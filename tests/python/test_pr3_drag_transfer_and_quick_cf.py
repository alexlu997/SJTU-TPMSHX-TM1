"""Independent-reference tests for design stage PR 3.

Covers:
1. Decision 1a-A: size transfer and unknown port transfer flags & scope text.
2. Decision 1b: water and Gyroid air HX geometry transfer.
3. Decision 1c-A: research admission of speeds inside application_u_mps outside [0.9 lo, 1.1 hi].
4. Opus C1: any transfer/extrapolation flag forces strict design_eligible == False in C++ result_stage.
5. Decision 5-A: Quick Design inertial cF scaling from preparation_df_v1.json and single-drag-basis rule.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from tm1.applications.design import verify_3d
from tm1.applications.design.cases import DesignCase
from tm1.applications.design.forward import forward
from tm1.applications.design.sizing import Design, size_fixed_cell
from tm1.applications.design.workflow import run_design
from tm1.cpp_interface import _native_df
from tm1.data_types.compute_config import (
    ComputeConfig,
    ExtrapPolicy,
    FluidConfig,
    GeometryConfig,
    PartialBCConfig,
    SolverConfig,
)
from tm1.data_types.portable_data import mutable_data
from tm1.physical_models.df_surrogate.experimental_correction import apply_correction, correction_scale
from tm1.postprocess.api import evaluate, evaluate_qualification
from tm1.postprocess.claims import EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED, claim_fields
from tm1.postprocess.research_admission import (
    NO_MEASURED_SPEED_DATA_NOTE,
    calibration_transfer_admission,
    evaluate_research_acceptance,
)
from tm1.preprocess.api import prepare_case, prepare_quick_design
from tm1.preprocess.quick_design import pressure_fractions, resolve_study_drag_basis
from tm1.run_control.diagnostics import QuickDesignDragVelocityError
from tm1.solvers.api import run_case


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DF_JSON_PATH = _REPO_ROOT / "python" / "model_configs" / "preparation_df_v1.json"
_DF_CSV_PATH = _REPO_ROOT / "python" / "physical_models" / "df_surrogate" / "_prebuilt" / "cfd_full_core_3cell_fixed_v2.csv"


def _independent_df_json() -> dict:
    return json.loads(_DF_JSON_PATH.read_text(encoding="utf-8"))


def _independent_smooth_k_cf(tpms: str, l_mm: float, t_mm: float) -> tuple[float, float]:
    """Independent bilinear lookup directly from the fixed CFD CSV resource."""
    rows = {}
    ls, ts = set(), set()
    with _DF_CSV_PATH.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["tp"] != tpms:
                continue
            lv = float(row["L_mm"])
            tv = float(row["t_mm"])
            ls.add(lv)
            ts.add(tv)
            rows[(lv, tv)] = (float(row["K_m2"]), float(row["cF_fixed_1_m"]))
    l_nodes = sorted(ls)
    t_nodes = sorted(ts)
    i = max(0, min(len(l_nodes) - 2, sum(x <= l_mm for x in l_nodes) - 1))
    j = max(0, min(len(t_nodes) - 2, sum(x <= t_mm for x in t_nodes) - 1))
    l0, l1 = l_nodes[i], l_nodes[i + 1]
    t0, t1 = t_nodes[j], t_nodes[j + 1]
    wl = (l_mm - l0) / (l1 - l0)
    wt = (t_mm - t0) / (t1 - t0)

    def _interp(idx: int) -> float:
        q00 = rows[(l0, t0)][idx]
        q10 = rows[(l1, t0)][idx]
        q01 = rows[(l0, t1)][idx]
        q11 = rows[(l1, t1)][idx]
        return (
            (1.0 - wl) * (1.0 - wt) * q00
            + wl * (1.0 - wt) * q10
            + (1.0 - wl) * wt * q01
            + wl * wt * q11
        )

    return _interp(0), _interp(1)


def _shanghai_air_water_cfg(
    *,
    tpms: str = "Gyroid",
    l_mm: float = 7.0,
    t_mm: float = 0.6,
    l_dom: float = 0.182,
    h_dom: float = 0.042,
    lz: float = 0.042,
    air_u: float = 12.0,
    water_u: float = 0.15,
    bc_a: PartialBCConfig | None = None,
    bc_b: PartialBCConfig | None = None,
    nz: int = 2,
    allow_extrap: bool = False,
) -> ComputeConfig:
    return ComputeConfig(
        fluid_A=FluidConfig(type="air", u_mps=air_u, T_in_K=400.0, P_in_Pa=150_000.0),
        fluid_B=FluidConfig(type="water", u_mps=water_u, T_in_K=300.0, P_in_Pa=200_000.0),
        geometry=GeometryConfig(
            tpms=tpms,
            L_cell_mm=l_mm,
            t_wall_mm=t_mm,
            L_dom_m=l_dom,
            H_dom_m=h_dom,
            Lz_m=lz if nz >= 2 else None,
        ),
        solver=SolverConfig(Nx=6, Ny=4, Nz=nz),
        bc_A=bc_a if bc_a is not None else PartialBCConfig(dir=0),
        bc_B=bc_b if bc_b is not None else PartialBCConfig(dir=1),
        extrap=ExtrapPolicy(allow=allow_extrap),
        df_mode="experimental",
    )


# ---------------------------------------------------------------------------
# 1. Decision 1a-A: Size transfer and unknown port transfer (separate flags)
# ---------------------------------------------------------------------------

def test_decision_1a_calibrated_shanghai_straight_and_staggered_have_zero_transfer_flags():
    shanghai_staggered_b = PartialBCConfig(
        dir=3,
        in_ctr=0.154,
        in_w=0.042,
        out_ctr=0.028,
        out_w=0.042,
    )
    cfg = _shanghai_air_water_cfg(bc_a=PartialBCConfig(dir=0), bc_b=shanghai_staggered_b)
    case = prepare_case(cfg, case_id="shanghai-calibrated")
    for side in ("A", "B"):
        app = case.parameters["df_application"][side]
        assert app.get("size_transfer", False) is False
        assert app.get("port_transfer", False) is False
        assert app.get("geometry_extrapolation", False) is False
        assert tuple(app.get("transfer_flags", ())) == ()


@pytest.mark.parametrize("tpms", ["Gyroid", "Diamond"])
def test_decision_1a_size_transfer_only_and_port_transfer_only_are_separate_flags(tpms):
    ref = _independent_df_json()
    expected_air_sf = float(ref["hx"]["sf"]["air"][tpms])
    expected_water_sf = float(ref["hx"]["sf"]["water"][tpms])

    # A) Non-Shanghai core size with full-open ports -> size_transfer ONLY (no port_transfer).
    cfg_size = _shanghai_air_water_cfg(tpms=tpms, l_dom=1.0, h_dom=0.5, lz=0.5)
    case_size = prepare_case(cfg_size, case_id=f"size-only-{tpms}")
    for side, expected_sf in (("A", expected_air_sf), ("B", expected_water_sf)):
        app = case_size.parameters["df_application"][side]
        assert app["scale_K"] == 1.0
        assert app["scale_F"] == pytest.approx(expected_sf, rel=0.0, abs=1e-15)
        assert app.get("size_transfer", False) is True
        assert app.get("port_transfer", False) is False
        assert app.get("geometry_extrapolation", False) is False
        assert tuple(app["transfer_flags"]) == ("size transfer",)
        assert "core drag only, no manifold loss, no physical validation at this size or port layout" in app["application_scope"]

    # B) Shanghai core size with custom partial port on B -> port_transfer ONLY on B, zero flags on A.
    custom_port = PartialBCConfig(dir=1, in_ctr=0.015, in_w=0.016, out_ctr=0.027, out_w=0.016)
    cfg_port = _shanghai_air_water_cfg(tpms=tpms, bc_b=custom_port)
    case_port = prepare_case(cfg_port, case_id=f"port-only-{tpms}")
    assert tuple(case_port.parameters["df_application"]["A"].get("transfer_flags", ())) == ()
    app_b = case_port.parameters["df_application"]["B"]
    assert app_b.get("size_transfer", False) is False
    assert app_b.get("port_transfer", False) is True
    assert tuple(app_b["transfer_flags"]) == ("unknown port transfer",)
    assert "core drag only, no manifold loss, no physical validation at this size or port layout" in app_b["application_scope"]

    # C) Both non-Shanghai size AND custom partial port on B -> both flags recorded separately.
    custom_meter_port = PartialBCConfig(dir=3, in_ctr=0.3, in_w=0.2, out_ctr=0.7, out_w=0.2)
    cfg_both = _shanghai_air_water_cfg(tpms=tpms, l_dom=1.0, h_dom=0.5, lz=0.5, bc_b=custom_meter_port)
    case_both = prepare_case(cfg_both, case_id=f"size-and-port-{tpms}")
    app_both = case_both.parameters["df_application"]["B"]
    assert app_both.get("size_transfer", False) is True
    assert app_both.get("port_transfer", False) is True
    assert tuple(app_both["transfer_flags"]) == ("size transfer", "unknown port transfer")


def test_decision_1a_guards_sco2_and_co2_unchanged():
    # sCO2 still rejects non-campaign domain and non-7/0.6 geometry.
    sco2_big = ComputeConfig(
        fluid_A=FluidConfig(type="sco2", u_mps=1.0, T_in_K=500.0, P_in_Pa=12e6),
        fluid_B=FluidConfig(type="sco2", u_mps=1.0, T_in_K=350.0, P_in_Pa=12e6),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=0.5, H_dom_m=0.5, Lz_m=0.5),
        solver=SolverConfig(Nx=4, Ny=4, Nz=2),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=1),
        df_mode="experimental",
    )
    with pytest.raises(ValueError, match="matching 0.182 x 0.042"):
        sco2_big.validate()

    # Plain CO2 keeps fixed CO2 factors (K0/2.5, 2.5*cF0) and is never replaced by Gyroid factors.
    co2_cfg = ComputeConfig(
        fluid_A=FluidConfig(type="co2", u_mps=0.5, T_in_K=350.0, P_in_Pa=9e6),
        fluid_B=FluidConfig(type="co2", u_mps=0.5, T_in_K=320.0, P_in_Pa=9e6),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=0.5, H_dom_m=0.2, Lz_m=0.2),
        solver=SolverConfig(Nx=4, Ny=4, Nz=2),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=1),
        extrap=ExtrapPolicy(allow=True),
        df_mode="experimental",
    )
    co2_case = prepare_case(co2_cfg, case_id="co2-invariant")
    for side in ("A", "B"):
        app = co2_case.parameters["df_application"][side]
        assert app["scale_K"] == pytest.approx(1.0 / 2.5)
        assert app["scale_F"] == pytest.approx(2.5)
        assert app["campaign"] == "co2-fixed-factors-20261009-v1"


# ---------------------------------------------------------------------------
# 2. Decision 1b (water part only): water non-7/0.6 geometry transfer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tpms,l_mm,t_mm", [
    ("Gyroid", 6.0, 0.5),
    ("Gyroid", 8.0, 0.4),
    ("Diamond", 6.0, 0.4),
    ("Diamond", 5.0, 0.35),
])
def test_decision_1b_water_non_7_06_uses_topology_hx_factor_with_geometry_transfer_flag(tpms, l_mm, t_mm):
    ref = _independent_df_json()
    expected_sf = float(ref["hx"]["sf"]["water"][tpms])
    other_tpms = "Diamond" if tpms == "Gyroid" else "Gyroid"
    other_sf = float(ref["hx"]["sf"]["water"][other_tpms])
    assert expected_sf != other_sf

    # Direct Python correction_scale / apply_correction check
    sK, sF, campaign, scope = correction_scale(tpms, "water", l_mm, t_mm, 0.15)
    assert float(sK) == 1.0
    assert float(sF) == pytest.approx(expected_sf, rel=0.0, abs=1e-15)
    assert campaign == "water-air-hx-7-6"
    assert scope == "HX-effective"

    k0, cf0 = _independent_smooth_k_cf(tpms, l_mm, t_mm)
    k_eff, cf_eff, meta = apply_correction(tpms, "water", l_mm, t_mm, k0, cf0, 0.15)
    assert float(k_eff) == pytest.approx(k0, rel=0.0, abs=1e-18)
    assert float(cf_eff) == pytest.approx(cf0 * expected_sf, rel=1e-14)
    assert meta["geometry_extrapolation"] is True
    assert "geometry transfer of drag calibration (water, single geometry source)" in meta["application_scope"]
    assert "geometry transfer of drag calibration (water, single geometry source)" in meta["transfer_flags"]

    # Full 3D preparation check (water/water non-7/0.6 on campaign size)
    cfg = ComputeConfig(
        fluid_A=FluidConfig(type="water", u_mps=0.15, T_in_K=350.0, P_in_Pa=200_000.0),
        fluid_B=FluidConfig(type="water", u_mps=0.15, T_in_K=300.0, P_in_Pa=200_000.0),
        geometry=GeometryConfig(tpms=tpms, L_cell_mm=l_mm, t_wall_mm=t_mm, L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042),
        solver=SolverConfig(Nx=6, Ny=4, Nz=2),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=1),
        df_mode="experimental",
    )
    case = prepare_case(cfg, case_id=f"water-1b-{tpms}-{l_mm}-{t_mm}")
    for side in ("A", "B"):
        app = case.parameters["df_application"][side]
        assert app["scale_F"] == pytest.approx(expected_sf, rel=0.0, abs=1e-15)
        assert app.get("geometry_extrapolation", False) is True
        assert app.get("size_transfer", False) is False
        assert "geometry transfer of drag calibration (water, single geometry source)" in app["application_scope"]
        assert "geometry transfer of drag calibration (water, single geometry source)" in app["transfer_flags"]


@pytest.mark.parametrize("l_mm,t_mm", [(5.0, 0.4), (6.0, 0.6), (4.0, 0.3)])
def test_decision_1b_air_specimen_query_rejects_outside_table(l_mm, t_mm):
    with pytest.raises(ValueError):
        correction_scale("Gyroid", "air", l_mm, t_mm, 12.0)


def _gyroid_air_reference(cell, wall):
    """Interpolate the raw specimen rows independently and normalize them at the HX geometry."""
    import numpy as np

    ref = _independent_df_json()
    specimen = ref["air_specimen"]
    hx = ref["hx"]

    def table(length, thickness):
        values = [np.interp(thickness, specimen["t_nodes_mm"], row) for row in specimen["sf"]["Gyroid"]]
        return np.interp(length, specimen["L_nodes_mm"], values)

    ratio = hx["sf"]["air"]["Gyroid"] / table(*hx["geometry_mm"])
    return table(cell, wall), table(cell, wall) * ratio


def test_gyroid_air_hx_transfer_and_specimen_separation():
    hx = _independent_df_json()["hx"]
    for cell, wall in [(7., .6), (6., .3), (6., .5), (8., .3), (8., .5), (7., .4),
                       (6.25, .35), (7.5, .45), (5., .4), (10., .7)]:
        raw, expected = _gyroid_air_reference(cell, wall)
        quick = _native_df.quick_side_selection("Gyroid", "air", cell, wall)
        selected = _native_df.selection("Gyroid", "air", cell, wall, 10., hx_design=True)
        transfer = (cell, wall) != (7., .6)
        assert quick["supported"] and quick["scope"] == "HX-effective"
        assert quick["campaign"] == hx["gyroid_air_calibration"]["version"]
        assert quick["geometry_transfer"] is transfer
        assert quick["scale_F"] == selected.scale_F == pytest.approx(expected, abs=1e-14, rel=0)
        if 6 <= cell <= 8 and .3 <= wall <= .5:
            for speed in (None, 10.):
                _, sf, campaign, scope = correction_scale("Gyroid", "air", cell, wall, speed)
                assert (campaign, scope) == ("air-specimen-friction", "core-calibrated")
                assert sf == pytest.approx(raw, abs=1e-15, rel=0)
        if (cell, wall) == (10., .7):
            # The multiplier has a limit here. The fixed CFD grid still excludes this cell.
            with pytest.raises(ValueError, match="CFD grid"):
                prepare_case(_shanghai_air_water_cfg(l_mm=cell, t_mm=wall), case_id="outside-cfd")
            continue
        cfg = _shanghai_air_water_cfg(l_mm=cell, t_mm=wall, air_u=10.)
        cfg.validate()
        app = prepare_case(cfg, case_id="air-geometry").parameters["df_application"]["A"]
        assert app["scale_K"] == 1. and app["scale_F"] == quick["scale_F"]
        assert app.get("geometry_extrapolation", False) is transfer
        if transfer:
            reason = hx["gyroid_air_geometry_transfer"]
            assert "ASSUMP-AIR-SF-GEOM-TRANSFER" in reason and "HX/specimen" in reason
            assert list(app["transfer_flags"]) == [reason]
            assert app["application_scope"] == reason
            assert app["geometry_application"] == "gyroid-air-geometry-transfer"
        else:
            assert app["scale_F"] == hx["sf"]["air"]["Gyroid"]
            assert "transfer_flags" not in app


@pytest.mark.parametrize("cell", [6., 5.])
def test_gyroid_air_hx_inlet_point_uses_the_design_factor_and_reason(cell):
    from tm1.applications.worker.query import tpms_point
    from tm1.physical_models.tpms_calc import compute

    args = ("Gyroid", cell, .4, 10., 365., 101325., 16., "air")
    smooth = compute(*args)
    _, expected = _gyroid_air_reference(cell, .4)
    cf = smooth["cF_df"] * expected
    gradient = smooth["mu"] * 10. / smooth["K_df"] + smooth["rho"] * cf * 10.**2
    point = compute(*args, df_mode="experimental")
    assert point["K_df"] == smooth["K_df"]
    assert point["cF_df"] == pytest.approx(cf, rel=1e-14)
    assert point["dP_per_L"] == pytest.approx(gradient, rel=1e-14)
    reply = tpms_point(*args, sco2_nu={}, co2_geometry=False, df_mode="experimental")
    assert reply["cF_df_1_m"] == point["cF_df"]
    assert reply["dP_per_L_Pa_m"] == point["dP_per_L"]

    _, sf, campaign, scope = correction_scale("Gyroid", "air", cell, .4, 10., hx_design=True)
    assert sf == pytest.approx(expected, rel=1e-14)
    hx = _independent_df_json()["hx"]
    assert (campaign, scope) == (hx["gyroid_air_calibration"]["version"], "HX-effective")
    _, applied, meta = apply_correction(
        "Gyroid", "air", cell, .4, smooth["K_df"], smooth["cF_df"], 10., hx_design=True)
    assert applied == point["cF_df"]
    assert meta["geometry_extrapolation"] is True
    assert meta["geometry_application"] == "gyroid-air-geometry-transfer"
    assert meta["transfer_flags"] == [hx["gyroid_air_geometry_transfer"]]
    assert meta["application_scope"] == hx["gyroid_air_geometry_transfer"]


def test_gyroid_air_hx_inlet_point_rejects_low_speed_but_specimen_uses_raw_table():
    from tm1.applications.protocol.framing import ProtocolError
    from tm1.applications.worker.query import tpms_point
    from tm1.physical_models.tpms_calc import compute

    args = ("Gyroid", 6., .4, 2., 365., 101325., 16., "air")
    with pytest.raises(ValueError, match="air HX experiment calibration requires .*m/s"):
        compute(*args, df_mode="experimental")
    with pytest.raises(ProtocolError, match="air HX experiment calibration requires .*m/s"):
        tpms_point(*args, sco2_nu={}, co2_geometry=False, df_mode="experimental")
    raw, _ = _gyroid_air_reference(6., .4)
    _, cf, meta = apply_correction("Gyroid", "air", 6., .4, 1., 1., 2.)
    assert cf == pytest.approx(raw, rel=1e-14)
    assert meta["scope"] == "core-calibrated" and "transfer_flags" not in meta


def test_gyroid_air_hx_calibrated_and_transferred_cells_share_one_study_basis():
    rows = []
    for cell, wall in ((7., .6), (6., .4)):
        cfg = _shanghai_air_water_cfg(l_mm=cell, t_mm=wall, air_u=10.)
        cfg.fluid_B = FluidConfig(type="air", u_mps=10., T_in_K=350., P_in_Pa=150_000.)
        prepared = prepare_case(cfg, case_id="air-study")
        app = prepared.parameters["df_application"]
        sources = {side: verify_3d._drag_source_entry(side, app[side], {}, cfg.df_mode) for side in ("A", "B")}
        rows.append({"eligibility": {"drag_sources": sources}})
    _, records, consistent, signatures = verify_3d._collect_per_side_drag_sources(rows)
    assert consistent and len(records) == len(signatures) == 1
    for side in ("A", "B"):
        calibrated, transferred = [row["eligibility"]["drag_sources"][side] for row in rows]
        assert calibrated["scale_F"] != transferred["scale_F"]
        assert "geometry_application" not in calibrated
        assert transferred["geometry_application"] == "gyroid-air-geometry-transfer"
        assert verify_3d._known_side_source_key(records[0][side]) == (
            "experimental", _independent_df_json()["hx"]["gyroid_air_calibration"]["version"], "HX-effective"
        )


def test_gyroid_air_hx_continuity_and_speed_window():
    def factor(cell, wall):
        return _native_df.quick_side_selection("Gyroid", "air", cell, wall)["scale_F"]

    for cell, wall in ((6., .4), (8., .4), (7., .3), (7., .5), (7., .6)):
        center = factor(cell, wall)
        for step in (-1e-8, 1e-8):
            assert factor(cell + step, wall) == pytest.approx(center, rel=0, abs=2e-8)
            assert factor(cell, wall + step) == pytest.approx(center, rel=0, abs=2e-8)
    for speed in (2., 24.60):
        cfg = _shanghai_air_water_cfg(l_mm=6., t_mm=.4, air_u=speed)
        with pytest.raises(ValueError, match="air HX experiment calibration requires"):
            cfg.validate()
        with pytest.raises(ValueError, match="air HX experiment calibration requires"):
            prepare_case(cfg, case_id="air-geometry-speed")


@pytest.mark.parametrize("cell", [6., 8.])
def test_gyroid_air_hx_exploration_only_at_10_mps(cell):
    cfg = _shanghai_air_water_cfg(l_mm=cell, t_mm=.4, air_u=10.)
    cfg.fluid_B = FluidConfig(type="air", u_mps=10., T_in_K=350., P_in_Pa=150_000.)
    field = run_case(prepare_case(cfg, case_id="air-geometry-10"))
    q = evaluate(field).qualification
    assert q["design"]["eligible"] is False
    assert tuple(q["design"]["reasons"]) == ("calibration_transfer",)
    assert tuple(q["design"]["transfer_flags"]) == ("A:geometry_extrapolation", "B:geometry_extrapolation")
    claims = claim_fields("run", q, applicability_evidence=field.metadata["applicability_evidence"])
    assert claims["experimental_validation"] == EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED
    for enabled in (False, True):
        acceptance = evaluate_research_acceptance(field, q, corner_limit=.05, allow_calibration_transfer=enabled)
        decision = verify_3d.detect_transfer_and_extrapolation_flags(field.metadata, q, claims, acceptance)
        assert decision["formal_eligible"] is False
        assert decision["exploration_eligible"] is enabled
        assert decision["exceptions_used"] == (["air_geometry_transfer"] if enabled else [])


@pytest.mark.parametrize("cell", [6., 8.])
def test_gyroid_air_quick_sizing_and_forward_use_hx_drag(cell):
    from tm1.physical_models.design_fluids import fluid_props
    from tm1.physical_models.tpms_calc import geometry

    props = [fluid_props("air", temp, 150_000.) for temp in (400., 350.)]
    area = geometry("Gyroid", cell, .4, 16.)["epsilon"] * .5 * .042**2
    dc = DesignCase(
        case=1, hot_fluid="air", T_in_h=400., P_in_h=150_000., mdot_h=10. * props[0].rho * area,
        cold_fluid="air", T_in_c=350., P_in_c=150_000., mdot_c=10. * props[1].rho * area,
        Q=100., dPlim_h=.2, dPlim_c=.2,
    )
    args = (dc, "Gyroid", cell, .4, .042, .182, "counter")
    sizing = pressure_fractions(*args, df_mode="experimental")
    result = forward(*args, df_mode="experimental")
    _, expected = _gyroid_air_reference(cell, .4)
    k0, cf0 = _independent_smooth_k_cf("Gyroid", cell, .4)
    for i, (side, temp, fraction) in enumerate((("A", 400., result.dP_hot_frac), ("B", 350., result.dP_cold_frac))):
        drag = result.drag_basis["sides"][side]
        assert drag["geometry_transfer"] is True
        assert drag["scale_F"] == pytest.approx(expected, rel=1e-14)
        flux = 10. * props[i].rho
        force = props[i].mu * flux / k0 + expected * cf0 * flux**2
        p_out = math.sqrt(150_000.**2 - 2. * 287.05 * temp * .182 * force)
        assert sizing[i] == pytest.approx((150_000. - p_out) / 150_000., rel=1e-12)
        assert fraction == pytest.approx(sizing[i], rel=1e-12)


# ---------------------------------------------------------------------------
# 3. Decision 1c-A: Research speed admission + hard preparation ceiling
# ---------------------------------------------------------------------------

def test_decision_1c_air_6mps_admitted_in_research_mode_and_24_60mps_hard_rejected():
    # 24.60 m/s exceeds application_u_mps upper bound (24.549241742563378 m/s) -> preparation hard rejects.
    cfg_hi = _shanghai_air_water_cfg(l_dom=1.0, h_dom=0.5, lz=0.5, air_u=24.60, water_u=0.15)
    with pytest.raises(ValueError, match="HX experiment calibration requires"):
        prepare_case(cfg_hi, case_id="air-24-60-hard-reject")

    # 6.0 m/s is inside application_u_mps [3.9128, 24.5492] but outside [0.9*8.0097, 1.1*22.4457].
    cfg_6 = ComputeConfig(
        fluid_A=FluidConfig(type="air", u_mps=6.0, T_in_K=400.0, P_in_Pa=150_000.0),
        fluid_B=FluidConfig(type="air", u_mps=10.0, T_in_K=350.0, P_in_Pa=150_000.0),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5),
        solver=SolverConfig(Nx=8, Ny=4, Nz=4, max_outer_ltne=25),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=2),
        extrap=ExtrapPolicy(allow=True),
        df_mode="experimental",
    )
    case_6 = prepare_case(cfg_6, case_id="air-6mps-research")
    assert case_6.parameters["df_application"]["A"]["extrapolated"] is True

    field = run_case(case_6)
    perf = evaluate(field)
    q = perf.qualification
    assert q["convergence"]["passed"] is True
    assert q["design"]["eligible"] is False
    assert "calibration_transfer" in q["design"]["reasons"]
    assert "speed_extrapolation" in q["design"]["reasons"]
    assert "A:df_velocity_extrapolated" in q["design"]["speed_extrapolation_flags"]
    assert "A:df_velocity_extrapolated" not in q["design"]["transfer_flags"]
    assert q["applicability"]["status"] == "failed"

    # Without 1c-A enabled, research acceptance rejects.
    acc_off = evaluate_research_acceptance(
        field, q,
        corner_limit=0.05,
        allow_df_speed_admission=False,
        allow_calibration_transfer=True,
    )
    assert acc_off["passed"] is False

    # With 1c-A + 1a enabled, research acceptance admits while keeping strict speed reject reason & no-data note.
    acc_on = evaluate_research_acceptance(
        field, q,
        corner_limit=0.05,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
    )
    assert acc_on["passed"] is True, f"unexpected reject: {acc_on}"
    assert acc_on["strict_passed"] is False
    speed_info = acc_on["df_speed_admission"]
    assert speed_info["passed"] is True
    assert "no measured data at this speed" in speed_info["note"]
    assert len(speed_info["strict_reasons"]) >= 1
    assert acc_on["calibration_transfer"]["passed"] is True
    assert any("size_transfer" in f for f in acc_on["calibration_transfer"]["admitted_flags"])


def test_decision_1c_does_not_bypass_g01_inlet_re_and_low_re_share_rejection():
    """G01 negative check: inlet water Re < 81 (e.g. ~70 / 54.25) and >5% low-Re share still reject with 1c-A on."""
    cfg = _shanghai_air_water_cfg(air_u=12.0, water_u=0.0175, allow_extrap=True)
    cfg.solver = SolverConfig(Nx=8, Ny=4, Nz=2)
    case = prepare_case(cfg, case_id="g01-negative-check")
    field = run_case(case)
    perf = evaluate(field)
    q = perf.qualification
    assert q["design"]["eligible"] is False

    acc = evaluate_research_acceptance(
        field, q,
        corner_limit=0.05,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
    )
    assert acc["passed"] is False
    assert acc["low_re_corners"]["passed"] is False


# ---------------------------------------------------------------------------
# 4. Opus C1: Hard strict design_eligible block in native/postprocess/result_stage.cpp
# ---------------------------------------------------------------------------

def test_opus_c1_meter_scale_air_10mps_all_seven_gates_pass_yet_design_eligible_false():
    cfg = ComputeConfig(
        fluid_A=FluidConfig(type="air", u_mps=10.0, T_in_K=400.0, P_in_Pa=150_000.0),
        fluid_B=FluidConfig(type="air", u_mps=10.0, T_in_K=350.0, P_in_Pa=150_000.0),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5),
        solver=SolverConfig(Nx=8, Ny=4, Nz=4, max_outer_ltne=25),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=2),
        df_mode="experimental",
    )
    case = prepare_case(cfg, case_id="c1-meter-10mps")
    field = run_case(case)
    perf = evaluate(field)
    q = perf.qualification

    # Every one of the independent numeric/scope gates must pass.
    for gate_name in ("execution", "convergence", "physical", "applicability", "metrics", "model_scope"):
        assert q[gate_name]["passed"] is True, f"gate {gate_name} failed unexpectedly: {q[gate_name]}"
    # Yet C1 hard rule in native result_stage.cpp forces design_eligible == False!
    assert q["design"]["eligible"] is False
    assert q["design"]["status"] == "rejected"
    assert q["optimization"]["passed"] is False
    assert "calibration_transfer" in q["design"]["reasons"]
    assert tuple(q["design"]["transfer_flags"]) == ("A:size_transfer", "B:size_transfer")
    assert field.metadata.get("experimental_validation", EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED) == EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED


@pytest.mark.parametrize("fluid_a,flag_name,expected_tag,approved_by_ct", [
    ("air", "size_transfer", "A:size_transfer", True),
    ("air", "port_transfer", "A:port_transfer", True),
    ("water", "geometry_extrapolation", "A:geometry_extrapolation", True),
    ("air", "geometry_extrapolation", "A:geometry_extrapolation", False),
    ("air", "continuous_transfer", "A:transfer_policy=frozen-hx-7-0.6-trend", False),
    ("air", "velocity_extrapolation", "A:df_velocity_extrapolated", False),
])
def test_opus_c1_every_transfer_or_extrapolation_flag_blocks_strict_design_eligible(
    fluid_a, flag_name, expected_tag, approved_by_ct,
):
    u_a = 12.0 if fluid_a == "air" else 0.15
    t_a = 400.0 if fluid_a == "air" else 350.0
    p_a = 150_000.0 if fluid_a == "air" else 200_000.0
    cfg = ComputeConfig(
        fluid_A=FluidConfig(type=fluid_a, u_mps=u_a, T_in_K=t_a, P_in_Pa=p_a),
        fluid_B=FluidConfig(type="air", u_mps=12.0, T_in_K=320.0, P_in_Pa=150_000.0),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042),
        solver=SolverConfig(Nx=6, Ny=4, Nz=2),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=1),
        df_mode="experimental",
    )
    case = prepare_case(cfg, case_id=f"c1-flag-{flag_name}")
    field = run_case(case)
    base_perf = evaluate(field)
    assert base_perf.qualification["design"]["eligible"] is True

    # Mutate only a mutable copy of df_metadata on field to inject the flag, then re-run evaluate_qualification.
    df_meta = mutable_data(field.metadata["df_metadata"])
    if flag_name == "velocity_extrapolation":
        df_meta["A"]["extrapolated"] = True
    elif flag_name == "continuous_transfer":
        df_meta["A"]["transfer_policy"] = "frozen-hx-7-0.6-trend"
    else:
        df_meta["A"][flag_name] = True
        if flag_name == "geometry_extrapolation" and fluid_a == "water":
            df_meta["A"]["geometry_application"] = "water-geometry-transfer"
    mutated_field = replace(field, metadata={**mutable_data(field.metadata), "df_metadata": df_meta})
    q = evaluate_qualification(mutated_field, base_perf.metrics)
    assert q["design"]["eligible"] is False
    assert q["design"]["status"] == "rejected"
    if flag_name == "velocity_extrapolation":
        assert "speed_extrapolation" in q["design"]["reasons"]
        assert "calibration_transfer" not in q["design"]["reasons"]
        assert expected_tag in q["design"]["speed_extrapolation_flags"]
        assert "transfer_flags" not in q["design"]
    else:
        assert "calibration_transfer" in q["design"]["reasons"]
        assert "speed_extrapolation" not in q["design"]["reasons"]
        assert expected_tag in q["design"]["transfer_flags"]
        assert "speed_extrapolation_flags" not in q["design"]
        ct = calibration_transfer_admission(mutated_field, q, q["design"]["transfer_flags"])
        assert ct["passed"] is approved_by_ct


# ---------------------------------------------------------------------------
# 5. Decision 5-A: Quick Design inertial cF scaling & single-drag-basis rule
# ---------------------------------------------------------------------------

def test_decision_5a_quick_design_scales_only_cf_and_matches_independent_formula():
    ref = _independent_df_json()
    expected_sf_air_g = float(ref["hx"]["sf"]["air"]["Gyroid"])
    expected_sf_water_g = float(ref["hx"]["sf"]["water"]["Gyroid"])
    # air_specimen L_nodes=[6.0, 8.0], t_nodes=[0.3, 0.4, 0.5] -> (8.0, 0.5) is [1][2]
    expected_sf_air_d85 = float(ref["air_specimen"]["sf"]["Diamond"][1][2])

    # Verify _native_df.quick_side_selection returns exact JSON values (no copied constants).
    sel_air_g = _native_df.quick_side_selection("Gyroid", "air", 7.0, 0.6)
    assert sel_air_g["supported"] is True and sel_air_g["scale_F"] == pytest.approx(expected_sf_air_g, rel=0.0, abs=1e-15)
    sel_water_g65 = _native_df.quick_side_selection("Gyroid", "water", 6.0, 0.5)
    assert sel_water_g65["supported"] is True and sel_water_g65["scale_F"] == pytest.approx(expected_sf_water_g, rel=0.0, abs=1e-15)
    assert sel_water_g65["geometry_transfer"] is True
    sel_air_d85 = _native_df.quick_side_selection("Diamond", "air", 8.0, 0.5)
    assert sel_air_d85["supported"] is True and sel_air_d85["scale_F"] == pytest.approx(expected_sf_air_d85, rel=0.0, abs=1e-15)
    # Diamond air outside the specimen table stays smooth.
    sel_air_54 = _native_df.quick_side_selection("Diamond", "air", 5.0, 0.4)
    assert sel_air_54["supported"] is False and sel_air_54["scale_F"] == 1.0
    # sCO2 and CO2 stay smooth in quick design (never replaced with Gyroid/Diamond air/water factors).
    assert _native_df.quick_side_selection("Gyroid", "sco2", 7.0, 0.6)["supported"] is False
    assert _native_df.quick_side_selection("Gyroid", "co2", 7.0, 0.6)["supported"] is False

    # Compare Quick Design forward() smooth vs experimental on air/water Gyroid 7/0.6 at identical (s, Lx):
    # K0 and Nu are unchanged, so Q_W and T_out MUST be bit-identical, while dP matches exact cF scaling!
    dc = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=0.01,
        cold_fluid="water", T_in_c=300.0, P_in_c=200_000.0, mdot_c=0.15,
        Q=2_000.0, dPlim_h=0.50, dPlim_c=0.50,
    )
    f_smooth = forward(dc, "Gyroid", 7.0, 0.6, s=0.042, Lx=0.182,
                       arrangement="cross", height=0.042, prop_model="const", df_mode="cfd_smooth")
    f_exp = forward(dc, "Gyroid", 7.0, 0.6, s=0.042, Lx=0.182,
                    arrangement="cross", height=0.042, prop_model="const", df_mode="experimental")

    # Thermal outputs (K0/Nu unchanged) are bit-identical!
    assert f_exp.Q_hot == f_smooth.Q_hot
    assert f_exp.Q_cold == f_smooth.Q_cold
    assert f_exp.T_out_hot == f_smooth.T_out_hot
    assert f_exp.T_out_cold == f_smooth.T_out_cold

    # Independent 1D D-F formula check for both air (compressible) and water (incompressible).
    prep_exp = prepare_quick_design(
        dc, "Gyroid", 7.0, 0.6, s=0.042, Lx=0.182,
        arrangement="cross", height=0.042, prop_model="const", df_mode="experimental",
        case_id="quick-5a-formula-check",
    )
    k0, cf0 = _independent_smooth_k_cf("Gyroid", 7.0, 0.6)
    eps_a = float(prep_exp.design_fields["eps_A"].flat[0])
    r_air = 287.05  # Fixed isothermal 1D air gas constant used by df_compressible.
    from tm1.physical_models.design_fluids import fluid_props
    pa = fluid_props("air", dc.T_in_h, dc.P_in_h)
    g_a = dc.mdot_h / (eps_a * (0.042 * 0.042))
    force_a = pa.mu * g_a / k0 + (expected_sf_air_g * cf0) * g_a * g_a
    p_out_a = math.sqrt(dc.P_in_h ** 2 - 2.0 * r_air * dc.T_in_h * 0.182 * force_a)
    expected_dp_frac_a = (dc.P_in_h - p_out_a) / dc.P_in_h
    assert f_exp.dP_hot_frac == pytest.approx(expected_dp_frac_a, rel=1e-12)

    pb = fluid_props("water", dc.T_in_c, dc.P_in_c)
    u_b = dc.mdot_c / (pb.rho * eps_a * (0.182 * 0.042))
    expected_dp_frac_b = 0.042 * (pb.mu * u_b / k0 + pb.rho * (expected_sf_water_g * cf0) * u_b * u_b) / dc.P_in_c
    assert f_exp.dP_cold_frac == pytest.approx(expected_dp_frac_b, rel=1e-12)
    assert f_exp.dP_hot_frac > f_smooth.dP_hot_frac
    assert f_exp.dP_cold_frac > f_smooth.dP_cold_frac


def test_decision_5a_quick_design_sizing_and_forward_agree_and_study_never_mixes_drag_bases():
    dc = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=2.0,
        cold_fluid="air", T_in_c=350.0, P_in_c=150_000.0, mdot_c=2.0,
        Q=85_000.0, dPlim_h=0.15, dPlim_c=0.15,
    )
    # 1. Single-cell sizing under df_mode='experimental' agrees with final forward()!
    d_exp = size_fixed_cell(
        [dc], "Gyroid", 7.0, 0.6,
        arrangement="cross", prop_model="mean",
        max_span_m=2.0, max_length_m=2.0, df_mode="experimental",
    )
    assert d_exp.feasible is True
    fw_exp = forward(
        dc, "Gyroid", 7.0, 0.6, d_exp.s, d_exp.Lx,
        arrangement="cross", prop_model="mean", df_mode="experimental",
    )
    assert d_exp.percase[0]["dP_hot_frac"] == pytest.approx(fw_exp.dP_hot_frac, rel=1e-12)
    assert d_exp.percase[0]["dP_cold_frac"] == pytest.approx(fw_exp.dP_cold_frac, rel=1e-12)
    # Size must grow compared to smooth because cF is 2.8475x larger.
    d_smooth = size_fixed_cell(
        [dc], "Gyroid", 7.0, 0.6,
        arrangement="cross", prop_model="mean",
        max_span_m=2.0, max_length_m=2.0, df_mode="cfd_smooth",
    )
    assert d_exp.V > d_smooth.V
    # Smooth Design must not leak a drag_basis field into asdict() or record rows (D1 parity).
    from dataclasses import asdict
    from tm1.applications.design.record import candidate_row
    assert "drag_basis" not in asdict(d_smooth)
    assert "drag_basis" not in candidate_row(d_smooth)
    assert "drag_basis" in candidate_row(d_exp)

    # 2. Mixed-basis study (Diamond 7/0.5 specimen + Diamond 7/0.6 HX) MUST NOT mix drag bases:
    #    stays smooth for the entire study and records why!
    basis = resolve_study_drag_basis([dc], [("Diamond", 7.0, 0.5), ("Diamond", 7.0, 0.6)], df_mode="experimental")
    assert basis["requested_df_mode"] == "experimental"
    assert basis["effective_df_mode"] == "cfd_smooth"
    assert basis["stayed_smooth"] is True
    assert "mix" in basis["reason"].lower()

    # And run_design applies that single-drag-basis rule end-to-end (results match cfd_smooth!).
    mixed_nodes = dict(topo=["Diamond"], l=[7.0], t=[0.5, 0.6])
    res_mixed, best_mixed = run_design(
        [dc], mode="auto", arrangement="cross",
        nodes=mixed_nodes,
        prop_model="const", max_span_m=2.0, max_length_m=2.0,
        n_jobs=1, df_mode="experimental",
    )
    res_smooth, _ = run_design(
        [dc], mode="auto", arrangement="cross",
        nodes=mixed_nodes,
        prop_model="const", max_span_m=2.0, max_length_m=2.0,
        n_jobs=1, df_mode="cfd_smooth",
    )
    assert [d.V for d in res_mixed] == [d.V for d in res_smooth]
    assert best_mixed is not None

    # 3. Water-water multi-geometry study (Gyroid 6/0.5 and 7/0.6) shares ONE constant water Gyroid
    #    HX factor (Decision 1b water part) -> stays experimental cleanly across the whole study!
    dc_ww = DesignCase(
        case=1,
        hot_fluid="water", T_in_h=350.0, P_in_h=300_000.0, mdot_h=1.0,
        cold_fluid="water", T_in_c=300.0, P_in_c=300_000.0, mdot_c=1.0,
        Q=25_000.0, dPlim_h=0.20, dPlim_c=0.20,
    )
    basis_ww = resolve_study_drag_basis(
        [dc_ww], [("Gyroid", 6.0, 0.5), ("Gyroid", 7.0, 0.6)], df_mode="experimental",
    )
    assert basis_ww["effective_df_mode"] == "experimental"
    assert basis_ww["stayed_smooth"] is False


def test_verify_3d_real_end_to_end_approved_exceptions_and_unapproved_block(monkeypatch):
    """End-to-end verify_3d check on real 3D solve: C1 size transfer -> exploration only; unapproved -> none."""
    case = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=400.0, P_in_h=200_000.0, mdot_h=2.0,
        cold_fluid="air", T_in_c=350.0, P_in_c=200_000.0, mdot_c=2.2,
        Q=10_000.0, dPlim_h=0.50, dPlim_c=0.50,
    )
    cand = Design(
        feasible=True, topo="Gyroid", l=7.0, t=0.6,
        s=0.60, Lx=0.50, arrangement="cross",
        V=0.60 * 0.50 * 0.60, weight=100.0,
        dP_hot_max=0.05, dP_cold_max=0.05, T_out_hot_max=370.0,
        reason="", percase=[], height=0.60, Re_hot_max=2000.0, Re_cold_max=2000.0,
    )
    # Run one real 3D solve on a fast coarse grid to obtain genuine FieldResult + PerformanceResult.
    cfg = verify_3d.build_3d_config(cand, case, grid=(8, 4, 4), port_template="full_open", df_mode="experimental")
    cfg.solver.max_outer_ltne = 25
    real_case = verify_3d.prepare_fixed_mass_flow_case(
        cfg,
        mass_flow_A_kg_s=case.mdot_h,
        mass_flow_B_kg_s=case.mdot_c,
        case_id="verify-3d-real-c1",
    )
    real_field = run_case(real_case)
    real_perf = evaluate(real_field)
    assert real_perf.qualification["design"]["eligible"] is False
    assert "calibration_transfer" in real_perf.qualification["design"]["reasons"]

    # Reuse the real FieldResult/PerformanceResult in verify_candidates_3d to test track selection cleanly.
    def _run_track(field_obj, perf_obj, *, allow_ct, allow_spd):
        monkeypatch.setattr(verify_3d, "prepare_fixed_mass_flow_case", lambda c, **kw: real_case)
        monkeypatch.setattr(verify_3d, "run_case", lambda c, **kw: field_obj)
        monkeypatch.setattr(verify_3d, "evaluate", lambda f, **kw: perf_obj)
        return verify_3d.verify_candidates_3d(
            [cand], [case],
            top_k=1,
            df_mode="experimental",
            port_template="full_open",
            coarse_grid=(8, 4, 4),
            fine_grid=(16, 8, 8),
            allow_calibration_transfer=allow_ct,
            allow_df_speed_admission=allow_spd,
        )

    # 1. Approved size transfer with allow_calibration_transfer=True -> exploration (NEVER formal).
    rep_size = _run_track(real_field, real_perf, allow_ct=True, allow_spd=False)
    assert rep_size["recommendation_track"] == "exploration"
    assert rep_size["recommended"] is not None
    assert rep_size["physical_validation"] == EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED
    assert rep_size["candidates"][0]["fine_conditions"][0]["claims"]["experimental_validation"] == EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED

    # 2. Size transfer with allow_calibration_transfer=False -> none.
    rep_off = _run_track(real_field, real_perf, allow_ct=False, allow_spd=False)
    assert rep_off["recommendation_track"] == "none"
    assert rep_off["recommended"] is None

    # 3. Unapproved continuous_transfer flag injected -> ALWAYS none!
    df_meta = mutable_data(real_field.metadata["df_metadata"])
    df_meta["A"]["transfer_policy"] = "frozen-hx-7-0.6-trend"
    bad_field = replace(real_field, metadata={**mutable_data(real_field.metadata), "df_metadata": df_meta})
    bad_perf = evaluate(bad_field)
    rep_bad = _run_track(bad_field, bad_perf, allow_ct=True, allow_spd=True)
    assert rep_bad["recommendation_track"] == "none"
    assert rep_bad["recommended"] is None


# ---------------------------------------------------------------------------
# 6. Astra Round 1 review regressions (R1-01, R1-03 .. R1-08, R1-10)
# ---------------------------------------------------------------------------

def test_r1_01_water_geometry_transfer_array_lengths_and_nonfinite_guards():
    import numpy as np

    # Scalar broadcast works cleanly for water non-7/0.6.
    sel_scalar = _native_df.selection(
        "Gyroid", "water", np.asarray(6.0), np.asarray(0.5), np.asarray(0.15), transfer=False,
    )
    assert bool(sel_scalar.flags & 8) is True  # TPMSHX_DF_FLAG_GEOMETRY_TRANSFER
    assert sel_scalar.scale_F == pytest.approx(
        float(_independent_df_json()["hx"]["sf"]["water"]["Gyroid"]), rel=0, abs=1e-15,
    )

    # Unequal-length vectors: check lengths and walls by their own sizes without OOB read.
    sel_unequal = _native_df.selection(
        "Gyroid", "water",
        np.asarray([6.0, 7.0], dtype=np.float64),
        np.asarray([0.4, 0.5, 0.6], dtype=np.float64),
        np.asarray(0.15),
        transfer=False,
    )
    assert bool(sel_unequal.flags & 8) is True

    # Out-of-table entry in the tail of walls (index >= len(lengths)) MUST be rejected!
    with pytest.raises(ValueError, match="CFD table"):
        _native_df.selection(
            "Gyroid", "water",
            np.asarray([6.0], dtype=np.float64),
            np.asarray([0.4, 0.9], dtype=np.float64),
            np.asarray(0.15),
            transfer=False,
        )

    # NaN / Inf in lengths or walls MUST be rejected!
    for bad_l, bad_t in (
        (np.asarray([math.nan]), np.asarray([0.5])),
        (np.asarray([math.inf]), np.asarray([0.5])),
        (np.asarray([6.0]), np.asarray([math.nan])),
        (np.asarray([6.0]), np.asarray([-math.inf])),
    ):
        with pytest.raises(ValueError, match="CFD table"):
            _native_df.selection("Gyroid", "water", bad_l, bad_t, np.asarray(0.15), transfer=False)


def test_r1_03_unknown_transfer_flags_and_unapproved_source_block_eligibility_and_recommendation():
    cfg = _shanghai_air_water_cfg(l_dom=0.182, h_dom=0.042, lz=0.042, air_u=12.0, water_u=0.15)
    cfg.solver = SolverConfig(Nx=6, Ny=4, Nz=2, max_outer_ltne=20)
    case = prepare_case(cfg, case_id="r1-03-base")
    field = run_case(case)

    # 1. Inject an unknown transfer flag in df_metadata -> strict ineligible AND research rejects.
    meta_unknown = mutable_data(field.metadata)
    meta_unknown["df_metadata"]["A"]["transfer_flags"] = ["experimental_custom_flag"]
    field_unknown = replace(field, metadata=meta_unknown)
    perf_unknown = evaluate(field_unknown)
    assert perf_unknown.qualification["design"]["eligible"] is False
    assert "calibration_transfer" in perf_unknown.qualification["design"]["reasons"]
    assert any("experimental_custom_flag" in f for f in perf_unknown.qualification["design"]["transfer_flags"])
    acc_unknown = evaluate_research_acceptance(
        field_unknown, perf_unknown.qualification,
        allow_calibration_transfer=True, allow_df_speed_admission=True,
    )
    assert acc_unknown["passed"] is False

    # 2. Inject an unknown transfer flag in parameters.df_application -> also blocked!
    meta_app_unknown = mutable_data(field.metadata)
    meta_app_unknown["parameters"]["df_application"]["B"]["transfer_flags"] = ["unapproved_port_model"]
    field_app_unknown = replace(field, metadata=meta_app_unknown)
    perf_app_unknown = evaluate(field_app_unknown)
    assert perf_app_unknown.qualification["design"]["eligible"] is False
    assert evaluate_research_acceptance(
        field_app_unknown, perf_app_unknown.qualification,
        allow_calibration_transfer=True, allow_df_speed_admission=True,
    )["passed"] is False

    # 3. size_transfer on a CFD-smooth-wall source is NOT an approved 1a exception!
    meta_smooth_size = mutable_data(field.metadata)
    meta_smooth_size["parameters"]["df_application"]["A"]["scope"] = "CFD-smooth-wall"
    meta_smooth_size["parameters"]["df_application"]["A"]["campaign"] = "water-sco2-cfd-fixed-v2"
    meta_smooth_size["parameters"]["df_application"]["A"]["size_transfer"] = True
    meta_smooth_size["df_metadata"]["A"]["scope"] = "CFD-smooth-wall"
    meta_smooth_size["df_metadata"]["A"]["campaign"] = "water-sco2-cfd-fixed-v2"
    field_smooth_size = replace(field, metadata=meta_smooth_size)
    perf_smooth_size = evaluate(field_smooth_size)
    assert perf_smooth_size.qualification["design"]["eligible"] is False
    adm = calibration_transfer_admission(
        field_smooth_size,
        perf_smooth_size.qualification,
        perf_smooth_size.qualification["design"]["transfer_flags"],
    )
    assert adm["passed"] is False
    assert any("HX-effective" in r for r in adm["reasons"])
    assert evaluate_research_acceptance(
        field_smooth_size, perf_smooth_size.qualification,
        allow_calibration_transfer=True, allow_df_speed_admission=True,
    )["passed"] is False


def test_r1_04_quick_design_enforces_application_u_window_without_switching_to_smooth():
    # Direct pressure_fractions / forward reject speeds outside application_u_mps.
    dc_slow = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=350.0, P_in_h=101_325.0, mdot_h=1.0,
        cold_fluid="water", T_in_c=300.0, P_in_c=200_000.0, mdot_c=10.0,
        Q=25_000.0, dPlim_h=0.05, dPlim_c=0.10,
    )
    # At s=1.0 m, Lx=0.5 m: air u_in ~ 2.9 m/s < 3.9128 m/s (application_u_mps lower bound).
    with pytest.raises(QuickDesignDragVelocityError) as exc_low:
        pressure_fractions(dc_slow, "Gyroid", 7.0, 0.6, s=1.0, Lx=0.5, arrangement="cross", df_mode="experimental")
    assert exc_low.value.details["side"] == "A"
    assert exc_low.value.details["fluid"] == "air"
    assert exc_low.value.details["inlet_u_mps"] < exc_low.value.details["application_u_mps"][0]

    # At s=0.10 m, Lx=0.5 m: air u_in ~ 290 m/s > 24.55 m/s (application_u_mps upper bound).
    with pytest.raises(QuickDesignDragVelocityError) as exc_high:
        forward(dc_slow, "Gyroid", 7.0, 0.6, s=0.10, Lx=0.5, arrangement="cross", prop_model="const", df_mode="experimental")
    assert exc_high.value.details["side"] == "A"
    assert exc_high.value.details["inlet_u_mps"] > exc_high.value.details["application_u_mps"][1]

    # Tiny flow where NO s in [0.028, 0.45] m can reach u_in >= 3.9128 m/s -> rejected with quick.df_velocity_window,
    # NEVER silently switched to cfd_smooth!
    dc_impossible = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=350.0, P_in_h=101_325.0, mdot_h=1e-4,
        cold_fluid="water", T_in_c=300.0, P_in_c=200_000.0, mdot_c=0.05,
        Q=2.0, dPlim_h=0.50, dPlim_c=0.50,
    )
    d_rej = size_fixed_cell(
        [dc_impossible], "Gyroid", 7.0, 0.6,
        arrangement="cross", prop_model="const",
        max_span_m=0.45, max_length_m=0.45, df_mode="experimental",
    )
    assert d_rej.feasible is False
    assert d_rej.code == "quick.df_velocity_window"
    assert d_rej.drag_basis["effective_df_mode"] == "experimental"
    assert d_rej.drag_basis["stayed_smooth"] is False


def test_r1_05_refinement_and_cli_verify_3d_inherit_study_drag_basis(tmp_path, monkeypatch):
    from tm1.applications.design import cli, optimize, workflow

    # Keep Nelder-Mead iterations small in unit tests while exercising the full refine=True path.
    orig_wsj = optimize.warm_start_joint
    seen_bases = []

    def _fast_wsj(*args, **kwargs):
        seen_bases.append(kwargs.get("_study_drag_basis"))
        kwargs.setdefault("maxiter", 2)
        return orig_wsj(*args, **kwargs)

    monkeypatch.setattr(optimize, "warm_start_joint", _fast_wsj)

    # 1. Mixed-basis auto study with refine=True MUST keep stayed_smooth through refinement!
    dc = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=380.0, P_in_h=200_000.0, mdot_h=0.5,
        cold_fluid="air", T_in_c=300.0, P_in_c=200_000.0, mdot_c=0.5,
        Q=8_000.0, dPlim_h=0.10, dPlim_c=0.10,
    )
    mixed_nodes = dict(topo=["Diamond"], l=[7.0], t=[0.5, 0.6])
    res_exp, best_exp = run_design(
        [dc], mode="auto", arrangement="cross", nodes=mixed_nodes,
        refine=True, prop_model="const", max_span_m=0.60, max_length_m=0.60,
        n_jobs=1, df_mode="experimental",
    )
    res_smooth, best_smooth = run_design(
        [dc], mode="auto", arrangement="cross", nodes=mixed_nodes,
        refine=True, prop_model="const", max_span_m=0.60, max_length_m=0.60,
        n_jobs=1, df_mode="cfd_smooth",
    )
    assert best_exp is not None and best_smooth is not None
    assert seen_bases[0] is not None and seen_bases[0]["stayed_smooth"] is True
    assert [d.V for d in res_exp] == [d.V for d in res_smooth]
    assert all(d.drag_basis["stayed_smooth"] is True for d in res_exp)
    assert best_exp.drag_basis["effective_df_mode"] == "cfd_smooth"

    # 2. CLI --df-mode experimental --verify-3d inherits experimental, never silently cfd_smooth.
    xlsx = tmp_path / "cases.xlsx"
    xlsx.write_bytes(b"")
    out_xlsx = tmp_path / "out.xlsx"
    values, _ = cli.route_values([
        "--xlsx", str(xlsx), "--out", str(out_xlsx),
        "--df-mode", "experimental", "--verify-3d",
    ])
    assert values["df_mode"] == "experimental"
    assert values["verify_3d"]["df_mode"] == "experimental"

    # 3. CLI rejects mismatched --df-mode experimental + --verify-df-mode cfd_smooth.
    with pytest.raises(SystemExit):
        cli.route_values([
            "--xlsx", str(xlsx), "--out", str(out_xlsx),
            "--df-mode", "experimental", "--verify-3d", "--verify-df-mode", "cfd_smooth",
        ])

    # 4. Workflow rejects verify_3d under experimental when screening stayed smooth!
    with pytest.raises(ValueError, match="stayed smooth"):
        workflow._run_verification_3d(
            res_exp, [dc],
            dict(df_mode="experimental", k_s_W_mK=16.0, rho_s_kg_m3=7900.0,
                 verify_3d=dict(enabled=True, df_mode="experimental")),
            control=None,
        )


def test_r1_06_per_candidate_drag_basis_records_own_scale_f_and_geometry_transfer():
    # The same Gyroid air HX basis gives a different factor for each candidate.
    dc_air = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=1.0,
        cold_fluid="air", T_in_c=350.0, P_in_c=150_000.0, mdot_c=1.0,
        Q=25_000.0, dPlim_h=0.10, dPlim_c=0.10,
    )
    res_air, _ = run_design(
        [dc_air], mode="auto", arrangement="cross",
        nodes=dict(topo=["Gyroid"], l=[6.0, 8.0], t=[0.5]),
        prop_model="const", max_span_m=2.0, max_length_m=2.0,
        n_jobs=1, df_mode="experimental",
    )
    assert len(res_air) == 2
    study = resolve_study_drag_basis([dc_air], [("Gyroid", 7., .6), ("Gyroid", 6., .4),
                                                ("Gyroid", 5., .4)], df_mode="experimental")
    assert not study["stayed_smooth"] and study["effective_df_mode"] == "experimental"
    assert study["refine_bounds"] == ((4., 8.), (.3, .6))
    assert {d.l for d in res_air} == {6., 8.}
    for d in res_air:
        _, expected = _gyroid_air_reference(d.l, d.t)
        for side in d.drag_basis["sides"].values():
            assert side["scale_F"] == pytest.approx(expected, rel=0, abs=1e-15)
            assert side["geometry_transfer"] is True
            assert side["campaign"] == study["sides"]["A"]["campaign"]

    # Water study across 7/0.6 and 6/0.5: geometry_transfer False on 7/0.6, True on 6/0.5!
    dc_water = DesignCase(
        case=1,
        hot_fluid="water", T_in_h=350.0, P_in_h=300_000.0, mdot_h=1.0,
        cold_fluid="water", T_in_c=300.0, P_in_c=300_000.0, mdot_c=1.0,
        Q=25_000.0, dPlim_h=0.20, dPlim_c=0.20,
    )
    res_w, _ = run_design(
        [dc_water], mode="auto", arrangement="cross",
        nodes=dict(topo=["Gyroid"], l=[6.0, 7.0], t=[0.5, 0.6]),
        prop_model="const", max_span_m=1.0, max_length_m=1.0,
        n_jobs=1, df_mode="experimental",
    )
    by_lt = {(d.l, d.t): d.drag_basis["sides"]["A"]["geometry_transfer"] for d in res_w}
    assert by_lt[(7.0, 0.6)] is False
    assert by_lt[(6.0, 0.5)] is True


def test_r1_07_verify_3d_custom_ports_reject_sco2_and_co2_in_experimental_mode():
    custom_port_a = dict(
        kind="partial_template",
        side_A=dict(in_ctr_frac=0.3, in_w_frac=0.2, out_ctr_frac=0.7, out_w_frac=0.2),
    )
    custom_port_b = dict(
        kind="partial_template",
        side_B=dict(in_ctr_frac=0.3, in_w_frac=0.2, out_ctr_frac=0.7, out_w_frac=0.2),
    )
    cand = Design(
        feasible=True, topo="Gyroid", l=7.0, t=0.6,
        s=0.042, Lx=0.182, arrangement="cross", height=0.042,
    )
    for bad_fluid in ("sco2", "co2"):
        case_bad_a = DesignCase(
            case=1,
            hot_fluid=bad_fluid, T_in_h=450.0, P_in_h=10e6, mdot_h=0.5,
            cold_fluid="water", T_in_c=300.0, P_in_c=200_000.0, mdot_c=0.5,
            Q=5_000.0, dPlim_h=0.10, dPlim_c=0.10,
        )
        with pytest.raises(ValueError, match="custom partial_template port on side A"):
            verify_3d.build_3d_config(cand, case_bad_a, grid=(8, 4, 4), port_template=custom_port_a, df_mode="experimental")
        case_bad_b = DesignCase(
            case=1,
            hot_fluid="air", T_in_h=350.0, P_in_h=120_000.0, mdot_h=0.05,
            cold_fluid=bad_fluid, T_in_c=350.0, P_in_c=10e6, mdot_c=0.5,
            Q=5_000.0, dPlim_h=0.10, dPlim_c=0.10,
        )
        with pytest.raises(ValueError, match="custom partial_template port on side B"):
            verify_3d.build_3d_config(cand, case_bad_b, grid=(8, 4, 4), port_template=custom_port_b, df_mode="experimental")
    # Approved air/water sides succeed!
    case_ok = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=350.0, P_in_h=120_000.0, mdot_h=0.05,
        cold_fluid="water", T_in_c=300.0, P_in_c=200_000.0, mdot_c=0.1,
        Q=2_000.0, dPlim_h=0.10, dPlim_c=0.10,
    )
    cfg_ok = verify_3d.build_3d_config(cand, case_ok, grid=(8, 4, 4), port_template=custom_port_a, df_mode="experimental")
    assert cfg_ok.df_mode == "experimental"


def test_r1_08_claims_record_each_used_exception_separately_and_pass_schema():
    import jsonschema
    from tm1.applications.protocol.catalog import Catalog

    # Meter-scale 6 m/s air/air case -> has BOTH calibration_transfer (size_transfer) AND df_speed_admission!
    cfg_6 = ComputeConfig(
        fluid_A=FluidConfig(type="air", u_mps=6.0, T_in_K=400.0, P_in_Pa=150_000.0),
        fluid_B=FluidConfig(type="air", u_mps=10.0, T_in_K=350.0, P_in_Pa=150_000.0),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5),
        solver=SolverConfig(Nx=8, Ny=4, Nz=4, max_outer_ltne=25),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=2),
        extrap=ExtrapPolicy(allow=True),
        df_mode="experimental",
    )
    field_6 = run_case(prepare_case(cfg_6, case_id="r1-08-both"))
    perf_6 = evaluate(field_6)
    acc_both = evaluate_research_acceptance(
        field_6, perf_6.qualification,
        corner_limit=0.05, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert acc_both["passed"] is True
    claims_both = claim_fields(
        "bo_condition",
        perf_6.qualification,
        applicability_evidence=field_6.metadata.get("applicability_evidence"),
        study_acceptance=acc_both,
    )
    assert claims_both["study"]["exception"] == "multiple"
    kinds = [entry["kind"] for entry in claims_both["study"]["exceptions"]]
    assert kinds == ["df_speed_admission", "calibration_transfer"]
    spd_entry, tr_entry = claims_both["study"]["exceptions"]
    assert len(spd_entry["checks"]) >= 1
    assert any("df_velocity_extrapolated" in f for f in spd_entry["flags"])
    assert tr_entry["checks"] == []
    assert any("size_transfer" in f for f in tr_entry["flags"])
    # The inlet u range row is marked study_exception=True!
    inlet_u_rows = [r for r in claims_both["ranges"] if r["quantity"] == "inlet u" and r["side"] == "A"]
    assert inlet_u_rows and inlet_u_rows[0]["study_exception"] is True

    # Calibration-transfer-only case (meter-scale 10 m/s) -> exception == "calibration_transfer".
    cfg_10 = replace(cfg_6, fluid_A=FluidConfig(type="air", u_mps=10.0, T_in_K=400.0, P_in_Pa=150_000.0))
    field_10 = run_case(prepare_case(cfg_10, case_id="r1-08-transfer-only"))
    perf_10 = evaluate(field_10)
    acc_tr = evaluate_research_acceptance(
        field_10, perf_10.qualification,
        corner_limit=0.05, allow_df_speed_admission=False, allow_calibration_transfer=True,
    )
    claims_tr = claim_fields(
        "bo_condition",
        perf_10.qualification,
        applicability_evidence=field_10.metadata.get("applicability_evidence"),
        study_acceptance=acc_tr,
    )
    assert claims_tr["study"]["exception"] == "calibration_transfer"
    assert len(claims_tr["study"]["exceptions"]) == 1
    assert claims_tr["study"]["exceptions"][0]["kind"] == "calibration_transfer"
    assert any("size_transfer" in f for f in claims_tr["study"]["exceptions"][0]["flags"])

    # Validate both claim dicts against the protocol JSON schema!
    catalog = Catalog()
    schema = {"$ref": "tm1:protocol/1/common/record_evidence#/$defs/claims"}
    validator = jsonschema.Draft202012Validator(schema, registry=catalog.registry)
    validator.validate(claims_both)
    validator.validate(claims_tr)


# ---------------------------------------------------------------------------
# 7. Astra Round 2 review regressions (R2-01 .. R2-05)
# ---------------------------------------------------------------------------

def test_r2_01_speed_admission_rejects_smooth_source_and_within_original_flag():
    # Counterexample 1: smooth-wall air field with no df-experimental inlet u check row
    # and metadata extrapolated=True, inlet_u_mps=6.0 -> MUST NOT be admitted by 1c-A!
    cfg_smooth = ComputeConfig(
        fluid_A=FluidConfig(type="air", u_mps=10.0, T_in_K=400.0, P_in_Pa=150_000.0),
        fluid_B=FluidConfig(type="air", u_mps=10.0, T_in_K=350.0, P_in_Pa=150_000.0),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5),
        solver=SolverConfig(Nx=6, Ny=4, Nz=4, max_outer_ltne=15),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=2),
        extrap=ExtrapPolicy(allow=True),
        df_mode="cfd_smooth",
    )
    field_smooth = run_case(prepare_case(cfg_smooth, case_id="r2-01-smooth-base"))
    meta_s = mutable_data(field_smooth.metadata)
    meta_s["parameters"]["df_application"] = {
        "A": {
            "scope": "CFD-smooth-wall",
            "campaign": "water-sco2-cfd-fixed-v2",
            "extrapolated": True,
            "inlet_u_mps": 6.0,
        },
        "B": {"scope": "CFD-smooth-wall", "campaign": "water-sco2-cfd-fixed-v2"},
    }
    field_smooth_fake = replace(field_smooth, metadata=meta_s)
    perf_smooth_fake = evaluate(field_smooth_fake)
    assert perf_smooth_fake.qualification["design"]["eligible"] is False
    acc_smooth_fake = evaluate_research_acceptance(
        field_smooth_fake, perf_smooth_fake.qualification,
        corner_limit=0.05, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert acc_smooth_fake["passed"] is False
    assert acc_smooth_fake["df_speed_admission"]["passed"] is False

    # Counterexample 2: calibrated HX field with u inside runtime_u (status='within_original')
    # and forced extrapolated=True -> MUST NOT be admitted by 1c-A!
    cfg_cal = _shanghai_air_water_cfg(l_dom=0.182, h_dom=0.042, lz=0.042, air_u=18.0, water_u=0.15)
    cfg_cal.solver = SolverConfig(Nx=6, Ny=4, Nz=2, max_outer_ltne=15)
    field_cal = run_case(prepare_case(cfg_cal, case_id="r2-01-cal-base"))
    meta_c = mutable_data(field_cal.metadata)
    meta_c["parameters"]["df_application"]["A"]["extrapolated"] = True
    field_cal_fake = replace(field_cal, metadata=meta_c)
    perf_cal_fake = evaluate(field_cal_fake)
    assert perf_cal_fake.qualification["design"]["eligible"] is False
    acc_cal_fake = evaluate_research_acceptance(
        field_cal_fake, perf_cal_fake.qualification,
        corner_limit=0.05, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert acc_cal_fake["passed"] is False
    assert acc_cal_fake["df_speed_admission"]["passed"] is False


def test_r2_02_bidirectional_drag_basis_matching_at_cli_protocol_and_saved_record(tmp_path):
    from tm1.applications.design import cli, record, workflow
    from tm1.applications.protocol.catalog import Catalog

    xlsx = tmp_path / "cases.xlsx"
    xlsx.write_bytes(b"")
    out_xlsx = tmp_path / "out.xlsx"

    # 1. CLI rejects BOTH directions: smooth+experimental AND experimental+smooth.
    with pytest.raises(SystemExit):
        cli.route_values([
            "--xlsx", str(xlsx), "--out", str(out_xlsx),
            "--df-mode", "cfd_smooth", "--verify-3d", "--verify-df-mode", "experimental",
        ])
    with pytest.raises(SystemExit):
        cli.route_values([
            "--xlsx", str(xlsx), "--out", str(out_xlsx),
            "--verify-3d", "--verify-df-mode", "experimental",
        ])
    with pytest.raises(SystemExit):
        cli.route_values([
            "--xlsx", str(xlsx), "--out", str(out_xlsx),
            "--df-mode", "experimental", "--verify-3d", "--verify-df-mode", "cfd_smooth",
        ])

    # 2. Protocol schema rejects BOTH directions on quick_design.search args!
    catalog = Catalog()
    base_args = dict(
        cases_file=str(xlsx), mode="auto", arrangement="cross", refine=False,
        rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model="const", output_dir=str(tmp_path / "out"),
    )
    with pytest.raises(Exception):
        catalog.validate("quick_design.search", "args", dict(
            base_args, verify_3d=dict(enabled=True, df_mode="experimental"),
        ))
    with pytest.raises(Exception):
        catalog.validate("quick_design.search", "args", dict(
            base_args, df_mode="cfd_smooth", verify_3d=dict(enabled=True, df_mode="experimental"),
        ))
    with pytest.raises(Exception):
        catalog.validate("quick_design.search", "args", dict(
            base_args, df_mode="experimental", verify_3d=dict(enabled=True, df_mode="cfd_smooth"),
        ))
    # Matching pairs validate cleanly.
    catalog.validate("quick_design.search", "args", dict(
        base_args, df_mode="experimental", verify_3d=dict(enabled=True, df_mode="experimental"),
    ))
    catalog.validate("quick_design.search", "args", dict(
        base_args, df_mode="cfd_smooth", verify_3d=dict(enabled=True, df_mode="cfd_smooth"),
    ))

    # 3. Saved-record verification rejects smooth screening paired with experimental 3D verify!
    dc = DesignCase(
        case=1, hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=1.0,
        cold_fluid="air", T_in_c=350.0, P_in_c=150_000.0, mdot_c=1.0,
        Q=20_000.0, dPlim_h=0.10, dPlim_c=0.10,
    )
    cand = Design(feasible=True, topo="Gyroid", l=7.0, t=0.6, s=0.5, Lx=0.5, V=0.125, weight=50.0)
    rec_path = tmp_path / record.FILE_NAME
    record.write(
        rec_path, cases_file=str(xlsx), cases=[dc],
        options=dict(mode="fixed", arrangement="cross", refine=False,
                     rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model="const"),
        designs=[cand], termination_reason="completed", elapsed_s=0.1,
        provenance={"status": "not_recorded", "reason": "test"},
    )
    with pytest.raises(ValueError, match="same drag basis"):
        workflow._verify_screening(
            dict(screening_record=str(rec_path), verify_3d=dict(enabled=True, df_mode="experimental")),
            tmp_path / "verify-out",
            control=None,
        )


def test_r2_03_sizing_keeps_native_velocity_endpoint_within_tolerance():
    # Astra R2-03 counterexample: Gyroid 7/0.6 air counterflow at s=0.45 m where u_A
    # equals 24.549241742563385 m/s (within native 1e-12 tolerance of application_u_mps[1]).
    dc = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=2.3925289651262647,
        cold_fluid="air", T_in_c=350.0, P_in_c=150_000.0, mdot_c=2.3925289651262647,
        Q=1_000.0, dPlim_h=0.99, dPlim_c=0.99,
    )
    # Native pressure_fractions accepts s=0.45 m cleanly.
    frac_h, frac_c = pressure_fractions(
        dc, "Gyroid", 7.0, 0.6, s=0.45, Lx=0.10, arrangement="counter", df_mode="experimental",
    )
    assert 0.0 < frac_h < 0.99 and 0.0 < frac_c < 0.99
    # size_fixed_cell MUST NOT reject the closed singleton endpoint [0.45, 0.45] m!
    d = size_fixed_cell(
        [dc], "Gyroid", 7.0, 0.6,
        arrangement="counter", prop_model="const",
        max_span_m=0.45, max_length_m=0.45, df_mode="experimental",
    )
    assert d.code != "quick.df_velocity_window", f"unexpected endpoint rejection: {d.details}"
    assert d.feasible is True
    assert d.s == pytest.approx(0.45, rel=0.0, abs=1e-15)


def test_r2_04_hot_screen_pressure_rejection_records_actual_sampled_length():
    # Astra R2-04 counterexample: Gyroid 7/0.6 air crossflow where B-side velocity window
    # raises the sampled length above lo_lx=0.014 m. Recorded Lx_m MUST replay the exact dP!
    dc = DesignCase(
        case=1,
        hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=0.8,
        cold_fluid="air", T_in_c=350.0, P_in_c=150_000.0, mdot_c=0.8,
        Q=5_000.0, dPlim_h=0.001, dPlim_c=0.99,
    )
    d = size_fixed_cell(
        [dc], "Gyroid", 7.0, 0.6,
        arrangement="cross", prop_model="const",
        max_span_m=0.45, max_length_m=0.45, df_mode="experimental",
    )
    assert d.feasible is False
    assert d.code == "quick.pressure_at_max_span"
    ev = d.details[0]["details"]
    assert ev["Lx_m"] > 0.014
    replayed_h, _ = pressure_fractions(
        dc, "Gyroid", 7.0, 0.6, s=ev["sample_span_m"], Lx=ev["Lx_m"],
        arrangement="cross", df_mode="experimental",
    )
    assert replayed_h == pytest.approx(ev["dP_hot_frac"], rel=1e-12, abs=1e-15)


# ---------------------------------------------------------------------------
# 8. Astra Round 3 review regressions (R3-02, R3-03)
# ---------------------------------------------------------------------------

def test_r3_02_saved_record_mixed_drag_basis_rejected_in_both_orders_and_single_basis_passes(tmp_path, monkeypatch):
    from tm1.applications.design import record, verify_3d, workflow

    xlsx = tmp_path / "cases.xlsx"
    xlsx.write_bytes(b"")
    dc = DesignCase(
        case=1, hot_fluid="air", T_in_h=400.0, P_in_h=150_000.0, mdot_h=1.0,
        cold_fluid="air", T_in_c=350.0, P_in_c=150_000.0, mdot_c=1.0,
        Q=20_000.0, dPlim_h=0.10, dPlim_c=0.10,
    )
    def _design_with_basis(l_val, t_val, basis):
        d = Design(feasible=True, topo="Gyroid", l=l_val, t=t_val, s=0.5, Lx=0.5, V=0.125, weight=50.0)
        d.drag_basis = basis
        return d

    row_smooth = _design_with_basis(
        6.0, 0.4,
        {
            "requested_df_mode": "experimental",
            "effective_df_mode": "cfd_smooth",
            "stayed_smooth": True,
            "reason": "mixed study",
        },
    )
    row_exp_spec_1 = _design_with_basis(
        6.2, 0.4,
        {
            "requested_df_mode": "experimental",
            "effective_df_mode": "experimental",
            "stayed_smooth": False,
            "sides": {
                "A": {"fluid": "air", "campaign": "air-specimen-friction", "scope": "core-calibrated", "scale_F": 2.4},
                "B": {"fluid": "air", "campaign": "air-specimen-friction", "scope": "core-calibrated", "scale_F": 2.4},
            },
        },
    )
    row_exp_spec_2 = _design_with_basis(
        8.0, 0.5,
        {
            "requested_df_mode": "experimental",
            "effective_df_mode": "experimental",
            "stayed_smooth": False,
            "sides": {
                "A": {"fluid": "air", "campaign": "air-specimen-friction", "scope": "core-calibrated", "scale_F": 1.9},
                "B": {"fluid": "air", "campaign": "air-specimen-friction", "scope": "core-calibrated", "scale_F": 1.9},
            },
        },
    )
    row_exp_hx = _design_with_basis(
        7.0, 0.6,
        {
            "requested_df_mode": "experimental",
            "effective_df_mode": "experimental",
            "stayed_smooth": False,
            "sides": {
                "A": {"fluid": "air", "campaign": "shanghai-straight-hx-2026-04-01", "scope": "HX-calibrated", "scale_F": 2.847519},
                "B": {"fluid": "air", "campaign": "shanghai-straight-hx-2026-04-01", "scope": "HX-calibrated", "scale_F": 2.847519},
            },
        },
    )

    calls: list[dict] = []

    def _fake_verify(rows, cases, **options):
        calls.append(dict(n=len(rows), df_mode=options["df_mode"]))
        return dict(format="quick_design_verify_3d_v1", status="completed", candidates=[])

    monkeypatch.setattr(verify_3d, "verify_candidates_3d", _fake_verify)

    class _DummyControl:
        def check_cancelled(self):
            return None

    # 1. Mixed cfd_smooth + experimental rows rejected in BOTH orders and for BOTH verify df_modes.
    for tag, pair in (("smooth_first", [row_smooth, row_exp_spec_1]), ("exp_first", [row_exp_spec_1, row_smooth])):
        rec_path = tmp_path / f"mixed_{tag}" / record.FILE_NAME
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        record.write(
            rec_path, cases_file=str(xlsx), cases=[dc],
            options=dict(mode="auto", arrangement="cross", refine=False,
                         rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model="const", df_mode="experimental"),
            designs=pair, termination_reason="completed", elapsed_s=0.1,
            provenance={"status": "not_recorded", "reason": "test"},
        )
        for vmode in ("experimental", "cfd_smooth"):
            with pytest.raises(ValueError, match="mixes drag bases across candidates"):
                workflow._verify_screening(
                    dict(screening_record=str(rec_path), verify_3d=dict(enabled=True, df_mode=vmode)),
                    tmp_path / f"out_{tag}_{vmode}",
                    control=_DummyControl(),
                )

    # 2. Mixed experimental sources (specimen + HX) on the same side also rejected.
    rec_mixed_src = tmp_path / "mixed_src" / record.FILE_NAME
    rec_mixed_src.parent.mkdir(parents=True, exist_ok=True)
    record.write(
        rec_mixed_src, cases_file=str(xlsx), cases=[dc],
        options=dict(mode="auto", arrangement="cross", refine=False,
                     rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model="const", df_mode="experimental"),
        designs=[row_exp_spec_1, row_exp_hx], termination_reason="completed", elapsed_s=0.1,
        provenance={"status": "not_recorded", "reason": "test"},
    )
    with pytest.raises(ValueError, match="mixes experimental drag sources"):
        workflow._verify_screening(
            dict(screening_record=str(rec_mixed_src), verify_3d=dict(enabled=True, df_mode="experimental")),
            tmp_path / "out_mixed_src",
            control=_DummyControl(),
        )
    assert calls == []

    # 3. Single-basis experimental record (two geometries with one source, distinct scale_F) verifies cleanly.
    rec_single = tmp_path / "single_basis" / record.FILE_NAME
    rec_single.parent.mkdir(parents=True, exist_ok=True)
    record.write(
        rec_single, cases_file=str(xlsx), cases=[dc],
        options=dict(mode="auto", arrangement="cross", refine=False,
                     rho_s_kg_m3=7900.0, k_s_W_mK=16.0, prop_model="const", df_mode="experimental"),
        designs=[row_exp_spec_1, row_exp_spec_2], termination_reason="completed", elapsed_s=0.1,
        provenance={"status": "not_recorded", "reason": "test"},
    )
    out_single = tmp_path / "out_single"
    out_single.mkdir(parents=True, exist_ok=True)
    workflow._verify_screening(
        dict(screening_record=str(rec_single), verify_3d=dict(enabled=True, df_mode="experimental")),
        out_single,
        control=_DummyControl(),
    )
    assert calls == [dict(n=2, df_mode="experimental")]


def test_r3_03_within_margin_vs_outside_limit_strict_speed_reason_text():
    ref = _independent_df_json()
    cal_lo, cal_hi = ref["hx"]["calibration_u_mps"]["air"]["Gyroid"]
    gate_lo, gate_hi = 0.9 * cal_lo, 1.1 * cal_hi

    # Case A: within_margin (7.5 m/s lies in [7.2087, 8.0097) -> inside margin gate, outside measured calibration).
    cfg_margin = ComputeConfig(
        fluid_A=FluidConfig(type="air", u_mps=7.5, T_in_K=400.0, P_in_Pa=150_000.0),
        fluid_B=FluidConfig(type="air", u_mps=10.0, T_in_K=350.0, P_in_Pa=150_000.0),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0, t_wall_mm=0.6, L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5),
        solver=SolverConfig(Nx=6, Ny=4, Nz=4, max_outer_ltne=15),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=2),
        extrap=ExtrapPolicy(allow=True),
        df_mode="experimental",
    )
    field_margin = run_case(prepare_case(cfg_margin, case_id="r3-03-within-margin"))
    perf_margin = evaluate(field_margin)
    assert perf_margin.qualification["design"]["eligible"] is False
    acc_margin = evaluate_research_acceptance(
        field_margin, perf_margin.qualification,
        corner_limit=0.05, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert acc_margin["passed"] is True
    spd_margin = acc_margin["df_speed_admission"]
    assert spd_margin["passed"] is True
    assert spd_margin["sides"]["A"]["status"] == "within_margin"
    reason_margin = spd_margin["sides"]["A"]["strict_reason"]
    assert "inside admission margin gate but outside measured calibration window" in reason_margin
    assert f"({cal_lo:g}, {cal_hi:g}) m/s" in reason_margin
    assert NO_MEASURED_SPEED_DATA_NOTE in reason_margin
    assert "outside admission margin gate" not in reason_margin

    # Case B: outside_limit (6.0 m/s < 7.2087 -> outside admission margin gate).
    cfg_outside = replace(cfg_margin, fluid_A=FluidConfig(type="air", u_mps=6.0, T_in_K=400.0, P_in_Pa=150_000.0))
    field_outside = run_case(prepare_case(cfg_outside, case_id="r3-03-outside-limit"))
    perf_outside = evaluate(field_outside)
    assert perf_outside.qualification["design"]["eligible"] is False
    acc_outside = evaluate_research_acceptance(
        field_outside, perf_outside.qualification,
        corner_limit=0.05, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert acc_outside["passed"] is True
    spd_outside = acc_outside["df_speed_admission"]
    assert spd_outside["passed"] is True
    assert spd_outside["sides"]["A"]["status"] == "outside_limit"
    reason_outside = spd_outside["sides"]["A"]["strict_reason"]
    assert "outside admission margin gate" in reason_outside
    assert f"({gate_lo:g}, {gate_hi:g}) m/s" in reason_outside
    assert NO_MEASURED_SPEED_DATA_NOTE in reason_outside
    assert "inside admission margin gate" not in reason_outside

