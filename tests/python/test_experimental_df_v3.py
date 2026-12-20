from tm1.applications.result_adapter import compute_result

import numpy as np
import pytest
from pathlib import Path

from tm1.physical_models.df_surrogate.experimental_correction import (
    apply_correction, correction_scale, hx_velocity_bounds)
from tm1.physical_models.df_surrogate.predict import predict_K_cF
from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, PartialBCConfig, SolverConfig)
from tm1.physical_models.tpms_calc import geometry


def _base(tpms, L, t):
    eps_f = geometry(tpms, L, t, 16.0)["epsilon"] / 2.0
    return predict_K_cF(tpms, L, t, eps_f)


def _air_cfg(**kwargs):
    cfg = ComputeConfig(
        fluid_A=FluidConfig(type="air"),
        fluid_B=FluidConfig(type="air"),
        geometry=GeometryConfig(tpms="Gyroid", L_cell_mm=7.0,
                                t_wall_mm=0.4),
        df_mode="experimental",
    )
    for key, value in kwargs.items():
        setattr(cfg, key, value)
    return cfg


@pytest.mark.parametrize('registered', [False, True])
def test_experiment_scope_rejects_unsupported_topology(monkeypatch, registered):
    from tm1.cpp_interface import _native_df
    from tm1.cpp_interface._native_values import TOPOLOGY_CODES

    if registered:
        monkeypatch.setitem(TOPOLOGY_CODES, 'Primitive', 2)
    with pytest.raises(ValueError, match='Primitive'):
        _native_df.experiment_scope('Primitive', ('air', 'water'), 0, 7., .6, True, (.182, .042))


def test_default_cfd_mode_keeps_production_predictor_values():
    cfg = ComputeConfig()
    before = _base("Gyroid", 7.0, 0.4)
    cfg.validate()
    after = _base("Gyroid", 7.0, 0.4)
    assert cfg.df_mode == "cfd_smooth"
    assert before == after


def test_original_hx_calibration_overrides_broader_application_history():
    from tm1.physical_models.range_policy import assess_range
    from tm1.run_control.run_warnings import (
        range_context, range_observations, warning_scope,
    )
    with warning_scope({}) as records, range_context(side='A', stage='prepared-df', layout='scalar'):
        _, _, metadata = apply_correction('Diamond', 'water', 7., .6, 1e-8, 40., .014)
    assert metadata['velocity_window_mps']['min'] < .014
    row, = range_observations(records)
    assert row['bounds'][0] == .10
    assert assess_range(row)['within_limit'] is False


def test_experiment_mode_json_roundtrip(tmp_path):
    cfg = _air_cfg()
    path = tmp_path / "cfg.json"
    cfg.to_json(path)
    assert ComputeConfig.from_json(path) == cfg


def test_air_scalar_and_array_apply_the_same_fixed_scale():
    K0, cF0 = _base("Gyroid", 7.0, 0.4)
    Ks, cFs, meta = apply_correction(
        "Gyroid", "air", 7.0, 0.4, K0, cF0)
    Ka, cFa, _ = apply_correction(
        "Gyroid", "air", np.full((3, 2), 7.0), np.full((3, 2), 0.4),
        np.full((3, 2), K0), np.full((3, 2), cF0))
    assert np.array_equal(Ka, np.full((3, 2), Ks))
    assert np.array_equal(cFa, np.full((3, 2), cFs))
    assert meta["base_K"] == K0 and meta["applied_K"] == K0
    assert meta["campaign"] == "air-specimen-friction"
    assert meta["scope"] == "core-calibrated"


def test_air_domain_does_not_extrapolate_t06():
    with pytest.raises(ValueError, match="t=0.6"):
        correction_scale("Diamond", "air", 7.0, 0.55)


def _water_air_cfg(*, tpms="Diamond", water_u=0.15, air_u=20.0,
                   fluid_A="water", fluid_B="air"):
    speed = {"water": water_u, "air": air_u}
    return ComputeConfig(
        fluid_A=FluidConfig(type=fluid_A, u_mps=speed[fluid_A]),
        fluid_B=FluidConfig(type=fluid_B, u_mps=speed[fluid_B]),
        geometry=GeometryConfig(tpms=tpms, L_cell_mm=7.0,
                                t_wall_mm=0.6, L_dom_m=0.182,
                                H_dom_m=0.042, Lz_m=0.042),
        solver=SolverConfig(Nx=4, Ny=4, Nz=2),
        bc_A=PartialBCConfig(dir=0), bc_B=PartialBCConfig(dir=1),
        df_mode="experimental")


def test_water_hx_velocity_window_is_explicit():
    _water_air_cfg().validate()
    _water_air_cfg(water_u=0.09).validate()
    with pytest.raises(ValueError, match="active side A.*0.0139648<=u"):
        _water_air_cfg(water_u=0.013).validate()
    with pytest.raises(ValueError, match="active side A.*0.254055"):
        _water_air_cfg(water_u=0.26).validate()
    with pytest.raises(ValueError, match="active side B.*22.7599"):
        _water_air_cfg(air_u=23.0).validate()


@pytest.mark.parametrize(
    "topology,lower,upper",
    [
        ("Diamond", 0.5826657772921353, 2.53960962894522),
        ("Gyroid", 0.6119811082039116, 2.470456518760552),
    ],
)
def test_sco2_hx_velocity_window_is_explicit(topology, lower, upper):
    assert hx_velocity_bounds("sco2", topology) == pytest.approx(
        (lower, upper))
    correction_scale(topology, "sco2", 7.0, 0.6,
                     0.5 * (lower + upper))
    correction_scale(topology, "sco2", 7.0, 0.6, lower - 0.01)
    with pytest.raises(ValueError, match="sco2 HX.*requires"):
        correction_scale(topology, "sco2", 7.0, 0.6, upper + 0.01)


@pytest.mark.parametrize("fluid,topology,lo,hi", [
    ("water", "Diamond", 0.013964829878811822, 0.25405479940574704),
    ("water", "Gyroid", 0.01623408984155984, 0.22587576822423192),
    ("air", "Diamond", 3.8832357133212434, 22.759887982116293),
    ("air", "Gyroid", 3.912822900405603, 24.549241742563378),
    ("sco2", "Diamond", 0.4349250602441561, 2.53960962894522),
    ("sco2", "Gyroid", 0.3814083098626136, 2.470456518760552),
])
def test_hx_application_window_retains_calibration_and_warns(fluid, topology, lo, hi):
    from tm1.run_control.run_warnings import (
        range_context, warning_scope, warning_messages,
        cache_warning_records, merge_warnings)

    original = hx_velocity_bounds(fluid, topology)
    assert original[0] > lo
    cached = {}
    with cache_warning_records(cached):
        K, cF, meta = apply_correction(topology, fluid, 7, .6, 2., 3., lo)
    assert K == 2. and cF == 3. * meta["scale_F"]
    assert meta["calibration_velocity_window_mps"] == dict(zip(("min", "max"), original))
    assert meta["velocity_window_mps"] == {"min": lo, "max": hi}
    assert meta["inlet_u_mps"] == lo and meta["extrapolated"] is True
    assert "measured combinations" in meta["application_scope"]
    for side in ("A", "B"):
        records = {}
        with warning_scope(records), range_context(side=side, stage="df-application"):
            merge_warnings(records, [cached], bind_context=True)
        notice, = warning_messages(records)
        assert f"side={side}" in notice and fluid in notice and topology in notice
        assert str(lo) in notice and str(meta["calibration_runtime_velocity_window_mps"]["min"]) in notice
        assert "approved application" in notice
    assert hx_velocity_bounds(fluid, topology) == original
    correction_scale(topology, fluid, 7., .6, hi)
    for outside in (lo - 1e-6, hi + 1e-6):
        with pytest.raises(ValueError, match="HX.*requires"):
            correction_scale(topology, fluid, 7., .6, outside)


def test_gyroid_air_straight_calibration_runtime_endpoints_and_provenance():
    from tm1.run_control.run_warnings import warning_scope, warning_messages

    endpoints = np.array([8.009702850800005, 22.44565081891314])
    with warning_scope({}) as warnings:
        K, cF, meta = apply_correction("Gyroid", "air", 7., .6, 2., 3., endpoints)
    np.testing.assert_array_equal(K, [2., 2.])
    np.testing.assert_array_equal(cF, 3. * np.full(2, 2.849716742132993))
    assert not meta["extrapolated"] and not list(warning_messages(warnings))
    assert meta["campaign"] == "shanghai-air-straight-3d-20260401-v3"
    assert meta["calibration"]["source"].endswith("experiment_20260401.xlsx")
    assert meta["calibration"]["excel_rows"] == "4:18"
    assert meta["calibration"]["cases"] == "2-16"
    assert "External tap losses are unknown" in meta["calibration"]["accuracy_scope"]
    assert meta["calibration_velocity_window_mps"] == dict(zip(("min", "max"), endpoints))
    # The accepted swapped-channel campaign extends above the fit window.
    with warning_scope({}) as warnings:
        _, _, outside = apply_correction("Gyroid", "air", 7., .6, 2., 3., 24.)
    assert outside["extrapolated"] and list(warning_messages(warnings))


@pytest.mark.parametrize("endpoint,direction", [
    (8.009702850800005, -1), (22.44565081891314, 1),
])
def test_gyroid_air_runtime_notice_uses_endpoint_tolerance(endpoint, direction):
    from tm1.run_control.run_warnings import range_observations, warning_messages, warning_scope

    outward = direction * np.inf
    limit = endpoint + direction * 1e-12
    for speed, expected in ((np.nextafter(endpoint, outward), False),
                            (limit, False), (np.nextafter(limit, outward), True)):
        with warning_scope({}) as warnings:
            _, _, meta = apply_correction("Gyroid", "air", 7., .6, 2., 3., speed)
        assert meta["extrapolated"] is expected
        assert any("[D-F extrap]" in msg for msg in warning_messages(warnings)) is expected
        row, = range_observations(warnings)
        assert row["bounds"] == (8.009702850800005, 22.44565081891314)
        assert row["minimum"][0] == row["maximum"][0] == speed


@pytest.mark.parametrize("speed,expected", [
    (np.nextafter(8.009702850800005, -np.inf), False),
    (8.009702850800005 - 1e-12, False),
    (np.nextafter(8.009702850800005 - 1e-12, -np.inf), True),
    (8.009702, True),
    (np.nextafter(22.44565081891314, np.inf), False),
    (22.44565081891314 + 1e-12, False),
    (np.nextafter(22.44565081891314 + 1e-12, np.inf), True),
    (22.445651, True),
])
def test_prepared_gyroid_air_runtime_notice(speed, expected):
    from tm1.preprocess.api import prepare_case

    cfg = _water_air_cfg(tpms="Gyroid", fluid_A="air", fluid_B="water", air_u=speed)
    cfg.extrap.allow = True
    case = prepare_case(cfg, case_id="gyroid-air-runtime-limit")
    assert case.parameters["df_application"]["A"]["extrapolated"] is expected
    assert any("[D-F extrap] air/Gyroid" in msg for msg in case.metadata["warnings"]) is expected
    row, = (row for row in case.metadata["applicability_inputs"]
            if row["source"] == ("df-experimental", "air", "Gyroid"))
    assert row["bounds"] == (8.009702850800005, 22.44565081891314)
    assert row["minimum"][0] == row["maximum"][0] == speed
    assert row["low"] == int(expected and speed < row["bounds"][0])
    assert row["high"] == int(expected and speed > row["bounds"][1])


def test_water_hx_allows_size_and_local_ports_while_sco2_keeps_campaign_domain():
    cfg = _water_air_cfg()
    cfg.geometry.L_dom_m = 0.18
    cfg.validate()
    cfg = _water_air_cfg()
    cfg.bc_B = PartialBCConfig(
        dir=1, in_ctr=0.012, in_w=0.012,
        out_ctr=0.030, out_w=0.012,
        in_z_ctr=0.012, in_z_w=0.012,
        out_z_ctr=0.030, out_z_w=0.012)
    cfg.validate()
    asym = _water_air_cfg()
    asym.geometry.delta_levelset = 0.05
    with pytest.raises(ValueError, match="requires delta=0"):
        asym.validate()
    sco2 = _sco2_cfg()
    sco2.geometry.L_dom_m = 0.18
    with pytest.raises(ValueError, match="matching 0.182 x 0.042"):
        sco2.validate()


_HX_FLUID = {
    "air": dict(u_mps=20.0, T_in_K=400.0, P_in_Pa=200_000.0),
    "water": dict(u_mps=0.15, T_in_K=300.0, P_in_Pa=2_000_000.0),
    "sco2": dict(u_mps=1.0, T_in_K=500.0, P_in_Pa=12_000_000.0),
}


def _experimental_hx_cfg(fluid_A, fluid_B, *, dir_A=0, dir_B=1, nz=2, tpms="Diamond"):
    return ComputeConfig(
        fluid_A=FluidConfig(type=fluid_A, **_HX_FLUID[fluid_A]),
        fluid_B=FluidConfig(type=fluid_B, **_HX_FLUID[fluid_B]),
        geometry=GeometryConfig(
            tpms=tpms, L_cell_mm=7.0, t_wall_mm=0.6,
            L_dom_m=0.182, H_dom_m=0.042,
            Lz_m=0.042 if nz > 1 else None),
        solver=SolverConfig(Nx=4, Ny=4, Nz=nz),
        bc_A=PartialBCConfig(dir=dir_A),
        bc_B=PartialBCConfig(dir=dir_B),
        df_mode="experimental")


@pytest.mark.parametrize("fluid,wall,speed,flow,length,failure,match", [
    ("air", .5, 20., None, .182, None, None),
    ("air", .6, None, .001, .182, None, None),
    ("air", .6, 100., None, .182, ValueError, "HX experiment calibration requires"),
    ("sco2", .6, 1.0, None, .18, ValueError, "matching 0.182 x 0.042"),
    ("air", .6, 20., None, .182, TypeError, "must be real number"),
], ids=["specimen", "pending-flow", "velocity", "sco2-campaign-length", "hx-depth"])
def test_saved_text_depth_is_checked_at_hx_selection(fluid, wall, speed, flow, length, failure, match):
    settings = _experimental_hx_cfg(fluid, fluid).to_dict()
    settings["geometry"].update(t_wall_mm=wall, L_dom_m=length, Lz_m="0.042")
    settings["fluid_A"].update(u_mps=speed, mass_flow_kg_s=flow)
    settings["fluid_B"]["mass_flow_kg_s"] = flow
    if failure is None:
        assert ComputeConfig.from_dict(settings, prepared_grid=True).geometry.Lz_m == "0.042"
    else:
        with pytest.raises(failure, match=match):
            ComputeConfig.from_dict(settings, prepared_grid=True)


@pytest.mark.parametrize(
    "fluid_A,fluid_B",
    [(a, b) for a in _HX_FLUID for b in _HX_FLUID],
)
@pytest.mark.parametrize("tpms", ["Diamond", "Gyroid"])
def test_experimental_hx_accepts_all_ordered_fluid_pairs(fluid_A, fluid_B, tpms):
    _experimental_hx_cfg(fluid_A, fluid_B, tpms=tpms).validate()


def _sco2_cfg(*, dir_B=1, local_port=False):
    width = 0.02 if local_port else 0.0
    return ComputeConfig(
        fluid_A=FluidConfig(type="sco2", u_mps=1.0,
                            T_in_K=500.0, P_in_Pa=12e6),
        fluid_B=FluidConfig(type="sco2", u_mps=1.0,
                            T_in_K=300.0, P_in_Pa=12e6),
        geometry=GeometryConfig(tpms="Diamond", L_cell_mm=7.0,
                                t_wall_mm=0.6, L_dom_m=0.182,
                                H_dom_m=0.042, Lz_m=0.042),
        solver=SolverConfig(Nx=4, Ny=4, Nz=2),
        bc_A=PartialBCConfig(dir=0, in_ctr=0.021, in_w=width,
                             out_ctr=0.021, out_w=width),
        bc_B=PartialBCConfig(dir=dir_B, in_ctr=0.021, in_w=width,
                             out_ctr=0.021, out_w=width),
        df_mode="experimental")


@pytest.mark.parametrize("direction", range(6))
def test_sco2_hx_effective_allows_local_ports_in_every_3d_direction(direction):
    _sco2_cfg(dir_B=direction, local_port=True).validate()


def test_side_scales_are_selected_independently_not_averaged():
    _, water_sF, water_campaign, _ = correction_scale(
        "Diamond", "water", 7.0, 0.6, 0.15)
    _, air_sF, air_campaign, _ = correction_scale(
        "Diamond", "air", 7.0, 0.6, 20.0)
    assert float(np.asarray(water_sF)) != float(np.asarray(air_sF))
    assert water_campaign == air_campaign == "water-air-hx-7-6"


@pytest.mark.slow
def test_2d_and_3d_apply_the_same_coefficients_once():


    def cfg(nz):
        return ComputeConfig(
            fluid_A=FluidConfig(type="air", u_mps=10, T_in_K=400,
                                P_in_Pa=150000),
            fluid_B=FluidConfig(type="air", u_mps=10, T_in_K=300,
                                P_in_Pa=150000),
            geometry=GeometryConfig(
                tpms="Gyroid", L_cell_mm=7, t_wall_mm=0.4,
                L_dom_m=0.04, H_dom_m=0.02,
                Lz_m=0.02 if nz > 1 else None),
            solver=SolverConfig(Nx=4, Ny=4, Nz=nz, max_outer_ltne=2,
                                max_iter_simple=100),
            bc_A=PartialBCConfig(dir=0), bc_B=PartialBCConfig(dir=1),
            df_mode="experimental")

    m2 = compute_result(cfg(1)).metadata["darcy_forchheimer"]
    m3 = compute_result(cfg(2)).metadata["darcy_forchheimer"]
    c2 = m2["A"]["applied_cF"]
    c3 = m3["A"]["applied_cF"]["min"]
    assert c2 == c3
    assert c2 / m2["A"]["base_cF"] == m2["A"]["scale_F"]
    assert m2["A"] == m2["B"] and m3["A"] == m3["B"]


@pytest.mark.slow
@pytest.mark.parametrize("tpms,water_sf,air_sf", [
    ("Diamond", 4.892779870412083, 1.8024228153853061),
    ("Gyroid", 4.143566571631879, 2.849716742132993),
])
def test_water_air_2d_and_3d_use_separate_hx_coefficients_once(tpms, water_sf, air_sf):


    def cfg(nz):
        if nz == 1:
            bc_A = PartialBCConfig(
                dir=2, in_ctr=0.091, in_w=0.091,
                out_ctr=0.091, out_w=0.091)
            bc_B = PartialBCConfig(
                dir=3, in_ctr=0.091, in_w=0.091,
                out_ctr=0.091, out_w=0.091)
        else:
            bc_A = PartialBCConfig(
                dir=4, in_ctr=0.091, in_w=0.091,
                out_ctr=0.091, out_w=0.091,
                in_z_ctr=0.021, in_z_w=0.021,
                out_z_ctr=0.021, out_z_w=0.021)
            bc_B = PartialBCConfig(
                dir=5, in_ctr=0.091, in_w=0.091,
                out_ctr=0.091, out_w=0.091,
                in_z_ctr=0.021, in_z_w=0.021,
                out_z_ctr=0.021, out_z_w=0.021)
        return ComputeConfig(
            fluid_A=FluidConfig(type="water", u_mps=0.15, T_in_K=300.0,
                                P_in_Pa=150000.0),
            fluid_B=FluidConfig(type="air", u_mps=20.0, T_in_K=400.0,
                                P_in_Pa=150000.0),
            geometry=GeometryConfig(
                tpms=tpms, L_cell_mm=7.0, t_wall_mm=0.6,
                L_dom_m=0.182, H_dom_m=0.042,
                Lz_m=0.042 if nz > 1 else None),
            # The 2D half-width ports split x into three aligned segments.
            solver=SolverConfig(Nx=6 if nz == 1 else 4, Ny=4, Nz=nz, max_outer_ltne=2,
                                max_iter_simple=100),
            bc_A=bc_A,
            bc_B=bc_B,
            df_mode="experimental")

    m2 = compute_result(cfg(1)).metadata["darcy_forchheimer"]
    m3 = compute_result(cfg(2)).metadata["darcy_forchheimer"]
    assert m2["A"]["scale_F"] == pytest.approx(water_sf)
    assert m2["B"]["scale_F"] == pytest.approx(air_sf)
    assert m3["A"]["scale_F"] == pytest.approx(m2["A"]["scale_F"])
    assert m3["B"]["scale_F"] == pytest.approx(m2["B"]["scale_F"])
    for side in ("A", "B"):
        assert (m2[side]["applied_cF"] / m2[side]["base_cF"]
                == pytest.approx(m2[side]["scale_F"]))
        campaign = ("shanghai-air-straight-3d-20260401-v3"
                    if tpms == "Gyroid" and side == "B" else "water-air-hx-7-6")
        assert m2[side]["campaign"] == m3[side]["campaign"] == campaign
    if tpms == "Gyroid":
        assert m2["B"]["calibration"] == m3["B"]["calibration"]


_RAW = Path(__file__).resolve().parents[2] / 'data' / 'raw_data'
_AIR_HX_BOOKS = (
    _RAW / 'experiments/water_air/water-air_D7-t0p6_experiment_water-straight_20260609.xlsx',
    _RAW / 'experiments/water_air/water-air_G7-t0p6_shanghai_experiment_20260401.xlsx',
)


@pytest.mark.skipif(not all(path.exists() for path in (
                        _RAW / 'experiments/air/air_DG_specimen_experiment_summary.xlsx',
                        _RAW / 'experiments/sco2/sco2_DG7-t0p6_hx_experiment_summary.xlsx')),
                    reason="private calibration data unavailable")
def test_reviewed_experiment_pressure_error_gates(monkeypatch):
    from tm1.development.validation.df_refit import fit_experimental_effective as evaluator
    air, _ = evaluator.fit_air()
    monkeypatch.setattr(evaluator, "_fit_sf", lambda *args: pytest.fail(
        "sCO2 acceptance must evaluate frozen sF, not refit it"))
    sco2, _ = evaluator.evaluate_sco2()
    approved = air[air.status == "approved"]
    assert approved.rmsre.max() <= 0.10
    assert approved.bias.abs().max() <= 0.10
    assert sco2.rmsre.max() <= 0.10
    assert sco2.bias.abs().max() <= 0.10
    for topology, count, sf in (("Diamond", 51, 6.313005350332494),
                               ("Gyroid", 44, 7.608907691857889)):
        row = sco2[sco2.topology == topology].iloc[0]
        assert row.n == row.n_total == count
        assert row.n_excluded == row.n_outside_scope == 0
        assert row.sF == row.packaged_sF == sf


@pytest.mark.skipif(not (_RAW / 'experiments/water_air/water-air_DG7-t0p6_hx_water-dp_with-air-temperature.xlsx').exists(),
                    reason="private water+air HX data unavailable")
def test_water_hx_quality_flags_and_frozen_candidates():
    from tm1.development.validation.df_refit.fit_experimental_effective import (
        fit_water_hx)

    summary, quality = fit_water_hx()
    expected = {
        "Diamond": (9, 4.892779870412083, 0.06838926916238654),
        "Gyroid": (11, 4.198913430360186, 0.009341008837567524),
    }
    for topology, (n, sF, rmsre) in expected.items():
        row = summary[summary.topology == topology].iloc[0]
        assert row.n == n
        assert row.sF == pytest.approx(sF, rel=1e-12)
        assert row.rmsre == pytest.approx(rmsre, rel=1e-12)
        if topology == "Gyroid":
            assert row.status == "historical_1d_reference"
            assert np.isnan(row.packaged_sF)
        else:
            assert row.status == "approved"
            assert row.packaged_sF == pytest.approx(sF, rel=1e-12)
        assert row.A_flow_m2 == pytest.approx(
            5.94e-4 if topology == "Diamond" else 6.50e-4)

    flagged = quality[~quality.quality_valid].set_index(["topology", "case"])
    assert set(flagged.index) == {
        ("Diamond", "工况10"), ("Diamond", "工况11"),
        ("Gyroid", "工况1"),
    }
    assert flagged.loc[("Gyroid", "工况1"), "exclusion_reason"] == (
        "dp_nonphysical")
    assert flagged.loc[("Diamond", "工况10"), "exclusion_reason"] == (
        "duplicate_row")
    assert flagged.loc[("Diamond", "工况11"), "exclusion_reason"] == (
        "duplicate_row")
    outside = quality[quality.exclusion_reason == "outside_velocity_window"]
    assert dict(outside.groupby("topology").size()) == {
        "Diamond": 7, "Gyroid": 4}


@pytest.mark.skipif(not all(path.exists() for path in (
                        _RAW / 'experiments/water_air/water-air_DG7-t0p6_hx_water-dp_with-air-temperature.xlsx', *_AIR_HX_BOOKS)),
                    reason="private water+air HX data unavailable")
def test_matching_hx_air_and_water_pair_use_separate_frozen_scales():
    from tm1.development.validation.df_refit.fit_experimental_effective import (
        fit_air_hx)

    air, quality = fit_air_hx()
    assert dict(zip(air.topology, air.status)) == {
        "Diamond": "approved", "Gyroid": "historical_1d_reference"}
    assert air.rmsre.max() <= 0.10
    assert air.bias.abs().max() <= 0.10
    assert dict(zip(air.topology, air.sF)) == pytest.approx({
        "Diamond": 1.8024228153853061,
        "Gyroid": 2.649010286988306,
    }, rel=1e-9)
    gyroid = air[air.topology == "Gyroid"].iloc[0]
    assert np.isnan(gyroid.packaged_sF)
    assert (gyroid.u_min_mps, gyroid.u_max_mps) == pytest.approx(
        (8.026110584256458, 22.441995588974073))
    assert gyroid.source.endswith("experiment_20260401.xlsx")
    assert gyroid.n == 15 and gyroid.n_total == 16
    assert gyroid.excluded_cases == "工况1:dp_floor"
    members = quality[(quality.topology == "Gyroid") & quality.included]
    assert members["case"].tolist() == [f"工况{i}" for i in range(2, 17)]
    assert members.excel_row.tolist() == list(range(4, 19))

    cfg = _water_air_cfg()
    cfg.validate()
    _, wsf, campaign_w, _ = correction_scale(
        "Diamond", "water", 7.0, 0.6, cfg.fluid_A.u_mps)
    _, asf, campaign_a, _ = correction_scale(
        "Diamond", "air", 7.0, 0.6, cfg.fluid_B.u_mps)
    assert float(np.asarray(wsf)) == pytest.approx(4.892779870412083)
    assert float(np.asarray(asf)) == pytest.approx(1.8024228153853061)
    assert campaign_w == campaign_a == "water-air-hx-7-6"


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('fluid_A', ['water', 'sco2'])
@pytest.mark.parametrize('tpms', ['Diamond', 'Gyroid'])
def test_application_coefficients_precede_real_seed_and_solver_setup(dim, fluid_A, tpms):
    from tm1.preprocess.api import prepare_case
    from tests.python.native.prepared_snapshot import native_prepared_state
    from tm1.physical_models import fluid_props
    from tm1.run_control.run_warnings import warning_scope, warning_messages

    cfg = ComputeConfig(
        fluid_A=FluidConfig(type=fluid_A, u_mps=.02 if fluid_A == 'water' else .45,
                            T_in_K=300. if fluid_A == 'water' else 350.,
                            P_in_Pa=150000. if fluid_A == 'water' else 1e7),
        fluid_B=FluidConfig(type='air', u_mps=4., T_in_K=400., P_in_Pa=150000.),
        geometry=GeometryConfig(tpms=tpms, L_cell_mm=7., t_wall_mm=.6,
                                L_dom_m=.182, H_dom_m=.042, Lz_m=.042 if dim == 3 else None),
        solver=SolverConfig(Nx=6, Ny=4, Nz=3 if dim == 3 else 1),
        bc_A=PartialBCConfig(dir=4 if dim == 3 else 2, in_ctr=.091, in_w=.091,
                            out_ctr=.091, out_w=.091),
        bc_B=PartialBCConfig(dir=5 if dim == 3 else 3, in_ctr=.091, in_w=.091,
                            out_ctr=.091, out_w=.091),
        df_mode='experimental')
    if fluid_A == 'water':
        # This case explicitly permits the low-Re closure range.
        cfg.extrap.allow = True
    cfg.validate()
    with warning_scope({}) as warnings:
        case = prepare_case(cfg, case_id='df-before-native-seed')
        parsed, state = case.parameters, native_prepared_state(case, phase=6)

    for index, (side, fc) in enumerate(zip('AB', (cfg.fluid_A, cfg.fluid_B))):
        meta = (parsed['flow_inputs'][side]['metadata'] if dim == 2
                else parsed['df_application'][side])
        base_K, base_cF = _base(tpms, 7., .6)
        _, scale, _, _ = correction_scale(tpms, fc.type, 7., .6, fc.u_mps)
        if dim == 2:
            permeability = state[f'input.sides.{index}.row_permeability']
            forchheimer = state[f'input.sides.{index}.row_forchheimer']
            pressure = state[f'state.flow.value.{index}.flow.reference_pressure'][0]
        else:
            permeability = state[f'state.result.flow.{index}.permeability']
            forchheimer = state[f'state.result.flow.{index}.forchheimer']
            pressure = state[f'state.result.flow.{index}.pressure_reference'][0]
        np.testing.assert_allclose(permeability, base_K, rtol=1e-13)
        np.testing.assert_allclose(forchheimer, base_cF*scale, rtol=1e-13)
        assert meta['extrapolated']
        assert meta['calibration_velocity_window_mps']['min'] > fc.u_mps
        if fc.type == 'air':
            model = fluid_props.get('air')
            rho = (fc.P_in_Pa/(287.05*fc.T_in_K) if dim == 2
                   else model.rho(fc.T_in_K, fc.P_in_Pa))
            mass = rho*fc.u_mps
            drag = model.mu(fc.T_in_K, fc.P_in_Pa)*mass/base_K + base_cF*float(scale)*mass**2
            expected = np.sqrt(fc.P_in_Pa**2 - 2.*287.05*fc.T_in_K*drag*.042)
            assert pressure == pytest.approx(expected, rel=1e-13)
    assert list(parsed['extrap_reasons']) == []
    messages = [*case.metadata['warnings'], *warning_messages(warnings)]
    for side in ('A', 'B'):
        assert any('[D-F extrap]' in msg and f'side={side}' in msg for msg in messages)


@pytest.mark.parametrize('water_diamond_status,expect_warning,expect_air_status', [
    ('approved', False, 'approved'),
    ('rejected', True, 'evidence_pass_companion_blocked'),
])
def test_fit_experimental_effective_cli_water_gate_output(
    monkeypatch, tmp_path, capsys, water_diamond_status, expect_warning, expect_air_status
):
    import pandas as pd
    from tm1.development.validation.df_refit import fit_experimental_effective as mod

    def _row(fluid, topology, sf, status, packaged_sf, scope='HX-effective'):
        return dict(
            fluid=fluid, topology=topology, L_mm=7.0, t_mm=0.6, n=10,
            sF=sf, rmsre=0.05, bias=0.0, status=status, packaged_sF=packaged_sf, scope=scope,
        )

    air_df = pd.DataFrame([_row('air', 'Gyroid', 2.0, 'approved', 2.0, 'specimen-effective')])
    sco2_df = pd.DataFrame([_row('sco2', 'Gyroid', 2.5, 'approved', 2.5, 'HX-effective')])
    water_hx_df = pd.DataFrame([
        _row('water', 'Diamond', 4.89, water_diamond_status, 4.89 if water_diamond_status == 'approved' else np.nan),
        _row('water', 'Gyroid', 4.20, 'historical_1d_reference', np.nan),
    ])
    air_hx_df = pd.DataFrame([
        _row('air', 'Diamond', 1.80, 'approved', 1.80),
        _row('air', 'Gyroid', 2.75, 'historical_1d_reference', np.nan),
    ])
    records = [('air', 'Gyroid', 1.0, 1.0, 3.0), ('sco2', 'Gyroid', 1.0, 1.0, 3.5)]
    empty_q = pd.DataFrame([dict(topology='Diamond', case='1', quality_valid=True, exclusion_reason='')])

    monkeypatch.setattr(mod, 'REPORT_DIR', tmp_path)
    monkeypatch.setattr(mod, 'fit_air', lambda: (air_df.copy(), records[:1]))
    monkeypatch.setattr(mod, 'evaluate_sco2', lambda: (sco2_df.copy(), records[1:]))
    monkeypatch.setattr(mod, 'fit_water_hx', lambda: (water_hx_df.copy(), empty_q.copy()))
    monkeypatch.setattr(mod, 'fit_air_hx', lambda: (air_hx_df.copy(), empty_q.copy()))

    assert mod.main() == 0
    out = capsys.readouterr().out
    gate_msg = 'Water failed the fixed 10% accuracy gate'
    assert (gate_msg in out) is expect_warning
    saved = pd.read_csv(tmp_path / 'experimental_effective_candidates.csv')
    air_d = saved[(saved.fluid == 'air') & (saved.topology == 'Diamond')].iloc[0]
    assert air_d.status == expect_air_status
    if expect_warning:
        assert np.isnan(air_d.packaged_sF)
    else:
        assert air_d.packaged_sF == pytest.approx(1.80)
