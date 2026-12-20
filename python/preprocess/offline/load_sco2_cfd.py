from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tm1.run_control.provenance import SOURCE_ROOT
from tm1.preprocess.offline.cfd_geometry import attach_geometry  # noqa: E402
from tm1.run_control.logutil import get_logger  # noqa: E402

_log = get_logger(__name__)

DATA_ROOT = SOURCE_ROOT / "data" / "raw_data" / 'cfd/sco2'
LATTICES = ("Diamond", "Gyroid")

def _resolve_csv(lattice: str, kind: str) -> Path:
    if lattice not in LATTICES:
        raise ValueError(f"lattice must be one of {LATTICES}, got {lattice!r}")
    d = DATA_ROOT / lattice
    core, seg, seen = None, None, []
    for p in sorted(d.glob("*.csv")):
        cols = set(pd.read_csv(p, nrows=0).columns)
        seen.append(p.name)
        if "segment" in cols:
            seg = p
        elif {"Nu_core", "Darcy_f_core"} & cols:
            core = p
    hit = core if kind == "core" else seg
    if hit is None:
        raise FileNotFoundError(
            f"{lattice} sCO2 {kind} CSV not found under {d} — saw {seen}. "
            f"(core = has Nu_core/Darcy_f_core; seg = has a `segment` column.)")
    return hit

_P_BY_CENTS = {82: 8.0, 16: 10.0, 12: 12.0, 48: 15.0}
_TPC_BY_P = {8.0: 307.82, 10.0: 318.16, 12.0: 327.12, 15.0: 337.48}

_RHO_GUARD_RTOL = 0.01   # CoolProp vs CSV reference density

ENTRANCE_SEGMENT = 1

def _attach_pressure(df: pd.DataFrame) -> pd.DataFrame:
    cents = (df["Tref"] * 100).round().astype(int) % 100
    unknown = sorted(set(cents.unique()) - set(_P_BY_CENTS))
    if unknown:
        raise ValueError(
            f"Tref decimal(s) {unknown} not in the pressure map "
            f"{_P_BY_CENTS} — new pressure level in an upload? Extend "
            f"_P_BY_CENTS/_TPC_BY_P after verifying with CoolProp.")
    out = df.copy()
    out["P_MPa"] = cents.map(_P_BY_CENTS)
    out["P_Pa"] = out["P_MPa"] * 1e6
    out["Tpc_K"] = out["P_MPa"].map(_TPC_BY_P)
    out["dT_pc"] = (out["Tref"] - out["Tpc_K"]).round(2)
    return out

def _verify_rho_guard(df: pd.DataFrame) -> None:
    from CoolProp.CoolProp import PropsSI

    rho_csv = df["rho_kg_m3"].to_numpy()
    if not np.all(np.isfinite(rho_csv) & (rho_csv > 0)):
        raise ValueError('CSV reference density must be finite and positive')
    states, inverse = np.unique(df[["Tref", "P_Pa"]].to_numpy(),
                                axis=0, return_inverse=True)
    rho_cp = np.atleast_1d(PropsSI("D", "T", states[:, 0],
                                 "P", states[:, 1], "CO2"))
    rel = np.abs(rho_cp[inverse.reshape(-1)] - rho_csv) / rho_csv
    if rel.max() > _RHO_GUARD_RTOL:
        bad = df.iloc[int(np.argmax(rel))]
        raise ValueError(
            f"Pressure-map guard tripped: CoolProp rho({bad.Tref} K, "
            f"{bad.P_Pa / 1e6:g} MPa) deviates {rel.max():.2%} from the CSV "
            f"reference density {bad.rho_kg_m3:g} — Tref->P mapping wrong "
            f"for this state?")
    _log.info(f"  pressure-map rho guard OK: {len(states)} states, "
              f"max dev {rel.max():.3%}")

def _attach_geometry(df: pd.DataFrame, lattice: str) -> pd.DataFrame:
    out = df
    expected_code = {"Diamond": "D", "Gyroid": "G"}[lattice]
    codes = set(out["lattice"].unique())
    if codes != {expected_code}:
        raise ValueError(f"{lattice} loader got lattice codes {codes} — "
                         f"wrong folder contents?")
    return attach_geometry(out, lattice)

def load_core(lattice: str = "Diamond", *, source=None) -> pd.DataFrame:
    if lattice not in LATTICES:
        raise ValueError(f'lattice must be one of {LATTICES}, got {lattice!r}')
    df = pd.read_csv(_resolve_csv(lattice, "core") if source is None else source)
    df = _attach_pressure(df)
    _verify_rho_guard(df)
    df = _attach_geometry(df, lattice)
    df = df.rename(columns={"Re": "Re_nominal"})
    df["tpms"] = lattice

    rho, mu, k = df["rho_kg_m3"], df["mu_Pa_s"], df["k_W_mK"]
    u, dh = df["Um_m_s"], df["Dh_m"]
    df["A_flow_m2"] = df["mdot_in_kg_s"] / (rho * u)
    df["G_kg_m2s"] = rho * u
    df["dpdl_Pa_m"] = df["dp_core_Pa"] / df["core_length_m"]
    df["Re"] = rho * u * dh / mu
    df["f"] = df["dpdl_Pa_m"] * dh / (0.5 * rho * u**2)
    df["Nu"] = df["h_core_W_m2K"] * dh / k
    df["Pr"] = mu * df["cp_J_kgK"] / k

    if (df["dp_core_Pa"] <= 0).any() or (df["Q_core_W"] <= 0).any():
        n = int(((df["dp_core_Pa"] <= 0) | (df["Q_core_W"] <= 0)).sum())
        raise ValueError(f"{n} core rows with non-positive dp or Q — "
                         f"upstream extraction problem, inspect before use.")
    _log.info(f"load_core[{lattice}]: {len(df)} cases, "
              f"{df['geometry_id'].nunique()} geometries, "
              f"P {sorted(df['P_MPa'].unique())} MPa")
    return df

def load_segments(lattice: str = "Diamond",
                  drop_entrance: bool = True, *, source=None) -> pd.DataFrame:
    from CoolProp.CoolProp import PropsSI

    if lattice not in LATTICES:
        raise ValueError(f'lattice must be one of {LATTICES}, got {lattice!r}')
    seg = pd.read_csv(_resolve_csv(lattice, "seg") if source is None else source)
    seg = _attach_pressure(seg)
    _verify_rho_guard(seg)
    seg = _attach_geometry(seg, lattice)
    seg = seg.rename(columns={"Re": "Re_nominal"})
    seg["tpms"] = lattice

    if drop_entrance:
        seg = seg[seg["segment"] != ENTRANCE_SEGMENT].reset_index(drop=True)

    seg["A_flow_m2"] = seg["mdot_in_kg_s"] / (seg["rho_kg_m3"] * seg["Um_m_s"])
    seg["G_kg_m2s"] = seg["mdot_in_kg_s"] / seg["A_flow_m2"]

    T_b = 0.5 * (seg["Tin_K"] + seg["Tout_K"])
    P = seg["P_Pa"].to_numpy()
    seg["T_b_K"] = T_b
    tb = T_b.to_numpy()
    tw = seg["Twall_K"].to_numpy()
    seg["rho_b"] = PropsSI("D", "T", tb, "P", P, "CO2")
    seg["mu_b"] = PropsSI("V", "T", tb, "P", P, "CO2")
    seg["cp_b"] = PropsSI("C", "T", tb, "P", P, "CO2")
    seg["k_b"] = PropsSI("L", "T", tb, "P", P, "CO2")
    seg["Pr_b"] = seg["mu_b"] * seg["cp_b"] / seg["k_b"]
    seg["rho_w"] = PropsSI("D", "T", tw, "P", P, "CO2")
    seg["mu_w"] = PropsSI("V", "T", tw, "P", P, "CO2")
    seg["k_w"] = PropsSI("L", "T", tw, "P", P, "CO2")
    h_b = PropsSI("H", "T", tb, "P", P, "CO2")
    h_w = PropsSI("H", "T", tw, "P", P, "CO2")
    seg["cp_bar"] = (h_w - h_b) / (tw - tb)

    dh = seg["Dh_m"]
    seg["Re_b"] = seg["G_kg_m2s"] * dh / seg["mu_b"]
    seg["Nu_b"] = seg["h_W_m2K"] * dh / seg["k_b"]
    seg["dpdl_Pa_m"] = seg["dp_Pa"] / (seg["x_start_mm"]
                                       - seg["x_end_mm"]).abs() * 1e3

    _log.info(f"load_segments[{lattice}]: {len(seg)} rows "
              f"({'periods 2-3' if drop_entrance else 'all periods'}), "
              f"Re_b [{seg['Re_b'].min():.0f}, {seg['Re_b'].max():.0f}], "
              f"Pr_b [{seg['Pr_b'].min():.2f}, {seg['Pr_b'].max():.2f}]")
    return seg
