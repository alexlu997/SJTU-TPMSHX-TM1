from __future__ import annotations

from pathlib import Path

import pandas as pd

from tm1.run_control.provenance import SOURCE_ROOT
from .cfd_geometry import attach_geometry
from tm1.run_control.logutil import get_logger  # noqa: E402

_log = get_logger(__name__)

WATER_XLSX = (SOURCE_ROOT / "data" / "raw_data" / "Water-CFD"
              / "水数值模拟数据.xlsx")
LATTICES = ("Diamond", "Gyroid")
_CODE = {"Diamond": "D", "Gyroid": "G"}

FLOW_SUSPECT = {"D_7_3", "D_7_4", "D_7_5"}

def load_water(lattice: str = "Diamond", *, source=None) -> pd.DataFrame:
    if lattice not in LATTICES:
        raise ValueError(f"lattice must be one of {LATTICES}, got {lattice!r}")
    source = WATER_XLSX if source is None else Path(source)
    xl = pd.read_excel(source)
    code = _CODE[lattice]
    df = xl[xl["geometry_id"].str.startswith(code)].copy()
    if df.empty:
        raise ValueError(f"no {lattice} ({code}_*) rows in {source.name}")
    df = attach_geometry(df, lattice)
    df = df.rename(columns={"Re": "Re_nominal"})
    df["tpms"] = lattice

    rho, mu, k = df["rho_kg_m3"], df["mu_Pa_s"], df["k_W_mK"]
    u, dh = df["Um_m_s"], df["Dh_m"]
    dh_ratio = df["Dh_m"] / df["Dh_cfd_m"]        # Nu, Re ∝ Dh at fixed h/u
    df["dpdl_Pa_m"] = df["dp_core_Pa"] / df["core_length_m"]
    df["Re"] = rho * u * dh / mu
    df["Pr"] = mu * df["cp_J_kgK"] / k
    df["Nu"] = df["h_core_W_m2K"] * dh / k
    df["Nu_dev"] = 0.5 * (df["Core2_Nu"] + df["Core3_Nu"]) * dh_ratio
    df["f"] = df["dpdl_Pa_m"] * dh / (0.5 * rho * u ** 2)
    df["flow_suspect"] = df["geometry_id"].isin(FLOW_SUSPECT)

    if (df["dp_core_Pa"] <= 0).any():
        n = int((df["dp_core_Pa"] <= 0).sum())
        raise ValueError(f"{n} water rows with non-positive dp — inspect.")
    _log.info(f"load_water[{lattice}]: {len(df)} cases, "
              f"{df['geometry_id'].nunique()} geometries, "
              f"Re {df['Re'].min():.0f}-{df['Re'].max():.0f}, "
              f"Pr {df['Pr'].min():.2f}-{df['Pr'].max():.2f}"
              + (f", {int(df['flow_suspect'].sum())} flow-suspect rows"
                 if df["flow_suspect"].any() else ""))
    return df
