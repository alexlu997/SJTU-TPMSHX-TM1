from __future__ import annotations

import numpy as np
import pandas as pd

from tm1.run_control.provenance import SOURCE_ROOT
from tm1.physical_models.tpms_props import geometry as tpms_geometry  # noqa: E402
from tm1.run_control.logutil import get_logger  # noqa: E402

_log = get_logger(__name__)

DATA_XLSX = SOURCE_ROOT / "data" / "raw_data" / 'experiments/air/air_DG_specimen_experiment_summary.xlsx'

_SHEETS = {"Diamond": "Diamond_汇总", "Gyroid": "Gyroid_汇总"}

_COL_LABEL = 0   # e.g. 'D_8_03'
_COL_L = 1       # L/mm
_COL_T = 2       # t/mm
_COL_RE = 3      # Re
_COL_MU = 9      # 动力粘度 Pa·s
_COL_RHO = 12    # 密度 kg/m³
_COL_U = 13      # 速度 m/s
_COL_DP_CORR = 47  # 摩擦压损 friction ΔP (入口已除; 旧注误称"修正压损/CFD") — single source of truth

_L8_RE_MIN = 1600.0

_K_S_DEFAULT = 16.0

def _load_sheet(tpms: str, *, source=None) -> pd.DataFrame:
    sheet = _SHEETS[tpms]
    raw = pd.read_excel(
        DATA_XLSX if source is None else source,
        sheet_name=sheet,
        engine="openpyxl",
        header=None,
        skiprows=1,  # skip header row 0
    )

    L_col = pd.to_numeric(raw.iloc[:, _COL_L], errors="coerce")
    mask = L_col.notna()

    df = pd.DataFrame(
        {
            "tpms": tpms,
            "label": raw.iloc[:, _COL_LABEL][mask].astype(str).values,
            "L_mm": L_col[mask].astype(float).values,
            "t_mm": pd.to_numeric(raw.iloc[:, _COL_T], errors="coerce")[mask]
            .astype(float)
            .values,
            "Re": pd.to_numeric(raw.iloc[:, _COL_RE], errors="coerce")[mask]
            .astype(float)
            .values,
            "u_mps": pd.to_numeric(raw.iloc[:, _COL_U], errors="coerce")[mask]
            .astype(float)
            .values,
            "dP_Pa": pd.to_numeric(raw.iloc[:, _COL_DP_CORR], errors="coerce")[mask]
            .astype(float)
            .values,
            "rho": pd.to_numeric(raw.iloc[:, _COL_RHO], errors="coerce")[mask]
            .astype(float)
            .values,
            "mu": pd.to_numeric(raw.iloc[:, _COL_MU], errors="coerce")[mask]
            .astype(float)
            .values,
        }
    )

    df = df.dropna(subset=["Re", "u_mps", "dP_Pa", "rho", "mu"]).reset_index(drop=True)

    n_before = len(df)
    l8_mask = (df["L_mm"] == 8.0) & (df["Re"] < _L8_RE_MIN)
    if l8_mask.any():
        df = df[~l8_mask].reset_index(drop=True)
        _log.info(f"  [{tpms}] dropped {n_before - len(df)} L=8 rows with Re < {_L8_RE_MIN:g}")

    return df

def _attach_geometry(df: pd.DataFrame) -> pd.DataFrame:
    cache: dict[tuple[str, float, float], tuple[float, float]] = {}

    eps = np.empty(len(df))
    rh = np.empty(len(df))
    for i, row in df.iterrows():
        key = (row["tpms"], float(row["L_mm"]), float(row["t_mm"]))
        if key not in cache:
            g = tpms_geometry(key[0], key[1], key[2], _K_S_DEFAULT)
            cache[key] = (float(g["epsilon"]), float(g["D_h"]) / 2.0)
        e, r = cache[key]
        eps[i] = e
        rh[i] = r

    out = df.copy()
    out["eps"] = eps
    out["eps_f"] = eps / 2.0   # ε_A: per-stream void fraction (sheet HX)
    out["r_h_m"] = rh
    return out[[
        "tpms", "L_mm", "t_mm", "eps", "eps_f", "r_h_m",
        "Re", "u_mps", "dP_Pa", "rho", "mu", "label",
    ]]

_SHANGHAI_GEOMETRY = (7.0, 0.6)   # (L_mm, t_mm)
_SHANGHAI_PATH_KEYWORDS = ('shanghai', '上海')

def _assert_no_shanghai_leakage(df: pd.DataFrame, *, source=None) -> None:
    source = DATA_XLSX if source is None else source
    src = str(source).lower()
    for kw in _SHANGHAI_PATH_KEYWORDS:
        if kw.lower() in src:
            raise ValueError(
                f"DATA_XLSX path contains Shanghai keyword {kw!r}: "
                f"{source!s} — training set must come from "
                f"air_DG_specimen_experiment_summary.xlsx, never a Shanghai workbook.")
    L_sh, t_sh = _SHANGHAI_GEOMETRY
    if (df['t_mm'] == t_sh).any():
        rows = df[df['t_mm'] == t_sh]
        raise ValueError(
            f"Training set contains {len(rows)} rows with t_mm={t_sh} mm "
            f"— this matches the Shanghai validation thickness. "
            f"Likely leakage from a Shanghai workbook. "
            f"Affected geometries: "
            f"{sorted(set(zip(rows['tpms'], rows['L_mm'])))}")
    if (df['L_mm'] == L_sh).any():
        rows = df[df['L_mm'] == L_sh]
        raise ValueError(
            f"Training set contains {len(rows)} rows with L_mm={L_sh} mm "
            f"— this matches the Shanghai cell size. Likely leakage. "
            f"Affected geometries: "
            f"{sorted(set(zip(rows['tpms'], rows['t_mm'])))}")

def load_all(*, source=None) -> pd.DataFrame:
    frames = [_attach_geometry(_load_sheet(tpms, source=source)) for tpms in _SHEETS]
    df = pd.concat(frames, ignore_index=True)
    _assert_no_shanghai_leakage(df, source=source)
    return df
