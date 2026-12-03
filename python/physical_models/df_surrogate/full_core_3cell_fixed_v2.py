"""Geometry-only Darcy--Forchheimer data from the native fixed CFD table."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import fixed_geometry_error

from tm1.cpp_interface import _native_df

METHOD = "cfd_full_core_3cell_fixed_v2"
TABLE_PATH = Path(__file__).parent / "_prebuilt" / f"{METHOD}.csv"


class FullCore3CellFixedDFV2:
    """Keep the fixed model interface and use the native table owner."""

    def __init__(self, tpms: str):
        if tpms not in ('Diamond', 'Gyroid'):
            raise ValueError('fixed sCO2 CFD coefficients support Diamond/Gyroid only')
        self.tpms = tpms

    def predict(self, L_mm: float, t_mm: float, eps_f: float | None = None) -> tuple[float, float]:
        del eps_f
        reject_boolean(L_mm)
        reject_boolean(t_mm)
        try:
            length, wall = float(L_mm), float(t_mm)
        except ValueError as failure:
            raise ValueError(fixed_geometry_error()) from failure
        k, f = _native_df.fixed(self.tpms, length, wall)
        return float(k), float(f)

    def predict_batch(self, L_mm, t_mm):
        """Evaluate matching arrays through the native interpolation owner."""
        lengths, walls = np.broadcast_arrays(
            np.asarray(reject_boolean(L_mm), dtype=float),
            np.asarray(reject_boolean(t_mm), dtype=float))
        return _native_df.fixed(self.tpms, lengths, walls)


__all__ = ['FullCore3CellFixedDFV2', 'METHOD', 'TABLE_PATH']
