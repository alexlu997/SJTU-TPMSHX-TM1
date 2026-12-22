"""Single gateway for native C++ interface access from physical_models."""

from tm1.cpp_interface import (
    _native_continuous,
    _native_df,
    _native_geometry,
    _native_grid,
    _native_lut,
    _native_properties,
    _native_result_balance,
    _native_result_checks,
    _native_sigmoid,
    _native_values,
    _native_zones,
    inlet_properties,
)
from tm1.cpp_interface._native_df import pressure_gradient
from tm1.cpp_interface._native_grid import adaptive, continuous_centres
from tm1.cpp_interface._native_properties import cache_controls, volumetric_transfer
from tm1.cpp_interface._native_result_checks import record_range
from tm1.cpp_interface._native_values import (
    TOPOLOGIES,
    TOPOLOGY_CODES,
    geometry_topology,
    real_array,
)

__all__ = [
    "TOPOLOGIES",
    "TOPOLOGY_CODES",
    "_native_continuous",
    "_native_df",
    "_native_geometry",
    "_native_grid",
    "_native_lut",
    "_native_properties",
    "_native_result_balance",
    "_native_result_checks",
    "_native_sigmoid",
    "_native_values",
    "_native_zones",
    "adaptive",
    "cache_controls",
    "continuous_centres",
    "geometry_topology",
    "inlet_properties",
    "pressure_gradient",
    "real_array",
    "record_range",
    "volumetric_transfer",
]
