"""Pack native Quick Design preparation inputs and copy the returned data."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from tm1.run_control.diagnostics import QuickDesignDragVelocityError, diagnosed

from . import _native_df, _native_flow, _native_properties, extensions
from ._native_values import real_array, real_scalar


def _raise_quick_error(operation, status, message, reason, detail, state):
    if status == 1 and reason:
        _native_properties.raise_geometry_error(operation, reason, state.topo, state.l, state.t, message)
    if (
        status == 1
        and isinstance(detail, tuple)
        and len(detail) == 6
        and detail[0] == 'df_velocity_window'
    ):
        _, side, fluid, inlet_u, lo_u, hi_u = detail
        problem = QuickDesignDragVelocityError(message)
        details = dict(
            side=str(side),
            fluid=str(fluid),
            inlet_u_mps=float(inlet_u),
            application_u_mps=(float(lo_u), float(hi_u)),
        )
        problem.details = details
        raise diagnosed(problem, 'df.velocity_outside_application', **details) from None
    _native_flow._check_status(operation, status, message)


def quick_side_selection(topology, fluid, cell_mm, wall_mm):
    """Query native Quick Design inertial factor selection from preparation_df_v1.json."""
    return _native_df.quick_side_selection(topology, fluid, cell_mm, wall_mm)


_NAMES = ('l', 't', 's', 'Lx', 'height', 'k_s', 'tol', 'mdot_h', 'mdot_c',
          'T_in_h', 'T_in_c', 'P_in_h', 'P_in_c')


def _copy_bytes(raw, shape=None):
    result = np.frombuffer(raw, dtype=np.float64).copy() if raw else np.empty(0, dtype=np.float64)
    return result if shape is None else result.reshape(shape)


def _copy_prepared(output):
    (shape, raw_axes, eps_raw, eps_a_raw, cond_raw, raw_controls,
     fractions, cell_length_m, wall_thickness_m,
     area_density_per_m, hydraulic_diameter_m) = output.snapshot()
    # A generator would convert StopIteration from the copier into RuntimeError.
    axes = [(_copy_bytes(widths), _copy_bytes(edges)) for widths, edges in raw_axes]
    (dir_b, ny, nz, max_iterations, alpha, q_relative_tolerance,
     chunk_iterations, have_q_relative_tolerance, have_chunk_iterations) = raw_controls
    controls = SimpleNamespace(
        dir_b=dir_b, ny=ny, nz=nz, max_iterations=max_iterations, alpha=alpha,
        q_relative_tolerance=q_relative_tolerance, chunk_iterations=chunk_iterations,
        have_q_relative_tolerance=int(have_q_relative_tolerance),
        have_chunk_iterations=int(have_chunk_iterations),
    )
    return SimpleNamespace(
        axes=tuple(axes),
        epsilon=_copy_bytes(eps_raw, shape),
        epsilon_a=_copy_bytes(eps_a_raw, shape),
        solid_conductivity=_copy_bytes(cond_raw, shape),
        controls=controls,
        fractions=tuple(fractions),
        cell_length_m=cell_length_m,
        wall_thickness_m=wall_thickness_m,
        area_density_per_m=area_density_per_m,
        hydraulic_diameter_m=hydraulic_diameter_m,
    )


def _loaded_module():
    return extensions.load('preparation')


@contextmanager
def _native_result(state, observe):
    """Keep the native output live until the binding has copied it."""
    loaded = _loaded_module()
    module = loaded.module
    values = tuple(real_scalar(value, name='quick-design ' + _NAMES[n])
                   for n, value in enumerate(state.values))
    chi = None if state.chi is None else real_scalar(state.chi, name='chi_s')
    initial = None
    if state.init is not None:
        arrays = [real_array(value, name='quick-design warm start', allow_nonfinite=True)
                  for value in state.init]
        shape = arrays[0].shape if arrays[0].ndim == 3 else (0, 0, 0)
        initial = (shape, tuple(arrays))
    handle = None
    df_mode = int(getattr(state, 'df_mode_code', 0))
    try:
        if state.full:
            operation = 'tpmshx_prepare_quick_design_v3'
            status, message, reason, raw_handle = module.prepare_quick_design(
                values, str(state.topo), str(state.arrangement), str(state.prop_model),
                tuple(state.fluids), True, chi, bool(state.strict), initial, df_mode)
            if status:
                _raise_quick_error(operation, status, message, reason, raw_handle, state)
            handle = raw_handle
            info = handle.pressure_info()
            _fractions, ranges, floating_events, pressures = info[:4]
            state.drag_info = info[4] if len(info) > 4 else None
            payload = handle
        else:
            operation = 'tpmshx_quick_pressure_fractions_v3'
            status, message, reason, payload = module.quick_pressure_fractions(
                values, str(state.topo), str(state.arrangement), str(state.prop_model),
                tuple(state.fluids), True, chi, bool(state.strict), df_mode)
            if status:
                _raise_quick_error(operation, status, message, reason, payload, state)
            _fractions, ranges, floating_events, pressures = payload[:4]
            state.drag_info = payload[4] if len(payload) > 4 else None
        def collect_range(arr, lower, upper):
            return _native_flow.collect_range(arr, lower, upper, module=module)
        observe(tuple(ranges), tuple(floating_events), tuple(pressures), collect_range,
                _native_properties._floating_events)
        yield payload
    finally:
        if handle is not None:
            handle.close()


def run_preparation(state, *, observe):
    """Return copied preparation data or the two pressure fractions."""
    with _native_result(state, observe) as result:
        return _copy_prepared(result) if state.full else tuple(result[0])
