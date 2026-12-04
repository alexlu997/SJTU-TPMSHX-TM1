"""B5b qualification tests for pure-nanobind 2D, 3D, and Quick preparation."""
from concurrent.futures import CancelledError
from dataclasses import replace
import gc
from pathlib import Path
import warnings
import weakref

import numpy as np
import pytest

from tests.python import native_preparation_abi
from tests.python.native_adapters.test_native_quick_prepare import _args as quick_args, _case as quick_case
from tests.python.native_thread_support import with_python_thread
from tm1.cpp_interface import (
    _native_lut,
    _native_preparation_3d,
    extensions,
    native_preparation,
    preparation_host,
    quick_preparation,
)
from tm1.physical_models import sigmoid_field
from tm1.preprocess import api, preparation as shared
from tm1.preprocess.quick_design import prepare_quick_design, pressure_fractions


ROOT = Path(__file__).resolve().parents[3]


class _CustomBaseAbort(BaseException):
    pass


class _FakeDLPackOnly:
    def __dlpack__(self, stream=None):
        raise AssertionError('DLPack must not be called')

    def __dlpack_device__(self):
        return (1, 0)


def test_b5b_module_surface_export_manifest_and_zero_ctypes():
    mod = extensions.load('preparation').module
    assert mod.INTERFACE_VERSION == 2
    expected_entries = (
        'prepare_2d_uniform_capacities', 'prepare_2d_uniform_resolve_flow', 'prepare_2d_uniform_case',
        'prepare_2d_continuous_capacities', 'prepare_2d_continuous_resolve_flow', 'prepare_2d_continuous_case',
        'prepare_2d_zoned_capacities', 'prepare_2d_zoned_resolve_flow', 'prepare_2d_zoned_case',
        'prepare_2d_sigmoid_capacities', 'prepare_2d_sigmoid_resolve_flow', 'prepare_2d_sigmoid_case',
        'prepare_2d_stripe_case',
        'prepare_3d_continuous_capacities', 'prepare_3d_continuous_resolve_flow', 'prepare_3d_continuous_case',
        'prepare_3d_spatial_capacities', 'prepare_3d_spatial_resolve_flow', 'prepare_3d_spatial_case',
        'prepare_quick_design', 'quick_pressure_fractions',
        'PreparedFlow2D', 'PreparedCase2D', 'SigmoidPrefix',
        'PreparedFlow3D', 'PreparedCase3D', 'QuickPrepared',
    )
    for name in expected_entries:
        assert hasattr(mod, name), name
    manifest = (ROOT / 'native/bindings/preparation.exports').read_text(encoding='utf-8').splitlines()
    assert manifest == ['_PyInit__tm1_preparation']
    for rel in (
        'python/cpp_interface/extensions.py',
        'python/cpp_interface/preparation_host.py',
        'python/cpp_interface/native_preparation.py',
        'python/cpp_interface/_native_preparation_3d.py',
        'python/cpp_interface/quick_preparation.py',
    ):
        text = (ROOT / rel).read_text(encoding='utf-8')
        assert 'import ctypes' not in text, rel


def test_gil_released_during_2d_3d_and_quick_preparation(monkeypatch):
    mod = extensions.load('preparation').module

    def observe_native(name, trigger, *, before_call=None):
        real = getattr(mod, name)
        observed_calls = 0

        def wrapped(*args):
            nonlocal observed_calls
            observed_calls += 1

            def exercise(call):
                if before_call is not None:
                    before_call()
                result = call(real, *args)
                assert result[0] == 0, result[:2]
                return result

            return with_python_thread(exercise)

        with monkeypatch.context() as patch:
            patch.setattr(mod, name, wrapped)
            value = trigger()
        assert observed_calls == 1
        return value

    cfg2d = native_preparation_abi._configuration_continuous(pair=('air', 'air'))
    cfg2d.solver.Nx, cfg2d.solver.Ny = 96, 96
    case2d = observe_native('prepare_2d_continuous_case', lambda: api.prepare_case(cfg2d, case_id='gil-2d'))
    assert case2d.grid['dimension'] == 2

    cfg3d = native_preparation_abi._configuration_continuous_3d(pair=('air', 'air'))
    cfg3d.solver.Nx, cfg3d.solver.Ny, cfg3d.solver.Nz = 32, 24, 16
    case3d = observe_native('prepare_3d_continuous_case', lambda: api.prepare_case(cfg3d, case_id='gil-3d'))
    assert case3d.grid['dimension'] == 3

    qa = quick_args(case=quick_case(hot_fluid='sco2', cold_fluid='co2'))
    qcase = observe_native(
        'prepare_quick_design',
        lambda: prepare_quick_design(**qa, case_id='gil-quick'),
        before_call=lambda: [mod.clear_cache(cid) for cid in (0, 1, 2)],
    )
    assert qcase.grid['dimension'] == 3


@pytest.mark.parametrize('exc_cls', [CancelledError, KeyboardInterrupt, _CustomBaseAbort])
@pytest.mark.parametrize('site', ['event', 'validate', 'grid', 'range', 'notice'])
def test_2d_callbacks_propagate_exact_base_exception_and_first_wins(monkeypatch, exc_cls, site):
    cfg = native_preparation_abi._configuration_mass_flow('Gyroid', ('air', 'air'))
    cfg.fluid_A.T_in_K = 1100.
    cfg.fluid_A.u_mps = 1e-4
    first = exc_cls(f'first-2d-{site}')
    second = RuntimeError('second-must-not-mask')
    calls = []

    def fail_first(*args, **kwargs):
        calls.append(site)
        if len(calls) == 1:
            raise first
        raise second

    if site == 'event':
        monkeypatch.setattr(shared.PreparationObservers, 'observe_event', fail_first)
    elif site == 'range':
        monkeypatch.setattr(shared.PreparationObservers, 'observe_range', fail_first)
    elif site == 'notice':
        monkeypatch.setattr(shared.PreparationObservers, 'observe_notice', fail_first)
    else:
        original_op = preparation_host.operation

        def wrapped_op(name, source, options, validate, water_error, *args, **kwargs):
            def intercept(stage, step):
                if (site == 'validate' and stage == 0) or (site == 'grid' and stage == 3):
                    fail_first(stage, step)
                if validate is not None:
                    return validate(stage, step)
            return original_op(name, source, options, intercept, water_error, *args, **kwargs)

        monkeypatch.setattr(preparation_host, 'operation', wrapped_op)

    with pytest.raises(exc_cls) as caught:
        api.prepare_case(cfg, case_id=f'cancel-2d-{site}')
    assert caught.value is first
    assert len(calls) == 1


@pytest.mark.parametrize('exc_cls', [CancelledError, KeyboardInterrupt, _CustomBaseAbort])
@pytest.mark.parametrize('site', ['event', 'validate', 'range', 'notice'])
def test_3d_callbacks_propagate_exact_base_exception_and_first_wins(monkeypatch, exc_cls, site):
    cfg = native_preparation_abi._configuration_3d('Gyroid', ('air', 'air'))
    cfg.fluid_A.T_in_K = 1100.
    cfg.fluid_A.u_mps = 1e-4
    first = exc_cls(f'first-3d-{site}')
    second = RuntimeError('second-must-not-mask')
    calls = []

    def fail_first(*args, **kwargs):
        calls.append(site)
        if len(calls) == 1:
            raise first
        raise second

    if site == 'event':
        monkeypatch.setattr(shared.PreparationObservers, 'observe_event', fail_first)
    elif site == 'range':
        monkeypatch.setattr(shared.PreparationObservers, 'observe_range', fail_first)
    elif site == 'notice':
        monkeypatch.setattr(shared.PreparationObservers, 'observe_notice', fail_first)
    else:
        original_op = preparation_host.volume_operation

        def wrapped_op(name, source, options, validate, policy, water_error):
            def intercept(stage, step):
                fail_first(stage, step)
            return original_op(name, source, options, intercept, policy, water_error)

        monkeypatch.setattr(preparation_host, 'volume_operation', wrapped_op)

    with pytest.raises(exc_cls) as caught:
        api.prepare_case(cfg, case_id=f'cancel-3d-{site}')
    assert caught.value is first
    assert len(calls) == 1


@pytest.mark.parametrize('exc_cls', [CancelledError, KeyboardInterrupt, _CustomBaseAbort])
@pytest.mark.parametrize('site', ['warning', 'copy'])
def test_quick_preparation_cancel_and_interrupt_close_handle(monkeypatch, exc_cls, site):
    first = exc_cls(f'quick-{site}')
    loaded = extensions.load('preparation')
    real_prepare = loaded.module.prepare_quick_design
    handles = []

    class _Proxy:
        def __getattr__(self, name):
            if name == 'prepare_quick_design':
                def tracked(*args, **kwargs):
                    status, message, reason, handle = real_prepare(*args, **kwargs)
                    if handle is not None:
                        handles.append(handle)
                    return status, message, reason, handle
                return tracked
            return getattr(loaded.module, name)

    monkeypatch.setattr(quick_preparation, '_loaded_module', lambda: type('Loaded', (), {'module': _Proxy()})())
    args = quick_args(case=quick_case(T_in_h=1200.))

    if site == 'warning':
        def stop_warning(*_args, **_kwargs):
            raise first
        with warnings.catch_warnings():
            warnings.simplefilter('always', UserWarning)
            monkeypatch.setattr(warnings, 'showwarning', stop_warning)
            with pytest.raises(exc_cls) as caught:
                prepare_quick_design(**args, case_id='quick-cancel-warn')
    else:
        def stop_copy(*_args, **_kwargs):
            raise first
        monkeypatch.setattr(quick_preparation, '_copy_bytes', stop_copy)
        with pytest.raises(exc_cls) as caught:
            prepare_quick_design(**args, case_id='quick-cancel-copy')

    assert caught.value is first
    assert len(handles) == 1 and handles[0].closed


def test_sigmoid_load_table_cancel_and_failed_resume_keeps_prefix_valid(monkeypatch):
    from tm1.preprocess.two_d import preparation as prep2d

    cfg = native_preparation_abi._configuration_spatial('sigmoid', 'Gyroid')
    _native_lut.table_value.cache_clear()

    # 1. CancelledError in load_table closes initial SigmoidPrefix cleanly.
    marker = CancelledError('load-table-cancelled')
    monkeypatch.setattr(sigmoid_field, 'load_default_table', lambda *args, **kwargs: (_ for _ in ()).throw(marker))
    with pytest.raises(CancelledError) as caught:
        api.prepare_case(cfg, case_id='sigmoid-cancel')
    assert caught.value is marker

    # 2. Direct SigmoidPrefix: closed table / wrong topology / wrong resolution do not consume prefix.
    _native_lut.table_value.cache_clear()
    source, zone_err = native_preparation.pack_input(
        cfg, None, lambda fluid: prep2d._inlet_speed('prepare_flow_case', None, fluid), prep2d._spatial_rows)
    assert zone_err is None
    mod = extensions.load('preparation').module
    status, msg, _fail, prefix = mod.prepare_2d_sigmoid_case(
        source.base, source.explicit_targets, source.kind, source.axis,
        source.regions, source.model, source.controls, source.lut,
        True, (0, True, 0.), None)
    assert status == 0 and isinstance(prefix, mod.SigmoidPrefix), msg
    try:
        cell_ax = np.frombuffer(prefix.cell_mm_bytes(), dtype=np.float64).copy()
        wall_ax = np.frombuffer(prefix.wall_mm_bytes(), dtype=np.float64).copy()
        por = np.full((cell_ax.size, wall_ax.size), 0.72, dtype=np.float64)
        area = np.full((cell_ax.size, wall_ax.size), 500.0, dtype=np.float64)

        # Wrong topology rejected without consuming prefix.
        st_bad, msg_bad, _, handle_bad = prefix.resume_raw(0, 256, cell_ax, wall_ax, por, area, 1, 1, None)
        assert st_bad == 1 and 'does not match' in msg_bad and handle_bad is None
        assert not prefix.closed

        # Closed SigmoidTable rejected without consuming prefix.
        table = _native_lut.table_value('Gyroid', 256, (cell_ax, wall_ax), tables=(por, area), private=True)
        table.close()
        with pytest.raises(ValueError, match='closed'):
            prefix.resume_table(table._native, None)
        assert not prefix.closed

        # Valid private SigmoidTable resumes cleanly and consumes prefix.
        good_table = _native_lut.table_value('Gyroid', 256, (cell_ax, wall_ax), tables=(por, area), private=True)
        try:
            st_ok, msg_ok, _, case_handle = prefix.resume_table(good_table._native, None)
            assert st_ok == 0 and isinstance(case_handle, mod.PreparedCase2D), msg_ok
            assert prefix.closed
            case_handle.close()
            assert case_handle.closed
        finally:
            good_table.close()
    finally:
        prefix.close()
        assert prefix.closed


def test_q8b_boolean_rejection_and_pair_error_order():
    # 1. api._fixed_mass_flow_inputs pair-error order.
    cfg = native_preparation_abi._configuration_mass_flow()
    cfg_none_lz = replace(cfg, geometry=replace(cfg.geometry, Lz_m=None))
    with pytest.raises(ValueError, match='positive physical Lz_m'):
        api.prepare_fixed_mass_flow_case(cfg_none_lz, mass_flow_A_kg_s=True, mass_flow_B_kg_s=.01, case_id='pair-1')
    cfg_bool_lz = replace(cfg, geometry=replace(cfg.geometry, Lz_m=True))
    with pytest.raises(TypeError, match='bool'):
        api.prepare_fixed_mass_flow_case(cfg_bool_lz, mass_flow_A_kg_s=-1., mass_flow_B_kg_s=.01, case_id='pair-2')
    with pytest.raises(ValueError, match='mass_flow_A_kg_s'):
        api.prepare_fixed_mass_flow_case(cfg, mass_flow_A_kg_s=-1., mass_flow_B_kg_s=True, case_id='pair-3')
    with pytest.raises(TypeError, match='bool'):
        api.prepare_fixed_mass_flow_case(cfg, mass_flow_A_kg_s=True, mass_flow_B_kg_s=-1., case_id='pair-4')

    # 2. quick_design l/t pair-error order.
    with pytest.raises(ValueError):
        pressure_fractions(**quick_args(l='bad', t=True))
    with pytest.raises(TypeError, match='bool'):
        pressure_fractions(**quick_args(l=True, t='bad'))

    # 3. quick_design warm-start init: bool array, memoryview(bool), memoryview(object), and pair-error order.
    valid = np.full((60, 40, 1), 350., dtype=np.float64)
    nan_arr = np.full((60, 40, 1), np.nan, dtype=np.float64)
    bool_arr = np.ones((60, 40, 1), dtype=bool)
    obj_arr = np.full((60, 40, 1), True, dtype=object)
    with pytest.raises(ValueError, match='non-finite'):
        prepare_quick_design(**quick_args(), init=(nan_arr, bool_arr, valid), case_id='init-pair-1')
    with pytest.raises(TypeError, match='bool'):
        prepare_quick_design(**quick_args(), init=(bool_arr, nan_arr, valid), case_id='init-pair-2')
    with pytest.raises(TypeError):
        prepare_quick_design(**quick_args(), init=(memoryview(bool_arr), valid, valid), case_id='init-mv-bool')
    with pytest.raises(TypeError):
        prepare_quick_design(**quick_args(), init=(memoryview(obj_arr), valid, valid), case_id='init-mv-obj')

    # 4. 2D/3D port.dir, spline controls, and 3D grid cell L/t boolean rejection.
    cfg_dir = native_preparation_abi._configuration_mass_flow()
    cfg_dir.bc_A = replace(cfg_dir.bc_A, dir=True)
    with pytest.raises(TypeError, match='bool'):
        native_preparation.pack_input(cfg_dir, None, lambda f: f.u_mps, lambda c: None)

    cfg_cont = native_preparation_abi._configuration_continuous()
    cfg_cont.zones.config['n_ctrl_x'] = True
    with pytest.raises(TypeError, match='bool'):
        native_preparation.pack_input(cfg_cont, None, lambda f: f.u_mps, lambda c: None)

    cfg_grid3d = native_preparation_abi._configuration_spatial_3d()
    cfg_grid3d.zones.grid['cells'][0]['L'] = True
    _, errors = _native_preparation_3d.pack_input(cfg_grid3d, None, lambda f: f.u_mps, 2_000_000)
    assert isinstance(errors.get('cells'), TypeError)

    # Numeric string in 3D grid cell L still converts cleanly.
    cfg_str3d = native_preparation_abi._configuration_spatial_3d()
    cfg_str3d.zones.grid['cells'][0]['L'] = '6.5'
    _, errors_str = _native_preparation_3d.pack_input(cfg_str3d, None, lambda f: f.u_mps, 2_000_000)
    assert 'cells' not in errors_str


def test_direct_nanobind_rejects_dlpack_bool_and_collects_cyclic_handles():
    mod = extensions.load('preparation').module
    # DLPack-only rejected on quick warm-start buffer.
    vals = (7., .5, .084, .025, .07, 16., 1e-5, .03, .02, 480., 320., 9e6, 9e6)
    with pytest.raises(TypeError, match='buffer'):
        mod.prepare_quick_design(vals, 'Diamond', 'cross', 'const', ('air', 'air'),
                                 True, None, False, ((60, 40, 1), (_FakeDLPackOnly(), _FakeDLPackOnly(), _FakeDLPackOnly())))
    # Non-bool int flag rejected.
    with pytest.raises(TypeError, match='bool'):
        mod.quick_pressure_fractions(vals, 'Diamond', 'cross', 'const', ('air', 'air'), 1, None, False)
    # Cyclic GC collectability of QuickPrepared handle while detached data survives.
    class _Holder:
        def __init__(self, item):
            self.item = item
            self.cycle = self

    status, msg, _, handle = mod.prepare_quick_design(
        vals, 'Diamond', 'cross', 'const', ('air', 'air'), True, None, False, None)
    assert status == 0 and isinstance(handle, mod.QuickPrepared), msg
    detached = quick_preparation._copy_prepared(handle)
    holder = _Holder(handle)
    ref = weakref.ref(holder)
    del handle, holder
    gc.collect()
    assert ref() is None
    assert detached.epsilon.shape == (60, 40, 1) and np.all(np.isfinite(detached.epsilon))


def test_2d_and_3d_pack_input_preserve_base_first_error_order():
    from tm1.cpp_interface import native_preparation

    # 2D: geometry.delta_levelset is validated before bc_A.in_ctr, and fluid_A.u_mps before bc_A.in_ctr.
    cfg2d = native_preparation_abi._configuration_mass_flow('Gyroid', ('air', 'air'))
    cfg2d.geometry.delta_levelset = 'bad'
    cfg2d.bc_A.in_ctr = 'bad'
    with pytest.raises(TypeError, match=r'geometry\.delta_levelset must be a real number'):
        api.prepare_case(cfg2d, case_id='b5b-order-2d-delta')

    cfg2d_side = native_preparation_abi._configuration_mass_flow('Gyroid', ('air', 'air'))
    cfg2d_side.fluid_A.u_mps = 'bad'
    cfg2d_side.bc_A.in_ctr = 'bad'
    with pytest.raises(TypeError, match=r'fluid_A\.u_mps must be a real number'):
        native_preparation.pack_input(cfg2d_side, None, lambda fluid: fluid.u_mps, lambda _: ({}, [], False, None))

    # 3D: geometry.delta_levelset is validated before bc_A.in_ctr in pack_volume_input.
    cfg3d = native_preparation_abi._configuration_continuous_3d(pair=('air', 'air'))
    cfg3d.geometry.delta_levelset = 'bad'
    cfg3d.bc_A.in_ctr = 'bad'
    with pytest.raises(TypeError, match=r'geometry\.delta_levelset must be a real number'):
        native_preparation.pack_volume_input(cfg3d, None, lambda fluid: fluid.u_mps, 1000)
