"""Contract tests for the B5a preparation query nanobind extension."""
import dis
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread, get_ident
import weakref

import numpy as np
import pytest

from tm1.cpp_interface import (
    _native_flow,
    _native_lut,
    _native_properties,
    extensions,
    inlet_properties,
)
from tm1.physical_models import co2_correlations, co2_props, fluid_props, sco2_props, sigmoid_field
from tm1.physical_models.df_surrogate import experimental_correction, full_core_3cell_fixed_v2, predict


ROOT = Path(__file__).resolve().parents[3]


class _FakeDLPackOnly:
    """Expose only DLPack hooks without the Python buffer protocol."""

    def __dlpack__(self, stream=None):
        raise AssertionError('DLPack must not be consulted by preparation bindings')

    def __dlpack_device__(self):
        return (1, 0)


class _InterruptingBuffer:
    """Raise a non-TypeError BaseException during buffer acquisition."""

    def __buffer__(self, flags):
        raise KeyboardInterrupt('buffer interrupted')


class _TrackedBuffer:
    """Track PEP 688 buffer export and release counts across multi-input calls."""

    def __init__(self, array, events, name):
        self._array = array
        self._events = events
        self._name = name
        self.active = 0

    def __buffer__(self, flags):
        self.active += 1
        self._events.append(('acquire', self._name, self.active))
        return memoryview(self._array)

    def __release_buffer__(self, view):
        view.release()
        self.active -= 1
        self._events.append(('release', self._name, self.active))


@pytest.mark.parametrize('value', [True, False, np.bool_(True)])
def test_direct_extension_rejects_booleans_for_numbers_and_ints_for_bools(value):
    mod = extensions.load('preparation').module
    with pytest.raises(TypeError, match='Boolean'):
        mod.relative_pressure(value, 1e5)
    with pytest.raises(TypeError, match='Boolean'):
        mod.empirical(value, np.array([300.]), None, np.empty(1))
    with pytest.raises(TypeError, match='Boolean'):
        mod.df_incompressible(1, value, .4, 4.7, 1.2, 1.8e-5, .182)
    with pytest.raises(TypeError, match='Boolean'):
        mod.cached_geometry(1, value, .4, 16, np.empty(5, dtype=np.float64))
    with pytest.raises(TypeError, match='Boolean'):
        mod.sigmoid_table(1, 1, value, np.array([4., 8.]), np.array([.3, .6]),
                          None, None, 1, 1, None)

    for bad_bool in (0, 1, np.int64(1)):
        with pytest.raises(TypeError, match='Python bool'):
            mod.df_compressible(1, 6., .4, 4.7, 310., 101325., 1.8e-5, .182, bad_bool)
        with pytest.raises(TypeError, match='Python bool'):
            mod.df_summarize(np.array([1.]), bad_bool)


@pytest.mark.parametrize('bad', [True, np.bool_(True), [True, 1.0], np.array([True])])
def test_public_physical_models_reject_booleans(bad):
    scalar = isinstance(bad, (bool, np.bool_))
    with pytest.raises(TypeError):
        co2_props.co2_prop('D', bad, 9e6)
    with pytest.raises(TypeError):
        co2_props.check_co2_state('co2', bad, 9e6)
    with pytest.raises(TypeError):
        sco2_props.sco2_prop('D', bad, 1e7)
    with pytest.raises(TypeError):
        sco2_props.sco2_temperature_from_enthalpy(bad, 1e7)
    if scalar:
        # Warm the integer-keyed lru_cache with 1 before passing True (1 == True in Python dicts).
        sco2_props.sco2_temperature.cache_clear()
        with pytest.raises(Exception):
            sco2_props.sco2_temperature(1, 1e7)
        with pytest.raises(TypeError):
            sco2_props.sco2_temperature(bad, 1e7)
    with pytest.raises(TypeError):
        fluid_props.check_water_state('water', bad, 2e5)
    with pytest.raises(TypeError):
        fluid_props.get('water').rho(bad, 2e5)
    with pytest.raises(TypeError):
        fluid_props.get('air').rho(bad, 101325.)
    with pytest.raises(TypeError):
        co2_correlations.apply_drag(bad, 100.)
    if scalar:
        with pytest.raises(TypeError):
            predict.predict_K_cF('Gyroid', bad, .4, .35)
        with pytest.raises(TypeError):
            predict.predict_dP('Gyroid', bad, .4, .35, 1., 1.2, 1.8e-5, .182)
        with pytest.raises(TypeError):
            predict.predict_dP_compressible('Gyroid', bad, .4, .35, 1., 310., 101325., 1.8e-5, .182)
    model = full_core_3cell_fixed_v2.FullCore3CellFixedDFV2('Gyroid')
    if scalar:
        with pytest.raises(TypeError):
            model.predict(bad, .4)
    with pytest.raises(TypeError):
        model.predict_batch(bad, .4)
    with pytest.raises(TypeError):
        experimental_correction.correction_scale('Gyroid', 'air', bad, .4)
    meta = dict(scale_K=1.0, scale_F=1.0, campaign='test', scope='test', fluid='air')
    with pytest.raises(TypeError):
        experimental_correction.apply_prepared_correction(bad, 100., meta)


def test_f5_sigmoid_lut_and_co2_keys_reject_booleans_even_with_warm_facade(tmp_path):
    # Warm a live N=1 facade so N=True would collide on dict equality if unguarded.
    warm = sigmoid_field.get_geometry_lut('Gyroid', n_L=2, n_t=2, N=1, cache_dir=tmp_path)
    assert warm.N == 1
    for kwargs in (
        dict(n_L=True, n_t=2, N=8),
        dict(n_L=2, n_t=np.bool_(True), N=8),
        dict(n_L=2, n_t=2, N=True, cache_dir=tmp_path),
        dict(n_L=2, n_t=2, N=np.bool_(True), cache_dir=tmp_path),
        dict(L_range=(True, 8.), n_L=2, n_t=2, N=8),
        dict(L_range=(np.bool_(True), 8.), n_L=2, n_t=2, N=8),
        dict(t_range=(0.3, True), n_L=2, n_t=2, N=8),
        dict(L_range=np.array([True, False]), n_L=2, n_t=2, N=8),
        dict(L_range=np.array([4., True], dtype=object), n_L=2, n_t=2, N=8),
    ):
        with pytest.raises(TypeError):
            sigmoid_field.get_geometry_lut('Gyroid', **kwargs)
        with pytest.raises(TypeError):
            sigmoid_field.GeometryLUT('Gyroid', **kwargs)

    # One-shot range iterators still work on both public entries and match tuple axes.
    ref_lut = sigmoid_field.GeometryLUT(
        'Gyroid', L_range=(4., 8.), t_range=(.3, .6), n_L=2, n_t=2, N=8, cache_dir=tmp_path / 'ref')
    iter_direct = sigmoid_field.GeometryLUT(
        'Gyroid', L_range=iter((4., 8.)), t_range=iter((.3, .6)), n_L=2, n_t=2, N=8, cache_dir=tmp_path / 'direct')
    iter_cached = sigmoid_field.get_geometry_lut(
        'Gyroid', L_range=iter((4., 8.)), t_range=iter((.3, .6)), n_L=2, n_t=2, N=8, cache_dir=tmp_path / 'cached')
    for candidate in (iter_direct, iter_cached):
        np.testing.assert_array_equal(candidate.L_vals, ref_lut.L_vals)
        np.testing.assert_array_equal(candidate.t_vals, ref_lut.t_vals)

    bool_view = memoryview(np.array([False, True], dtype=np.bool_))
    readonly_bool_view = bool_view.toreadonly()
    obj_bool_view = memoryview(np.array([0, True], dtype=object))
    obj_np_bool_view = memoryview(np.array([0, np.bool_(True)], dtype=object))
    for bad_keys in (
        [True],
        [0, True],
        [np.bool_(True)],
        np.array([True]),
        np.array([0, True], dtype=object),
        np.array([0, np.bool_(True)], dtype=object),
        bool_view,
        readonly_bool_view,
        obj_bool_view,
        obj_bool_view.toreadonly(),
        obj_np_bool_view,
        obj_np_bool_view.toreadonly(),
    ):
        with pytest.raises(TypeError):
            _native_properties.co2_pt(bad_keys, [330.], [9e6])

    # Object-dtype integer keys and uint32/object memoryviews stay accepted; non-array containers keep BASE errors.
    ref_co2 = _native_properties.co2_pt([0, 1], [330.], [9e6])
    u32_view = memoryview(np.array([0, 1], dtype=np.uint32))
    obj_int_view = memoryview(np.array([0, 1], dtype=object))
    for valid_keys in (
        np.array([0, 1], dtype=object),
        u32_view,
        u32_view.toreadonly(),
        obj_int_view,
        obj_int_view.toreadonly(),
    ):
        actual_co2 = _native_properties.co2_pt(valid_keys, [330.], [9e6])
        for expected, actual in zip(ref_co2, actual_co2, strict=True):
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        _native_properties.co2_pt(b'\x01', [330.], [9e6])
    with pytest.raises(TypeError):
        _native_properties.co2_pt({0: 'D', 1: 'V'}, [330.], [9e6])
    with pytest.raises(TypeError):
        _native_properties.co2_pt((i for i in (0, 1)), [330.], [9e6])


def test_f4_quick_design_flags_preserve_integer_conversion_and_range_errors():
    for bad in (2, -1, '2'):
        with pytest.raises(ValueError, match='preparation flag must be zero or one'):
            _native_flow.quick_design_sections(.7, 2., 3., .5, bad)
        with pytest.raises(ValueError, match='preparation flag must be zero or one'):
            _native_flow.quick_design_flow(1., 2., 4., bad)

    # Numeric strings "0" and "1" keep BASE integer selection semantics.
    sec0 = _native_flow.quick_design_sections(.7, 2., 3., .5, 0)
    sec_s0 = _native_flow.quick_design_sections(.7, 2., 3., .5, '0')
    assert sec_s0[:3] == sec0[:3] and sec_s0[2] == pytest.approx(.7)
    sec1 = _native_flow.quick_design_sections(.7, 2., 3., .5, 1)
    assert _native_flow.quick_design_sections(.7, 2., 3., .5, '1') == sec1
    assert _native_flow.quick_design_sections(.7, 2., 3., .5, True) == sec1
    assert _native_flow.quick_design_sections(.7, 2., 3., .5, False) == sec0

    flow0 = _native_flow.quick_design_flow(1., 2., 4., 0)
    flow1 = _native_flow.quick_design_flow(1., 2., 4., 1)
    assert _native_flow.quick_design_flow(1., 2., 4., '0')[0] == flow0[0]
    assert _native_flow.quick_design_flow(1., 2., 4., '1') == flow1


def test_f6_sco2_temperature_preserves_pressure_before_enthalpy_error_order():
    class CountingReal:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        def __float__(self):
            self.calls += 1
            return float(self.value)

    sco2_props.sco2_temperature.cache_clear()
    with pytest.raises(ValueError, match='sCO2 pressure must be within'):
        sco2_props.sco2_temperature('bad', 1.)
    with pytest.raises(ValueError, match='sCO2 pressure must be within'):
        sco2_props.sco2_temperature(10**500, 1.)
    proxy = CountingReal(600000.)
    with pytest.raises(ValueError, match='sCO2 pressure must be within'):
        sco2_props.sco2_temperature(proxy, 1.)
    assert proxy.calls == 0
    with pytest.raises(ValueError, match='could not convert string to float'):
        sco2_props.sco2_temperature('bad', 1e7)
    with pytest.raises(OverflowError):
        sco2_props.sco2_temperature(10**500, 1e7)
    with pytest.raises(TypeError):
        sco2_props.sco2_temperature(True, 1.)
    with pytest.raises(TypeError):
        sco2_props.sco2_temperature(True, 1e7)
    # Valid pressure hits cache cleanly without extra native calls.
    t1 = sco2_props.sco2_temperature(600000., 1e7)
    t2 = sco2_props.sco2_temperature(600000., 1e7)
    assert t1 == t2 and sco2_props.sco2_temperature.cache_info().hits == 1


def test_f3_output_overlap_rejected_atomically_across_bindings():
    mod = extensions.load('preparation').module
    # 1. df_fixed: same array as both outputs, overlapping slices, and output aliasing input.
    lengths = np.array([5., 7.], dtype=np.float64)
    walls = np.array([.5, .6], dtype=np.float64)
    shared = np.array([-11., -22.], dtype=np.float64)
    status, msg, _ = mod.df_fixed(1, lengths, walls, shared, shared)
    assert status == 1 and 'overlaps' in msg
    np.testing.assert_array_equal(shared, [-11., -22.])

    slab = np.array([-1., -2., -3.], dtype=np.float64)
    status, msg, _ = mod.df_fixed(1, lengths, walls, slab[:-1], slab[1:])
    assert status == 1 and 'overlaps' in msg
    np.testing.assert_array_equal(slab, [-1., -2., -3.])

    l_copy = lengths.copy()
    out_f = np.array([-33., -44.], dtype=np.float64)
    status, msg, _ = mod.df_fixed(1, l_copy, walls, l_copy, out_f)
    assert status == 1 and 'overlaps' in msg
    np.testing.assert_array_equal(l_copy, [5., 7.])
    np.testing.assert_array_equal(out_f, [-33., -44.])

    # 2. Other multi-output and single-output bindings.
    # closure_geometry_ratio: output == input
    d = np.array([.003, .004], dtype=np.float64)
    status, msg, _ = mod.closure_geometry_ratio(d, lengths, d)
    assert status == 1 and 'overlaps' in msg
    np.testing.assert_array_equal(d, [.003, .004])

    # df_pressure_gradient: output == input
    g = np.array([1.2], dtype=np.float64)
    status, msg, _fp, _val = mod.df_pressure_gradient(g, np.array([1.8e-5]), np.array([4.]),
                                                      np.array([5e-8]), np.array([200.]), g)
    assert status == 1 and 'overlaps' in msg and g[0] == 1.2

    # df_row_means: same output array
    grid = np.full((2, 2), 6., dtype=np.float64)
    status, msg, _ = mod.df_row_means(2, 2, grid, grid, False, False, shared, shared)
    assert status == 1 and 'overlaps' in msg
    np.testing.assert_array_equal(shared, [-11., -22.])

    # inlet_re_pr: same output array
    v = np.array([1.2], dtype=np.float64)
    o = np.array([-9.], dtype=np.float64)
    status, msg, _fail, _val = mod.inlet_re_pr(v, np.array([1.8e-5]), np.array([.026]),
                                               np.array([1005.]), np.array([4.]), np.array([.003]), o, o)
    assert status == 1 and 'overlaps' in msg and o[0] == -9.

    # sigmoid_sample & SigmoidTable.fill_arrays / sample
    axes = (np.array([4., 8.]), np.array([.3, .6]))
    status, msg, tbl = mod.sigmoid_table(1, 1, 16, axes[0], axes[1], None, None, 1, 1, None)
    assert status == 0 and tbl is not None
    try:
        arr4 = np.full((2, 2), -5., dtype=np.float64)
        with pytest.raises(ValueError, match='overlaps'):
            tbl.fill_arrays(arr4, arr4)
        np.testing.assert_array_equal(arr4, -5.)
        qx, qy = np.array([5., 6.]), np.array([.4, .5])
        status, msg, _ = tbl.sample(qx, qy, shared, shared)
        assert status == 1 and 'overlaps' in msg
        np.testing.assert_array_equal(shared, [-11., -22.])
        status, msg, _ = tbl.sample(qx, qy, qx, out_f)
        assert status == 1 and 'overlaps' in msg
        np.testing.assert_array_equal(qx, [5., 6.])
    finally:
        tbl.close()


def test_f1_sigmoid_resume_validates_topology_and_resolution_and_preserves_counts(monkeypatch):
    from tm1.preprocess import api
    from tests.python import native_preparation_abi

    def make_case():
        cfg = native_preparation_abi._configuration_spatial('sigmoid', 'Gyroid')
        cfg.solver.Nx, cfg.solver.Ny = 8, 6
        return cfg

    # 1. Wrong resolution (N=16) rejected before consuming prefix.
    _native_lut.table_value.cache_clear()
    def wrong_res(topology, resolution, cell_mm, wall_mm, image):
        shape = (len(cell_mm), len(wall_mm))
        return _native_lut.table_value(
            topology, 16, (cell_mm, wall_mm),
            tables=(np.full(shape, 0.7), np.full(shape, 1300.0)), private=True, image=image)
    monkeypatch.setattr(sigmoid_field, 'load_default_table', wrong_res)
    with pytest.raises(ValueError, match='sigmoid resume table does not match the request'):
        api.prepare_case(make_case(), case_id='f1-wrong-res')

    # 2. Wrong topology (Diamond for Gyroid request) rejected.
    _native_lut.table_value.cache_clear()
    def wrong_topo(topology, resolution, cell_mm, wall_mm, image):
        shape = (len(cell_mm), len(wall_mm))
        other = 'Diamond' if topology == 'Gyroid' else 'Gyroid'
        return _native_lut.table_value(
            other, resolution, (cell_mm, wall_mm),
            tables=(np.full(shape, 0.7), np.full(shape, 1300.0)), private=True, image=image)
    monkeypatch.setattr(sigmoid_field, 'load_default_table', wrong_topo)
    with pytest.raises(ValueError, match='sigmoid resume table does not match the request'):
        api.prepare_case(make_case(), case_id='f1-wrong-topo')

    # 3. Matching private table succeeds via private CachedTable path without extra cache hits/misses.
    _native_lut.table_value.cache_clear()
    before_private_resume = []
    def private_ok(topology, resolution, cell_mm, wall_mm, image):
        shape = (len(cell_mm), len(wall_mm))
        table = _native_lut.table_value(
            topology, resolution, (cell_mm, wall_mm),
            tables=(np.full(shape, 0.7), np.full(shape, 1300.0)), private=True, image=image)
        before_private_resume.append(_native_lut.table_value.cache_info())
        return table
    monkeypatch.setattr(sigmoid_field, 'load_default_table', private_ok)
    private_case = api.prepare_case(make_case(), case_id='f1-private-ok')
    assert private_case.design_fields['eps_arr'].shape == (8, 6)
    info = _native_lut.table_value.cache_info()
    assert before_private_resume == [info]
    assert (info.hits, info.misses, info.currsize) == (0, 1, 0), info

    # 4. Matching shared table succeeds via peek_table cache hit without extra hits/misses,
    #    and a follow-up case hits the shared cache directly without calling load_default_table.
    _native_lut.table_value.cache_clear()
    before_shared_resume = []
    def shared_ok(topology, resolution, cell_mm, wall_mm, image):
        shape = (len(cell_mm), len(wall_mm))
        table = _native_lut.table_value(
            topology, resolution, (cell_mm, wall_mm),
            tables=(np.full(shape, 0.7), np.full(shape, 1300.0)), private=False, image=image)
        before_shared_resume.append(_native_lut.table_value.cache_info())
        return table
    monkeypatch.setattr(sigmoid_field, 'load_default_table', shared_ok)
    shared_case = api.prepare_case(make_case(), case_id='f1-shared-ok')
    assert shared_case.design_fields['eps_arr'].shape == (8, 6)
    np.testing.assert_array_equal(shared_case.design_fields['eps_arr'], private_case.design_fields['eps_arr'])
    info_after_shared = _native_lut.table_value.cache_info()
    assert len(before_shared_resume) == 1 and before_shared_resume[0] == info_after_shared
    assert info_after_shared.currsize == 1 and info_after_shared.hits == 0, info_after_shared

    warm_case = api.prepare_case(make_case(), case_id='f1-warm-ok')
    np.testing.assert_array_equal(warm_case.design_fields['eps_arr'], shared_case.design_fields['eps_arr'])
    assert len(before_shared_resume) == 1
    assert _native_lut.table_value.cache_info().hits == 1


def test_f2_identity_checks_cannot_be_bypassed_and_active_quick_keeps_pinned_loaded(tmp_path):
    """Verify replaced alias paths are rejected everywhere and active Quick objects keep their Loaded."""
    selected = extensions.load('preparation').path
    path_a = tmp_path / 'a' / selected.name
    path_b = tmp_path / 'b' / selected.name
    for target in (path_a, path_b):
        target.parent.mkdir()
        shutil.copy2(selected, target)
    code = r'''
import os
from pathlib import Path
import numpy as np
from tm1.cpp_interface import _native_df, quick_preparation
from tm1.cpp_interface.stage_libraries import preparation_library

path_a = Path(os.environ['TEST_PREP_A'])
path_b = Path(os.environ['TEST_PREP_B'])

os.environ['TPMSHX_PREPARATION_EXTENSION'] = str(path_a)
owner_a = preparation_library.get()
quick_b = quick_preparation._bindings(str(path_a))

# Byte-identical alias path B reuses the same Loaded and BoundLibrary.
os.environ['TPMSHX_PREPARATION_EXTENSION'] = str(path_b)
owner_b = preparation_library.get()
assert owner_b is owner_a and owner_b.loaded is owner_a.loaded

# Replace path B with distinct bytes (different build).
with path_b.open('ab') as stream:
    stream.write(b'TM1-B5a-second-build')

for call in (
    lambda: preparation_library.get(),
    lambda: preparation_library.load(str(path_b)),
    lambda: _native_df.experiment_scope('Gyroid', ('air', 'water'), 0, 7.0, 0.6, True, (0.182, 0.042)),
):
    try:
        call()
    except RuntimeError as exc:
        assert 'new process' in str(exc), str(exc)
    else:
        raise AssertionError('replaced image was accepted')

# Changing environment to a missing path must not break an active Quick _Bindings object.
os.environ['TPMSHX_PREPARATION_EXTENSION'] = str(path_a.parent / 'absent-image')
sample = quick_b.collect_range(np.array([1.0, 2.0]), 0.5, 1.5)
assert sample.have_finite == 1 and sample.minimum == 1.0 and sample.maximum == 2.0 and sample.high == 1
'''
    env = dict(os.environ, TEST_PREP_A=str(path_a), TEST_PREP_B=str(path_b))
    process = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr


def test_buffer_protocol_only_lifetime_gc_and_interrupt_propagation():
    mod = extensions.load('preparation').module
    dlpack_only = _FakeDLPackOnly()
    with pytest.raises(TypeError, match='buffer'):
        mod.collect_range(dlpack_only, 0., 1.)
    out = np.empty(1, dtype=np.float64)
    with pytest.raises(TypeError, match='buffer'):
        mod.df_fixed(1, dlpack_only, np.array([.4]), out, out)
    with pytest.raises(TypeError, match='buffer'):
        mod.co2_pt(np.array([0], dtype=np.uint32), dlpack_only, np.array([9e6]), out)
    with pytest.raises(TypeError, match='buffer'):
        mod.sigmoid_sample(np.array([4., 8.]), np.array([.3, .6]), np.ones(4), np.ones(4),
                           1, 1, dlpack_only, np.array([.4]), out, out)

    with pytest.raises(KeyboardInterrupt, match='buffer interrupted'):
        mod.collect_range(_InterruptingBuffer(), 0., 1.)

    # PEP 688 export lifetime: first buffer stays active while second is acquired, both release once.
    events = []
    b1 = _TrackedBuffer(np.array([5., 7.], dtype=np.float64), events, 'L')
    b2 = _TrackedBuffer(np.array([.5, .6], dtype=np.float64), events, 't')
    k_out, f_out = np.empty(2, dtype=np.float64), np.empty(2, dtype=np.float64)
    status, msg, _ = mod.df_fixed(1, b1, b2, k_out, f_out)
    assert status == 0, msg
    assert events[:2] == [('acquire', 'L', 1), ('acquire', 't', 1)]
    assert b1.active == 0 and b2.active == 0
    assert sum(1 for ev in events if ev[0] == 'release') == 2

    # SigmoidTable + facade cyclic GC collectability while detached outputs remain intact.
    axes = (np.array([4., 8.]), np.array([.3, .6]))
    table = _native_lut.table_value('Gyroid', 16, axes,
                                    tables=(np.full((2, 2), .7), np.full((2, 2), 1300.)), private=True)
    porosity, area = table.arrays()
    holder = [table]
    holder.append(holder)  # reference cycle
    ref = weakref.ref(table)
    del table, holder
    gc.collect()
    assert ref() is None
    np.testing.assert_array_equal(porosity, 0.7)
    np.testing.assert_array_equal(area, 1300.0)


def test_loaded_cdll_is_restricted_to_preparation_only():
    for stage in ('result', 'geometry', 'solver'):
        assert not hasattr(extensions.load(stage), 'cdll')
    prep = extensions.load('preparation')
    assert prep.cdll is not None and prep.module is not None


def test_split_stage_same_image_and_shared_caches_across_boundaries(tmp_path):
    """Verify one _tm1_preparation image backs both nanobind queries and ctypes case entries."""
    code = r'''
from pathlib import Path
import sys
import numpy as np
from tm1.cpp_interface import _native_lut, extensions
from tm1.cpp_interface.stage_libraries import preparation_library
from tm1.physical_models.tpms_geometry import compute_geometry
from tm1.preprocess import api
from tests.python import native_preparation_abi

images = []
def audit(event, args):
    if event == 'ctypes.dlopen' and args[0] and any(k in Path(args[0]).name.lower() for k in ('tpmshx_', '_tm1_')):
        images.append(Path(args[0]).resolve())
sys.addaudithook(audit)

loaded = extensions.load('preparation')
owner = preparation_library.get()
assert loaded.cdll is not None and owner.loaded is loaded and owner.library is loaded.cdll
assert set(images) == {loaded.path}

# 1. Populate geometry cache via nanobind, hit via ctypes 2D case preparation.
compute_geometry.cache_clear()
compute_geometry('Gyroid', 6.0, 0.4, 128)
before = compute_geometry.cache_info()
assert before == (0, 1, 32768, 1), before

cfg = native_preparation_abi._configuration_mass_flow('Gyroid', ('air', 'water'))
cfg.geometry.L_cell_mm, cfg.geometry.t_wall_mm = 6.0, 0.4
api.prepare_case(cfg, case_id='shared-cache-check')
after = compute_geometry.cache_info()
assert after[0] > before[0], (before, after)

# 2. Clear via nanobind and verify ctypes populates the same cache.
compute_geometry.cache_clear()
assert compute_geometry.cache_info() == (0, 0, 32768, 0)
api.prepare_case(cfg, case_id='shared-cache-repopulate')
repop = compute_geometry.cache_info()
assert repop[1] >= 1 and repop[3] >= 1, repop
'''
    env = dict(os.environ, TPMSHX_PREPARATION_EXTENSION=str(extensions.load('preparation').path))
    process = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr


def _call_native(function, args):
    return function(*args)


def _assert_frame_overlap_gil_release(exercise):
    """Prove GIL release via deterministic frame overlap without timing assertions."""
    caller = get_ident()
    call_offset = next(instruction.offset for instruction in dis.get_instructions(_call_native)
                       if instruction.opname == 'CALL_FUNCTION_EX')
    step, sampled, observed, finished = Event(), Event(), Event(), Event()

    def observe():
        sampled.set()
        while True:
            step.wait()
            step.clear()
            if finished.is_set():
                return
            frame = sys._current_frames()[caller]
            if frame.f_code is _call_native.__code__ and frame.f_lasti == call_offset:
                observed.set()
            sampled.set()

    def call(function, *args):
        sampled.clear()
        step.set()
        try:
            return _call_native(function, args)
        finally:
            assert sampled.wait(5), 'Observer thread did not sample the native call'

    thread = Thread(target=observe)
    thread.start()
    previous = sys.getswitchinterval()
    try:
        assert sampled.wait(5), 'Observer thread did not start'
        sys.setswitchinterval(10.)
        for _ in range(40):
            exercise(call)
            if observed.is_set():
                break
        assert observed.is_set(), 'Python observer thread never observed the native frame with GIL released'
    finally:
        sys.setswitchinterval(previous)
        finished.set()
        step.set()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.parametrize('entry', [
    'sigmoid_table',
    'sigmoid_sample',
    'table_sample',
    'query_inlet_properties',
    'query_cached_inlet',
    'co2_pt',
    'df_fixed',
    'df_pressure_gradient',
    'df_correction_select',
    'closure_geometry_ratio',
    'collect_range',
])
def test_preparation_entries_release_gil_during_native_work(entry):
    """Cover all 11 array-processing and long-running nb::gil_scoped_release sites in _tm1_preparation."""
    mod = extensions.load('preparation').module
    if entry == 'sigmoid_table':
        axes = (np.linspace(4., 8., 6), np.linspace(.3, .6, 6))
        def run(call):
            _native_lut.table_value.cache_clear()
            status, msg, handle = call(mod.sigmoid_table, 1, 1, 32, axes[0], axes[1], None, None, 1, 1, None)
            assert status == 0 and handle is not None, msg
            handle.close()
        _assert_frame_overlap_gil_release(run)
    elif entry == 'sigmoid_sample':
        axes = (np.linspace(4., 8., 4), np.linspace(.3, .6, 4))
        por, area = np.full((4, 4), .7), np.full((4, 4), 1300.)
        qx, qy = np.linspace(4.1, 7.9, 60000), np.linspace(.31, .59, 60000)
        oe, oa = np.empty(60000), np.empty(60000)
        def run(call):
            status, msg, _ = call(mod.sigmoid_sample, axes[0], axes[1], por, area, 1, 1, qx, qy, oe, oa)
            assert status == 0, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'table_sample':
        axes = (np.linspace(4., 8., 4), np.linspace(.3, .6, 4))
        status, msg, tbl = mod.sigmoid_table(
            3, 1, 16, axes[0], axes[1], np.full((4, 4), .7), np.full((4, 4), 1300.), 1, 1, None)
        assert status == 0 and tbl is not None, msg
        qx, qy = np.linspace(4.1, 7.9, 60000), np.linspace(.31, .59, 60000)
        oe, oa = np.empty(60000), np.empty(60000)
        try:
            def run(call):
                st, err, _ = call(tbl.sample, qx, qy, oe, oa)
                assert st == 0, err
            _assert_frame_overlap_gil_release(run)
        finally:
            tbl.close()
    elif entry == 'query_inlet_properties':
        # Cold CO2 EOS inlet evaluation releases GIL across native EOS + closure work.
        key = (1, 7.0, 0.5, 3, 2.0, 350.0, 9.0e6, None, True)
        def run(call):
            status, msg, _fail, val = call(mod.query_inlet_properties, key, 0.003, 0.35, True, None)
            assert status == 0 and len(val) == 12, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'query_cached_inlet':
        # Clear inlet & geometry caches on each iteration so native EOS + geometry run cold.
        key = (1, 6.5, 0.45, 3, 2.0, 360.0, 9.5e6, None, False)
        def run(call):
            mod.clear_cache(3)
            mod.clear_cache(0)
            status, msg, _fail, val = call(mod.query_cached_inlet, key, None)
            assert status == 0 and val is not None, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'co2_pt':
        temps = np.linspace(320., 480., 1500)
        press = np.full(1500, 9.5e6)
        keys = np.array([0, 1, 2, 3, 4], dtype=np.uint32)
        out = np.empty((5, 1500), dtype=np.float64)
        def run(call):
            status, msg, _fail, _val = call(mod.co2_pt, temps, press, keys, out)
            assert status == 0, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'df_fixed':
        ls = np.linspace(4.1, 7.9, 60000)
        ts = np.linspace(.31, .59, 60000)
        ok, of = np.empty(60000), np.empty(60000)
        def run(call):
            status, msg, _ = call(mod.df_fixed, 1, ls, ts, ok, of)
            assert status == 0, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'df_pressure_gradient':
        n = 120000
        rho = np.full(n, 1.2)
        mu = np.full(n, 1.8e-5)
        u = np.linspace(1., 8., n)
        k = np.full(n, 4.8e-8)
        cf = np.full(n, 240.)
        out = np.empty(n)
        def run(call):
            status, msg, _fp, _ev = call(mod.df_pressure_gradient, rho, mu, u, k, cf, out)
            assert status == 0, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'df_correction_select':
        n = 120000
        ls = np.full(n, 7.0)
        ts = np.full(n, 0.6)
        vel = np.full(n, 4.5)
        def run(call):
            status, msg, val = call(mod.df_correction_select, 1, 0, False, ls, ts, vel, True)
            assert status == 0 and val is not None, msg
        _assert_frame_overlap_gil_release(run)
    elif entry == 'collect_range':
        values = np.linspace(1.0, 5.0, 250000)
        def run(call):
            status, msg, sample = call(mod.collect_range, values, 2.0, 4.0)
            assert status == 0 and sample is not None, msg
        _assert_frame_overlap_gil_release(run)
    else:
        ds = np.linspace(.002, .005, 120000)
        ls = np.linspace(4., 8., 120000)
        out = np.empty(120000)
        def run(call):
            status, msg, _ = call(mod.closure_geometry_ratio, ds, ls, out)
            assert status == 0, msg
        _assert_frame_overlap_gil_release(run)


def test_inlet_callback_reacquires_gil_and_preserves_first_exception():
    sentinel = RuntimeError('first callback exception')
    calls = []

    def fail_range(*args):
        calls.append(args)
        raise sentinel

    with pytest.raises(RuntimeError) as caught:
        inlet_properties.query_values(
            'Gyroid', 7., .5, 6., 1200., 200000., 'air',
            None, {'D_h': .003, 'epsilon_A': .35}, fail_range, None, None, ValueError, ValueError,
            records=None, exact_co2_drag=False)
    assert caught.value is sentinel and len(calls) == 1


def test_f10_invalid_geometry_failure_record_preserves_sentinel_fields():
    """Verify invalid geometry preserves BASE failure sentinels on both cached_inlet and cached_geometry."""
    import math
    mod = extensions.load('preparation').module
    # 1. Original cached_inlet path (BASE preparation_case_c_smoke.c:736-740).
    key = (0, -1.0, 0.5, 0, 5.0, 380.0, 160000.0, None, False)
    status, msg, inlet_failure, payload = mod.query_cached_inlet(key, None)
    assert status == 1 and msg and payload is None
    kind, _side, have_property, prop_failure, _causes = inlet_failure
    assert kind == 1 and have_property is True and prop_failure is not None
    reason, _inp, index, first_t, first_p, temp, press, detail, _fp_cause, _fp_events, cause_text = prop_failure
    assert reason == 1
    assert index == _native_properties._SIZE_T_MAX
    assert first_t == _native_properties._SIZE_T_MAX
    assert first_p == _native_properties._SIZE_T_MAX
    assert math.isnan(temp) and math.isnan(press) and math.isnan(detail)
    assert cause_text is None

    # 2. Standalone cached_geometry path (BASE preparation_c_smoke.c:24).
    out = np.full(5, -99.0, dtype=np.float64)
    status, msg, failure_data, value = mod.cached_geometry(0, -1.0, 0.5, 32, out)
    assert status == 1 and msg and value is None
    np.testing.assert_array_equal(out, -99.0)
    reason, _inp, index, first_t, first_p, temp, press, detail, _fp_cause, _fp_events, cause_text = failure_data
    assert reason == 1
    assert index == _native_properties._SIZE_T_MAX
    assert first_t == _native_properties._SIZE_T_MAX
    assert first_p == _native_properties._SIZE_T_MAX
    assert math.isnan(temp) and math.isnan(press) and math.isnan(detail)
    assert cause_text is None


def test_f9_frozen_preparation_report_detects_disabled_water_validation(monkeypatch):
    """Verify frozen_extension_probe.preparation_report fails if native water_pt validation is bypassed."""
    from engineering.scripts import frozen_extension_probe as probe

    baseline = probe.preparation_report()
    assert baseline['water_valid'] == [2]
    assert baseline['water_rejected'][0] == 10

    real_paired = _native_properties.paired_state
    def bypassed_water(name, temperature, pressure):
        if name == 'water_pt':
            return np.broadcast_shapes(np.shape(temperature), np.shape(pressure)), []
        return real_paired(name, temperature, pressure)

    monkeypatch.setattr(_native_properties, 'paired_state', bypassed_water)
    with pytest.raises(RuntimeError, match='water_pt failed to reject'):
        probe.preparation_report()
