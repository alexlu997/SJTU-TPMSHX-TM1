"""Contract tests for the B5a preparation query nanobind extension."""
import dis
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread, get_ident

import numpy as np
import pytest

from tm1.cpp_interface import _native_lut, extensions, inlet_properties
from tm1.physical_models import co2_correlations, co2_props, fluid_props, sco2_props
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


def test_buffer_protocol_only_and_interrupt_propagation():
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

# 3. Gap 2 peek_table non-mutating check: private sigmoid LUT resume does not alter table_value hits/misses.
_native_lut.table_value.cache_clear()
axes = (np.linspace(4.0, 8.0, 2), np.linspace(0.3, 0.6, 2))
private_lut = _native_lut.table_value('Gyroid', 16, axes,
    tables=(np.full((2, 2), 0.7), np.full((2, 2), 1000.0)), private=True)
info = _native_lut.table_value.cache_info()
assert (info.hits, info.misses, info.currsize) == (0, 0, 0), info
private_lut.close()
'''
    env = dict(os.environ, TPMSHX_PREPARATION_EXTENSION=str(extensions.load('preparation').path))
    process = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stdout + process.stderr


def _call_native(function, args):
    return function(*args)


def test_preparation_extension_releases_gil_during_heavy_native_work():
    """Prove GIL release via deterministic frame overlap without timing assertions."""
    mod = extensions.load('preparation').module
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
    axes = (np.linspace(4., 8., 6), np.linspace(.3, .6, 6))
    try:
        assert sampled.wait(5), 'Observer thread did not start'
        sys.setswitchinterval(10.)
        for _ in range(30):
            _native_lut.table_value.cache_clear()
            status, message, handle = call(mod.sigmoid_table, 1, 1, 32, axes[0], axes[1], None, None, 1, 1, None)
            assert status == 0 and handle is not None, message
            handle.close()
            if observed.is_set():
                break
        assert observed.is_set(), 'Python observer thread never ran while sigmoid_table held the native frame'
    finally:
        sys.setswitchinterval(previous)
        finished.set()
        step.set()
        thread.join(timeout=5)
        assert not thread.is_alive()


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
