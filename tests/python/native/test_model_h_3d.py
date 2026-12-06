"""Native 3D coupled Newton-GMRES/ILUT model-h equations, budgets and physical gates."""
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from tests.python.native.result_reference.shared_math import compute_phase2a
from tm1.physical_models.tpms_props import model_h_coefficients
from tests.python.native.model_h_history import (
    driver_function, heat_in_driver_order, read_progress, stable_chunks,
)
from tests.python.native import model_h_audit_3d as energy


FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
SIDE_KEYS = ("net_outward_mass_kg_s", "convective_inward_W", "inlet_diffusion_inward_W",
             "numerical_external_inward_W", "fluid_solid_exchange_to_fluid_W", "explicit_source_W",
             "residual_sum_W", "residual_max_abs_W", "strict_normalization_W")
FACE_KEYS = ("outward_mass_kg_s", "outward_model_h_W", "non_inlet_inward_mass_kg_s",
             "inlet_reverse_outward_mass_kg_s")
TOTAL_KEYS = ("full_volume_m3", "numerical_external_inward_W", "explicit_source_W", "solid_residual_sum_W",
              "solid_residual_max_abs_W", "full_residual_sum_W", "telescoping_error_W")


@pytest.fixture(scope="module")
def native():
    root = Path(__file__).resolve().parents[3]
    platform = "windows-x64" if os.name == "nt" else "macos-arm64"
    suffix = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    name = ("" if os.name == "nt" else "lib") + "model_h_3d_test" + suffix
    override = os.environ.get("TPMSHX_MODEL_H_3D_LIBRARY")
    library = Path(override) if override else root / ".cache/native-deps/build" / ("pilot-"+platform) / name
    if not library.is_file():
        message = f"native 3D model-h qualification library not built: {library}"
        if override or os.environ.get("TPMSHX_REQUIRE_NATIVE_DEPS_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    official_library = ctypes.CDLL(str(library))
    function = driver_function(official_library, 3)
    dp = ctypes.POINTER(ctypes.c_double)

    def run(c, *, cancel_at=0, bad_size=None, alias=False, history=None):
        output = [np.full(c["shape"], np.nan) for _ in range(3)]
        output += [np.full(tuple(n for axis, n in enumerate(c["shape"]) if axis != direction//2), np.nan)
                   for direction in c["directions"]]
        output += [np.full(tuple(n for ax, n in enumerate(c["shape"]) if ax != axis), np.nan)
                   for _side in range(2) for axis in range(3) for _end in range(2)]
        output += [np.full(7*(c["maxit"]+1), np.nan)]
        arrays = [*c["widths"], *c["state"], c["ks"], c["source_s"], *c["a"], *c["b"], *output]
        assert len(arrays) == 42
        assert all(x.dtype == np.float64 and x.flags.c_contiguous for x in arrays)
        pointers = (dp*len(arrays))(*(x.ctypes.data_as(dp) for x in arrays))
        sizes = (ctypes.c_size_t*len(arrays))(*(x.size for x in arrays))
        if bad_size is not None:
            sizes[bad_size] -= 1
        if alias:
            pointers[6] = pointers[3]
        dimensions = (ctypes.c_size_t*3)(*c["shape"])
        config = (ctypes.c_size_t*13)(c["maxit"], 0, c["warm"], 0,
                                      0, *c["fluids"], *c["directions"], cancel_at,
                                      history is not None, c.get("strict", False), c.get("cpu_threads", 1))
        values = (ctypes.c_double*7)(*c["tin"], c["qtol"], c.get("step_limit", 1.0), 0.0, 0.0,
                                     c.get("temperature_tol", .01))
        status, metrics, error = (ctypes.c_size_t*30)(), (ctypes.c_double*84)(), ctypes.create_string_buffer(512)
        code = function(dimensions, pointers, sizes, config, values, status, metrics, error, len(error))
        if history is not None:
            history[:] = read_progress(official_library, c["shape"])
        return code, tuple(status), np.array(metrics), output, error.value.decode()

    return run


def case(shape=(4, 3, 3), directions=(0, 2), fluids=(0, 1), sweeps=20):
    rng = np.random.default_rng(1862)
    widths = [rng.uniform(.005, .025, n) for n in shape]
    sides = []
    for side, direction in enumerate(directions):
        fields = [rng.uniform(.02, .4, shape), rng.uniform(3000, 15000, shape)]
        masses = [rng.uniform(-.000002, .000002, tuple(n+(axis == ax) for ax, n in enumerate(shape)))
                  for axis in range(3)]
        masses[direction//2] += .000008 if direction % 2 == 0 else -.000008
        face_shape = tuple(n for axis, n in enumerate(shape) if axis != direction//2)
        profile = rng.uniform(345, 360, face_shape) if side == 0 else rng.uniform(295, 305, face_shape)
        opening = rng.uniform(.1, 1, face_shape)
        opening.flat[::3] = 0
        opening.flat[-1] = 1
        sides.append([*fields, *masses, profile, opening, np.empty(0)])
    return dict(shape=shape, widths=widths, a=sides[0], b=sides[1], source_s=np.empty(0),
                state=[rng.uniform(310, 340, shape) for _ in range(3)], ks=rng.uniform(.5, 4, shape),
                tin=(355., 300.), directions=directions, fluids=fluids, maxit=sweeps,
                warm=True, step_limit=1.0, qtol=1e-4)


def assert_finishing_history(c, actual, history):
    """Recompute stability and physical gates at each accepted Newton step."""
    _, status, metrics, output, _ = actual
    assert not c.get("strict", False)
    expected_done = list(range(1, status[1]+1))
    assert [done for done, _ in history] == expected_done
    assert len(history) == status[3]
    has_sources = any(np.any(source != 0) for source in (c["a"][7], c["b"][7], c["source_s"]))
    checks = []
    for done, state, stable in stable_chunks(c, history):
        assert all(np.all(np.isfinite(field)) for field in state)
        info = returned_model_info(dict(c, state=state))
        if not info["model_h_balance"]["physical_boundary_complete"]:
            certificate = compute_phase2a(dict(info, _audit_fB=True))
            checks.append([done, *(passed for _, passed in certificate["gates"])])
            assert done == status[1] and status[0] == 1
            break
        if not stable:
            continue
        certificate = compute_phase2a(dict(info, _audit_fB=True))
        gates = [passed for _, passed in certificate["gates"]]
        checks.append([done, *gates])
        if done == status[1] and status[0] == 0 and not has_sources:
            assert all(gates)
    assert status[29] == len(checks)
    np.testing.assert_array_equal(output[-1][:7*status[29]].reshape(-1, 7),
                                  np.asarray(checks).reshape(-1, 7))
    if history:
        assert metrics[1] == pytest.approx(heat_in_driver_order(c, history[-1][1]), rel=2e-9, abs=2e-9)


def returned_model_info(c):
    """Existing read-only Python equations evaluated on the actual native T."""
    zero = np.zeros(c["shape"])
    profiles, openings, sources = [], [], []
    for index, side in enumerate((c["a"], c["b"])):
        face_shape = tuple(n for axis, n in enumerate(c["shape"])
                           if axis != c["directions"][index]//2)
        profiles.append(side[5] if side[5].size else np.full(face_shape, c["tin"][index]))
        openings.append(side[6] if side[6].size else np.ones(face_shape))
        sources.append(side[7] if side[7].size else zero)
    balance = energy._model_h_balance(
        c["state"][:2], c["state"][2], (tuple(c["a"][2:5]), tuple(c["b"][2:5])),
        tuple(model_h_coefficients(("air", "water")[f]) for f in c["fluids"]),
        c["directions"], profiles, openings, (c["a"][0], c["b"][0]), c["ks"],
        (c["a"][1], c["b"][1]), (np.full(c["shape"], .35),)*2, sources,
        c["source_s"] if c["source_s"].size else zero, *c["widths"])
    info = dict(model_h_balance=balance, _native_model_h=balance.pop("_native_faces"))
    for side, data in balance["sides"].items():
        scale = data["strict_normalization_W"]
        info[f"eps_{side}_strict"] = abs(data["residual_sum_W"])/scale
        info[f"eps_{side}_strict_cellmax"] = data["residual_max_abs_W"]*c["state"][0].size/scale
        info[f"Q_s{side}"] = data["fluid_solid_exchange_to_fluid_W"]
    return info


def assert_actual_state(c, actual):
    code, status, metrics, output, error = actual
    assert code == 0, error
    assert status[0] in (0, 1) and 0 <= status[1] <= c["maxit"]
    assert np.isfinite(metrics[0]) and metrics[0] >= 0
    assert all(np.all(np.isfinite(t)) for t in c["state"])
    info = returned_model_info(c)
    balance = info["model_h_balance"]
    certificate = compute_phase2a(dict(info, _audit_fB=True))
    has_sources = any(np.any(source != 0) for source in (c["a"][7], c["b"][7], c["source_s"]))
    assert status[5] == 1 and status[6] == has_sources
    assert status[7] == balance["physical_boundary_complete"]
    assert status[8] == all(passed for _, passed in certificate["gates"])
    assert status[9:15] == tuple(passed for _, passed in certificate["gates"])
    assert status[15:17] == tuple(balance["sides"][s]["physical_boundary_complete"] for s in ("A", "B"))
    assert status[17:29] == tuple(balance["sides"][s]["faces"][f]["unknown_inflow_count"]
                                   for s in ("A", "B") for f in FACES)
    scalars = []
    for side in ("A", "B"):
        data = balance["sides"][side]
        scalars.extend(data["temperature_range_K"])
        scalars.extend(data[key] for key in SIDE_KEYS)
        scalars.extend([info[f"eps_{side}_strict"], info[f"eps_{side}_strict_cellmax"]])
    scalars.extend(balance["sides"][side]["faces"][face][key]
                   for side in ("A", "B") for face in FACES for key in FACE_KEYS)
    scalars.extend(balance[key] for key in TOTAL_KEYS)
    scalars.append(certificate["eps_LTNE"])
    np.testing.assert_allclose(metrics[2:], scalars, rtol=2e-9, atol=2e-9)
    for i, side in enumerate(("A", "B")):
        for f, name in enumerate(FACES):
            np.testing.assert_allclose(output[5+6*i+f], info["_native_model_h"][side][name], rtol=2e-9, atol=2e-9)
    zeros, eps = np.zeros(c["shape"]), np.full(c["shape"], .35)
    zero_faces = tuple(np.zeros_like(face) for face in c["a"][2:5])
    exchange = []
    for i, key in enumerate(("a", "b")):
        side, direction = c[key], c["directions"][i]
        face_shape = tuple(n for axis, n in enumerate(c["shape"]) if axis != direction//2)
        inlet = side[5] if side[5].size else np.full(face_shape, c["tin"][i])
        opening = side[6] if side[6].size else np.ones(face_shape)
        residual, source, diffusion = energy._conservation_residual_sum(
            c["state"][i], c["state"][2], *zero_faces, eps, side[0], zeros, side[1], *c["widths"],
            direction, inlet, opening, side[7] if side[7].size else zeros,
            model_mass=tuple(side[2:5]), model_cp=model_h_coefficients(("air", "water")[c["fluids"][i]]),
            return_field=True)
        exchange.append(source)
        np.testing.assert_allclose(output[i], residual, rtol=2e-9, atol=2e-9)
        np.testing.assert_allclose(output[3+i], diffusion, rtol=2e-9, atol=2e-9)
    solid, _, _ = energy._conservation_residual_sum(
        c["state"][2], c["state"][2], *zero_faces, eps, c["ks"], zeros, zeros, *c["widths"],
        0, c["state"][2][0], np.zeros_like(c["state"][2][0]),
        c["source_s"] if c["source_s"].size else zeros, return_field=True)
    np.testing.assert_allclose(output[2], solid+exchange[0]+exchange[1], rtol=2e-9, atol=2e-9)
    checks = output[-1][:7*status[29]].reshape(-1, 7)
    assert len(checks) == status[29] <= status[1]
    if len(checks):
        assert np.all(np.isfinite(checks))
        assert np.all((checks[:, 1:] == 0) | (checks[:, 1:] == 1))
        assert np.all(np.diff(checks[:, 0]) > 0)
        assert np.all((checks[:, 0] > 0) & (checks[:, 0] <= status[1]))
    if status[0] == 0:
        assert len(checks) > 0
        if not has_sources:
            assert status[8] == 1
        np.testing.assert_array_equal(checks[-1], [status[1], *(passed for _, passed in certificate["gates"])])
    elif status[1] < c["maxit"]:
        assert not balance["physical_boundary_complete"]
    if c["maxit"]:
        volume = c["widths"][0][:, None, None]*c["widths"][1][None, :, None]*c["widths"][2][None, None, :]
        q = np.sum(c["b"][1]*(c["state"][2]-c["state"][1])*volume)
        assert metrics[1] == pytest.approx(q, rel=2e-9, abs=2e-9)
    else:
        assert np.isnan(metrics[1])
    return status, metrics, output


def equivalent(c, native):
    history = []
    actual = native(c, history=history)
    result = assert_actual_state(c, actual)
    assert_finishing_history(c, actual, history)
    return result


@pytest.mark.parametrize("directions", [(0, 2), (1, 3), (2, 4), (3, 5), (4, 1), (5, 0)])
def test_six_directions_nonuniform_partial_sou(native, directions):
    c = case(directions=directions)
    equivalent(c, native)


@pytest.mark.parametrize("fluids", [(0, 0), (0, 1), (1, 0)])
@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 4, 2), (4, 1, 2)])
def test_thin_grids_cold_start(native, fluids, shape):
    c = case(shape=shape, directions=(4, 5), fluids=fluids)
    c["warm"] = False
    for key in ("a", "b"):
        c[key][5] = c[key][6] = np.empty(0)
    equivalent(c, native)


def straight_case(sweeps=100):
    c = case(shape=(8, 3, 3), directions=(0, 1), sweeps=sweeps)
    c.update(warm=False, qtol=1e-5, step_limit=1.0)
    for key, mass in (("a", .000007), ("b", -.00002)):
        c[key][0][:] = .03 if key == "a" else .2
        c[key][1][:] = 25000
        c[key][2][:] = mass
        c[key][3][:] = c[key][4][:] = 0
        c[key][5] = c[key][6] = np.empty(0)
    c["ks"][:] = 2
    return c


def test_complete_solve_preserves_acceptance(native):
    c = straight_case()
    status, _, _ = equivalent(c, native)
    assert status[0] == 0 and status[8] == 1
    assert 0 < status[1] < c["maxit"]


def test_step_limit_damps_single_newton_step(native):
    full = straight_case(sweeps=1)
    damped = copy.deepcopy(full)
    damped["step_limit"] = 0.25
    status_full, metrics_full, _ = equivalent(full, native)
    status_damped, metrics_damped, _ = equivalent(damped, native)
    assert status_full[0] == 1 and status_full[1] == 1
    assert status_damped[0] == 1 and status_damped[1] == 1
    assert metrics_damped[0] < metrics_full[0]


@pytest.mark.parametrize("strict", [False, True])
def test_isolated_source_zero_budget_vs_positive_budget(native, strict):
    def isolated(sweeps, sa, sb):
        c = case(shape=(1, 1, 2), directions=(0, 1), fluids=(0, 0), sweeps=sweeps)
        c.update(strict=strict, warm=True, widths=[np.ones(1), np.ones(1), np.full(2, 0.5)],
                 state=[np.full((1, 1, 2), value) for value in (350., 300., 325.)])
        c["ks"][:] = 0.
        for side in (c["a"], c["b"]):
            side[0][:] = 0.
            side[1][:] = 2.
            side[2][:] = side[3][:] = side[4][:] = 0.
            side[5] = side[6] = np.empty(0)
        c["a"][7] = np.full((1, 1, 2), sa)
        c["b"][7] = np.full((1, 1, 2), sb)
        return c

    zero = isolated(0, 2.0, 0.0)
    before = copy.deepcopy(zero["state"])
    res_zero = native(zero)
    assert res_zero[0] == 0, res_zero[-1]
    assert res_zero[1][0] == 1 and res_zero[1][1] == 0
    assert np.isnan(res_zero[2][1])
    for actual, target in zip(zero["state"], before):
        np.testing.assert_array_equal(actual, target)

    pos_incompat = isolated(10, 2.0, 0.0)
    res_incompat = native(pos_incompat)
    assert res_incompat[0] == 2, res_incompat[-1]

    pos_balanced = isolated(20, 2.0, -2.0)
    res_balanced = native(pos_balanced)
    assert res_balanced[0] == 0 and res_balanced[1][0] == 0, res_balanced[-1]


@pytest.mark.parametrize("sources", [False, True])
def test_zero_budget_final_audit(native, sources):
    c = case(sweeps=0)
    if sources:
        c["a"][7] = np.full(c["shape"], 1400.)
        c["b"][7] = np.full(c["shape"], -900.)
        c["source_s"] = np.full(c["shape"], -700.)
    state = copy.deepcopy(c["state"])
    status, _, _ = equivalent(c, native)
    assert status[0] == 1 and status[6] == sources
    for actual, target in zip(c["state"], state):
        np.testing.assert_array_equal(actual, target)


def test_manufactured_sources_converge_with_physical_gate(native):
    c = straight_case()
    c["a"][7] = np.full(c["shape"], 2400.)
    c["b"][7] = np.full(c["shape"], -900.)
    c["source_s"] = np.full(c["shape"], -700.)
    status, _, _ = equivalent(c, native)
    assert status[0] == 0 and status[6] == 1 and status[29] > 0


def test_short_budget_partial_openings_with_sources_keep_certificate(native):
    c = case(sweeps=1)
    c["a"][7] = np.full(c["shape"], 31.)
    c["b"][7] = np.full(c["shape"], -29.)
    c["source_s"] = np.full(c["shape"], 3.)
    assert_actual_state(c, native(c))


def test_unknown_inflow_hands_back_immediately_without_certificate(native):
    c = straight_case()
    c["a"][2][-1] = -.000001
    status, _, _ = equivalent(c, native)
    assert status[0] == 1 and status[1] == 1 and status[7:9] == (0, 0)


@pytest.mark.parametrize("cancel_at", [1, 2, 3, 5])
def test_cancel_and_recovery(native, cancel_at):
    result = native(straight_case(), cancel_at=cancel_at)
    assert result[0] == 0 and result[1][0] == 2 and result[1][5] == 0
    assert np.isnan(result[2][1])
    successful = native(straight_case())
    assert successful[0] == 0 and successful[1][0] == 0


@pytest.mark.parametrize("invalid", ["extent", "nan", "alias", "WW", "co2", "opening",
                                     "step_limit_zero", "step_limit_high", "threads"])
def test_invalid_inputs_leave_fields_unchanged(native, invalid):
    c = case()
    options = {}
    if invalid == "extent":
        options["bad_size"] = 10
    elif invalid == "nan":
        c["a"][2][0, 0, 0] = np.nan
    elif invalid == "alias":
        options["alias"] = True
    elif invalid == "WW":
        c["fluids"] = (1, 1)
    elif invalid == "co2":
        c["fluids"] = (2, 0)
    elif invalid == "opening":
        c["a"][6][0, 0] = 1.1
    elif invalid == "step_limit_zero":
        c["step_limit"] = 0.0
    elif invalid == "step_limit_high":
        c["step_limit"] = 1.5
    elif invalid == "threads":
        c["cpu_threads"] = 0
    before = copy.deepcopy(c["state"])
    result = native(c, **options)
    assert result[0] == 1, result[-1]
    for actual, expected in zip(c["state"], before):
        np.testing.assert_array_equal(actual, expected)


def test_parallel_state_and_cancel_isolation(native):
    with ThreadPoolExecutor(2) as pool:
        cancelled = pool.submit(native, straight_case(), cancel_at=2)
        successful = pool.submit(native, straight_case())
        assert cancelled.result()[1][0] == 2
        assert successful.result()[1][0] == 0


@pytest.mark.parametrize('residual,passed', [(1.57e-6, True), (.005, True), (.02, False)])
def test_zero_duty_source_gate_matches_existing_strict_energy_scale(native, residual, passed):
    c = case(shape=(2, 2, 2), directions=(0, 0), fluids=(0, 0), sweeps=0)
    volume = np.prod([width.sum() for width in c['widths']])
    c['tin'] = (350., 350.)
    for side in (c['a'], c['b']):
        side[1][:] = 1./volume
        for mass in side[2:5]:
            mass[:] = 0.
        side[5][:] = 350.
        side[6][:] = 1.
    for T in c['state']:
        T[:] = 350.
    c['state'][0][:] += residual
    actual = native(c)
    assert_actual_state(c, actual)
    assert bool(actual[1][13]) is passed  # Fifth certificate gate: solid source balance.
    certificate = compute_phase2a(dict(returned_model_info(c), _audit_fB=True))
    assert certificate['eps_LTNE'] == pytest.approx(residual, abs=1e-11)


def test_field_change_control_changes_finishing_without_relaxing_physical_gates(native):
    counts = []
    for tolerance in (1e6, 1e-12):
        c = straight_case(sweeps=2)
        c.update(qtol=1e6, temperature_tol=tolerance)
        history = []
        actual = native(c, history=history)
        assert actual[0] == 0, actual[-1]
        assert_finishing_history(c, actual, history)
        counts.append(actual[1][29])
    assert counts[0] > 0 and counts[1] == 0


@pytest.mark.parametrize('tolerance', [0., float('nan')])
def test_invalid_field_change_control_preserves_input_state(native, tolerance):
    c = case()
    c['temperature_tol'] = tolerance
    original = [field.copy() for field in c['state']]
    actual = native(c)
    assert actual[0] == 1 and 'control' in actual[-1]
    for field, expected in zip(c['state'], original):
        np.testing.assert_array_equal(field, expected)


def assert_thread_equivalence(native, c, threads, *, cancel_at=0):
    parallel = copy.deepcopy(c)
    parallel["cpu_threads"] = threads
    reference_history, parallel_history = [], []
    reference = native(c, history=reference_history, cancel_at=cancel_at)
    actual = native(parallel, history=parallel_history, cancel_at=cancel_at)
    assert actual[0] == reference[0] == 0, (actual[-1], reference[-1])
    assert actual[1] == reference[1]
    assert actual[2].tobytes() == reference[2].tobytes()
    for fields in (zip(actual[3], reference[3]), zip(parallel["state"], c["state"])):
        for result, expected in fields:
            assert result.tobytes() == expected.tobytes()
    assert len(parallel_history) == len(reference_history)
    for (done, fields), (expected_done, expected_fields) in zip(parallel_history, reference_history):
        assert done == expected_done
        for result, expected in zip(fields, expected_fields):
            assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("direction", range(6))
@pytest.mark.parametrize("threads", [2, 4, 8])
def test_parallel_coupled_matches_single_thread(native, direction, threads):
    c = case(shape=(4, 5, 6), directions=(direction, (direction+2) % 6), sweeps=5)
    assert_thread_equivalence(native, c, threads)


@pytest.mark.parametrize("shape", [(1, 4, 3), (4, 1, 3), (2, 2, 2)])
@pytest.mark.parametrize("cancel_at", [0, 2])
def test_parallel_thin_cold_cancel_and_sources(native, shape, cancel_at):
    c = case(shape=shape, sweeps=10)
    c["warm"] = False
    c["source_s"] = np.full(shape, 120.)
    c["a"][7] = np.full(shape, -20.)
    assert_thread_equivalence(native, c, 8, cancel_at=cancel_at)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("threads", [2, 4, 8])
def test_parallel_strict_and_normal_equivalence(native, strict, threads):
    c = straight_case(sweeps=10)
    c["strict"] = strict
    assert_thread_equivalence(native, c, threads)


def test_independent_ledger_3d_sensitivity_strict_and_given_b(native):
    from tests.python.native.model_h_audit_3d import independent_energy_mass_audit_3d

    # 1. Review 2-cell 1e-6 K perturbation negative control (normalized by max(|Q_A|, |Q_B|, 1 W)).
    dx, dy, dz = np.array([1.0]), np.array([1.0]), np.array([1.0, 1.0])
    shape = (1, 1, 2)
    zeros = np.zeros(shape)
    ones = np.ones(shape)
    zero_mass = (np.zeros((2, 1, 2)), np.zeros((1, 2, 2)), np.zeros((1, 1, 3)))
    t_base = np.array([[[300.0, 400.0]]])
    t_a_bad = t_base.copy()
    t_a_bad[0, 0, 0] += 1e-6
    neg = independent_energy_mass_audit_3d(
        (t_a_bad, t_base.copy()), t_base.copy(), (zero_mass, zero_mass),
        ('air', 'water'), (0, 1), (np.full((1, 2), 300.0), np.full((1, 2), 300.0)),
        (np.ones((1, 2)), np.ones((1, 2))),
        (zeros, zeros), zeros, (ones, ones), (dx, dy, dz),
    )
    assert neg['energy_scale_W'] == pytest.approx(1.0)
    assert neg['l1_ratios']['A'] == pytest.approx(1e-6, rel=1e-3)
    assert not neg['gates']['l1_ok'] and not neg['passed']

    # 1b. Two-cell manufactured-source negative control (1 m3 cells, zero mass, zero K,
    # Ta/Tb/Ts = 300/400/350 K, hv = 10 W/(m3*K), S_A/S_B = -500/+500 W/m3): port heat
    # power is 0 W (scale 1 W), whereas interphase exchange is 1000 W. Perturbing Ta[0]
    # by 1e-7 K must fail (L1 ~ 1e-6 > 1e-7) rather than pass at 1e-9.
    dx_s, dy_s, dz_s = np.ones(2), np.ones(1), np.ones(1)
    sh_s = (2, 1, 1)
    zm_s = (np.zeros((3, 1, 1)), np.zeros((2, 2, 1)), np.zeros((2, 1, 2)))
    z_s = np.zeros(sh_s)
    hv_s = np.full(sh_s, 10.0)
    ta_s = np.full(sh_s, 300.0)
    tb_s = np.full(sh_s, 400.0)
    ts_s = np.full(sh_s, 350.0)
    src_a_s = np.full(sh_s, -500.0)
    src_b_s = np.full(sh_s, 500.0)
    ok_src = independent_energy_mass_audit_3d(
        (ta_s, tb_s), ts_s, (zm_s, zm_s), ('air', 'water'), (0, 1),
        (np.full((1, 1), 300.0), np.full((1, 1), 400.0)),
        (np.ones((1, 1)), np.ones((1, 1))),
        (z_s, z_s), z_s, (hv_s, hv_s), (dx_s, dy_s, dz_s),
        sources=(src_a_s, src_b_s),
    )
    assert ok_src['energy_scale_W'] == pytest.approx(1.0)
    assert ok_src['passed'] and ok_src['max_phase_l1_ratio'] <= 1e-14
    ta_s_bad = ta_s.copy()
    ta_s_bad[0, 0, 0] += 1e-7
    neg_src = independent_energy_mass_audit_3d(
        (ta_s_bad, tb_s), ts_s, (zm_s, zm_s), ('air', 'water'), (0, 1),
        (np.full((1, 1), 300.0), np.full((1, 1), 400.0)),
        (np.ones((1, 1)), np.ones((1, 1))),
        (z_s, z_s), z_s, (hv_s, hv_s), (dx_s, dy_s, dz_s),
        sources=(src_a_s, src_b_s),
    )
    assert neg_src['energy_scale_W'] == pytest.approx(1.0)
    assert neg_src['port_power_W'] == {'A': 0.0, 'B': 0.0}
    assert neg_src['l1_ratios']['A'] == pytest.approx(1e-6, rel=1e-3)
    assert neg_src['l1_ratios']['solid'] == pytest.approx(1e-6, rel=1e-3)
    assert not neg_src['gates']['l1_ok'] and not neg_src['passed']

    # 2. Strict-mode 3D solve requires strict end-face enthalpy and inlet-neighbor conduction.
    def _audit_bridge_case(c, *, solve_b=True, strict_boundary=True):
        shape_c = tuple(int(w.size) for w in c['widths'])
        inlets_c, masks_c = [], []
        for idx, (side, d) in enumerate(zip((c['a'], c['b']), c['directions'])):
            fshape = tuple(n for ax, n in enumerate(shape_c) if ax != d // 2)
            prof = np.asarray(side[5], dtype=np.float64)
            opn = np.asarray(side[6], dtype=np.float64)
            inlets_c.append(prof.reshape(fshape) if prof.size else np.full(fshape, float(c['tin'][idx]), dtype=np.float64))
            masks_c.append(opn.reshape(fshape) if opn.size else np.ones(fshape, dtype=np.float64))
        fluid_names = tuple(('air', 'water')[f] for f in c['fluids'])
        return independent_energy_mass_audit_3d(
            (c['state'][0], c['state'][1]), c['state'][2],
            (tuple(c['a'][2:5]), tuple(c['b'][2:5])),
            fluid_names, c['directions'],
            tuple(inlets_c), tuple(masks_c),
            (c['a'][0], c['b'][0]), c['ks'],
            (c['a'][1], c['b'][1]), c['widths'],
            solve_b=solve_b, strict_boundary=strict_boundary,
        )

    c_strict = straight_case(sweeps=50)
    c_strict.update(strict=True, qtol=1e-9, temperature_tol=1e-9)
    res_strict = native(c_strict)
    assert res_strict[0] == 0 and res_strict[1][0] == 0, res_strict[-1]
    audit_strict = _audit_bridge_case(c_strict, strict_boundary=True)
    assert audit_strict['passed'], audit_strict
    assert audit_strict['max_phase_l1_ratio'] <= 1e-10
    assert audit_strict['telescoping_error_W'] <= 1e-11
    audit_non_strict = _audit_bridge_case(c_strict, strict_boundary=False)
    assert not audit_non_strict['passed']

    # 3. Given-B (prescribed B) strict CC public solve audited independently using thermal-call K.
    from tests.python.native import stage_interception, test_cpp_full_3d as full3d
    given_b_case = full3d.saved_case(
        'air-air', counts=(3, 4, 2), max_iter_simple=40,
        fluid_B_cfg=None, conservative_ltne=False, force_cc_ltne=True,
        prepared_values=dict(max_outer=2),
    )
    stage = stage_interception.run_stage(given_b_case, full3d.control(stage_interception.library_path()))
    res = stage.result
    p = given_b_case.parameters
    widths = (given_b_case.grid['dx'], given_b_case.grid['dy'], given_b_case.grid['dz'])
    shape_g = tuple(int(w.size) for w in widths)
    dir_a = p['fluid_A_cfg']['dir']
    fshape_a = tuple(n for ax, n in enumerate(shape_g) if ax != dir_a // 2)
    inlet_a = np.full(fshape_a, float(p['T_inA']), dtype=np.float64)
    mask_a = np.asarray(p['prepared']['openings']['A']['inlet'], dtype=np.float64)
    zero_mass_b = tuple(np.full(tuple(n + int(d == ax) for d, n in enumerate(shape_g)), np.nan) for ax in range(3))
    audit_given = independent_energy_mass_audit_3d(
        (res.fields['Ta'], res.fields['Tb']), res.fields['Ts'],
        (tuple(res.boundary_fluxes['mass_A']), zero_mass_b),
        (p['fluid_type_A'], p['fluid_type_B']), (dir_a, 3),
        (inlet_a, np.empty((0, 0))), (mask_a, np.empty((0, 0))),
        (stage.arrays['conductivity'][0], stage.arrays['conductivity'][1]),
        np.broadcast_to(np.asarray(given_b_case.design_fields['K_ss'], dtype=np.float64), shape_g).copy(),
        (res.fields['h_vA'], res.fields['h_vB']), widths,
        solve_b=False, strict_boundary=True,
    )
    assert audit_given['passed'], audit_given
    assert audit_given['max_phase_l1_ratio'] <= 1e-8
    assert audit_given['telescoping_error_W'] <= 1e-11
