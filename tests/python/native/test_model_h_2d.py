"""Native 2D coupled Newton-GMRES/ILUT model-h equations, state ownership, budgets and physical gates."""
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from tests.python.native import model_h_audit_2d as energy
from tm1.physical_models.tpms_props import model_h_coefficients
from tests.python.native.model_h_history import (
    driver_function, heat_in_driver_order, read_progress, stable_chunks,
)


SIDE_KEYS = (
    "Q_advective_W_per_m", "inlet_conduction_W_per_m", "exchange_W_per_m",
    "residual_sum_W_per_m", "residual_max_abs_W_per_m", "linearized_residual_sum_W_per_m",
    "linearized_residual_max_abs_W_per_m", "linearization_defect_sum_W_per_m",
    "linearization_defect_max_abs_W_per_m", "mass_net_out_kg_s_per_m",
    "mass_local_max_abs_kg_s_per_m", "mass_in_kg_s_per_m", "mass_out_kg_s_per_m",
    "strict_normalization_W_per_m", "residual_cellmax_rel",
)
AUDIT_KEYS = (
    "solid_residual_sum_W_per_m", "solid_residual_max_abs_W_per_m",
    "solid_residual_cellmax_rel", "residual_sum_W_per_m", "telescoping_error_W_per_m",
    "net_boundary_in_W_per_m", "D2_W_per_m", "energy_imbalance_rel", "solid_imbalance_rel",
)
GATE_KEYS = ("physical_boundary_complete", "finite", "energy_ok", "solid_ok", "equations_ok", "passed")


@pytest.fixture(scope="module")
def native():
    root = Path(__file__).resolve().parents[3]
    platform = "windows-x64" if os.name == "nt" else "macos-arm64"
    suffix = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    name = ("" if os.name == "nt" else "lib") + "model_h_2d_test" + suffix
    override = os.environ.get("TPMSHX_MODEL_H_2D_LIBRARY")
    library = Path(override) if override else root / ".cache/native-deps/build" / ("pilot-" + platform) / name
    if not library.is_file():
        message = f"native model-h qualification library not built: {library}"
        if override or os.environ.get("TPMSHX_REQUIRE_NATIVE_DEPS_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    official_library = ctypes.CDLL(str(library))
    function = driver_function(official_library, 2)
    dp = ctypes.POINTER(ctypes.c_double)

    def run(case, *, bad_size=None, cancel_at=0, alias=False, history=None):
        shape = case["shape"]
        outputs = [np.full(shape, np.nan) for _ in range(7)]
        outputs += [np.full_like(case[key][index], np.nan) for key in ("a", "b") for index in (2, 3)]
        outputs += [np.full(shape[1] if direction < 2 else shape[0], np.nan) for direction in case["directions"]]
        outputs += [np.full(3 * (case["maxit"] + 1), np.nan)]
        arrays = [*case["widths"], *case["state"], case["ks"], *case["a"], *case["b"], *outputs]
        assert len(arrays) == 33
        assert all(a.dtype == np.float64 and a.flags.c_contiguous for a in arrays)
        pointers = (dp * len(arrays))(*(a.ctypes.data_as(dp) for a in arrays))
        sizes = (ctypes.c_size_t * len(arrays))(*(a.size for a in arrays))
        if bad_size is not None:
            sizes[bad_size] -= 1
        if alias:
            pointers[6] = pointers[3]
        config = (ctypes.c_size_t * 13)(
            case["maxit"], 0, case["warm"], 0, 0,
            *case["fluids"], *case["directions"], cancel_at, history is not None,
            case.get("strict", False), case.get("cpu_threads", 1),
        )
        values = (ctypes.c_double * 5)(
            *case["tin"], case["qtol"], case.get("temperature_tol", .01), case.get("step_limit", 1.0),
        )
        dimensions = (ctypes.c_size_t * 3)(*shape, 1)
        status, metrics = (ctypes.c_size_t * 19)(), (ctypes.c_double * 43)()
        error = ctypes.create_string_buffer(512)
        code = function(dimensions, pointers, sizes, config, values, status, metrics, error, len(error))
        if history is not None:
            history[:] = read_progress(official_library, case["shape"])
        return code, tuple(status), np.array(metrics), outputs, error.value.decode()

    return run


def case(shape=(5, 4), directions=(0, 2), fluids=(0, 1), sweeps=20):
    rng = np.random.default_rng(901)
    widths = [rng.uniform(.005, .025, n) for n in shape] + [np.ones(1)]
    sides = []
    for side, direction in enumerate(directions):
        fields = [rng.uniform(.02, .2, shape), rng.uniform(2000, 15000, shape)]
        mx = rng.uniform(-.0001, .0001, (shape[0] + 1, shape[1]))
        my = rng.uniform(-.0001, .0001, (shape[0], shape[1] + 1))
        axis = direction // 2
        (mx if axis == 0 else my)[:] += .0003 if direction % 2 == 0 else -.0003
        profile = rng.uniform(360, 385, shape[1 - axis]) if side == 0 else rng.uniform(290, 315, shape[1 - axis])
        opening = rng.uniform(.1, 1, len(profile))
        opening[::3] = 0
        opening[-1] = 1
        sides.append([*fields, mx, my, profile, opening])
    return dict(shape=shape, widths=widths, a=sides[0], b=sides[1],
                state=[rng.uniform(315, 355, shape) for _ in range(3)],
                ks=rng.uniform(.3, 5, shape), directions=directions, fluids=fluids,
                tin=(375., 300.), maxit=sweeps, qtol=1e-4, warm=True, step_limit=1.0)


def assert_actual_state(c, actual):
    """Audit the returned non-strict state and its native accepted snapshots."""
    code, status, metrics, output, error = actual
    assert code == 0, error
    assert status[0] in (0, 1) and 0 <= status[1] <= c["maxit"]
    assert status[5] == 1
    assert np.isfinite(metrics[0]) and metrics[0] >= 0
    assert all(np.all(np.isfinite(t)) for t in (*c["state"], *output[:2]))
    a, b = c["a"], c["b"]
    profiles, openings = [], []
    for index, side in enumerate((a, b)):
        size = c["shape"][1 - c["directions"][index] // 2]
        profiles.append(side[4] if side[4].size else np.full(size, c["tin"][index]))
        openings.append(side[5] if side[5].size else np.ones(size))
    coefficients = [model_h_coefficients(("air", "water")[f]) for f in c["fluids"]]
    balance = energy._model_h_balance(
        *c["state"], a[0], b[0], c["ks"], a[1], b[1], *c["widths"][:2],
        tuple(a[2:4]), tuple(b[2:4]), *coefficients, *c["directions"],
        *profiles, *openings, True, *output[:2])
    assert status[6:8] == tuple(balance[s]["unknown_inflow_faces"] for s in ("A", "B"))
    assert status[8:14] == tuple(balance[key] for key in GATE_KEYS)
    scalars = [balance[s][key] for s in ("A", "B") for key in SIDE_KEYS]
    scalars += [balance[key] for key in AUDIT_KEYS]
    np.testing.assert_allclose(metrics[2:41], scalars, rtol=2e-10, atol=2e-8)

    dx, dy = c["widths"][:2]
    area = dx[:, None] * dy[None, :]

    def divergence(faces):
        return np.diff(faces[0], axis=0) + np.diff(faces[1], axis=1)

    def conduction(t, k):
        flux_x, flux_y = np.zeros_like(a[2]), np.zeros_like(a[3])
        resistance_x = .5 * (dx[:-1, None] * k[1:] + dx[1:, None] * k[:-1])
        resistance_y = .5 * (dy[None, :-1] * k[:, 1:] + dy[None, 1:] * k[:, :-1])
        gx = np.divide(k[:-1] * k[1:], resistance_x,
                       out=np.zeros_like(resistance_x), where=resistance_x > 0)
        gy = np.divide(k[:, :-1] * k[:, 1:], resistance_y,
                       out=np.zeros_like(resistance_y), where=resistance_y > 0)
        flux_x[1:-1] = gx * dy[None, :] * (t[:-1] - t[1:])
        flux_y[:, 1:-1] = gy * dx[:, None] * (t[:, :-1] - t[:, 1:])
        return -divergence((flux_x, flux_y))

    exchanges = []
    for i, (name, side) in enumerate((("A", a), ("B", b))):
        t, ts = c["state"][i], c["state"][2]
        flux, linear_flux = energy._model_h_direct_and_newton_linear_flux(
            t, output[i], tuple(side[2:4]), coefficients[i], c["directions"][i],
            profiles[i], openings[i], True, dx, dy)
        for axis in range(2):
            np.testing.assert_allclose(output[7 + 2 * i + axis], flux[axis], rtol=2e-10, atol=2e-8)
        inlet = np.asarray(balance[name]["inlet_conduction_faces_W_per_m"])
        np.testing.assert_allclose(output[11 + i], inlet, rtol=2e-10, atol=2e-8)
        defect = divergence(linear_flux) - divergence(flux)
        exchange = side[1] * (ts - t) * area
        residual = -divergence(flux) + conduction(t, side[0]) + exchange
        boundary = [slice(None), slice(None)]
        boundary[c["directions"][i] // 2] = -1 if c["directions"][i] % 2 else 0
        residual[tuple(boundary)] += inlet
        np.testing.assert_allclose(output[2 + i], residual, rtol=2e-10, atol=2e-8)
        np.testing.assert_allclose(output[5 + i], defect, rtol=2e-10, atol=2e-8)
        exchanges.append(exchange)
    solid = conduction(c["state"][2], c["ks"]) - exchanges[0] - exchanges[1]
    np.testing.assert_allclose(output[4], solid, rtol=2e-10, atol=2e-8)
    checks = output[-1][:3 * status[14]].reshape(-1, 3)
    assert len(checks) == status[14] <= status[1]
    if len(checks):
        assert np.all(np.isfinite(checks))
        assert np.all((checks[:, 1:] == 0) | (checks[:, 1:] == 1))
        assert np.all(np.diff(checks[:, 0]) > 0)
        assert np.all((checks[:, 0] > 0) & (checks[:, 0] <= status[1]))
        assert np.all(checks[:, 1] <= checks[:, 2])
    if status[0] == 0:
        assert balance["passed"] and len(checks) > 0
        assert metrics[41] <= 1e-7
        assert metrics[42] <= 1e-8
        assert status[17] >= 1 and status[18] == status[1]
        np.testing.assert_array_equal(checks[-1], [status[1], True, True])
    elif status[1] < c["maxit"]:
        assert not balance["physical_boundary_complete"]
        assert status[1] == 1 and status[18] == 0
    if c["maxit"]:
        q = np.sum(b[1] * (c["state"][2] - c["state"][1]) * area)
        assert metrics[1] == pytest.approx(q, rel=2e-10, abs=2e-8)
    else:
        assert np.isnan(metrics[1])
    return status, metrics, output


def assert_finishing_history(c, actual, history):
    """Recompute stability and physical gates at each accepted coupled Newton step."""
    _, status, metrics, output, _ = actual
    assert not c.get("strict", False)
    expected_done = list(range(1, status[1] + 1))
    assert [done for done, _ in history] == expected_done
    assert len(history) == status[3]
    profiles, openings = [], []
    for i, side in enumerate((c["a"], c["b"])):
        size = c["shape"][1 - c["directions"][i] // 2]
        profiles.append(side[4] if side[4].size else np.full(size, c["tin"][i]))
        openings.append(side[5] if side[5].size else np.ones(size))
    coefficients = [model_h_coefficients(("air", "water")[f]) for f in c["fluids"]]
    checks = []
    if not status[8] and status[1] == 1:
        # Incomplete boundary hands back immediately on step 1 with a single failing check.
        assert status[14] == 1
        return
    dx, dy = c["widths"][:2]
    area = dx[:, None] * dy[None, :]
    for done, state, stable in stable_chunks(c, history):
        assert all(np.all(np.isfinite(field)) for field in state)
        if stable:
            balance = energy._model_h_balance(
                *state, c["a"][0], c["b"][0], c["ks"], c["a"][1], c["b"][1],
                *c["widths"][:2], tuple(c["a"][2:4]), tuple(c["b"][2:4]),
                *coefficients, *c["directions"], *profiles, *openings, True, *state[:2])
            ledger = balance["_physical_ledger"]
            err = max(
                abs(sum(float(np.sum(f)) for phase in ("A", "B", "solid")
                        for kind in ("advective_out", "diffusive_out")
                        for f in ledger[kind][phase].values())),
                *(float(np.sum(np.abs(ledger["residual"][phase]))) for phase in ("A", "B", "solid")),
            )
            qa = float(np.sum(c["a"][1] * (state[0] - state[2]) * area))
            qb = float(np.sum(c["b"][1] * (state[2] - state[1]) * area))
            scale = max(abs(qa), abs(qb), 1.0)
            phys_ok = balance["physical_boundary_complete"] and (err / scale <= 1e-7)
            passed = bool(phys_ok and balance["passed"])
            checks.append([done, passed, balance["equations_ok"]])
            if passed:
                assert done == status[1]
                assert status[0] == 0
    assert status[14] == len(checks)
    np.testing.assert_array_equal(output[-1][:3 * status[14]].reshape(-1, 3),
                                  np.asarray(checks).reshape(-1, 3))
    if history:
        assert metrics[1] == pytest.approx(heat_in_driver_order(c, history[-1][1]), rel=2e-10, abs=2e-8)


def equivalent(c, native):
    history = []
    actual = native(c, history=history)
    result = assert_actual_state(c, actual)
    assert_finishing_history(c, actual, history)
    return result


@pytest.mark.parametrize("directions", [(0, 2), (1, 3), (2, 1), (3, 0), (0, 1), (2, 3)])
def test_directed_nonuniform_sou_and_final_audit(native, directions):
    c = case(directions=directions)
    equivalent(c, native)


@pytest.mark.parametrize("fluids", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1)])
def test_thin_grids_cold_start(native, fluids, shape):
    c = case(shape=shape, fluids=fluids, sweeps=10)
    c["warm"] = False
    for key in ("a", "b"):
        c[key][4] = c[key][5] = np.empty(0)
    equivalent(c, native)


def straight_case(*, sweeps=40):
    c = case(shape=(8, 3), directions=(0, 1), sweeps=sweeps)
    c.update(warm=False, qtol=1e-5)
    for key, mass in (("a", .0007), ("b", -.002)):
        c[key][0][:] = .03 if key == "a" else .2
        c[key][1][:] = 25000
        c[key][2][:] = mass
        c[key][3][:] = 0
        c[key][4] = c[key][5] = np.empty(0)
    c["ks"][:] = 2
    return c


def test_same_budget_and_physical_acceptance(native):
    c = straight_case()
    status, metrics, _ = equivalent(c, native)
    assert status[0] == 0
    assert status[13] == 1
    assert status[1] < c["maxit"]
    assert metrics[41] <= 1e-7
    # Run the independent 2D ledger and all 4 negative controls on the converged state.
    level = dict(
        dx=c["widths"][0], dy=c["widths"][1],
        temperature=c["state"],
        conductivity=[c["a"][0], c["b"][0]],
        solid_conductivity=c["ks"],
        hv=[c["a"][1], c["b"][1]],
        mass_x=[c["a"][2], c["b"][2]],
        mass_y=[c["a"][3], c["b"][3]],
    )
    openings = [np.ones(c["shape"][1 - d // 2]) for d in c["directions"]]
    nc = energy.verify_2d_ledger_negative_controls(
        level, fluids=("air", "water"), directions=c["directions"],
        inlet_T=c["tin"], openings=openings, sou_b=True,
    )
    assert nc["baseline"]["energy_error_over_port_scale"] <= 1e-7


def test_zero_budget_real_audit(native):
    c = case(sweeps=0)
    state = copy.deepcopy(c["state"])
    status, _, _ = equivalent(c, native)
    assert status[0] == 1 and status[1] == 0
    for before, after in zip(state, c["state"]):
        np.testing.assert_array_equal(before, after)


def test_missing_inflow_stops_for_flow_update(native):
    c = straight_case(sweeps=40)
    c["a"][2][-1] = -.0001
    status, _, _ = equivalent(c, native)
    assert status[0] == 1 and status[1] == 1 and status[6] > 0 and status[8] == 0


def test_stiff_counterflow_converges_tightly_under_coupled_newton(native):
    c = case(shape=(30, 2), directions=(0, 1), fluids=(0, 0), sweeps=40)
    c["widths"] = [np.full(30, .1 / 30), np.full(2, .005), np.ones(1)]
    x = (np.arange(30) + .5) / 30
    initial = np.broadcast_to((350.5 - x + .15 * np.sin(2 * np.pi * x))[:, None], (30, 2)).copy()
    c.update(state=[initial.copy() for _ in range(3)], tin=(350.5, 349.5), qtol=.001)
    for key, mass, k in (("a", .005, .025), ("b", -.005, .018)):
        c[key][0][:] = k
        c[key][1][:] = 1e7
        c[key][2][:] = mass
        c[key][3][:] = 0
        c[key][4] = c[key][5] = np.empty(0)
    c["ks"][:] = 5
    status, metrics, _ = equivalent(c, native)
    assert status[0] == 0 and status[12] == status[13] == 1
    assert status[1] <= 20 and metrics[41] <= 1e-7


@pytest.mark.parametrize("refine", [1, 2])
def test_cancelling_cell_residuals_are_not_an_energy_certificate(native, refine):
    dx = np.repeat([.25, .75], refine) / refine
    dy = np.repeat([.4, .6], refine) / refine
    shape = (len(dx), len(dy))
    c = case(shape=shape, directions=(0, 0), sweeps=0)
    c["widths"] = [dx, dy, np.ones(1)]
    c["state"] = [np.full(shape, 300.), np.full(shape, 300.),
                  300. + np.repeat([1., -1 / 3], refine)[:, None] * np.ones(shape)]
    c["tin"] = (300., 300.)
    c["ks"][:] = 0
    for key in ("a", "b"):
        c[key][0][:] = 0
        c[key][1][:] = 1
        c[key][2][:] = c[key][3][:] = 0
        c[key][4] = c[key][5] = np.empty(0)
    status, metrics, _ = equivalent(c, native)
    assert status[10:14] == (1, 1, 0, 0)
    assert metrics[16] == pytest.approx(.6, abs=1e-12)
    assert metrics[31] == pytest.approx(.6, abs=1e-12)
    assert metrics[34] == pytest.approx(1.2, abs=1e-12)


@pytest.mark.parametrize("cancel_at", [1, 2, 3, 5])
def test_cancel_then_recover(native, cancel_at):
    c = straight_case()
    result = native(c, cancel_at=cancel_at)
    assert result[0] == 0, result[-1]
    assert result[1][0] == 2
    assert result[1][5] == 0
    assert np.isnan(result[2][1])
    recovered = native(straight_case())
    assert recovered[0] == 0 and recovered[1][0] == 0


@pytest.mark.parametrize("invalid", ["extent", "alias", "nan", "fluid", "opening", "step_limit", "depth"])
def test_invalid_before_state_write(native, invalid):
    c = case()
    options = {}
    if invalid == "extent":
        options["bad_size"] = 9
    elif invalid == "alias":
        options["alias"] = True
    elif invalid == "nan":
        c["a"][2][0, 0] = np.nan
    elif invalid == "fluid":
        c["fluids"] = (2, 1)
    elif invalid == "opening":
        c["a"][5][0] = 1.1
    elif invalid == "step_limit":
        c["step_limit"] = 0.0
    elif invalid == "depth":
        c["widths"][2][0] = .5
    before = copy.deepcopy(c["state"])
    result = native(c, **options)
    assert result[0] == 1, result[-1]
    for actual, expected in zip(c["state"], before):
        np.testing.assert_array_equal(actual, expected)


def test_parallel_calls_keep_state_and_cancellation_independent(native):
    with ThreadPoolExecutor(2) as pool:
        cancelled = pool.submit(native, straight_case(), cancel_at=2)
        successful = pool.submit(native, straight_case())
        assert cancelled.result()[1][0] == 2
        assert successful.result()[1][0] == 0


def test_one_cell_water_exact_coupled_equilibrium(native):
    c = case(shape=(1, 1), directions=(0, 1), fluids=(1, 1), sweeps=1)
    c["tin"] = (350., 300.)
    c["widths"] = [np.array([.01]), np.array([.01]), np.ones(1)]
    for array, value in zip(c["state"], (350., 300., 325.)):
        array[:] = value
    c["ks"][:] = 0
    for key, mass in (("a", .0001), ("b", -.0001)):
        c[key][0][:] = 0
        c[key][1][:] = 2000
        c[key][2][:] = mass
        c[key][3][:] = 0
        c[key][4] = c[key][5] = np.empty(0)
    cap, h = .0001 * 4182., 2000. * .01 * .01
    expected_a = 350. - 25. * h / (cap + h)
    expected_b = 300. + 25. * h / (cap + h)
    expected_s = 325.
    result = native(c)
    assert result[0] == 0, result[-1]
    np.testing.assert_allclose([x.item() for x in c["state"]],
                               [expected_a, expected_b, expected_s], rtol=0, atol=1e-11)


def test_variable_cp_short_budget_nonzero_linearization_defect(native):
    c = straight_case(sweeps=1)
    c["tin"] = (600., 300.)
    actual = native(c)
    status, metrics, _ = assert_actual_state(c, actual)
    assert status[0] == 1 and status[1] == 1
    # metrics[2 + 8] is A.linearization_defect_max_abs_W_per_m
    assert metrics[10] > 0. and np.isfinite(metrics[10])


def test_field_change_control_changes_finishing_without_relaxing_physical_gates(native):
    counts = []
    for tolerance in (1e6, 1e-12):
        c = straight_case(sweeps=3)
        c.update(qtol=1e6, temperature_tol=tolerance)
        history = []
        actual = native(c, history=history)
        assert actual[0] == 0, actual[-1]
        assert_finishing_history(c, actual, history)
        counts.append(actual[1][14])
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
