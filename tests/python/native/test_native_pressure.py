"""Isolated pressure candidate: fixed equations and original-residual gates.

The native executable owns no production solver binding. Direct LU compares
at rtol=1e-10/atol=1e-12 Pa, with original relative residual <=1e-10.
AMG ports locked PyAMG 5.3 modified classical interpolation, symmetric GS,
and pseudo-inverse, plus the SciPy 1.17.1 BiCGStab sequence. It retains 200
iterations per attempt and the original breakdown retry. Small 3D AMG uses
rtol=1e-10. Above 2,000 cells it uses the configured rtol in [1e-7,1e-3].
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve


@pytest.fixture(scope='module')
def pressure_executable():
    root = Path(__file__).resolve().parents[3]
    platform = 'windows-x64' if os.name == 'nt' else 'macos-arm64'
    default = root / '.cache' / 'native-deps' / 'build' / ('pilot-' + platform) / (
        'pressure_smoke.exe' if os.name == 'nt' else 'pressure_smoke')
    executable = Path(os.environ.get('TPMSHX_NATIVE_PRESSURE_EXE', str(default)))
    if not executable.is_file():
        message = 'native pressure candidate executable is unavailable: ' + str(executable)
        if ('TPMSHX_NATIVE_PRESSURE_EXE' in os.environ
                or os.environ.get('TPMSHX_REQUIRE_NATIVE_DEPS_TESTS') == '1'):
            pytest.fail(message)
        pytest.skip(message)
    return executable


def request(matrix, rhs, pins, *, dimension=3, rtol=1e-7, rebuild=False, drift=.05):
    matrix = sparse.csr_matrix(matrix)
    return dict(dimension=dimension, n=matrix.shape[0], ptr=matrix.indptr.copy(),
                col=matrix.indices.copy(), val=matrix.data.copy(),
                rhs=np.asarray(rhs, dtype=float).copy(), pins=np.asarray(pins, dtype=int).copy(),
                rtol=rtol, rebuild=rebuild, drift=drift)


def encode(job):
    # 17 significant digits preserve the input doubles; no hidden rescaling.
    parts = ['TM1_PRESSURE_V1', str(job['dimension']), str(job['n']), str(len(job['val'])),
             format(job['rtol'], '.17g'), str(int(job['rebuild'])), format(job['drift'], '.17g')]
    for name in ('ptr', 'col', 'val', 'rhs', 'pins'):
        parts.extend(format(x, '.17g') for x in job[name])
    return ' '.join(parts) + '\n'


def run_requests(executable, jobs):
    completed = subprocess.run([str(executable), '--stream'], input=''.join(map(encode,jobs)),
                               text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, (completed.returncode, completed.stdout, completed.stderr)
    rows = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(rows) == len(jobs), completed.stdout
    return rows


def manufactured(n=2001):
    matrix = sparse.diags((-np.ones(n-1), np.full(n,4.), -np.ones(n-1)), (-1,0,1), format='lil')
    matrix[0,:] = 0.; matrix[0,0] = 1.
    matrix = matrix.tocsr()
    expected = (np.arange(n) % 17) * .125
    pins = np.zeros(n, dtype=int); pins[0] = 1
    return matrix, expected, pins


def verify(job, result, expected, *, direct=False, strict=False, scale=1.):
    assert result['status'] == 'solved', result
    matrix = sparse.csr_matrix((job['val'],job['col'],job['ptr']), shape=(job['n'],job['n']))
    x = np.asarray(result['x'])
    # Independently evaluate the ORIGINAL CSR rows, including unmodified pins.
    residual = np.array([sum(job['val'][k] * x[job['col'][k]]
                            for k in range(job['ptr'][i],job['ptr'][i+1])) - job['rhs'][i]
                         for i in range(job['n'])])
    bnorm = np.linalg.norm(job['rhs'])
    relative = np.linalg.norm(residual) / bnorm if bnorm else np.linalg.norm(residual)
    assert relative <= (1e-10 if direct or strict else job['rtol'])
    assert result['relative_residual'] == pytest.approx(relative, rel=1e-5, abs=1e-14)
    assert np.max(np.abs(x[job['pins'].astype(bool)])) <= 1e-10
    if direct:
        np.testing.assert_allclose(x, expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(x, spsolve(matrix,job['rhs']), rtol=1e-10, atol=1e-12)
    else:
        assert np.max(np.abs(x/scale-expected)) <= 1e-7
        assert result['iterations'] <= 200


def test_standalone_known_equations_and_tiny_rhs(pressure_executable):
    completed = subprocess.run([str(pressure_executable)], text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, (completed.stdout,completed.stderr)
    assert json.loads(completed.stdout)['status'] == 'passed'


@pytest.mark.parametrize('dimension,n,method,strict', [
    (2,10336,'superlu_colamd',False), (3,479,'superlu_colamd',False),
    (3,480,'pyamg_classical_bicgstab',True), (3,2000,'pyamg_classical_bicgstab',True),
    (3,2001,'pyamg_classical_bicgstab',False)])
def test_pressure_method_and_original_residual_at_cell_limits(pressure_executable, dimension, n, method, strict):
    matrix, expected, pins = manufactured(n)
    job = request(matrix,matrix @ expected,pins,dimension=dimension,rtol=1e-3 if strict else 1e-7)
    result, = run_requests(pressure_executable,[job])
    assert result['method'] == method
    verify(job,result,expected,direct=method == 'superlu_colamd',strict=strict)


@pytest.mark.parametrize('scale,reason', [(1e-200,'original_residual_failure'), (1e160,'nonfinite_arithmetic')])
def test_strict_amg_audits_rhs_norm_underflow_and_overflow(pressure_executable, scale, reason):
    matrix, expected, pins = manufactured(600)
    job = request(matrix,scale*(matrix @ expected),pins)
    result, = run_requests(pressure_executable,[job])
    assert result['status'] == 'solved' and result['method'] == 'superlu_after_amg'
    assert result['amg_exit'] == reason and result['superlu_info'] == 0
    if reason == 'original_residual_failure':
        # The Krylov norm underflows to zero. The original matrix rejects its zero solution.
        assert result['iterations'] == 0 and result['iterative_relative_residual'] == 1.
    assert result['relative_residual'] <= 1e-10 and result['pin_max_abs'] <= 1e-10
    x = np.asarray(result['x'])
    assert np.max(np.abs(x[pins.astype(bool)])) <= 1e-10
    scaled_rhs = job['rhs']/scale
    assert np.linalg.norm(matrix @ (x/scale) - scaled_rhs) <= 1e-10*np.linalg.norm(scaled_rhs)
    np.testing.assert_allclose(x/scale,expected,rtol=1e-10,atol=1e-12)


def test_large_amg_stops_at_each_configured_tolerance(pressure_executable):
    matrix, expected, pins = manufactured(2001)
    rhs = matrix @ expected
    jobs = [request(matrix, rhs, pins, rtol=limit) for limit in (1e-3, 1e-7)]
    results = run_requests(pressure_executable, jobs)
    # This matrix reaches the two tolerances on different iterations.
    for result, job, tighter in zip(results, jobs, (1e-7, 1e-10), strict=True):
        assert result['status'] == 'solved' and result['method'] == 'pyamg_classical_bicgstab'
        x = np.asarray(result['x'])
        relative = np.linalg.norm(matrix @ x - rhs) / np.linalg.norm(rhs)
        assert tighter < relative <= job['rtol']
        assert result['relative_residual'] == pytest.approx(relative, rel=1e-5, abs=1e-14)
        assert np.max(np.abs(x[pins.astype(bool)])) <= 1e-10


def test_large_amg_propagates_nonfinite_arithmetic(pressure_executable):
    matrix, expected, pins = manufactured(2001)
    job = request(matrix, 1e160 * (matrix @ expected), pins)
    result, = run_requests(pressure_executable, [job])
    assert result['status'] == 'backend_error'
    assert 'nonfinite classical BiCGStab dot product' in result['detail']


def test_direct_order_reuse_matches_a_fresh_solve(pressure_executable):
    n = 49
    matrix = sparse.diags((-.4, -.8, 3.7, -1.1, -.6), (-7, -1, 0, 1, 7),
                          shape=(n, n), format='lil')
    for row in (0, 1):
        matrix[row, :] = 0.
        matrix[row, row] = 1.
    matrix = matrix.tocsr()
    pins = np.zeros(n, dtype=int)
    pins[0] = 1
    moved_pin = np.roll(pins, 1)
    expected = np.sin(np.arange(n) * .17)
    expected[:2] = 0.
    varied = matrix.copy()
    varied.data[varied.data < 0.] *= .93
    indices = np.arange(n)
    indices[[18, 27]] = indices[[27, 18]]
    changed = varied[indices][:, indices]
    changed.sort_indices()
    assert np.array_equal(changed.indptr, varied.indptr)
    assert not np.array_equal(changed.indices, varied.indices)
    jobs = [request(a, a @ expected, p, dimension=2)
            for a, p in ((matrix, pins), (varied, pins), (changed, pins), (changed, moved_pin))]
    singular = sparse.eye(n, format='lil')
    singular[-2, -1] = singular[-1, -2] = 1.
    failed_job = request(singular, np.zeros(n), moved_pin, dimension=2)
    jobs += [failed_job, jobs[-1]]
    for job, warm in zip(jobs, run_requests(pressure_executable, jobs), strict=True):
        cold, = run_requests(pressure_executable, [job])
        if job is failed_job:
            assert warm['status'] == cold['status'] == 'linear_failure'
            assert cold['exit'] == warm['exit'] == 'singular' and warm['x'] == []
            continue
        assert warm['method'] == cold['method'] == 'superlu_colamd'
        verify(job, warm, expected, direct=True)
        assert np.asarray(warm['x']).tobytes() == np.asarray(cold['x']).tobytes()
        assert warm['relative_residual'] == cold['relative_residual']


@pytest.mark.parametrize('rtol', [1e-3,1e-7])
def test_nonzero_small_rhs_and_zero_rhs_are_distinct(pressure_executable, rtol):
    matrix, expected, pins = manufactured()
    jobs = [request(matrix,scale*(matrix @ expected),pins,rtol=rtol) for scale in (1.,1e-30,0.)]
    # Both nonzero problems have the same normalized solve. At the loose
    # tolerance, compare those solutions rather than assert a tighter x gate.
    rows = run_requests(pressure_executable,jobs)
    for job,result in zip(jobs,rows):
        assert result['status'] == 'solved' and result['method'] == 'pyamg_classical_bicgstab'
        x = np.asarray(result['x'])
        residual = matrix @ x - job['rhs']
        scale = np.linalg.norm(job['rhs'])
        assert (np.linalg.norm(residual)/scale if scale else np.linalg.norm(residual)) <= rtol
        assert result['pin_max_abs'] <= 1e-10 and result['rebuild_count'] == 1
    assert rows[1]['rhs_scale'] > 0. and rows[1]['amg_exit'] == 'solved'
    np.testing.assert_allclose(np.asarray(rows[1]['x'])/1e-30, rows[0]['x'], rtol=1e-10, atol=1e-12)
    assert rows[2]['amg_exit'] == 'zero_rhs' and rows[2]['iterations'] == 0
    np.testing.assert_array_equal(rows[2]['x'],np.zeros(matrix.shape[0]))


def test_current_matrix_reuse_diagonal_drift_pattern_and_cadence(pressure_executable):
    matrix, expected, pins = manufactured()
    different = matrix.copy()
    # A changed off-diagonal must affect matvec even though diagonal drift=0.
    for row in range(1,matrix.shape[0]):
        start, end = different.indptr[row:row+2]
        for k in range(start,end):
            if different.indices[k] != row: different.data[k] *= .6
    drifted = different.copy()
    for row in range(1,matrix.shape[0]):
        start, end = drifted.indptr[row:row+2]
        drifted.data[start:end][drifted.indices[start:end] == row] *= 1.06
    pattern = drifted.copy().tolil()
    pattern[-1,1] = -.125
    pattern = pattern.tocsr(); pattern.sort_indices()
    jobs = [request(a,a @ expected,pins,rebuild=force)
            for a,force in ((matrix,False),(different,False),(drifted,False),(pattern,False),(pattern,True))]
    rows = run_requests(pressure_executable,jobs)
    assert [r['rebuild_reason'] for r in rows] == [
        'cold','','active_diagonal_drift','pattern_or_pins_changed','caller_cadence']
    assert [r['rebuild_count'] for r in rows] == [1,1,2,3,4]
    assert rows[1]['diagonal_drift'] == 0.
    assert rows[2]['diagonal_drift'] == pytest.approx(.06)
    for job,row in zip(jobs,rows):
        assert row['method'] == 'pyamg_classical_bicgstab'
        verify(job,row,expected)


@pytest.mark.parametrize('bad', ['ptr','column','duplicate','nan_matrix','nan_rhs','pin_row','pin_rhs','no_pin','rtol'])
def test_invalid_inputs_are_reported_before_c_solver(pressure_executable,bad):
    matrix, expected, pins = manufactured(4)
    job = request(matrix,matrix @ expected,pins,dimension=2)
    if bad == 'ptr': job['ptr'][-1] -= 1
    elif bad == 'column': job['col'][-1] = 9
    elif bad == 'duplicate': job['col'][2] = job['col'][1]
    elif bad == 'nan_matrix': job['val'][1] = np.nan
    elif bad == 'nan_rhs': job['rhs'][1] = np.nan
    elif bad == 'pin_row': job['val'][0] = 2.
    elif bad == 'pin_rhs': job['rhs'][0] = 1.
    elif bad == 'no_pin': job['pins'][:] = 0
    elif bad == 'rtol': job['rtol'] = 1e-8
    row, = run_requests(pressure_executable,[job])
    assert row['status'] == 'invalid_input' and row['detail']
    assert 'x' not in row


def test_singular_lu_is_a_failure_with_no_solution(pressure_executable):
    matrix = sparse.csr_matrix([[1.,0.,0.],[0.,1.,1.],[0.,1.,1.]])
    job = request(matrix,[0.,1.,2.],[1,0,0],dimension=2)
    row, = run_requests(pressure_executable,[job])
    assert row['status'] == 'linear_failure' and row['exit'] == 'singular'
    assert 0 < row['superlu_info'] <= 3 and row['x'] == []
    assert row['relative_residual'] is None


@pytest.mark.parametrize('n', [1536, 2001])
def test_iterative_failure_uses_lu_and_audits_original_equations(pressure_executable, n):
    # A nonsingular indefinite tridiagonal, with a physical-format unit pin.
    # This is a manufactured failure-path case, not a production PPE sample.
    # No artificial iteration limit or injected backend failure is used.
    matrix = sparse.diags((-np.ones(n-1),np.full(n,1.001),-np.ones(n-1)),
                          (-1,0,1),format='lil')
    matrix[0,:] = 0.; matrix[0,0] = 1.
    matrix = matrix.tocsr()
    expected = np.sin(np.arange(n)*.17); expected[0] = 0.
    pins = np.zeros(n,dtype=int); pins[0] = 1
    job = request(matrix,matrix @ expected,pins)
    result, = run_requests(pressure_executable,[job])
    assert result['method'] == 'superlu_after_amg'
    if n == 2001:
        assert result['amg_exit'] == 'breakdown' and result['detail'].endswith('info=-11')
    if result['amg_exit'] == 'breakdown':
        assert result['rhs_scale'] == pytest.approx(np.linalg.norm(job['rhs']))
    else:
        assert result['amg_exit'] == 'max_iterations' and 200 <= result['iterations'] <= 400
    tolerance = 1e-10 if n == 1536 else job['rtol']
    assert result['iterative_relative_residual'] > tolerance
    assert result['superlu_info'] == 0
    verify(job,result,expected,direct=True)


def test_failed_request_does_not_poison_existing_hierarchy(pressure_executable):
    matrix, expected, pins = manufactured()
    job = request(matrix,matrix @ expected,pins)
    invalid = deepcopy(job); invalid['val'][1] = np.nan
    first, bad, last = run_requests(pressure_executable,[job,invalid,job])
    assert bad['status'] == 'invalid_input'
    assert first['rebuild_count'] == last['rebuild_count'] == 1
    assert last['rebuild_reason'] == ''
    verify(job,last,expected)


@pytest.mark.parametrize('rtol', [1e-3, 1e-7])
def test_original_classical_algorithm_current_matrix_and_breakdown_retry(pressure_executable, rtol):
    # A three-dimensional seven-point operator crosses the real AMG gate;
    # one full outlet plane uses the original unprojected unit-row pins.
    shape = (13, 14, 12)
    axes = [sparse.diags((-np.ones(n-1),np.full(n,2.),-np.ones(n-1)),(-1,0,1)) for n in shape]
    matrix = sparse.kronsum(sparse.kronsum(axes[2],axes[1]),axes[0]).tolil()
    pins = np.zeros(np.prod(shape), dtype=int)
    pins.reshape(shape)[:, -1, :] = 1
    for row in np.flatnonzero(pins):
        matrix.rows[row] = [int(row)]
        matrix.data[row] = [1.]
    matrix = matrix.tocsr()
    target = np.sin(np.arange(matrix.shape[0])*.013)
    target[pins.astype(bool)] = 0.
    changed = matrix.copy()
    for row in np.flatnonzero(~pins.astype(bool)):
        start, end = changed.indptr[row:row+2]
        changed.data[start:end][changed.indices[start:end] != row] *= .97
    jobs = [request(a, scale*(a @ target), pins, rtol=rtol)
            for a, scale in ((matrix, 1.), (changed, 1.), (changed, 1e-30))]
    rows = run_requests(pressure_executable, jobs)
    for job, actual in zip(jobs, rows):
        a = sparse.csr_matrix((job['val'],job['col'],job['ptr']),shape=matrix.shape)
        assert actual['method'] == 'pyamg_classical_bicgstab' and actual['amg_exit'] == 'solved'
        assert 0 < actual['iterations'] <= 400
        assert actual['rebuild_count'] == 1
        x = np.asarray(actual['x'])
        relative = np.linalg.norm(a@x-job['rhs'])/np.linalg.norm(job['rhs'])
        assert relative <= rtol
        assert actual['relative_residual'] == pytest.approx(relative,rel=1e-5,abs=1e-14)
        np.testing.assert_array_equal(x[pins.astype(bool)],0.)
    assert rows[-1]['rhs_scale'] == pytest.approx(np.linalg.norm(jobs[-1]['rhs']))
    np.testing.assert_allclose(np.asarray(rows[-1]['x'])/1e-30,rows[-2]['x'],rtol=2e-10,atol=2e-11)
