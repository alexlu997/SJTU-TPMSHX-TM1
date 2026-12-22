import subprocess
import sys

def test_three_d_preparation_without_solver_import():
    result = subprocess.run([sys.executable, '-c', '''
import sys
import numpy as np
from tm1.data_types.compute_config import ComputeConfig
from tm1.preprocess.prepare_3d import prepare_case
config = ComputeConfig()
config.geometry.Lz_m = .03
config.solver.Nx, config.solver.Ny, config.solver.Nz = 6, 5, 4
case = prepare_case(config, case_id='3d')
assert case.design_fields['eps_arr'].shape == (6, 5, 4)
assert case.design_fields['K_m2'].shape == (6, 5, 4)
assert case.parameters['prepared']['openings']['A']['inlet'].shape == (5, 4)
for axis, n, length in zip('xyz', (6, 5, 4), (config.geometry.L_dom_m, config.geometry.H_dom_m, .03)):
    np.testing.assert_array_equal(case.grid['d' + axis], np.full(n, length / n))
    np.testing.assert_allclose(case.grid[axis + '_edges'][-1], length)
for prefix in ('tm1.solvers', 'tm1.pipelines', 'numba', 'PySide6'):
    assert not any(name == prefix or name.startswith(prefix + '.') for name in sys.modules), prefix
'''], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
