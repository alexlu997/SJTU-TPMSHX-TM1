"""Physical ports retain their declared meaning in the selected solver image."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.python.native.shared_library import HOST, library_path
from tests.python.result_balance_reference import assert_physical_ports
from tm1.run_control import module_ports
from tm1.solvers.physical_ledger import ports_complete


@pytest.mark.parametrize('dimension,direction', [(d, side) for d in (2, 3) for side in range(2*d)])
def test_actual_boundary_mass_requires_open_prescribed_ports(dimension, direction, monkeypatch):
    selected = library_path()
    monkeypatch.setenv('TPMSHX_NATIVE_SOLVER_EXTENSION', str(selected))
    monkeypatch.setenv('TPMSHX_RESULT_EXTENSION', '/missing/result')
    assert_physical_ports(ports_complete, dimension, direction)


def test_standalone_uses_published_solver_and_reports_invalid_selection(tmp_path, monkeypatch):
    selected = library_path().resolve()
    directory = tmp_path / HOST
    directory.mkdir()
    shutil.copyfile(selected, directory / selected.name)
    monkeypatch.delenv('TPMSHX_NATIVE_SOLVER_EXTENSION', raising=False)
    monkeypatch.setenv('TPMSHX_RESULT_EXTENSION', '/missing/result')
    monkeypatch.setattr(module_ports, 'PUBLISHED_LIBRARY_DIR', tmp_path)
    assert_physical_ports(ports_complete, 3, 5)
    missing = tmp_path / 'missing-solver'
    monkeypatch.setenv('TPMSHX_NATIVE_SOLVER_EXTENSION', str(selected))
    with pytest.raises(FileNotFoundError) as error:
        ports_complete((np.zeros((3, 3)), np.zeros((2, 4))), 0, np.ones(3), np.ones(3), solver_library=missing)
    assert Path(error.value.filename) == missing
