"""Native resource controls preserve inputs and reach each desktop worker."""
from dataclasses import asdict
import pytest

from tm1.run_control.module_ports import RunControl
from tests.python.gui_workbench_support import _result
from tests.python.gui_worker_support import _accept_preflight, _wait_for, configured_window, controlled_job
from tm1.applications.gui.ui.window_config import config_from_window


@pytest.fixture
def win(tmp_path, monkeypatch):
    from PySide6.QtCore import QProcess
    from tm1.applications.gui.controllers import user_storage

    library = tmp_path / 'solver-library'
    library.touch()
    control = RunControl(native_library=str(library), native_table_directory=str(tmp_path / 'tables'))
    def record_start(process, program, arguments):
        process.setProgram(program)
        process.setArguments(arguments)
    monkeypatch.setattr(QProcess, 'start', record_start)
    monkeypatch.setattr(user_storage, '_appearance_dir', lambda: tmp_path)
    with configured_window(tmp_path, monkeypatch, control) as window:
        window.showNormal()
        yield window


def test_cpu_budget_updates_consumers_without_changing_case_or_result(win, tmp_path):
    library = tmp_path / 'solver-library'
    win.workbench.show_quick_design()
    win.results.publish(_result('2d'))
    accepted = win.cache.get_result('2d')
    config = asdict(config_from_window(win))
    for count in (1, 0, 1):
        win.spin_cpu_cores.setValue(count)
        assert win.run_control.backend == 'cpp'
        assert win.run_control.cpu_threads == (count or None)
        assert win.run_control.native_library == str(library)
        assert win.cache.get_result('2d') is accepted
        assert asdict(config_from_window(win)) == config


@pytest.mark.parametrize('kind', ['compute', 'optimize', 'quick_design'])
def test_native_control_reaches_workers_and_stays_locked_through_cancel(
        win, tmp_path, monkeypatch, kind):
    from tm1.applications.gui.ui import optimize_panel
    from tm1.applications.gui.ui.background_tasks import has_active_tasks

    library = tmp_path / 'solver-library'
    win.workbench.show_quick_design()
    win.spin_cpu_cores.setValue(1)
    job = controlled_job(win, monkeypatch)
    if kind == 'compute':
        _accept_preflight(win, monkeypatch)
        win.single_run.submit()
        cancel = win.single_run.cancel
        assert job.route == 'run.full'
    elif kind == 'optimize':
        monkeypatch.setattr(optimize_panel, 'optimization_output_dir', lambda: tmp_path)
        win.combo_dim.setCurrentIndex(0)
        win.optimization.conditions = [dict(condition_id='selector', T_in_A_K=400., P_in_A_Pa=130000.,
            mass_flow_A_kg_s=.003, T_in_B_K=295., P_in_B_Pa=120000., mass_flow_B_kg_s=.015)]
        win.optimization.start()
        cancel = win.optimization.cancel
        assert job.route == 'optimization.study'
    else:
        page = win.quick_design
        page.le_qd_file.setText('not-read.xlsx')
        page.mode_selector.set_value('fixed')
        page.submit()
        cancel = page.cancel
        assert job.route == 'quick_design.search'
    try:
        assert 'control' not in job.args and job.cpu_limit == win.run_control.cpu_threads == 1
        arguments = win.worker_link.process.arguments()
        assert arguments[arguments.index('--native-library') + 1] == str(library)
        assert arguments[arguments.index('--native-table-directory') + 1] == str(tmp_path / 'tables')
        assert not win.spin_cpu_cores.isEnabled()
        assert has_active_tasks(win)
        win.spin_cpu_cores.setValue(0)
        assert win.run_control.cpu_threads == win.spin_cpu_cores.value() == 1
        cancel()
        assert job.actions == [(job.key, 'cancel')]
        assert win.run_control.backend == 'cpp'
        assert not win.spin_cpu_cores.isEnabled()
    finally:
        job.terminal('cancelled')
        _wait_for(lambda: not has_active_tasks(win))
    _wait_for(win.spin_cpu_cores.isEnabled)
