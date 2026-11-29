"""Keep GUI run snapshots, saved checkpoint identity and the last accepted result."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from tests.python.gui_worker_support import win as win, _configure, _wait_for, controlled_job
from tests.python.gui_workbench_support import _result

def test_saved_pause_keeps_the_last_complete_gui_result(win, tmp_path, monkeypatch):
    _configure(win, monkeypatch, '2d')
    win.results.publish(_result('2d'))
    accepted = win.cache.get_result('2d')
    job = controlled_job(win, monkeypatch)
    win.single_run.submit()
    checkpoint = job.directory / 'checkpoint.h5'
    card = win._run_status_card
    assert not card.pause_button.isHidden()
    card.pause_button.click()
    assert card.state == 'pausing' and not card.pause_button.isEnabled() and not win.single_run.is_idle()
    assert job.actions == [(job.key, 'pause')]
    job.terminal('paused', outputs={'checkpoint': str(checkpoint)})
    _wait_for(win.single_run.is_idle)
    assert card.state == 'paused'
    assert str(checkpoint) in card.note.text()
    assert card.pause_button.isHidden() and card.cancel_button.isHidden()
    assert win.cache.get_result('2d') is accepted
    assert win.single_run.checkpoint_file == str(checkpoint)
    assert not win._test_error_dialogs
    assert win.single_run.provenance is None
    assert win.btn_compute.isEnabled()


@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('from_gui', [False, True])
def test_resume_uses_saved_inputs_and_provenance_without_changing_draft(
        win, tmp_path, monkeypatch, mode, from_gui):
    from tm1.applications.execution.recovery import read_run_checkpoint
    from tm1.file_io.case_io import save_case
    from tm1.file_io import file_snapshot
    from tm1.file_io.solver_checkpoint_io import save_solver_checkpoint
    from tm1.file_io.text_file import write_json
    from tm1.data_types.solver_checkpoint import SolverCheckpoint
    from tests.python.io_tm1.io_support import sample_case

    config = _configure(win, monkeypatch, '2d')
    config = replace(config, geometry=replace(config.geometry, Lz_m=.03 if mode == '3d' else None),
                     solver=replace(config.solver, Nx=4, Ny=6, Nz=2 if mode == '3d' else 1))
    preset = win.case_files.capture_current_preset('Saved inputs')
    preset['line_edits']['le_Nx'] = '4'
    provenance = dict(preset=preset, preset_source='Saved GUI inputs') if from_gui else None
    case = sample_case()
    grid = dict(case.grid)
    if mode == '3d':
        grid.update(dimension=3, axis_order=('x', 'y', 'z'), dz=grid['dy'], z_edges=grid['y_edges'])
    case = replace(case, grid=grid, design_fields={}, config_snapshot=config.to_dict())
    checkpoint = tmp_path / 'old' / 'checkpoint.h5'
    checkpoint.parent.mkdir()
    case_path = checkpoint.with_name('case.h5')
    save_case(case, case_path)
    state = dict(build='first-build', **{'state.phase': np.array([2], dtype=np.uint64)})
    saved = SolverCheckpoint(str(case_path), case.case_id, case.model_refs, state, f'full_{mode}_continuation_v1')
    save_solver_checkpoint(saved, checkpoint)
    record = dict(format='native_run_v1', case_id=case.case_id, run_id='original', created_utc='now',
                  checkpoint_interval_s=42, gui_provenance=provenance, checkpoint_count=1)
    write_json(checkpoint.with_name('run.json'), record)
    copy = file_snapshot.copy_saved_file
    def copy_and_save_again(source, dest):
        copy(source, dest)
        if source == checkpoint:
            next_state = dict(build='second-build', **{'state.phase': np.array([9], dtype=np.uint64)})
            save_solver_checkpoint(replace(saved, native_state=next_state), checkpoint)
            write_json(checkpoint.with_name('run.json'), dict(record, checkpoint_count=2, checkpoint_phase=9,
                                                               checkpoint_build='second-build'))
    monkeypatch.setattr(file_snapshot, 'copy_saved_file', copy_and_save_again)
    win.le_Nx.setText('99')
    win.le_uA.setText('7.77')
    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args[1:3]))
    prompts = []
    monkeypatch.setattr(QMessageBox, 'question', lambda _, title, text, *args:
                        prompts.append(text) or QMessageBox.StandardButton.Yes)
    job = controlled_job(win, monkeypatch)
    win.single_run.resume(checkpoint)
    assert len(prompts) == 1 and 'first-build' in prompts[0] and '保存阶段：2' in prompts[0]
    assert '未记录' in prompts[0] and 'second-build' not in prompts[0]
    assert job.route == 'run.resume' and job.args['resumed_from'] == str(checkpoint)
    frozen = Path(job.args['checkpoint_file'])
    assert frozen.is_relative_to(win.case_files.store.base_dir / 'resume-inputs')
    saved_copy, saved_case, record_copy = read_run_checkpoint(frozen)
    assert saved_case.case_id == case.case_id and saved_copy.native_state['build'] == 'first-build'
    assert int(saved_copy.native_state['state.phase'][0]) == 2 and record_copy['checkpoint_count'] == 2
    assert job.args['checkpoint_interval_s'] == 42 and job.directory.parent == win.case_files.store.base_dir / 'runs'
    win.le_Nx.setText('123')
    display = _result(mode)
    display.metadata['inlet_inputs'] = {'A': {'mass_flow_kg_s': .1, 'u_mps': .2}}
    job.complete(display)
    _wait_for(win.single_run.is_idle)
    result = win.cache.get_result(mode)
    saved = result.metadata['run_provenance']
    assert saved['mode'] == mode
    assert saved['input_grid'] == ([4, 6, 2] if mode == '3d' else [4, 6])
    assert saved['resumed_from'] == str(checkpoint)
    assert saved['preset'] == (preset if from_gui else None)
    assert win.le_Nx.text() == '123' and win.le_uA.text() == '7.77'
    assert win.single_run.active_directory is None
    if from_gui:
        assert win.history.recent_runs[0]['preset']['line_edits']['le_Nx'] == '4'
    else:
        assert win.history.recent_runs[0]['preset'] is None
    action = next(action for action in win.btn_recent.menu().actions()
                  if action.text().strip().startswith('#1'))
    assert action.isEnabled() is from_gui
    assert not win._test_error_dialogs
    assert not warnings


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_new_gui_run_saves_native_state_and_frozen_input_provenance(
        win, tmp_path, monkeypatch, mode):
    config = _configure(win, monkeypatch, mode)
    preset = win.case_files.capture_current_preset('Run inputs')
    job = controlled_job(win, monkeypatch)
    monkeypatch.setattr(win.results, 'render', lambda mode: True)
    win.single_run.submit()
    assert job.route == 'run.full' and job.args['config'] == config.to_dict()
    assert job.directory.parent == win.case_files.store.base_dir / 'runs'
    assert job.args['checkpoint_interval_s'] == 60 and job.args['gui_provenance']['mode'] == mode
    assert win.single_run.active_directory == job.directory and str(job.directory) in win._run_status_card.note.text()
    assert not win._run_status_card.pause_button.isHidden()
    win.le_Nx.setText('123')
    assert job.args['gui_provenance']['preset'] == preset
    job.complete(_result(mode))
    _wait_for(win.single_run.is_idle)
    assert win.cache.get_result(mode).metadata['run_provenance']['preset'] == preset
    assert win.single_run.active_directory is None
    assert win.single_run.provenance is None
    assert not win._test_error_dialogs


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_rejected_new_run_clears_pending_recovery_state(win, monkeypatch, mode):
    _configure(win, monkeypatch, mode)
    win.run_control = replace(win.run_control, backend='cpp')
    monkeypatch.setattr(win.worker_link, 'submit_job', lambda key, *args:
                        win.worker_link.job_error.emit(key, {'message': 'rejected'}))
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: None)
    win.single_run.submit()
    assert win.single_run.active_directory is None
    assert win.single_run.provenance is None
    assert not (win.case_files.store.base_dir / 'runs').exists()
    _wait_for(win.single_run.is_idle)


@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_failed_new_run_keeps_accepted_result_and_exposes_saved_state(
        win, tmp_path, monkeypatch, mode):
    _configure(win, monkeypatch, mode)
    win.results.publish(_result(mode))
    accepted = win.cache.get_result(mode)
    job = controlled_job(win, monkeypatch)
    win.single_run.submit()
    job.directory.mkdir(parents=True)
    checkpoint = job.directory / 'checkpoint.h5'
    checkpoint.touch()
    job.terminal('failed', message='test storage failure after a saved state')
    _wait_for(win.single_run.is_idle)
    assert win.cache.get_result(mode) is accepted
    assert win._run_status_card.state == 'error'
    assert win.single_run.checkpoint_file == str(checkpoint)
    assert str(checkpoint) in win._run_status_card.note.text()
    assert win.single_run.active_directory is None
    assert len(win._test_error_dialogs) == 1
