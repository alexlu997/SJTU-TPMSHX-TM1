"""GUI preflight, advice and launch use the same captured inputs."""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QMainWindow, QMessageBox
from tm1.data_types.compute_config import ComputeConfig, SolverConfig
from tests.python.gui_worker_support import win as win
from tests.python.window_stubs import _StubWindow
from tm1.applications.gui.ui.single_run import SingleRun
from tm1.applications.gui.ui.window_config import config_from_window


@pytest.fixture
def run():
    from tm1.applications.gui.ui.shell_dialogs import ShellDialogs

    window = QMainWindow()
    from tm1.applications.gui.controllers.worker_link import WorkerLink
    from tm1.run_control.module_ports import RunControl
    window.worker_link = WorkerLink('.', RunControl())
    window.dialogs = ShellDialogs(window)
    yield SingleRun(window)
    window.worker_link.shutdown()
    window.deleteLater()


def _config_uv(uA, uB):
    return config_from_window(_StubWindow(uA=uA, uB=uB), force_3d=False)


def test_highvel_notice_blank_uB_inherits_uA(run):
    """uA=20 (high velocity), uB blank -> u_B inherits u_A -> notice must fire."""
    cfg = _config_uv("20", "")
    run._maybe_highvel_notice(cfg)
    assert run.window.dialogs.last_notice, "blank u_B zeroed the high-velocity check (notice suppressed)"
    assert "请关注收敛与压降" in run.window.dialogs.last_notice


def test_highvel_notice_below_threshold_silent(run):
    cfg = _config_uv("5", "")
    run._maybe_highvel_notice(cfg)
    assert not run.window.dialogs.last_notice


def test_highvel_notice_both_blank_silent(run):
    cfg = _config_uv("", "")
    run._maybe_highvel_notice(cfg)
    assert not run.window.dialogs.last_notice


def test_highvel_notice_high_uB_only(run):
    cfg = _config_uv("5", "20")
    run._maybe_highvel_notice(cfg)
    assert run.window.dialogs.last_notice


@pytest.mark.parametrize('mass_sides', ['A', 'B', 'AB'])
def test_highvel_notice_excludes_mass_flow_speeds(run, mass_sides):
    cfg = _config_uv('20', '20')
    for side in mass_sides:
        getattr(cfg, 'fluid_' + side).mass_flow_kg_s = .003
    run._maybe_highvel_notice(cfg)
    if mass_sides == 'AB':
        assert not run.window.dialogs.last_notice
    else:
        message = run.window.dialogs.last_notice
        assert f'u_{mass_sides}=' not in message
        assert f'u_{"B" if mass_sides == "A" else "A"}=20.0' in message


def test_stored_high_speed_does_not_warn_for_low_prescribed_speed(run):
    cfg = _config_uv('20', '5')
    cfg.fluid_A.mass_flow_kg_s = .003
    run._maybe_highvel_notice(cfg)
    assert not run.window.dialogs.last_notice


# ── U4: Large-grid confirm reflects the actual refine setting ───────────────
def _grid_config(nx, ny, nz):
    return ComputeConfig(solver=SolverConfig(Nx=nx, Ny=ny, Nz=nz))


def test_large_grid_no_confirm_when_refine_off(run):
    """40^3 = 64000 actual cells with refine OFF is below the 100k threshold ->
    no confirm dialog. Pre-fix the unconditional +16 inflated it to
    56^3 = 175616 and popped a spurious 'Large 3D Grid' confirm."""
    cfg = _grid_config(40, 40, 40)
    with patch.object(QMessageBox, 'question') as q, \
         patch.object(QMessageBox, 'warning'):
        proceed, est, label = run._preflight_3d(cfg)
    q.assert_not_called()
    assert proceed is True
    assert est == 64000
    assert label == "40×40×40"


def test_large_grid_confirms_using_total_input_counts(run):
    cfg = _grid_config(50, 50, 50)
    with patch.object(QMessageBox, 'question',
                      return_value=QMessageBox.StandardButton.Yes) as q, \
         patch.object(QMessageBox, 'warning'):
        proceed, est, label = run._preflight_3d(cfg)
    q.assert_called_once()
    assert proceed is True
    assert est == 50 ** 3
    assert label == "50×50×50"
    text = q.call_args.args[2]
    assert 'selected scheme' in text
    assert 'Nz=5' not in text and '~30 s' not in text


@pytest.mark.parametrize('answer', [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No])
def test_large_grid_keeps_confirmation_choice(run, answer):
    with patch.object(QMessageBox, 'question', return_value=answer):
        proceed, _, _ = run._preflight_3d(_grid_config(50, 50, 50))
    assert proceed == (answer == QMessageBox.StandardButton.Yes)


def test_too_few_z_cells_reject_before_preflight_and_launch(win, monkeypatch):
    win.combo_dim.setCurrentIndex(1)
    win.le_Nz.setText('1')
    with patch.object(QMessageBox, 'warning') as warning, \
         patch.object(win.single_run, 'preflight_grid') as grid, \
         patch.object(win.worker_link, 'submit_job') as start:
        win.single_run.submit()
    assert 'Nz must be >= 2' in warning.call_args.args[2]
    grid.assert_not_called()
    start.assert_not_called()


@pytest.mark.parametrize('dimension', [0, 1])
def test_run_captures_once_for_preflight_advice_and_worker(win, monkeypatch, dimension):
    win.combo_dim.setCurrentIndex(dimension)
    win.le_Nz.setText('4')
    observed = []

    def grid(method, params, receive, error):
        assert method == 'case.preflight'
        observed.append(params['config'])
        receive(dict(errors=[], warnings=[], info=[]))

    def advice(config):
        observed.append(config)

    def grid_3d(config):
        observed.append(config)
        return True, 8, 'test'

    def submit(key, route, args, cpu_limit):
        assert route == 'run.full' and args['gui_provenance']['mode'] == ('3d' if dimension else '2d')
        observed.append(args['config'])
        win.worker_link.job_event.emit(key, dict(job_id=key, type='state', data={'state': 'cancelled'}))

    monkeypatch.setattr(win.worker_link, 'call', grid)
    monkeypatch.setattr(win.single_run, '_preflight_3d', grid_3d)
    monkeypatch.setattr(win.single_run, '_maybe_highvel_notice', advice)
    monkeypatch.setattr(win.worker_link, 'submit_job', submit)
    with patch('tm1.applications.gui.ui.window_config.config_from_window', wraps=config_from_window) as capture:
        win.single_run.submit()
    capture.assert_called_once_with(win, strict=True, force_3d=bool(dimension))
    assert len(observed) == 3 + dimension
    assert observed[0] == observed[1].to_dict() == observed[-1]
    assert all(config is observed[1] for config in observed[1:-1])


@pytest.mark.parametrize('dimension', [0, 1])
@pytest.mark.parametrize('zone_axis', [None, 'x', 'y', 'grid', 'continuous'])
def test_grid_preflight_uses_captured_geometry_ports_and_temperatures(run, win, monkeypatch, dimension, zone_axis):
    from tm1.preprocess.preflight import Preflight

    win.combo_dim.setCurrentIndex(dimension)
    win.le_Nz.setText('4')
    cfg = config_from_window(win, strict=True)
    cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K = 310., 330.
    cfg.bc_A.in_z_ctr, cfg.bc_A.in_z_w = (.02, .01) if dimension else (None, None)
    cfg.zones.enabled = zone_axis is not None
    cfg.zones.axis = zone_axis or 'y'
    captured = []

    def preflight(**kwargs):
        captured.append(kwargs)
        return Preflight()

    monkeypatch.setattr('tm1.preprocess.preflight.compute_preflight', preflight)
    from tm1.applications.worker.query import preflight as query
    assert run._confirm_preflight(query(cfg.to_dict()))
    inputs = captured[0]
    assert (inputs['L'], inputs['H'], inputs['Lz']) == (
        cfg.geometry.L_dom_m, cfg.geometry.H_dom_m, cfg.geometry.Lz_m)
    assert (inputs['Nx'], inputs['Ny'], inputs['Nz'], inputs['is_3d']) == (
        cfg.solver.Nx, cfg.solver.Ny, cfg.solver.Nz, bool(dimension))
    assert (inputs['T_inA'], inputs['T_inB']) == (310., 330.)
    assert inputs['port_wall_refine'] == cfg.flags.port_wall_refine
    assert inputs['zone_axis'] == zone_axis
    for side in 'AB':
        port, bc = inputs['fluid_' + side], getattr(cfg, 'bc_' + side)
        for name in ('dir', 'in_ctr', 'in_w', 'out_ctr', 'out_w'):
            assert getattr(port, name) == getattr(bc, name)
        assert (port.z_in_ctr, port.z_in_w) == (bc.in_z_ctr, bc.in_z_w)


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('is_3d,direction',
                         [(False, d) for d in range(4)] + [(True, d) for d in range(6)])
def test_zero_width_ports_use_prepared_full_face_geometry(run, win, monkeypatch, graded, is_3d, direction):
    from tm1.preprocess.api import prepare_case
    from tm1.preprocess.preflight import Preflight, compute_preflight

    win.combo_dim.setCurrentIndex(int(is_3d))
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(graded))
    for name, value in dict(L='.182', H='.042', Lz='.042', Nx='20', Ny='22', Nz='24').items():
        getattr(win, 'le_' + name).setText(value)
    for side in 'AB':
        getattr(win, 'combo_dir' + side).setCurrentIndex(direction)
        for end in ('in', 'out'):
            getattr(win, f'le_pipe{side}_{end}_ctr').setText('0')
            getattr(win, f'le_pipe{side}_{end}_w').setText('0')
            getattr(win, f'le_pipe{side}_{end}_z_ctr').clear()
            getattr(win, f'le_pipe{side}_{end}_z_w').clear()
    if is_3d:
        win.le_pipeB_out_z_ctr.setText('.0105')
        win.le_pipeB_out_z_w.setText('.021')
    cfg = config_from_window(win, strict=True, force_3d=is_3d).validate()
    case = prepare_case(cfg, case_id='captured-full-face-ports')
    captured = {}

    def preflight(**kwargs):
        captured.update(kwargs, report=compute_preflight(**kwargs))
        return Preflight()

    monkeypatch.setattr('tm1.preprocess.preflight.compute_preflight', preflight)
    from tm1.applications.worker.query import preflight as query
    assert run._confirm_preflight(query(cfg.to_dict()))
    report = captured['report']
    assert not report.errors, report.errors
    counts = (20, 22, 24) if is_3d else ((20, 22) if graded else (36, 38))
    axes = 'xyz' if is_3d else 'xy'
    assert tuple(len(case.grid['d' + axis]) for axis in axes) == counts
    assert any(' × '.join(map(str, counts)) + ' =' in text for text in report.info)
    cross_axis = 'y' if direction < 2 else 'x'
    cross_width = .042 if direction < 2 else .182
    cross_count = counts[axes.index(cross_axis)]
    for side in 'AB':
        port = captured['fluid_' + side]
        prepared = case.parameters[('fluid_' + side + '_cfg') if is_3d else ('cfg' + side)]
        for name, value in dict(dir=direction, in_ctr=cross_width / 2, in_w=cross_width,
                                out_ctr=cross_width / 2, out_w=cross_width).items():
            assert getattr(port, name) == prepared[name] == value
        assert getattr(cfg, 'bc_' + side).in_w == getattr(cfg, 'bc_' + side).out_w == 0
        for end in ('inlet', 'outlet'):
            assert f'Fluid {side} {end} covers {cross_count} cells on {cross_axis} axis.' in report.info
        assert port.z_in_ctr is None and port.z_in_w is None
        expected_z = (.0105, .021) if is_3d and side == 'B' else (None, None)
        assert (port.z_out_ctr, port.z_out_w) == expected_z
        if is_3d:
            second_axis = 'y' if direction >= 4 else 'z'
            second_count = 22 if direction >= 4 else 24
            assert f'Fluid {side} inlet covers {second_count} cells on {second_axis} axis.' in report.info
            outlet_count = second_count // 2 if side == 'B' else second_count
            assert f'Fluid {side} outlet covers {outlet_count} cells on {second_axis} axis.' in report.info


@pytest.mark.parametrize('is_3d', [False, True])
@pytest.mark.parametrize('side', ['A', 'B'])
@pytest.mark.parametrize('empty_end', ['in', 'out'])
def test_mixed_zero_width_ports_still_block_preflight(run, win, is_3d, side, empty_end):

    win.combo_dim.setCurrentIndex(int(is_3d))
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(False))
    win.le_Nx.setText('20')
    win.le_Ny.setText('22')
    win.le_Nz.setText('24')
    getattr(win, 'combo_dir' + side).setCurrentIndex(0)
    for end in ('in', 'out'):
        getattr(win, f'le_pipe{side}_{end}_ctr').setText('.021')
        getattr(win, f'le_pipe{side}_{end}_w').setText('0' if end == empty_end else '.042')
    cfg = config_from_window(win, strict=True, force_3d=is_3d)
    with pytest.raises(ValueError, match='must both be'):
        cfg.validate_static_inputs()
    with patch.object(QMessageBox, 'exec', return_value=QMessageBox.StandardButton.Ok), \
         patch.object(QMessageBox, 'setText') as text:
        from tm1.applications.worker.query import preflight as query
        assert not run._confirm_preflight(query(cfg.to_dict()))
    end_label = 'inlet' if empty_end == 'in' else 'outlet'
    assert f'Fluid {side} {end_label} covers 0 cells' in text.call_args.args[0]


def test_captured_invalid_geometry_still_blocks_grid_checks(run, monkeypatch):
    cfg = ComputeConfig()
    cfg.geometry.L_dom_m = -1.
    monkeypatch.setattr('tm1.preprocess.preflight.compute_preflight',
                        lambda **kwargs: pytest.fail('grid construction after invalid geometry'))
    from tm1.applications.protocol.framing import ProtocolError
    from tm1.applications.worker.query import preflight as query
    with pytest.raises(ProtocolError, match='L_dom must be > 0, got -1.0') as error:
        query(cfg.to_dict())
    assert error.value.data['details'] == {'field': 'geometry'}
    run._preflight_token = 'invalid-geometry'
    with patch.object(QMessageBox, 'critical') as dialog:
        run._preflight_error('invalid-geometry', error.value.data)
    dialog.assert_called_once_with(run.window, '几何输入不合法', str(error.value))
