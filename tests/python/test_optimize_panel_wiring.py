"""Native multi-condition GUI handoff, without running an optimization."""
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import json
import types

import numpy as np
import pytest

from tm1.applications.gui.ui import optimize_panel as panel
from tm1.applications.gui.ui.theme import resolve_cmap
from tm1.applications.optimization import optimization_job as job_input
from tm1.run_control.module_ports import RunControl
from tests.python.gui_io_support import win as win
from tests.python.optimization_support import condition, report as display_report
from tests.python.gui_worker_support import _wait_for, controlled_job


def report(window, *, status='completed'):
    return dict(format='optimization_v1', stage='finished', baseline=dict(status='completed'),
                **display_report(window, status=status))


@pytest.mark.parametrize('policy', [{}, {'allow_low_re_corners': True, 'max_low_re_heat_share': .025}])
def test_pareto_display_and_excel_identify_the_low_re_policy(window, tmp_path, policy):
    from openpyxl import load_workbook
    from tm1.applications.optimization.pareto_io import export_pareto_data

    page = window.optimization
    page.report = study = dict(report(window), **policy)
    page.show_pareto(study)
    label = '允许低 Re 死角，单侧热量占比上限 2.5%'
    for text in (page.kpi_q_caption.text(), page.pareto_canvas.figure.axes[0].get_title(loc='right'),
                 page.status.text()):
        assert (label in text) == bool(policy)
    path = tmp_path/'pareto.xlsx'
    export_pareto_data(study, path)
    book = load_workbook(path, read_only=True)
    try:
        metadata = dict(book['metadata'].values)
    finally:
        book.close()
    assert {key: metadata[key] for key in ('allow_low_re_corners', 'max_low_re_heat_share') if key in metadata} == policy
    if policy:
        both = panel._termination_label(dict(study, mass_requirements={'allow_nu_re_extrapolation': True}))
        assert '允许 Nu-Re 外推' in both and label in both


def test_baseline_archive_stages_have_chinese_labels(tmp_path):
    stages = {'open_run': '打开计算归档', 'read_baseline': '读取基准结果', 'read_case': '读取算例', 'read_result': '读取结果'}
    directory = tmp_path/'baseline'
    directory.mkdir()
    rows = [dict(condition_id=str(i), status='failed', stage=s) for i, s in enumerate(stages)]
    (directory/'batch.json').write_text(json.dumps({'conditions': rows}), encoding='utf-8')
    stage_summary = job_input.baseline_failure_details({'directory': 'baseline'}, tmp_path)['stage']
    assert all(label in stage_summary and key not in stage_summary for key, label in stages.items())


@pytest.fixture
def route_callbacks(window, monkeypatch):
    """Execute the real route with the test's injected numerical callbacks."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from threading import Event
    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.worker.job_child import RouteContext

    link = window.worker_link
    catalog = Catalog()
    requests = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = []

        def submit(key, route, args, cpu_limit):
            values = deepcopy(args)
            catalog.validate(route, 'args', values)
            directory = link.store / key
            directory.mkdir(parents=True)
            cancel, pause = Event(), Event()
            requests[key] = {'cancel': cancel, 'pause': pause}

            def emit(kind, data):
                link.job_event.emit(key, dict(job_id=key, type=kind, data=data))

            def run():
                with ExitStack() as stack:
                    control = replace(window.run_control, cpu_threads=cpu_limit, cancel_check=cancel.is_set)
                    context = RouteContext(control, pause.is_set, emit, stack, job_directory=directory)
                    outcome = catalog.handler(route)(values, context)
                emit('state', outcome)

            futures.append(pool.submit(run))
        monkeypatch.setattr(link, 'submit_job', submit)
        monkeypatch.setattr(link, 'job_action', lambda key, action: requests[key][action].set())
        yield
        for future in futures:
            future.result(timeout=10)


@pytest.fixture
def window(win):
    win.case_files.load_named_preset('Shanghai (3D Gyroid)')
    page = win.optimization
    page.depth.setText(win.le_Lz.text())
    win._continuous_field_spec = None
    page.conditions = None
    page.mass_requirements = None
    for edit in page.controls.values():
        edit.setValue(3)
    win.le_Nx.setText('12'); win.le_Ny.setText('8'); win.le_Nz.setText('6')
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(False))
    for key, value in (('L_min', 4.), ('L_max', 8.), ('t_min', .3), ('t_max', .6)):
        page.bounds[key].setValue(value)
    return win


@pytest.mark.parametrize('save_failure', [False, True])
def test_worker_pause_requires_saved_terminal_status(window, tmp_path, monkeypatch, save_failure):
    page = window.optimization
    from tm1.applications.optimization import multi_condition_optimizer as search
    from tests.python.optimization_support import _fake_batches
    from tests.python.optimization_support import _checkpoint_fault
    _fake_batches(monkeypatch)
    if save_failure:
        _checkpoint_fault(monkeypatch, search, 'optimization.json',
            lambda record, _: record['status'] == 'paused', persistent=True)
    from contextlib import ExitStack
    from tm1.applications.worker.job_child import RouteContext
    args = job_input.study_arguments(page.capture_case(), [condition()], page.field_spec(),
                                     'sobol', 1, 0, 1, 0, None)
    directory = tmp_path / 'paused'
    with ExitStack() as stack:
        context = RouteContext(RunControl(), lambda: True, None, stack)
        outcome = job_input.study(dict(args, output_dir=str(directory)), context)
    if save_failure:
        assert outcome['state'] == 'failed' and 'checkpoint write failed' in str(outcome['error']['details'])
    else:
        assert outcome['state'] == 'paused' and outcome['error'] is None
        result = json.loads((directory / 'optimization.json').read_text())
        assert result['status'] == 'paused' and panel._termination_label(result) == '已暂停'
        assert (directory / 'optimization-input.json').is_file()


@pytest.mark.parametrize('stale_speed', [False, True])
def test_resume_button_uses_saved_input_and_restores_idle_controls(window, tmp_path, monkeypatch, stale_speed, route_callbacks):
    page = window.optimization
    from PySide6.QtWidgets import QFileDialog
    from tm1.applications.optimization import multi_condition_optimizer as search
    from tests.python.gui_worker_support import _wait_for
    from tests.python.optimization_support import _conditions, _fake_batches
    calls = _fake_batches(monkeypatch)
    source = tmp_path / 'source'
    conditions = _conditions()[:1]
    if stale_speed:
        from tm1.preprocess.api import prepare_inlet_mass_capacities
        name, config, _, _ = conditions[0]
        config.df_mode = 'experimental'
        capacity = prepare_inlet_mass_capacities(config)
        conditions = [(name, config, capacity['A']*10., capacity['B']*.1)]
        config.fluid_A.u_mps = .001
        with pytest.raises(ValueError):
            config.validate()
    expected = search.run_multi_condition_optimization(conditions, output_dir=source,
        method='sobol', n_init=2, n_iter=0, workers=1)
    monkeypatch.setattr(page, 'capture_case', lambda: pytest.fail('recovery read current widgets'))
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(source / 'optimization.json'), ''))
    page.resume_button.click()
    assert not page.resume_button.isEnabled() and page.cancel_button.isEnabled()
    _wait_for(page.is_idle)
    assert page.report['status'] == 'completed', page.status.text()
    assert page.report['field_spec'] == expected['field_spec']
    assert len(calls) == 3
    assert page.resume_button.isEnabled() and not page.pause_button.isEnabled()
    assert not page.cancel_button.isEnabled() and window._cpu_card.isEnabled()
    assert page.last_output_dir != source


def archive_candidate(window, study, output_dir):
    page = window.optimization
    from tm1.data_types.compute_config import ComputeConfig, ZoneInputConfig
    from tm1.file_io.case_io import save_case
    from tm1.applications.optimization.multi_condition import prepare_fixed_mass_flow_case
    candidate = study['history'][0]
    row = study['conditions'][0]
    cfg = replace(ComputeConfig.from_dict(row['config']), zones=ZoneInputConfig(
        enabled=True, axis='continuous',
        config={**study['field_spec'], 'x_decision': candidate['x_decision']}))
    case = prepare_fixed_mass_flow_case(cfg, case_id='saved:one',
        mass_flow_A_kg_s=row['mass_flow_A_kg_s'], mass_flow_B_kg_s=row['mass_flow_B_kg_s'])
    directory = output_dir / candidate['directory']
    (directory / 'condition_001').mkdir(parents=True)
    save_case(case, directory / 'condition_001/case.yaml')
    batch = dict(status='completed', conditions=[dict(condition_id=row['condition_id'],
        status='completed', case_id=case.case_id, case_file='condition_001/case.yaml',
        mass_flow_A_kg_s=row['mass_flow_A_kg_s'], mass_flow_B_kg_s=row['mass_flow_B_kg_s'])])
    (directory / 'batch.json').write_text(json.dumps(batch))
    (output_dir / 'optimization.json').write_text(json.dumps(study))
    page.last_output_dir = output_dir
    return case, batch


def pick_front(page, point=0):
    from matplotlib.backend_bases import MouseEvent

    canvas = page.pareto_view.canvas
    ax = canvas.figure.axes[0]
    front = sorted((pt for pt in page.pareto_view._points if pt.on_front), key=lambda pt: pt.x)
    target = front[point]
    px, py = ax.transData.transform((target.x, target.y))
    mouse = MouseEvent('button_press_event', canvas, px, py, button=1)
    canvas.callbacks.process('button_press_event', mouse)


def test_export_button_uses_archived_objectives_after_ui_edits(window, tmp_path, monkeypatch):
    page = window.optimization
    import csv
    from PySide6.QtWidgets import QFileDialog

    study = report(window, status='cancelled')
    page.report = study
    page.show_pareto(study)
    window.le_TinA.setText('450')
    target = tmp_path / 'pareto.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(target), 'CSV (*.csv)'))
    assert page.export_pareto_button.isEnabled()
    page.export_pareto_button.click()
    with target.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]['pressure_ratio']) == .25
    assert float(rows[0]['heat_gain_percent']) == -2.
    assert rows[0]['run_status'] == 'cancelled'


def test_long_export_path_keeps_pareto_plot_inside_viewport(window, tmp_path, monkeypatch):
    page = window.optimization
    from PySide6.QtCore import QEventLoop, QPoint
    from PySide6.QtWidgets import QApplication, QFileDialog

    page.report = study = report(window)
    page.show_pareto(study)
    window.workbench.switch_tab('pareto')
    window.resize(1300, 900)
    window.show()
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 1000)
    initial_width = window.width()
    viewport = window._canvas_scroll.viewport()
    canvas = page.pareto_canvas
    assert canvas.isVisible()
    origin = canvas.mapTo(viewport, QPoint(0, 0))
    assert origin.x() + canvas.width() <= viewport.width()
    target = tmp_path / ('continuous_field_optimization_' * 4) / 'pareto_data.csv'
    target.parent.mkdir()
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(target), 'CSV (*.csv)'))
    try:
        page.export_pareto_button.click()
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 1000)
        assert target.is_file()
        assert str(target) in page.status.text()
        assert canvas.isVisible()
        origin = canvas.mapTo(viewport, QPoint(0, 0))
        assert origin.x() + canvas.width() <= viewport.width()
        assert window.width() == initial_width
    finally:
        window.hide()


@pytest.mark.parametrize('width', [1280, 1442])
def test_optimization_bounds_show_complete_decimal_values(window, width):
    page = window.optimization
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication

    previous_size = window.size()
    previous_page = page.stack.currentIndex()
    previous_tab = window.workbench.active_tab
    window.workbench.switch_tab('pareto')
    page.stack.setCurrentIndex(0)
    window.resize(width, 932)
    window.show()
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 1000)
    try:
        for spin in page.bounds.values():
            edit = spin.lineEdit()
            margins = edit.textMargins()
            available = edit.contentsRect().width() - margins.left() - margins.right() - 4
            assert edit.fontMetrics().horizontalAdvance(spin.text()) <= available, spin.text()
    finally:
        page.stack.setCurrentIndex(previous_page)
        window.workbench.switch_tab(previous_tab)
        window.resize(previous_size)
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 1000)
        window.hide()


@pytest.mark.parametrize('dimension', [0, 1])
def test_control_counts_and_selected_export_keep_frozen_design(window, tmp_path, dimension):
    page = window.optimization
    from tm1.applications.optimization.export_ntop_csv import export_study_design
    window.combo_dim.setCurrentIndex(dimension)
    for axis, count in zip('xyz', (1, 2, 5)):
        page.controls[axis].setValue(count)
    spec = page.field_spec()
    assert spec['n_ctrl_x'] == 1 and spec['n_ctrl_y'] == 2
    if dimension:
        assert spec['n_ctrl_z'] == 5
    assert ('20' if dimension else '4') + ' 个变量' in page.field_layout.text()
    preset = window.case_files.capture_current_preset('controls')
    window.case_files.validate_preset(preset, complete=True)
    page.controls['x'].setValue(3)
    window.case_files.apply_user_preset(preset, show_notice=False)
    assert [edit.value() for edit in page.controls.values()] == [1, 2, 5]
    study = report(window)
    second = deepcopy(study['history'][0])
    second['index'] = 1
    second['objectives']['pressure_ratio'] = 0.15
    study['history'].append(second)
    study.update(pareto_indices=[0, 1], n_evaluated=2, n_usable=2)
    archive_candidate(window, study, tmp_path / 'archive')
    page.show_pareto(study)
    window.le_L.setText('0.2')
    pick_front(page, 1)
    assert page.selected_index == 0
    assert page.field_canvas.figure.axes[0].images[0].get_extent()[1] == pytest.approx(182.)
    assert page.export_geometry_button.isEnabled()
    frozen = deepcopy(study)
    page.controls['x'].setValue(4)
    summary = export_study_design(page.report, page.selected_index,
                                 tmp_path / 'geometry', (3, 2, 4) if dimension else (3, 2))
    assert study == frozen
    assert summary['L_domain_mm'] == pytest.approx(182.)
    assert summary['geometry_config']['n_ctrl_x'] == 1
    assert summary['source']['design_id'] == 0
    assert summary['decision_vector'] == study['history'][0]['x_decision']
    page.show_pareto(study)
    assert page.selected_index is None
    assert not page.load_button.isEnabled()
    assert not page.export_geometry_button.isEnabled()


@pytest.mark.parametrize('dimension', [0, 1])
def test_complete_case_and_field_dimension_reach_optimizer(window, dimension):
    page = window.optimization
    from tm1.applications.gui.ui.window_config import config_from_window
    window.combo_dim.setCurrentIndex(dimension)
    depth = .042 if dimension else .063
    window.le_Lz.setText(str(depth))
    if not dimension:
        page.depth.setText(str(depth))
        window.le_Lz.setText('0.051')
    cfg = page.capture_case()
    ordinary = config_from_window(window, strict=True)
    assert cfg.bc_A == ordinary.bc_A and cfg.bc_B == ordinary.bc_B
    assert cfg.solver == ordinary.solver and cfg.df_mode == 'experimental'
    assert cfg.geometry.Lz_m == depth
    assert cfg.is_3d == bool(dimension)
    if not dimension:
        assert ordinary.geometry.Lz_m is None
    spec = page.field_spec()
    assert spec['symmetric_y'] is False and spec['spline_order'] == 2
    assert ('n_ctrl_z' in spec) == bool(dimension)
    assert str(54 if dimension else 18) in page.field_layout.text()


@pytest.mark.parametrize('bad', ['bad', '0', '-1', 'nan'])
def test_2d_total_flow_depth_is_explicit_and_strict(window, bad):
    page = window.optimization
    window.combo_dim.setCurrentIndex(0)
    actual_depth = window.le_Lz.text()
    page.depth.setText(bad)
    assert window.le_Lz.text() == actual_depth
    with pytest.raises(ValueError, match='2D total-flow depth'):
        page.capture_case()


@pytest.mark.parametrize('damage', ['extra', 'missing', 'duplicate', 'bool', 'nonfinite', 'empty'])
def test_import_contract_rejects_ambiguous_or_invalid_operating_inputs(damage):
    payload = {'conditions': [condition()]}
    if damage == 'extra': payload['conditions'][0]['df_mode'] = 'experimental'
    if damage == 'missing': del payload['conditions'][0]['P_in_A_Pa']
    if damage == 'duplicate': payload['conditions'].append(condition())
    if damage == 'bool': payload['conditions'][0]['mass_flow_A_kg_s'] = True
    if damage == 'nonfinite': payload['conditions'][0]['T_in_A_K'] = float('nan')
    if damage == 'empty': payload['conditions'] = []
    with pytest.raises(ValueError):
        job_input.validate_condition_table(payload)


def test_import_changes_only_operating_conditions(window, tmp_path, monkeypatch):
    page = window.optimization
    from PySide6.QtWidgets import QFileDialog
    before = asdict(page.capture_case())
    path = tmp_path / 'conditions.json'
    path.write_text(json.dumps({'conditions': [condition('solo')]}))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    page.import_conditions()
    assert page._objective_val.text() == '1 工况均值'
    path.write_text(json.dumps({'conditions': [condition('a'), condition('b')]}))
    page.import_conditions()
    assert page._objective_val.text() == '2 工况均值'
    current = page.capture_case()
    rows = job_input.condition_inputs(current, page.conditions)
    assert [r[0] for r in rows] == ['a', 'b']
    for _, cfg, flow_a, flow_b in rows:
        assert cfg.geometry == current.geometry and cfg.bc_B == current.bc_B
        assert cfg.solver == current.solver and cfg.df_mode == current.df_mode
        assert cfg.fluid_A.T_in_K == 400. and cfg.fluid_B.P_in_Pa == 120000.
        assert (flow_a, flow_b) == (.003, .015)
    assert asdict(page.capture_case()) == before
    path.write_text('{"conditions": []}')
    page.import_conditions()
    assert len(page.conditions) == 2
    assert '工况导入失败' in window.dialogs.last_notice
    prev_report = report(window)
    prev_report['conditions'] = [
        dict(prev_report['conditions'][0], condition_id='hot-500'),
        dict(prev_report['conditions'][0], condition_id='hot-490'),
    ]
    page.report = prev_report
    page.use_current_condition()
    assert page.conditions is None and '当前工况' in page.condition_summary.text()
    assert page._objective_val.text() == '当前工况'
    assert page._cond_header._count_label.text() == '1'


@pytest.mark.parametrize('dimension', [0, 1])
def test_current_condition_flow_uses_prepared_fractional_pore_area(window, dimension, monkeypatch):
    page = window.optimization
    from tm1.preprocess.api import prepare_case
    window.combo_dim.setCurrentIndex(dimension)
    cfg = page.capture_case()
    rows = job_input.condition_inputs(cfg, None)
    case = prepare_case(cfg, case_id='independent-inlet-check')
    if not dimension:
        from tests.python.native.prepared_snapshot import native_prepared_state
        state = native_prepared_state(case, phase=6)
    for side, flow in zip('AB', rows[0][2:]):
        if dimension:
            prepared = case.parameters['prepared']
            axis = prepared['axes'][side]
            eps = np.take(case.design_fields['eps_'+side], -1 if axis['is_reverse'] else 0,
                          axis=axis['stream_real_axis'])
            area = np.asarray(axis['dcross1'])[:, None]*np.asarray(axis['dcross2'])[None, :]
            pore_area = np.sum(eps * prepared['openings'][side]['inlet'] * area)
            rho = prepared['properties'][side]['rho']
        else:
            prefix = f'state.flow.value.{"AB".index(side)}.flow.'
            shape = (len(state[prefix+'dx']), len(state[prefix+'dy']))
            density = state[prefix+'density'].reshape(shape)
            epsilon = state[prefix+'epsilon'].reshape(shape)
            velocity = state[prefix+'v'].reshape(shape[0], shape[1]+1)
            actual = np.sum(density[:, 0]*epsilon[:, 0]/2.*velocity[:, 0]
                            *state[prefix+'dx'])*cfg.geometry.Lz_m
            assert flow == pytest.approx(actual, rel=1e-14)
        if dimension:
            assert flow == pytest.approx(rho*pore_area*getattr(cfg, 'fluid_'+side).u_mps, rel=1e-14)


def test_worker_passes_native_contract_and_reports_cancellation(window, tmp_path, monkeypatch):
    page = window.optimization
    from tm1.applications.optimization import multi_condition_optimizer as native
    cfg = page.capture_case()
    rows = [condition()]
    conditions = job_input.condition_inputs(cfg, rows)
    from contextlib import ExitStack
    from tm1.applications.worker.job_child import RouteContext
    host_progress, requested = [], [False]
    host = RunControl(backend='cpp', native_library='/host/solver',
                      native_table_directory='/host/tables', progress=host_progress.append,
                      cancel_check=lambda: requested[0])
    args = job_input.study_arguments(cfg, rows, page.field_spec(), 'sobol', 2, 0, 1, 3, None)
    rows[0]['T_in_A_K'] = 500.
    expected = report(window, status='cancelled')
    events = []
    directory = tmp_path / 'output'
    def run(actual, **kwargs):
        assert actual == conditions and actual is not conditions
        assert kwargs['method'] == 'sobol' and kwargs['field_spec']['n_ctrl_z'] == 3
        assert kwargs['control'].cancel_check() is False
        assert kwargs['control'].backend == 'cpp'
        assert kwargs['control'].native_library == host.native_library
        assert kwargs['control'].native_table_directory == host.native_table_directory
        kwargs['control'].report_progress(17)
        kwargs['on_update']({'report': expected, 'conditions': [], 'elapsed_s': 1., 'eta_s': None})
        directory.mkdir()
        kwargs['on_output_created'](directory)
        (directory / 'optimization.json').write_text(json.dumps(expected))
        requested[0] = True
        kwargs['control'].check_cancelled()
    monkeypatch.setattr(native, 'run_multi_condition_optimization', run)
    with ExitStack() as stack:
        context = RouteContext(host, None, lambda kind, data: events.append((kind, data)), stack, job_directory=tmp_path)
        outcome = job_input.study(dict(args, output_dir=str(directory)), context)
    assert outcome['state'] == 'cancelled' and outcome['error'] is None
    assert host_progress == [17] and events[0] == ('progress', {'percent': 17})
    assert events[1][0] == 'update'
    assert json.loads((tmp_path / events[1][1]['report_file']).read_text()) == expected
    assert json.loads((directory / 'optimization.json').read_text()) == expected


def test_live_status_and_pareto_keep_run_page_and_cancel_request(window, tmp_path):
    page = window.optimization
    study = report(window, status='running')
    study.update(stage='proposal', iteration=1)
    page._stop_requested = False
    page.stack.setCurrentIndex(1)
    state = dict(report=study, elapsed_s=30., eta_s=90.,
        conditions=[dict(condition_id='hot', status='running', stage='prepare', reason=None)])
    samples = []
    job_input.LiveReports(tmp_path, lambda kind, data: samples.append(data))(state)
    state = dict(samples[0], report=study)
    page.show_live_update(state)
    assert page.kpi_gen.text() == '1/4'
    assert '数值合格 1' in page.live_details.text()
    assert 'hot：前处理' in page.live_details.text()
    assert '1.5 min' in page.kpi_eta.text()
    assert page.status.text() == '选择候选'
    assert page.show_pareto(study, running=True) is None
    assert page.stack.currentIndex() == 1
    assert page._pick_id is None
    assert not page.export_geometry_button.isEnabled()
    page._stop_requested = True
    page.show_live_update(state)
    assert '取消请求已收到' in page.status.text()
    terminal = {**study, 'status': 'failed', 'reason': 'save failed'}
    page.show_live_update({**state, 'report': terminal, 'eta_s': None, 'reasons': ['save failed']})
    assert page.status.text() == '失败'
    assert 'save failed' in page.live_details.text()
    fail_notice = page.readout_spec()[1]
    assert fail_notice is not None and 'save failed' in fail_notice.detail


def test_live_status_keeps_active_later_conditions_visible(window, tmp_path, monkeypatch):
    page = window.optimization
    study = report(window, status='running')
    study.update(stage='evaluation', iteration=1)
    conditions = [dict(condition_id=f'finished-{i}', status='completed',
                       stage='qualification', reason=None) for i in range(4)]
    conditions += [dict(condition_id='fifth', status='running', stage='solve', reason=None),
                   dict(condition_id='sixth', status='failed', stage='prepare', reason='bad input')]
    page._stop_requested = False
    job = controlled_job(window, monkeypatch)
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    page.conditions = [condition()]
    page.method.setCurrentIndex(page.method.findData('sobol'))
    page.start()
    assert job.submits, page.status.text()
    directory = window.worker_link.store / job.key
    directory.mkdir(parents=True)
    samples = []
    writer = job_input.LiveReports(directory, lambda kind, data: samples.append(data))
    update = dict(report=study, elapsed_s=30., eta_s=None, conditions=conditions)
    writer(update)
    study['stage'] = 'proposal'
    study['history'][0]['objectives']['pressure_ratio'] = .40
    writer(update)
    job.event('update', **samples[0])
    _wait_for(lambda: page._last_drawn == 1)
    lines = page.live_details.text().splitlines()
    assert lines[2:4] == ['fifth：原生求解', 'sixth：失败']
    assert '另有 2 个工况' in lines and 'bad input' in lines
    assert page.status.text() == '候选计算'
    assert page.pareto_view._points[0].x == .25
    assert page.report['history'][0]['batch'] == {'status': 'not_read_live'}
    assert not (directory / 'live' / 'design_0000' / 'batch.json').exists()

    for stage in ('evaluation', 'model_fit', 'proposal', 'evaluation'):
        study['stage'] = stage
        study['history'][0]['objectives']['pressure_ratio'] += .01
        writer(update)
    assert not (directory / samples[0]['report_file']).exists()
    job.event('update', **dict(samples[0], elapsed_s=120.))
    page._apply_update()
    assert '已用时 2.0 min' in page.live_details.text() and page._last_drawn == 1
    assert not (directory / samples[1]['report_file']).exists()
    job.event('update', **samples[1])
    page._apply_update()
    assert page._last_drawn == 1 and page.pareto_view._points[0].x == .25
    assert page.status.text() == '候选计算' and 'bad input' in page.live_details.text()
    for sample in (samples[-2], samples[-1], samples[-2]):
        job.event('update', **sample)
    _wait_for(lambda: page._last_drawn == 6)
    assert page.pareto_view._points[0].x == pytest.approx(.44)
    job.event('update', **samples[-2])
    page._apply_update()
    assert page._last_drawn == 6 and page.status.text() == '候选计算'
    page.cancel()
    assert job.actions == [(job.key, 'cancel')]
    job.terminal('cancelled')
    assert page.is_idle() and '已取消' in page.status.text()


@pytest.mark.parametrize('failure', ['cancelled', 'error'])
def test_presearch_stop_preserves_previous_report_and_archive(window, tmp_path, monkeypatch, failure, route_callbacks):
    page = window.optimization
    from tm1.run_control.cancellation import CancelledError
    from tests.python.gui_worker_support import _wait_for
    previous = report(window)
    archive_candidate(window, previous, tmp_path / 'previous')
    page.report = deepcopy(previous)
    page.show_pareto(previous)
    old_directory = page.last_output_dir
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    def stop(*args):
        raise CancelledError('test cancellation') if failure == 'cancelled' else RuntimeError('test error')
    monkeypatch.setattr(job_input, 'condition_inputs', stop)
    page.start()
    _wait_for(page.is_idle)
    assert page.report == previous
    assert page.last_output_dir == old_directory
    pick_front(page)
    page.load_button.click()
    _wait_for(lambda: window._continuous_field_spec is not None)
    assert window._continuous_field_spec['x_decision'] == previous['history'][0]['x_decision']


@pytest.mark.parametrize('save_failure', [False, True])
def test_proposal_error_restores_pareto_only_after_saved_terminal(window, tmp_path, monkeypatch, save_failure, route_callbacks):
    page = window.optimization
    from tm1.applications.optimization import multi_condition_optimizer as search
    from tests.python.gui_worker_support import _wait_for
    from tests.python.optimization_support import _fake_batches
    from tests.python.optimization_support import _checkpoint_fault
    _fake_batches(monkeypatch)
    monkeypatch.setattr(search, '_bo_versions', lambda: {})
    def fail(*args, **kwargs):
        raise RuntimeError('injected proposal failure')
    monkeypatch.setattr(search, '_propose_bo', fail)
    if save_failure:
        _checkpoint_fault(monkeypatch, search, 'optimization.json',
                          lambda record, _: record['status'] == 'failed', persistent=True)
        # Deliver the terminal state before the GUI draws the last live update.
        monkeypatch.setattr(page._update_timer, 'start', lambda: None)
        def fail_draw():
            raise RuntimeError('injected retained plot failure')
        monkeypatch.setattr(page.pareto_canvas, 'draw', fail_draw)
    page.conditions = [condition()]
    page.method.setCurrentIndex(page.method.findData('qlognehvi'))
    for key, value in dict(n_init=2, n_iter=1, q_batch=1).items():
        page.parameters[key].setValue(value)
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    page.start()
    _wait_for(page.is_idle)
    assert 'injected proposal failure' in page.status.text()
    prop_notice = page.readout_spec()[1]
    assert prop_notice is not None and 'injected proposal failure' in prop_notice.detail
    assert 'injected proposal failure' in window.dialogs.last_notice
    if save_failure:
        assert 'injected retained plot failure' in prop_notice.detail
        assert 'injected retained plot failure' in window.dialogs.last_notice
    assert page.report['n_usable'] == 2
    assert page.report['status'] == ('running' if save_failure else 'failed')
    assert page.export_pareto_button.isEnabled() is not save_failure
    assert (page._pick_id is not None) is not save_failure
    assert page.stack.currentIndex() == (0 if save_failure else 2)


@pytest.mark.parametrize('cancel_during_prepare', [False, True])
def test_single_condition_prepares_in_worker_and_can_cancel_before_checkpoint(
        window, tmp_path, monkeypatch, cancel_during_prepare, route_callbacks):
    page = window.optimization
    import threading
    from PySide6.QtCore import QThread, QTimer
    from PySide6.QtWidgets import QApplication
    from tm1.preprocess import api
    from tm1.applications.optimization import multi_condition_optimizer as native
    from tests.python.gui_worker_support import _wait_for
    entered, release = threading.Event(), threading.Event()
    prepare = api.prepare_case
    cfg = page.capture_case()
    resolved = api.resolve_inlet_flow_config(cfg)
    expected = report(window)
    received, ticks = [], []

    def held_prepare(actual, **kwargs):
        assert QThread.currentThread() != QApplication.instance().thread()
        assert actual == cfg and actual is not cfg
        entered.set()
        assert release.wait(5)
        return prepare(actual, **kwargs)

    def run(conditions, **kwargs):
        assert conditions[0][0] == 'current'
        assert conditions[0][1] == resolved
        np.testing.assert_allclose(conditions[0][2:],
            [cfg.fluid_A.mass_flow_kg_s, cfg.fluid_B.mass_flow_kg_s], rtol=1e-14)
        received.append(conditions)
        directory = Path(kwargs['output_dir'])
        directory.mkdir()
        kwargs['on_output_created'](directory)
        (directory / 'optimization.json').write_text(json.dumps(expected))
        return expected

    monkeypatch.setattr(api, 'prepare_case', held_prepare)
    monkeypatch.setattr(native, 'run_multi_condition_optimization', run)
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    page.show_pareto(expected)
    assert page.readout_spec()[0]
    page.start()
    QTimer.singleShot(0, lambda: ticks.append(True))
    try:
        _wait_for(lambda: entered.is_set() and bool(ticks))
        assert '1 个工况' in page.status.text()
        assert not page.start_button.isEnabled()
        # Stale previous-study readout stays hidden while the new run is preparing (B04).
        assert page.readout_spec() == ([], None)
        # Editing the live widgets cannot alter the worker's captured input.
        window.le_TinA.setText('450')
        if cancel_during_prepare:
            monkeypatch.setattr(panel, 'read_record', lambda *a: pytest.fail('cancel before first save opened a report'))
            page.cancel()
    finally:
        release.set()
    _wait_for(page.is_idle)
    assert page.start_button.isEnabled()
    if cancel_during_prepare:
        assert not received
        assert '尚未启动优化搜索' in page.status.text()
        cancel_items, cancel_notice = page.readout_spec()
        assert cancel_items  # Previous report restored after pre-search cancel.
        assert cancel_notice is not None and '尚未启动优化搜索' in cancel_notice.detail
        assert not list(tmp_path.glob('*/optimization.json'))
    else:
        assert len(received) == 1
        assert '完成' in page.status.text()


@pytest.mark.parametrize('status', ['completed', 'failed', 'cancelled', 'error'])
def test_job_stays_active_until_its_terminal_state(window, tmp_path, monkeypatch, status):
    page = window.optimization
    job = controlled_job(window, monkeypatch)
    page.conditions = [condition()]
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    expected = report(window, status=status)
    if status == 'failed':
        expected.update(baseline=dict(status='failed', reason='One or more conditions failed',
                                      directory='baseline'), reason='Uniform baseline batch failed',
                        history=[], pareto_indices=[], n_evaluated=0, n_usable=0)
    page.start()
    key = job.key
    job.event('progress', percent=25)
    assert not page.is_idle() and not page.start_button.isEnabled() and not window._cpu_card.isEnabled()
    assert page.progress_bar.value() == 25
    page.start()
    assert job.submits == [key]
    if status == 'error':
        previous = page.report
        job.directory.mkdir()
        (job.directory / 'optimization.json').write_text(json.dumps(report(window)))
        monkeypatch.setattr(panel, 'read_record', lambda *a: pytest.fail('opened an older study on submit failure'))
        job.event('state', state='failed', outputs={}, error=dict(code='job.output_exists',
                  message='test failure: output directory exists', details={}))
        assert page.report is previous
    else:
        job.directory.mkdir()
        path = job.directory / 'optimization.json'
        path.write_text(json.dumps(expected))
        if status == 'failed':
            directory = job.directory / 'baseline'
            directory.mkdir(parents=True)
            (directory / 'batch.json').write_text(json.dumps(dict(conditions=[
                dict(
                    condition_id='one', status='failed', stage='qualification',
                    reason='inlet pressure outside range',
                    qualification=dict(
                        optimization=dict(reasons=['applicability']),
                        applicability=dict(checks=[dict(
                            side='B', quantity='Re', source=['nu', 'water', 'Gyroid'], passed=False,
                        )]),
                    ),
                ),
                dict(condition_id='two', status='failed', stage='save_result', reason='disk full'),
            ])))
        job.terminal(status, outputs=dict(report=str(path)), message=expected.get('reason') or '')
    assert page.is_idle() and page.start_button.isEnabled()
    assert ('ERROR' if status == 'error' else panel._termination_label(expected)) in page.status.text()
    if status == 'failed':
        assert '均匀基准失败' in page.summary_banner.text()
        assert 'one：inlet pressure outside range' in page.status.text()
        assert page.status_badge_spec() == ('err', '失败 · 均匀基准未通过')
        assert page._result_body_stack.currentWidget() is page._failed_card_host
        assert 'one' in page._fail_cond_val.text() and 'two' in page._fail_cond_val.text()
        assert '资格检查' in page._fail_stage_val.text() and '保存结果' in page._fail_stage_val.text()
        assert 'Nu' in page._fail_reason_val.text() and 'disk full' in page._fail_reason_val.text()
        assert not page.pareto_ready() and not page.load_button.isEnabled()
    elif status == 'error':
        err_notice = page.readout_spec()[1]
        assert err_notice is not None and 'test failure' in err_notice.detail
        assert 'test failure' in window.dialogs.last_notice


@pytest.mark.parametrize('entry,status', [('direct', 'completed'), ('worker', 'completed'),
                                         ('worker', 'cancelled'), ('worker', 'failed')])
def test_pareto_render_failure_keeps_numerical_terminal_and_disables_half_plot(
        window, tmp_path, monkeypatch, entry, status, route_callbacks):
    page = window.optimization
    import sys
    from pathlib import Path
    from tm1.applications.optimization import multi_condition_optimizer as native
    from tests.python.gui_worker_support import _wait_for
    study = report(window, status=status)
    if status == 'failed':
        study['reason'] = 'too few usable designs'
    page.report = deepcopy(study)
    page.conditions = [condition()]
    page.show_pareto(study)
    caught = []
    monkeypatch.setattr(sys, 'excepthook', lambda cls, exc, tb: caught.append(exc))
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)

    def result(*args, **kwargs):
        directory = Path(kwargs['output_dir'])
        directory.mkdir()
        kwargs['on_output_created'](directory)
        (directory / 'optimization.json').write_text(json.dumps(study))
        return study

    def fail_draw():
        raise RuntimeError('injected Pareto rendering failure')

    monkeypatch.setattr(native, 'run_multi_condition_optimization', result)
    with monkeypatch.context() as draw:
        draw.setattr(page.pareto_canvas, 'draw', fail_draw)
        if entry == 'worker':
            page.start()
            _wait_for(page.is_idle)
            assert page.start_button.isEnabled() and not page.cancel_button.isEnabled()
            directory = Path(page.last_output_dir)
            assert json.loads((directory / 'optimization.json').read_text()) == study
        else:
            try:
                page.show_pareto(study)
            except RuntimeError as exc:
                caught.append(exc)
    assert not caught
    assert all(page.report[key] == value for key, value in study.items() if key != 'history')
    assert [{key: value for key, value in row.items() if key != 'batch'} for row in page.report['history']] == study['history']
    label = panel._termination_label(study)
    assert page.kpi_gen.text() == label
    assert label in page.status.text() and '绘图失败' in page.status.text()
    assert 'injected Pareto rendering failure' in page.status.text()
    render_notice = page.readout_spec()[1]
    assert render_notice is not None and '绘图失败' in render_notice.title
    assert 'injected Pareto rendering failure' in render_notice.detail
    if status == 'failed':
        assert study['reason'] in render_notice.detail
    assert 'injected Pareto rendering failure' in window.dialogs.last_notice
    assert '绘图失败' in page.summary_banner.text()
    assert page.stack.currentIndex() == 2
    assert not page.pareto_ready()
    assert not page.pareto_ready() and page._pick_id is None
    assert not page.pareto_canvas.figure.axes and page.pareto_canvas.isHidden()
    assert not page.field_ready() and not page.volume_ready()
    # The retained numerical report can be drawn again after a display failure.
    page.show_pareto(study)
    assert page.pareto_ready() and not page.pareto_canvas.isHidden()
    assert label in page.status.text()
    assert '1/1 个候选数值合格' in page.status.text()
    assert '绘图失败' not in page.status.text()
    assert '绘图失败' not in page.summary_banner.text()


@pytest.mark.parametrize('failure', ['invalid_json', 'unreadable'])
def test_cancel_checkpoint_read_failure_reaches_error_terminal(window, tmp_path, monkeypatch, failure, route_callbacks):
    page = window.optimization
    import sys
    from pathlib import Path
    from tm1.run_control.cancellation import CancelledError
    from tm1.applications.optimization import multi_condition_optimizer as native
    from tests.python.gui_worker_support import _wait_for
    previous = report(window)
    cancelled = report(window, status='cancelled')
    page.report = deepcopy(previous)
    page.conditions = [condition()]
    caught, checkpoint = [], []
    monkeypatch.setattr(sys, 'excepthook', lambda cls, exc, tb: caught.append(exc))
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)

    def cancel(*args, **kwargs):
        directory = Path(kwargs['output_dir'])
        directory.mkdir()
        kwargs['on_output_created'](directory)
        path = directory / 'optimization.json'
        path.write_text('{"truncated":' if failure == 'invalid_json'
                        else json.dumps(cancelled))
        checkpoint.append(path)
        raise CancelledError('cancelled')

    original_open = Path.open
    if failure == 'unreadable':
        def deny_checkpoint_read(path, mode='r', *args, **kwargs):
            if path in checkpoint and mode == 'r':
                raise PermissionError('injected checkpoint read failure')
            return original_open(path, mode, *args, **kwargs)
        monkeypatch.setattr(Path, 'open', deny_checkpoint_read)
    monkeypatch.setattr(native, 'run_multi_condition_optimization', cancel)
    page.start()
    _wait_for(page.is_idle)
    assert not caught
    assert page.start_button.isEnabled() and not page.cancel_button.isEnabled()
    assert page.kpi_gen.text() == 'ERROR'
    assert 'ERROR' in page.status.text()
    expected_err = 'JSONDecodeError' if failure == 'invalid_json' else 'PermissionError'
    assert expected_err in page.status.text()
    err_notice = page.readout_spec()[1]
    assert err_notice is not None and expected_err in err_notice.detail
    assert expected_err in window.dialogs.last_notice
    assert str(checkpoint[0].parent) in page.status.text()
    assert page.report == previous
    assert checkpoint[0].exists()


@pytest.mark.parametrize('dimension', [0, 1])
def test_pareto_keeps_relative_objectives_and_full_field_through_save_replay(window, dimension, tmp_path, monkeypatch):
    page = window.optimization
    from tm1.applications.gui.ui.window_config import config_from_window
    from tm1.preprocess.api import prepare_case
    from tm1.data_types.compute_result import ComputeResult
    window.combo_dim.setCurrentIndex(dimension)
    study = report(window)
    archived_case, _ = archive_candidate(window, study, tmp_path)
    page.report = deepcopy(study)
    page.show_pareto(study)
    from tm1.applications.gui.ui.symbols import MPL
    ax = page.pareto_canvas.figure.axes[0]
    assert ax.get_xlabel() == MPL['pr_ratio']
    assert ax.get_ylabel() == MPL['hg_pct']
    step_line = ax.lines[0]
    assert np.any((np.isclose(step_line.get_xdata(), .25)) & (np.isclose(step_line.get_ydata(), -2.)))
    # Baseline #0 in pareto_indices must stay on the attainment step curve (B01).
    base_study = deepcopy(study)
    base_study['history'] = [
        {**study['history'][0], 'index': 0, 'phase': 'initial',
         'objectives': dict(pressure_ratio=1.0, heat_gain_percent=0.0)},
        {**study['history'][0], 'index': 1, 'phase': 'iteration',
         'objectives': dict(pressure_ratio=0.95, heat_gain_percent=-0.5)},
        {**study['history'][0], 'index': 2, 'phase': 'iteration',
         'objectives': dict(pressure_ratio=1.02, heat_gain_percent=0.4)},
    ]
    base_study.update(pareto_indices=[0, 1, 2], n_evaluated=3, n_usable=3)
    page.show_pareto(base_study)
    base_ax = page.pareto_canvas.figure.axes[0]
    step_curve = max(base_ax.lines, key=lambda line: len(line.get_xdata()))
    assert np.any(
        np.isclose(step_curve.get_xdata(), 1.0) & np.isclose(step_curve.get_ydata(), 0.0)
    )
    # Restore original study for replay & load checks, and verify unmatched ID does not select (B08).
    page.report = deepcopy(study)
    page.show_pareto(study)
    page.select_design(999)
    assert page.selected_index is None
    anchor = (window.le_Lcell.text(), window.le_t.text())
    original = window.case_files.capture_current_preset('before-pick')
    case_result = ComputeResult(Q_W=1.)
    mode = '3d' if dimension else '2d'
    window.cache.set_result(mode, case_result)
    with monkeypatch.context() as click:
        click.setattr('tm1.preprocess.api.prepare_case',
                      lambda *args, **kwargs: pytest.fail('Pareto click recomputed preparation'))
        pick_front(page)
        assert window.case_files.capture_current_preset('before-pick') == original
        assert window.cache.get_result(mode) is case_result
        assert page.load_button.isEnabled() and page.field_ready()
        window.combo_inlet_modeA.setCurrentIndex(0)
        window.le_uA.setText('0.001')
        current = config_from_window(window, strict=True)
        assert current.df_mode == 'experimental'
        with pytest.raises(ValueError, match='experimental calibration unavailable for active side A'):
            current.validate()
        page.load_button.click()
        _wait_for(lambda: window._continuous_field_spec is not None)
    assert window.cache.get_result(mode) is None
    cfg = config_from_window(window, strict=True).validate()
    assert cfg.zones.axis == 'continuous', page.status.text()
    assert cfg.zones.config['x_decision'] == study['history'][0]['x_decision']
    assert ('n_ctrl_z' in cfg.zones.config) == bool(dimension)
    assert (window.le_Lcell.text(), window.le_t.text()) == anchor
    for side in 'AB':
        assert getattr(cfg, 'fluid_'+side).u_mps == archived_case.config_snapshot['fluid_'+side]['u_mps']
    preset = window.case_files.capture_current_preset('full-continuous')
    window.case_files.validate_preset(preset, complete=True)
    page.clear_continuous_field()
    window.case_files.apply_user_preset(preset, show_notice=False)
    replay = config_from_window(window, strict=True).validate()
    assert replay.zones.config == cfg.zones.config
    actual_flows = job_input.condition_inputs(page.capture_case(), page.conditions)[0][2:]
    np.testing.assert_allclose(actual_flows, [.003, .015], rtol=2e-14)
    case = prepare_case(replay, case_id='replayed-field')
    if dimension:
        assert np.any(case.design_fields['L_field_m'][:, :, 0] != case.design_fields['L_field_m'][:, :, -1])
    page.show_field_preview(study['history'][0]['x_decision'])
    previous_preview = page.field_canvas.figure.axes[0].images[0].get_array().copy()
    if dimension:
        assert 'z =' in page.field_canvas.figure.axes[0].get_title(loc='left')
    # A saved design must preview after reopening, without the optimizer's history.
    page.report = None
    page.show_field_preview()
    np.testing.assert_array_equal(page.field_canvas.figure.axes[0].images[0].get_array(), previous_preview)
    bad = deepcopy(preset)
    bad['combos']['combo_dim'] = 1-dimension
    with pytest.raises(ValueError, match='dimension'):
        window.case_files.validate_preset(bad, complete=True)


def test_stale_result_cannot_be_loaded_into_other_geometry(window, tmp_path, monkeypatch):
    page = window.optimization
    page.report = report(window)
    case, _ = archive_candidate(window, page.report, tmp_path)
    page.show_pareto(page.report)
    pick_front(page)
    with monkeypatch.context() as patch:
        queries = []
        patch.setattr(window.worker_link, 'call', lambda method, params, apply, error: queries.append((method, apply)))
        page.load_button.click()
        [(method, apply)] = queries
        assert method == 'optimization.load_design'
        window.le_Nx.setText('16')
        from tm1.data_types.portable_data import mutable_data
        apply({'config': mutable_data(case.config_snapshot)})
        assert window._continuous_field_spec is None
    page.load_button.click()
    _wait_for(lambda: '原几何' in page.status.text())
    assert '原几何' in window.dialogs.last_notice
    assert window._continuous_field_spec is None


@pytest.mark.parametrize('dimension', [0, 1])
@pytest.mark.parametrize('error_type', [FileNotFoundError, OSError, RuntimeError])
def test_field_preview_reports_native_failures_and_clears_old_volume(window, monkeypatch, dimension, error_type):
    page = window.optimization
    from unittest.mock import Mock
    from tm1.cpp_interface import _native_continuous

    window.combo_dim.setCurrentIndex(dimension)
    page.report = study = report(window)
    message = f'injected native field {error_type.__name__}'
    reached = []

    def fail(*args, **kwargs):
        reached.append('XYZ sample' if dimension else 'XY construction')
        raise error_type(message)

    if dimension:
        monkeypatch.setattr(_native_continuous, 'tensor_sample', fail)
    else:
        monkeypatch.setattr(_native_continuous.XYFit, '__init__', fail)
    previous_renderer = page.volume_panel
    renderer = types.SimpleNamespace(hide=Mock())
    page.volume_panel = renderer
    page.volume_data = object()
    page._volume_ready = True
    page.result_tabs.setTabEnabled(2, True)
    try:
        page.show_field_preview(study['history'][0]['x_decision'])
        assert reached == ['XYZ sample' if dimension else 'XY construction']
        assert '连续场预览失败' in page.status.text()
        assert message in page.status.text()
        assert '连续场预览失败' in window.dialogs.last_notice and message in window.dialogs.last_notice
        preview_notice = page.readout_spec()[1]
        assert preview_notice is not None and message in preview_notice.detail
        assert page.volume_data is None and not page._volume_ready
        assert not page.result_tabs.isTabEnabled(2)
        renderer.hide.assert_called_once_with()
    finally:
        page.volume_panel = previous_renderer


@pytest.mark.parametrize('dimension', [0, 1])
def test_field_preview_belongs_to_optimization_and_keeps_other_figures(window, dimension):
    page = window.optimization
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication
    window.combo_dim.setCurrentIndex(dimension)
    page.report = study = report(window)
    page.show_pareto(study)
    status_before_preview = page.status.text()
    assert panel._termination_label(study) in status_before_preview
    assert '1/1 个候选数值合格' in status_before_preview
    pareto_line = page.pareto_canvas.figure.axes[0].lines[0]
    geometry_axes = window.canvas_layout.figure.axes.copy()
    window.workbench.switch_tab('layout')
    drawn = window.cache.get_drawn_tabs().copy()

    page.show_field_preview(study['history'][0]['x_decision'])

    assert window.workbench.active_tab == 'pareto'
    assert page.stack.currentIndex() == 2
    assert page.result_tabs.currentWidget() is page.field_canvas
    assert window.canvas_layout.figure.axes == geometry_axes
    assert window.cache.get_drawn_tabs() == drawn
    assert page.pareto_canvas.figure.axes[0].lines[0] is pareto_line
    assert all(ax.images[0].get_cmap().name == resolve_cmap('L_mm')
               for ax in page.field_canvas.figure.axes if ax.images)
    assert page.result_tabs.isTabEnabled(2) == bool(dimension)
    volume = page.volume_data
    if dimension:
        assert volume['L_mm'].shape == volume['t_mm'].shape == (80, 40, 41)
        for name in ('L_mm', 't_mm'):
            for axis in range(3):
                assert np.any(np.diff(volume[name], axis=axis) != 0.)
        geom = page.report['conditions'][0]['config']['geometry']
        for spacing, length in (('dx', 'L_dom_m'), ('dy', 'H_dom_m'), ('dz', 'Lz_m')):
            assert volume[spacing].sum() == pytest.approx(geom[length])
        assert volume['flow_dir'] is None
    else:
        assert volume is None
    page.result_tabs.setCurrentIndex(0)
    assert page.result_tabs.currentWidget() is page.pareto_canvas
    window.resize(1280, 900)
    window.show()
    # Visit configuration before results so the plot uses the settled viewport.
    page.stack.setCurrentIndex(0)
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 1000)
    page.stack.setCurrentIndex(2)
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 1000)
    heights = []
    try:
        for _ in range(3):
            page.show_field_preview(study['history'][0]['x_decision'])
            QApplication.processEvents()
            canvas = page.field_canvas
            canvas.draw()
            for ax in canvas.figure.axes:
                if not ax.images:
                    continue
                # Two fields must use the available width without stretching
                # the physical x/y aspect ratio to fill the canvas.
                assert ax.get_position().width > .65
                x0, x1, y0, y1 = ax.images[0].get_extent()
                box = ax.get_window_extent()
                assert box.width / box.height == pytest.approx((x1-x0)/(y1-y0))
            heights.append(page.result_tabs.height())
            page.result_tabs.setCurrentIndex(0)
            QApplication.processEvents()
        # Figure pixel sizes must not feed back into ever-growing Qt tab hints.
        assert max(heights) - min(heights) <= 2
        assert max(heights) < window.height()
    finally:
        window.hide()
    assert page.status.text() == status_before_preview


@pytest.mark.parametrize('failure', ['raised', 'no_actor'])
@pytest.mark.parametrize('update', ['field_switch', 'new_design'])
def test_volume_tab_is_lazy_reuses_panel_and_keeps_failed_updates_unavailable(window, monkeypatch, failure, update):
    page = window.optimization
    from PySide6.QtWidgets import QWidget
    from unittest.mock import Mock
    from tm1.applications.gui.ui import panel_vis_3d

    created = []

    class VolumePanel(QWidget):
        def __init__(self, parent):
            super().__init__(parent)
            self.set_fields = Mock()
            self.cleanup = Mock()
            self.restore_color_ranges = Mock()
            self.color_range_state = lambda: {'mode': 'global', 'ranges': {}}
            self._volume_actor = object()
            created.append(self)

    monkeypatch.setattr(panel_vis_3d, 'ThreeDVisPanel', VolumePanel)
    monkeypatch.setattr(window.workbench, 'import_error', None)
    study = report(window)
    page.report = study
    page.show_field_preview(study['history'][0]['x_decision'])
    assert not created
    try:
        page.result_tabs.setCurrentIndex(2)
        from tests.python.gui_worker_support import _wait_for
        _wait_for(lambda: not page._volume_loading)
        assert len(created) == 1 and page._volume_ready
        renderer = created[0]
        assert set(renderer.set_fields.call_args.kwargs) == {
            'L_mm', 't_mm', 'dx', 'dy', 'dz', 'flow_dir'}
        page.result_tabs.setCurrentIndex(1)
        page.result_tabs.setCurrentIndex(2)
        renderer.set_fields.assert_called_once()

        # A field switch can lose the actor after the initial load succeeded.
        # Reopening must retry despite the cached flag, and reset it on failure.
        renderer._volume_actor = None
        assert page._volume_ready
        if failure == 'raised':
            renderer.set_fields.side_effect = RuntimeError('render failed')
        if update == 'new_design':
            page.show_field_preview(study['history'][0]['x_decision'])
        else:
            page.result_tabs.setCurrentIndex(1)
        page.result_tabs.setCurrentIndex(2)
        assert renderer.set_fields.call_count == 2
        assert len(created) == 1
        assert not page._volume_ready and renderer.isHidden()
        message = 'render failed' if failure == 'raised' else '未能生成三维体图'
        assert message in page.volume_placeholder.text()

        renderer.set_fields.side_effect = lambda **kwargs: setattr(renderer, '_volume_actor', object())
        page.result_tabs.setCurrentIndex(1)
        page.result_tabs.setCurrentIndex(2)
        assert renderer.set_fields.call_count == 3
        assert page._volume_ready and page.volume_ready()
        page.show_field_preview([1.])  # invalid new candidate
        assert page.volume_data is None and not page._volume_ready
        assert not page.result_tabs.isTabEnabled(2) and renderer.isHidden()

        page.show_pareto(study)
        assert page.volume_data is None and not page._volume_ready
        assert not page.result_tabs.isTabEnabled(2)
    finally:
        page.result_tabs.setCurrentIndex(0)
        page.volume_panel = None
        for widget in created:
            page.volume_host.layout().removeWidget(widget)
            widget.deleteLater()


def test_missing_or_mismatched_archive_keeps_current_design(window, tmp_path, monkeypatch):
    page = window.optimization
    from tm1.file_io.case_io import save_case
    study = report(window)
    case, batch = archive_candidate(window, study, tmp_path)
    page.report = study
    directory = tmp_path / study['history'][0]['directory']
    original = asdict(page.capture_case())
    page.show_pareto(study)
    pick_front(page)
    monkeypatch.setattr('tm1.preprocess.api.prepare_case',
                        lambda *args, **kwargs: pytest.fail('Missing archive caused new preparation'))
    for damage in ('missing', 'condition', 'flow', 'case_id', 'config', 'vector', 'speed'):
        changed = deepcopy(batch)
        changed_case = case
        if damage == 'missing': changed['conditions'][0]['case_file'] = 'missing.yaml'
        if damage == 'condition': changed['conditions'][0]['condition_id'] = 'other'
        if damage == 'flow': changed['conditions'][0]['mass_flow_A_kg_s'] *= 2
        if damage == 'case_id': changed['conditions'][0]['case_id'] = 'other'
        if damage in ('config', 'vector', 'speed'):
            from tm1.data_types.portable_data import mutable_data
            snapshot = mutable_data(case.config_snapshot)
            if damage == 'config': snapshot['df_mode'] = 'cfd_smooth'
            elif damage == 'vector': snapshot['zones']['config']['x_decision'][0] += .1
            else: snapshot['fluid_A']['u_mps'] *= 2
            changed_case = replace(case, config_snapshot=snapshot)
        save_case(changed_case, directory / 'condition_001/case.yaml')
        (directory / 'batch.json').write_text(json.dumps(changed))
        page.status.clear()
        page.load_button.click()
        _wait_for(lambda: '载入失败' in page.status.text())
        assert '载入失败' in window.dialogs.last_notice, damage
        expected_reason = dict(missing='No such file', condition='归档工况', flow='归档工况',
                               case_id='归档算例', config='归档算例', vector='归档算例', speed='归档入口速度')
        assert expected_reason[damage] in page.status.text(), page.status.text()
        assert expected_reason[damage] in window.dialogs.last_notice, window.dialogs.last_notice
        assert window._continuous_field_spec is None
        assert asdict(page.capture_case()) == original


@pytest.mark.parametrize('field,label,value', [
    (field, label, value)
    for field, label in [('le_L', 'Domain Length'), ('le_TinB', 'Inlet Temp B'),
                         ('le_PinB', 'Inlet Pressure B')]
    for value in ['', 'oops', 'nan', 'inf']
    if value or field != 'le_PinB'  # Optional pressure blank retains its default.
])
def test_bad_case_input_cannot_launch(window, field, label, value, monkeypatch, tmp_path):
    page = window.optimization
    from unittest.mock import Mock
    page.capture_case()  # Establish that only this test's edit is invalid.
    getattr(window, field).setText(value)
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    factory = Mock(side_effect=RuntimeError('invalid input launched'))
    monkeypatch.setattr(window.worker_link, 'submit_job', factory)
    page.start()
    factory.assert_not_called()
    assert '启动失败' in page.status.text()
    assert label in page.status.text()
    assert '启动失败' in window.dialogs.last_notice and label in window.dialogs.last_notice
    assert page.is_idle() and page.start_button.isEnabled()


@pytest.mark.parametrize('side', ['A', 'B'])
def test_blank_optional_pressure_keeps_default(window, side):
    page = window.optimization
    widget = getattr(window, f'le_Pin{side}')
    widget.setText('')
    cfg = page.capture_case()
    assert getattr(cfg, f'fluid_{side}').P_in_Pa == 101325.0
    assert widget.text() == ''


@pytest.mark.parametrize('imported', [False, True])
def test_imported_flows_defer_speed_validation_to_worker(window, monkeypatch, tmp_path, imported):
    page = window.optimization
    from unittest.mock import Mock
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText('0.001')  # Outside the active experimental velocity window.
    page.conditions = [condition()] if imported else None
    factory = Mock(side_effect=RuntimeError('reached worker construction'))
    monkeypatch.setattr(window.worker_link, 'submit_job', factory)
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    page.start()
    if imported:
        factory.assert_called_once()
        assert 'reached worker construction' in page.status.text()
    else:
        factory.assert_not_called()
        assert '启动失败' in page.status.text()


@pytest.mark.parametrize('failure', ['primary_error', 'stale_cancel', 'missing_cancel', 'stale_without_note'])
def test_worker_checkpoint_error_keeps_cause_and_rejects_stale_results(
        window, tmp_path, monkeypatch, failure, route_callbacks):
    page = window.optimization
    from pathlib import Path
    from tm1.run_control.cancellation import CancelledError
    from tm1.applications.optimization import multi_condition_optimizer as native
    from tests.python.gui_worker_support import _wait_for
    previous = report(window)
    page.report = deepcopy(previous)
    page.conditions = [condition()]
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path)
    paths = []
    stale = report(window, status='running')
    def fail(*args, **kwargs):
        directory = Path(kwargs['output_dir'])
        directory.mkdir()
        kwargs['on_output_created'](directory)
        paths.append(directory)
        if failure.startswith('stale'):
            (directory/'optimization.json').write_text(json.dumps(stale))
        error = (RuntimeError('original solver failure') if failure == 'primary_error'
                 else CancelledError('original cancellation'))
        if failure != 'stale_without_note':
            error.add_note("Could not save checkpoint: OSError('checkpoint write failed')")
        raise error
    monkeypatch.setattr(native, 'run_multi_condition_optimization', fail)
    page.start()
    _wait_for(page.is_idle)
    assert page.kpi_gen.text() == 'ERROR'
    text = page.status.text()
    assert str(paths[0]) in text
    if failure == 'stale_without_note':
        assert 'cancelled' in text
    else:
        assert ('original solver failure' if failure == 'primary_error' else 'original cancellation') in text
        assert 'checkpoint write failed' in text
    assert page.report == previous
    if failure.startswith('stale'):
        assert json.loads((paths[0]/'optimization.json').read_text())['status'] == 'running'
    else:
        assert not (paths[0]/'optimization.json').exists()


def test_mass_requirements_import_and_current_condition_reset(window, tmp_path, monkeypatch):
    page = window.optimization
    from PySide6.QtWidgets import QFileDialog
    from tests.python.test_mass_design import requirements
    payload = dict(conditions=[condition()], mass_requirements=dict(
        requirements(('one',)), allow_nu_re_extrapolation=True))
    payload['mass_requirements']['conditions']['one'].update(T_out_B_min_K=310., P_out_A_min_Pa=1e5)
    path = tmp_path / 'requirements.json'
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(path), ''))
    page.import_conditions()
    assert page.method.currentData() == 'qlognei'
    assert page.mass_requirements == payload['mass_requirements']
    assert page._objective_val.text() == '逐项达标'
    assert 'Nu-Re' in page.eval_preview.text()
    assert '芯体质量最小' in page.eval_preview.text()
    page.use_current_condition()
    assert page.mass_requirements is None
    assert page.method.currentData() == 'qlognehvi'


def test_mass_study_reads_live_axes_and_terminal_evidence_from_separate_directories(window, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel, QScrollArea
    from tm1.applications.gui.ui import design_peek
    from tm1.applications.gui.ui.symbols import rng, val_unit
    from tm1.applications.optimization.multi_condition import _optimization_acceptance
    from tm1.data_types.portable_data import mutable_data
    from tm1.file_io.result_io import save_result
    from tm1.file_io.text_file import write_json
    from tm1.postprocess.api import evaluate_qualification
    from tests.python.postprocess_tm1.test_claims import _qualified_2d_true_h
    from tests.python.postprocess_tm1.test_qualification import required_metrics
    from tests.python.test_mass_design import requirements

    page = window.optimization
    window.combo_dim.setCurrentIndex(0)
    ids = ('hot_full_load_500K_case_A', 'cold_part_load_T<400K_case_B_at_minimum_recirculation_flow')
    page.conditions = [condition(name) for name in ids]
    page.mass_requirements = dict(requirements(ids), allow_nu_re_extrapolation=True)
    page.method.setCurrentIndex(page.method.findData('sobol'))
    monkeypatch.setattr(panel, 'optimization_output_dir', lambda: tmp_path / 'study')
    job = controlled_job(window, monkeypatch)
    page.start()
    store = window.worker_link.store / job.key
    store.mkdir(parents=True)
    writer = job_input.LiveReports(store, lambda kind, data: job.event(kind, **data))
    study = report(window, status='running')
    study['conditions'] = [dict(study['conditions'][0], condition_id=name) for name in ids]
    study.update(method='sobol', stage='evaluation', mass_requirements=page.mass_requirements, n_feasible=1)
    row, = study['history']
    row.update(feasible=True, objectives=dict(core_mass_kg=.25, heat_shortfall=-.5,
                                              pressure_excess_A=-.2, pressure_excess_B=-.4))
    writer(dict(report=study, elapsed_s=1., eta_s=None, conditions=[]))
    _wait_for(lambda: page._last_drawn == 1)
    axis = page.pareto_canvas.figure.axes[0]
    assert '芯体质量' in axis.get_ylabel() and '约束残差' in axis.get_xlabel()
    assert (page.pareto_view._points[0].x, page.pareto_view._points[0].y) == (-20., .25)
    assert page.report['history'][0]['batch'] == {'status': 'not_read_live'}

    design = job.directory / row['directory']
    design.mkdir(parents=True)
    field = _qualified_2d_true_h()
    metadata = mutable_data(field.metadata)
    metadata['applicability_evidence']['final'][0].update(minimum=(85., (0,)), low=1)
    field = replace(field, metadata=metadata)
    save_result(field, design / 'results.h5')
    qualification = evaluate_qualification(field, required_metrics(2))
    acceptance = _optimization_acceptance(field, qualification, allow_nu_re_extrapolation=True)
    write_json(design / 'batch.json', dict(status='completed', conditions=[dict(
        condition_id=name, status='completed', result_file='results.h5', qualification=qualification,
        acceptance=acceptance, mass_flow_A_kg_s=.003, mass_flow_B_kg_s=.015) for name in ids]))
    study.update(stage='finished', status='completed')
    path = job.directory / 'optimization.json'
    write_json(path, study)
    job.terminal('completed', outputs=dict(report=str(path)))
    assert page.last_output_dir == job.directory and not job.directory.is_relative_to(store)
    axis = page.pareto_canvas.figure.axes[0]
    assert '芯体质量' in axis.get_ylabel() and '约束残差' in axis.get_xlabel()
    assert (page.pareto_view._points[0].x, page.pareto_view._points[0].y) == (-20., .25)
    claims = page.report['history'][0]['batch']['conditions'][0]['claims']
    assert claims['design']['status'] == 'rejected'
    assert claims['study']['accepted'] and claims['study']['strict_passed'] is False
    assert [(r['group'], r['study_exception']) for r in claims['ranges']] == [('inlet', False), ('final', True)]
    for evidence, minimum in zip(claims['ranges'], (100., 85.), strict=True):
        assert [evidence[key] for key in ('observed_min', 'allowed_min', 'allowed_max')] == pytest.approx(
            [minimum, 90., 220.], abs=1e-12, rel=0)
    make_label = design_peek._make_label
    def wide_label(*args, **kwargs):
        label = make_label(*args, **kwargs)
        font = label.font()
        font.setStretch(115)
        label.setFont(font)
        return label
    monkeypatch.setattr(design_peek, '_make_label', wide_label)
    window.workbench.switch_tab('pareto')
    page.select_design(0)
    selected = page.selected_panel
    wide_range = rng('0.300', '0.600', 'mm')
    # The selected row uses the heavier font. It has the widest real formats: a four-digit ID
    # inside the evaluation budget, a four-decimal primary value, and a long signed percentage.
    wide_front = (design_peek.FrontListItem(1855, .3, '1.2345', val_unit('+123.456', '%')),
                  design_peek.FrontListItem(1024, .35, '0.1234', val_unit('-20.00', '%')))
    spec_rows = tuple(replace(row, value=wide_range) if row.label.startswith('壁厚') else row
                      for row in selected._data.spec_rows)
    selected.set_data(replace(selected._data, index=1855, spec_rows=spec_rows,
                              front_items=(*selected._data.front_items, *wide_front)))
    scroll, = [s for s in window.inspector_drawer.findChildren(QScrollArea) if s.isAncestorOf(selected)]
    original_size = window.size()
    window.show()
    try:
        for width in (1442, 1280):
            window.resize(width, 900)
            QApplication.processEvents()
            sections = [selected.layout().itemAt(i).widget() for i in range(selected.layout().count())]
            front = [row.findChildren(QLabel) for row in selected.findChildren(design_peek._FrontRow)]
            assert selected.width() <= scroll.viewport().width(), (
                [item.minimumSizeHint().width() for item in sections],
                [(label.text(), label.sizeHint().width()) for row in front for label in row])
            labels = [item for item in selected.findChildren(QLabel) if item.isVisible()]
            names = [label for label in labels if label.text() in ids]
            assert {label.text() for label in names} == set(ids)
            assert all(label.wordWrap() and label.textFormat() == Qt.TextFormat.PlainText for label in names)
            assert all(label.toolTip() == label.accessibleName() == label.text() for label in names)
            long_name, = [label for label in names if label.text() == ids[1]]
            assert long_name.fontMetrics().horizontalAdvance(ids[1]) > long_name.width()
            assert long_name.height() >= long_name.heightForWidth(long_name.width()) > long_name.fontMetrics().height()
            heading, = [label for label in labels if label.text().startswith('质量流量')]
            assert '[kg/s]' in heading.text() and heading.height() >= heading.heightForWidth(heading.width()) > 0
            assert [[label.text() for label in row] for row in front][1:] == [
                ['#1855', '1.2345', val_unit('+123.456', '%')], ['#1024', '0.1234', val_unit('-20.00', '%')]]
            assert front[1][0].font().weight() > front[2][0].font().weight()
            spec_value, = [label for label in labels if label.text() == wide_range]
            for column in zip(*front):
                assert len({label.width() for label in column}) == 1
            for label in (spec_value, *(label for row in front for label in row)):
                assert label.font().stretch() == 115
                assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()
            evidence = [label for label in labels if '严格资格未通过' in label.text()]
            assert len(evidence) == 2
            assert all(label.font().stretch() == 115 for label in (*names, *evidence))
            for label in evidence:
                assert 'A 0.0030 · B 0.0150' in label.text() and '设计资格：不合格' in label.text()
                assert '实际 85–200；允许 90–220' in label.text()
                assert label.wordWrap() and label.height() >= label.heightForWidth(label.width()) > 42
    finally:
        window.resize(original_size)
        window.hide()


@pytest.mark.parametrize(('feasible', 'attained'), [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize('allow_extrapolation', [False, True])
@pytest.mark.parametrize('outlet_limit', [False, True])
def test_mass_result_display_and_exports_keep_feasibility(window, tmp_path, feasible, attained, allow_extrapolation, outlet_limit):
    page = window.optimization
    import csv
    from tm1.applications.optimization.pareto_io import export_pareto_data
    from tm1.applications.optimization.export_ntop_csv import export_study_design
    from tests.python.test_mass_design import requirements
    study = report(window)
    study.update(method='qlognei', mass_requirements=dict(requirements(('one',)),
                 allow_nu_re_extrapolation=allow_extrapolation),
                 n_feasible=int(feasible), pareto_indices=[0] if feasible else [])
    row = study['history'][0]
    row.update(feasible=feasible, objectives=dict(core_mass_kg=.25,
        heat_shortfall=-.1 if feasible else .1, pressure_excess_A=-.2, pressure_excess_B=-.3),
        constraint_checks={'one': dict(Q_W=110. if feasible else 90., dP_A_Pa=8., dP_B_Pa=14.,
            residuals=[-.1 if feasible else .1, -.2, -.3], feasible=feasible)})
    if outlet_limit:
        study['mass_requirements']['conditions']['one']['T_out_B_min_K'] = 310.
        row['objectives'].update(heat_shortfall=-.1,
            outlet_temperature_shortfall_B=-.05 if feasible else .05)
        row['constraint_checks']['one'].update(Q_W=110., T_out_B_K=325.5 if feasible else 294.5,
            residuals=[-.1, -.2, -.3, -.05 if feasible else .05])
    if attained:
        study.update(stop_reason='mass_lower_bound', mass_lower_bound=dict(
            mass_kg=.25, geometry_model='tpms_geometry', x_decision=row['x_decision']))
    page.report = study
    assert page.show_pareto(study) is None
    assert page.pareto_ready()
    assert 'pareto' in [key for _, key in window.result_export.available_figure_entries()]
    if not feasible:
        from matplotlib.backend_bases import MouseEvent
        canvas = page.pareto_view.canvas
        ax = canvas.figure.axes[0]
        pt = page.pareto_view._points[0]
        px, py = ax.transData.transform((pt.x, pt.y))
        canvas.callbacks.process('button_press_event', MouseEvent('button_press_event', canvas, px, py, button=1))
        assert page.selected_index == 0
        assert not page.load_button.isEnabled()
        assert not page.export_geometry_button.isEnabled()
    assert '芯体质量' in page.pareto_canvas.figure.axes[0].get_ylabel()
    assert '[kg]' in page.pareto_canvas.figure.axes[0].get_ylabel()
    assert ('允许 Nu-Re 外推' in page.pareto_canvas.figure.axes[0].get_title(loc='right')) == allow_extrapolation
    assert ('Nu-Re' in page.kpi_q_caption.text()) == allow_extrapolation
    assert ('Nu-Re' in panel._termination_label(study)) == allow_extrapolation
    assert ('达到模型质量下界' in panel._termination_label(study)) == attained
    assert page.kpi_dp.text() == str(int(feasible))
    path = tmp_path / 'results.csv'
    export_pareto_data(study, path)
    with path.open(encoding='utf-8-sig') as stream:
        exported = list(csv.DictReader(stream))
    assert exported[0]['feasible'] == str(feasible)
    assert float(exported[0]['core_mass_kg']) == .25
    assert json.loads(exported[0]['mass_requirements']) == study['mass_requirements']
    if outlet_limit:
        assert float(exported[0]['outlet_temperature_shortfall_B']) == (-.05 if feasible else .05)
    if attained:
        assert json.loads(exported[0]['mass_lower_bound']) == study['mass_lower_bound']
        assert exported[0]['stop_reason'] == 'mass_lower_bound'
    if feasible:
        exported = export_study_design(study, 0, str(tmp_path / 'geometry'), (3, 3, 3))
        assert exported['source']['mass_requirements'] == study['mass_requirements']
        assert exported['source']['constraint_checks'] == row['constraint_checks']
        if attained:
            assert exported['source']['mass_lower_bound'] == study['mass_lower_bound']
            assert exported['source']['stop_reason'] == 'mass_lower_bound'
    else:
        study['pareto_indices'] = [0]
        with pytest.raises(ValueError, match='constraints'):
            export_study_design(study, 0, str(tmp_path / 'invalid'), (3, 3, 3))



def test_equal_cell_bounds_keep_thickness_controls_active(window):
    page = window.optimization
    page.bounds['L_min'].setValue(7.)
    page.bounds['L_max'].setValue(7.)
    assert page.field_spec()['L_bounds'] == [7., 7.]
    assert '27 个变量' in page.field_layout.text()
