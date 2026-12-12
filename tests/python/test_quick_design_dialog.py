"""Check visible Quick Design controls and workbook export."""
from types import SimpleNamespace

import pytest

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QWidget

from tm1.applications.gui.ui.quick_design_panel import QuickDesignPage
from tm1.run_control.module_ports import RunControl
from tests.python.gui_worker_support import InProcessJobs, _wait_for


@pytest.fixture
def make_page(tmp_path):
    window = QWidget()
    window.run_control = RunControl()
    window._close_pending = False
    window.case_files = SimpleNamespace(store=SimpleNamespace(base_dir=tmp_path))
    # The page submits through this link. The real handler runs in a thread of the test process.
    window.worker_link = InProcessJobs()
    pages = []

    def make(mode='auto'):
        page = QuickDesignPage(window)
        page.le_qd_file.setText('spec.xlsx')
        page.mode_selector.set_value(mode)
        pages.append(page)
        return page

    yield make

    for page in pages:
        if not page.is_idle():
            page.cancel()
            _wait_for(page.is_idle)
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize('mode,arrangement,properties', [
    ('auto', 'counter', 'mean'), ('fixed', 'cross', 'const'),
])
def test_display_labels_do_not_change_backend_values(make_page, mode, arrangement, properties, monkeypatch):
    monkeypatch.setattr('tm1.applications.gui.ui.quick_design_panel.TRAIN_T_NODES', (.3000004, .6))
    page = make_page()
    page.mode_selector.set_value(mode)
    page.arrangement_selector.set_value(arrangement)
    page.prop_model_selector.set_value(properties)
    for selector in (page.mode_selector, page.arrangement_selector, page.prop_model_selector):
        selector.set_label(selector.current_index(), '修改后的显示名称')
    params = page._gather_inputs()
    assert (params['mode'], params['arrangement'], params['prop_model']) == (
        mode, arrangement, properties)
    if mode == 'auto':
        assert params['nodes']['t'] == [.3000004, .6]
    assert page.le_qd_l.isVisibleTo(page._input_drawer_body) == (mode == 'auto')
    assert page.le_qd_cell_l.isVisibleTo(page._input_drawer_body) == (mode == 'fixed')


@pytest.mark.parametrize('alias', [False, True])
def test_export_preserves_accepted_input_after_file_draft_changes(make_page, tmp_path, monkeypatch, alias):
    from openpyxl import load_workbook
    from PySide6.QtWidgets import QFileDialog, QPushButton
    from tm1.applications.design.cases import load_cases
    from tm1.applications.design.sizing import Design
    from tests.python.design.test_cases import _make_xlsx

    source = tmp_path / 'input.xlsx'
    _make_xlsx(source)
    previous = source.read_bytes()
    target = source
    if alias:
        target = tmp_path / 'input-alias.xlsx'
        try:
            target.symlink_to(source)
        except OSError:
            pytest.skip('symlinks unavailable')
    calls = []

    def candidate(cases, *args, **kwargs):
        calls.append(len(cases))
        return Design(True, topo='Diamond', l=7., t=.5, V=.001)

    import importlib

    # Import workflow before the patch so select keeps the real size_fixed_cell binding.
    importlib.import_module('tm1.applications.design.workflow')
    monkeypatch.setattr('tm1.applications.design.sizing.size_fixed_cell', candidate)
    # Actual buttons, route handler, input loader and XLSX writer; only numerical
    # sizing and the headless file chooser's selected path are substituted.
    page = make_page()
    assert not page._qd_export_btn.isEnabled()
    page.le_qd_file.setText(str(source))
    page.mode_selector.set_value('fixed')
    page._qd_run_btn.click()
    _wait_for(page.is_idle)
    assert page._qd_export_btn.isEnabled()
    assert calls == [2]
    assert page.last_result['params']['file'] == str(source)
    page.le_qd_file.setText(str(tmp_path / 'next-input.xlsx'))
    assert page.last_result['case_limits'] == [
        dict(case=1, dPlim_h=.075, dPlim_c=.05), dict(case=2, dPlim_h=.07, dPlim_c=.05)]
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(target), ''))
    export = next(b for b in page.findChildren(QPushButton) if b.text() == '导出 xlsx')
    export.click()
    assert page._qd_status.text() == '导出失败: 导出文件不能覆盖输入算例文件'
    assert page._action_notice is not None and '输入算例文件' in page._action_notice.detail
    assert source.read_bytes() == previous
    assert len(load_cases(str(source))) == 2
    if alias:
        assert target.is_symlink()
    target = tmp_path / 'report.xlsx'
    export.click()
    assert '已导出' in page._qd_status.text()
    workbook = load_workbook(target, read_only=True)
    try:
        assert workbook.sheetnames == ['构型汇总', '算例明细']
        cells = list(workbook['构型汇总'].values)
        row = dict(zip(cells[0], cells[1]))
        assert row['拓扑'] == 'Diamond' and row['l_mm'] == 7.
    finally:
        workbook.close()
    assert source.read_bytes() == previous


@pytest.fixture
def screened_design(make_page, monkeypatch, tmp_path):
    from tm1.applications.design import sizing, workflow  # Initialize the route before replacing sizing.

    source = tmp_path / "conditions.csv"
    source.write_text(
        "case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n"
        "7,air,430,150,0.4,water,305,200,0.11,12,0.05,0.08\n", encoding="utf-8")
    design = sizing.Design(True, topo="Gyroid", l=7., t=.6, s=.7, Lx=1.1, V=.539, weight=80.)
    monkeypatch.setattr(sizing, "size_fixed_cell", lambda *args, **kwargs: design)
    page = make_page("fixed")
    page.le_qd_file.setText(str(source))
    page._qd_run_btn.click()
    _wait_for(page.is_idle)
    monkeypatch.setattr(workflow, "run_design", lambda *a, **kw: pytest.fail("Unexpected second sizing run"))
    return page, design, source


@pytest.mark.parametrize("track", ["formal", "exploration", "pending_fine_check"])
def test_verify_saved_inputs_display_and_export(screened_design, monkeypatch, tmp_path, track):
    import threading
    from openpyxl import load_workbook
    from PySide6.QtWidgets import QFileDialog
    from tm1.applications.design import verify_3d
    from tm1.applications.records import read_record

    page, design, source = screened_design
    original = page.last_result["record_path"]
    source.write_text("changed after screening", encoding="utf-8")
    page.le_qd_span.setText("25")
    fine_enabled = track != "pending_fine_check"
    calls = []

    def verified(rows, cases, **options):
        calls.append((rows, cases, options, threading.get_ident()))
        condition = dict(case=7, metrics=dict(Q_hot_W=12500., dP_hot_frac=.035,
                                              T_out_hot_K=357.858, T_out_cold_K=392.182),
                         constraints=dict(passed=True))
        fine = dict(case=7, metrics=dict(Q_hot_W=12400., dP_hot_frac=.036,
                                         T_out_hot_K=357.688, T_out_cold_K=392.351),
                    constraints=dict(passed=True, thermal=dict(kind="duty", margin_norm=1/30),
                                     dP_hot=dict(margin_norm=.28)), artifacts={"result": "fine.h5"})
        entry = dict(config_id="Gyroid_l7_t0.6", rank_3d=1, screening_rank=1,
                     approx=dict(percase=[dict(case=7, Q_W=12100., dP_hot_frac=.03)]),
                     coarse_conditions=[condition], fine_conditions=[fine] if fine_enabled else [],
                     fine_check_status="passed_" + track if fine_enabled else "skipped",
                     coarse_summary=dict(constraints_passed=True, unapproved_rejects=[]), fine_flip_reasons=[])
        exceptions = ["low_re_corners", "air_geometry_transfer"] if track == "exploration" else []
        recommended = dict(rank_3d=1, exceptions_used=exceptions,
                           low_re_heat_share_max=dict(A=0., B=.0165338)) if fine_enabled else None
        return dict(format="quick_design_verify_3d_v1", candidates=[entry], recommendation_track=track,
                    recommended_config_id=entry["config_id"] if fine_enabled else None, recommended=recommended,
                    recommendation_label_zh=verify_3d.RECOMMENDATION_LABELS_ZH[track],
                    accuracy_statement=verify_3d.PER_SIDE_ACCURACY_STATEMENT,
                    policy=dict(top_k=1, fine_check=fine_enabled))

    monkeypatch.setattr(verify_3d, "verify_candidates_3d", verified)
    panel = page.verification_panel
    panel.fine.setChecked(fine_enabled)
    panel.verify.click()
    _wait_for(page.is_idle)
    (rows, cases, options, thread), = calls
    assert thread != threading.get_ident() and rows == [design]
    assert (cases[0].case, cases[0].mdot_h, cases[0].mdot_c, cases[0].Q) == (7, .4, .11, 12000.)
    assert options["fine_check"] is fine_enabled and options["artifact_dir"].name == "fields"
    assert panel.condition.currentData() == 7
    assert [cell.text() for cell in panel.cells[0]] == (
        ["12.1", "12.5", "12.4", "3.33"] if fine_enabled else ["12.1", "12.5", "—", "—"])
    assert [cell.text() for cell in panel.cells[3][1:3]] == ["357.86", "357.69" if fine_enabled else "—"]
    assert [cell.text() for cell in panel.cells[4][1:3]] == ["392.18", "392.35" if fine_enabled else "—"]
    assert "尚未建立10%实物验收" in panel.accuracy.text()
    if track == "formal":
        assert panel.label.text() == "正式推荐" and "800" not in panel.label.styleSheet()
    elif track == "exploration":
        assert "探索推荐" in panel.label.text() and "800" in panel.label.styleSheet()
        assert "低 Re 死角" in panel.details.text()
        assert "ASSUMP-AIR-SF-GEOM-TRANSFER" in panel.details.text()
        assert "换热器与试件的 sF 比值不随胞元几何变化" in panel.details.text()
        assert "热侧 A 0.00%，冷侧 B 1.65%" in panel.details.text()
    else:
        assert panel.label.text() == page._status_short == "待核"
    assert "verification_3d" not in read_record(original)["body"]
    assert read_record(page.last_result["record_path"])["body"]["verification_3d"]["recommendation_track"] == track
    target = tmp_path / "report.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    page._qd_export_btn.click()
    wb = load_workbook(target, read_only=True, data_only=True)
    try:
        header, row = list(wb["3D 复核对照"].values)
        assert row[header.index("近似热侧Q_kW")] == 12.1
        assert row[header.index("总推荐轨道")] == track
    finally:
        wb.close()
    if not fine_enabled:
        panel.set_result(page.last_result["verification_3d"], None)
        assert panel.label.text() == "未进入本次复核范围"
        assert panel.comparison.isHidden() and not panel.load.isEnabled()
        assert page._status_short == "待核"
    panel.fine.toggle()
    assert page.last_result["verification_3d"] is None and not panel.load.isEnabled()
    assert not panel.label.styleSheet() and not panel.details.text()
    if track == "exploration":
        assert panel.label.text() == "待核"


@pytest.mark.parametrize("terminal", ["cancel", "error"])
def test_verification_stop_keeps_screening_and_restores_controls(screened_design, monkeypatch, terminal):
    from pathlib import Path
    from threading import Event
    from PySide6.QtWidgets import QPushButton
    from tm1.applications.design import verify_3d

    page, design, _ = screened_design
    path = Path(page.last_result["record_path"])
    original = path.read_bytes()
    entered, release = Event(), Event()

    def wait_for_action(*args, control, **kwargs):
        entered.set()
        assert release.wait(5)
        control.check_cancelled()
        raise RuntimeError("复核工况读取失败")

    monkeypatch.setattr(verify_3d, "verify_candidates_3d", wait_for_action)
    panel = page.verification_panel
    import_button = next(button for button in page._input_drawer_body.findChildren(QPushButton)
                         if button.text() == "从当前算例导入工况")
    panel.verify.click()
    try:
        _wait_for(entered.is_set)
        assert not import_button.isEnabled() and not panel.verify.isEnabled()
        assert page._qd_cancel_btn.isEnabled()
        if terminal == "cancel":
            page._qd_cancel_btn.click()
    finally:
        release.set()
    _wait_for(page.is_idle)
    message = page._qd_status.text()
    if terminal == "cancel":
        assert "复核已取消" in message and "已保留初筛结果" in message
    else:
        assert "复核工况读取失败" in message and "已保留完整初筛结果" in message
    assert path.read_bytes() == original and page.last_result["record_path"] == str(path)
    assert page.last_result["all"] == [design] and not page.last_result["partial"]
    assert page.last_result["verification_3d"] is None and not panel.load.isEnabled()
    assert not list(path.parent.parent.glob("verify-*/quick_design.json"))
    assert import_button.isEnabled() and panel.verify.isEnabled() and page._qd_export_btn.isEnabled()
    assert not page._qd_cancel_btn.isEnabled()


def test_r3_01_gui_drag_model_before_screening_and_readonly_verification_panel(make_page, monkeypatch, tmp_path):
    """GUI selects drag model before screening; verification panel shows it read-only and reuses it."""
    from PySide6.QtWidgets import QComboBox, QLabel
    from tm1.applications.design import sizing, verify_3d
    from tm1.preprocess.quick_design import candidate_drag_basis, resolve_study_drag_basis
    from tm1.applications.records import read_record

    source = tmp_path / "r3_01_cases.csv"
    source.write_text(
        "case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,Q_kW,dPlim_h,dPlim_c\n"
        "1,air,400,150,0.4,water,305,200,0.2,12,0.10,0.10\n",
        encoding="utf-8",
    )

    seen_verify_df_modes: list[str] = []

    def _fake_verify(rows, cases, **options):
        seen_verify_df_modes.append(options["df_mode"])
        condition = dict(
            case=1,
            metrics=dict(Q_hot_W=12100.0, dP_hot_frac=0.04, T_out_hot_K=370.0, T_out_cold_K=319.0),
            constraints=dict(passed=True),
        )
        entry = dict(
            config_id=f"{rows[0].topo}_l{rows[0].l:g}_t{rows[0].t:g}",
            rank_3d=1, screening_rank=1,
            approx=dict(percase=[dict(case=1, Q_W=12000.0, dP_hot_frac=0.04)]),
            coarse_conditions=[condition], fine_conditions=[],
            fine_check_status="skipped",
            coarse_summary=dict(constraints_passed=True, unapproved_rejects=[]),
            fine_flip_reasons=[],
        )
        return dict(
            format="quick_design_verify_3d_v1",
            candidates=[entry],
            recommendation_track="pending_fine_check",
            recommended_config_id=None,
            recommended=None,
            recommendation_label_zh=verify_3d.RECOMMENDATION_LABELS_ZH["pending_fine_check"],
            accuracy_statement=verify_3d.PER_SIDE_ACCURACY_STATEMENT,
            policy=dict(top_k=1, fine_check=False, df_mode=options["df_mode"]),
        )

    def _fast_size(cases, topo, l, t, arrangement, *, df_mode="cfd_smooth", **kwargs):
        d = sizing.Design(True, topo=topo, l=l, t=t, s=0.5, Lx=0.5, V=0.125, weight=40.0)
        d.drag_basis = candidate_drag_basis(cases, topo, l, t, resolve_study_drag_basis(cases, [(topo, l, t)], df_mode=df_mode))
        return d

    monkeypatch.setattr(sizing, "size_fixed_cell", _fast_size)
    monkeypatch.setattr(verify_3d, "verify_candidates_3d", _fake_verify)

    page = make_page("fixed")
    panel = page.verification_panel
    assert page.df_mode_selector.current_value() == "cfd_smooth"
    assert isinstance(panel.drag, QLabel) and not isinstance(panel.drag, QComboBox)

    page.le_qd_file.setText(str(source))
    page.prop_model_selector.set_value("const")
    page.combo_qd_cell_topo.setCurrentText("Gyroid")
    page.le_qd_cell_l.setText("7.0")
    page.le_qd_cell_t.setText("0.6")
    page.le_qd_span.setText("1000")
    page.le_qd_length.setText("1000")
    panel.fine.setChecked(False)

    # 1. Experimental screening on calibrated Gyroid 7/0.6 -> read-only panel shows 实验标定 and submits experimental.
    page.df_mode_selector.set_value("experimental")
    page._qd_run_btn.click()
    _wait_for(page.is_idle, timeout=30)
    assert page.last_result["feasible"]
    assert page.last_result["screening_df_mode"] == "experimental"
    rec_exp = read_record(page.last_result["record_path"])["body"]
    assert rec_exp["inputs"]["options"]["df_mode"] == "experimental"
    assert rec_exp["rows"][0]["drag_basis"]["effective_df_mode"] == "experimental"
    assert panel.drag.text() == "实验标定"
    assert panel.options()["df_mode"] == "experimental"
    panel.verify.click()
    _wait_for(page.is_idle, timeout=30)
    assert seen_verify_df_modes[-1] == "experimental"

    # 2. Smooth screening -> read-only panel shows CFD 光滑壁面 and submits cfd_smooth.
    page.df_mode_selector.set_value("cfd_smooth")
    page._qd_run_btn.click()
    _wait_for(page.is_idle, timeout=30)
    assert page.last_result["screening_df_mode"] == "cfd_smooth"
    assert panel.drag.text() == "CFD 光滑壁面"
    assert panel.options()["df_mode"] == "cfd_smooth"
    panel.verify.click()
    _wait_for(page.is_idle, timeout=30)
    assert seen_verify_df_modes[-1] == "cfd_smooth"

    # 3. Diamond air outside the specimen table stays smooth.
    page.df_mode_selector.set_value("experimental")
    page.combo_qd_cell_topo.setCurrentText("Diamond")
    page.le_qd_cell_l.setText("5.0")
    page.le_qd_cell_t.setText("0.4")
    page._qd_run_btn.click()
    _wait_for(page.is_idle, timeout=30)
    assert page.last_result["feasible"]
    assert page.last_result["screening_df_mode"] == "cfd_smooth"
    assert panel.drag.text() == "CFD 光滑壁面（初筛保持光滑）"
    assert panel.options()["df_mode"] == "cfd_smooth"
    panel.verify.click()
    _wait_for(page.is_idle, timeout=30)
    assert seen_verify_df_modes == ["experimental", "cfd_smooth", "cfd_smooth"]

