from __future__ import annotations

from dataclasses import replace
import json, tempfile
from pathlib import Path
import numpy as np
import pytest

from tm1.applications.gui.ui.shell.window_config import config_from_window
from tm1.data_types.compute_config import (
    ComputeConfig, ExtrapPolicy, FeatureFlags, FluidConfig, GeometryConfig, PartialBCConfig, SolverConfig, ZoneInputConfig,
)
from tests.python.support.window_stubs import _StubCheckBox, _StubComboBox, _StubLineEdit, _StubWindow

def _from_tmp_json(src: ComputeConfig | dict) -> ComputeConfig:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'cfg.json'
        if isinstance(src, ComputeConfig):
            src.to_json(str(path))
        else:
            path.write_text(json.dumps(src), encoding='utf-8')
        return ComputeConfig.from_json(str(path))

def _attach_pipe(window, side: str, label: str, idx: int, ctr: str, w: str,
                 *, z_ctr: str | None = None, z_w: str | None = None, z_hidden: bool = False):
    setattr(window, f'combo_dir{side}', _StubComboBox(label, index=idx))
    for k, val in (('in_ctr', ctr), ('in_w', w), ('out_ctr', ctr), ('out_w', w)):
        setattr(window, f'le_pipe{side}_{k}', _StubLineEdit(val))
    if z_ctr is not None:
        for k, val in (('in_z_ctr', z_ctr), ('in_z_w', z_w), ('out_z_ctr', z_ctr), ('out_z_w', z_w)):
            setattr(window, f'le_pipe{side}_{k}', _StubLineEdit(val, hidden=z_hidden))

def _window_3d_no_lz():
    w = _StubWindow(Nz='5')
    if hasattr(w, 'le_Lz'): del w.le_Lz
    return w

def test_default_compute_config_is_2d():
    cfg = ComputeConfig()
    assert (cfg.solver.Nz, cfg.is_3d, cfg.fluid_A.type, cfg.geometry.tpms) == (1, False, 'air', 'Gyroid')

def test_is_3d_triggers_at_nz_2():
    cfg = ComputeConfig()
    for nz, expected in ((1, False), (2, True), (20, True)):
        cfg.solver.Nz = nz
        assert cfg.is_3d is expected

def test_json_roundtrip_canonical():
    cfg2 = _from_tmp_json(ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=12.3, T_in_K=420.0, P_in_Pa=2e5),
        fluid_B=FluidConfig(type='water', u_mps=0.15, T_in_K=305.0, P_in_Pa=1.5e5),
        geometry=GeometryConfig(tpms='Diamond', L_cell_mm=8.0, t_wall_mm=0.5, k_s_W_mK=18.0, L_dom_m=0.20, H_dom_m=0.05, Lz_m=0.05),
        solver=SolverConfig(Nx=40, Ny=80, Nz=10, T_s_init_K=350.0),
    ))
    assert cfg2.fluid_A.u_mps == pytest.approx(12.3) and cfg2.fluid_B.type == 'water' and cfg2.geometry.tpms == 'Diamond'
    assert cfg2.geometry.Lz_m == pytest.approx(0.05) and cfg2.solver.Nz == 10 and cfg2.solver.T_s_init_K == pytest.approx(350.0) and cfg2.is_3d

@pytest.mark.parametrize('key', ['port_wall_refine', 'wall_refine_3d'])
@pytest.mark.parametrize('value', [True, False])
def test_removed_wall_refinement_flags_are_not_ignored(key, value):
    with pytest.raises(ValueError, match=rf'Wall refinement was removed\. Remove .*flags\.{key}'):
        ComputeConfig.from_dict({'flags': {key: value}})

def test_json_legacy_shanghai_baseline_layout():
    cfg = _from_tmp_json({'_meta': {'case_name': 'unit test'},
                          'geometry': {'tpms': 'Gyroid', 'L_cell_mm': 7.0, 't_wall_mm': 0.6, 'k_s_W_mK': 16.0},
                          'domain': {'L_dom_m': 0.182, 'H_dom_m': 0.042, 'Lz_m': 0.042}})
    assert cfg.geometry.tpms == 'Gyroid' and cfg.fluid_A.type == 'air' and cfg.geometry.L_cell_mm == pytest.approx(7.0)
    assert cfg.geometry.L_dom_m == pytest.approx(0.182) and cfg.geometry.Lz_m == pytest.approx(0.042)

def test_repo_shanghai_baseline_loads():
    cfg = ComputeConfig.from_json(Path(__file__).resolve().parents[3] / 'src' / 'tm1' / 'model_configs' / 'shanghai_baseline.json')
    assert cfg.geometry.tpms == 'Gyroid' and cfg.geometry.L_cell_mm == pytest.approx(7.0) and cfg.geometry.L_dom_m == pytest.approx(0.182)

def test_config_from_window_full_smoke():
    cfg = config_from_window(_StubWindow(
        tpms='Diamond', Lcell='8.0', t='0.5', ks='20.0', L='0.20', H='0.05', Lz='0.05', Nx='40', Ny='80', Nz='5',
        fluidA='Air', fluidB='Water', uA='10.0', uB='2.0', TinA='400.0', TinB='300.0', PinA='200000.0', PinB='101325.0'))
    assert (cfg.geometry.tpms, cfg.solver.Nz, cfg.solver.T_s_init_K, cfg.fluid_A.type, cfg.fluid_B.type, cfg.is_3d) == ('Diamond', 5, None, 'air', 'water', True)
    assert cfg.geometry.L_cell_mm == pytest.approx(8.0) and cfg.geometry.Lz_m == pytest.approx(0.05) and cfg.fluid_A.u_mps == pytest.approx(10.0) and cfg.fluid_B.P_in_Pa == pytest.approx(101325.0)

def test_config_from_window_optional_widgets_missing():
    window = _StubWindow(Nz='1', fluidA='Air')
    del window.le_Lz, window.combo_tpms
    cfg = config_from_window(window)
    assert (cfg.geometry.tpms, cfg.geometry.Lz_m, cfg.solver.T_s_init_K, cfg.solver.Nz, cfg.fluid_B.type, cfg.is_3d) == ('Gyroid', None, None, 1, 'air', False)

@pytest.mark.parametrize('label', ['Helium', 'Heavy water', 'sCO₂ blend'])
def test_config_from_window_rejects_unknown_fluid_label(label):
    with pytest.raises(ValueError, match=label): config_from_window(_StubWindow(fluidB=label))

def test_config_from_window_empty_fluid_uses_air():
    assert config_from_window(_StubWindow(fluidB='')).fluid_B.type == 'air'

def test_config_from_window_temp_to_K_hook_called():
    window = _StubWindow(TinA='100', TinB='50')
    window._temp_to_K = lambda widget: float(widget.text()) + 273.15
    cfg = config_from_window(window)
    assert cfg.fluid_A.T_in_K == pytest.approx(373.15) and cfg.fluid_B.T_in_K == pytest.approx(323.15)

def test_config_from_window_blank_lineedit_uses_default():
    cfg = config_from_window(_StubWindow(uA='', Nx='', Ny='', Lz='', TinA=''))
    assert (cfg.fluid_A.u_mps, cfg.solver.Nx, cfg.solver.Ny, cfg.geometry.Lz_m, cfg.fluid_A.T_in_K) == (5.0, 30, 60, None, 300.0)

def test_config_from_window_strict_passes_on_full_window():
    assert config_from_window(_StubWindow(), strict=True).fluid_A.u_mps == pytest.approx(10.0)

def test_config_from_window_strict_flags_blank_required_field():
    with pytest.raises(ValueError) as exc: config_from_window(_StubWindow(uA='', H=''), strict=True)
    assert 'Velocity A' in str(exc.value) and 'Domain Height' in str(exc.value)

def test_config_from_window_strict_flags_non_numeric_grid():
    with pytest.raises(ValueError, match='Grid Nx'): config_from_window(_StubWindow(Nx='abc'), strict=True)

def test_config_from_window_strict_3d_requires_Lz_Nz():
    with pytest.raises(ValueError, match='Width Lz'): config_from_window(_window_3d_no_lz(), strict=True, force_3d=True)

def test_config_from_window_strict_autodetects_3d():
    with pytest.raises(ValueError, match='Width Lz'): config_from_window(_window_3d_no_lz(), strict=True)

def test_c4_new_dataclasses_have_safe_defaults():
    bc, zn, fl, ex = PartialBCConfig(), ZoneInputConfig(), FeatureFlags(), ExtrapPolicy()
    assert (bc.dir, bc.in_w, bc.in_ctr, bc.in_z_ctr, bc.out_z_w) == (0, 0.0, 0.0, None, None)
    assert (zn.enabled, zn.axis, zn.grid, zn.pareto_x_decision) == (False, 'y', None, None)
    assert (fl.fixed_port_x_cells, fl.variable_rho_cp, fl.temp_unit, ex.allow) == (None, True, 'K', False)

def test_read_feature_flags_use_current_gui_transport_policy():
    from types import SimpleNamespace
    from tm1.applications.gui.ui.shell.window_config import _read_feature_flags
    flags = _read_feature_flags(SimpleNamespace())
    assert flags.variable_rho_cp and flags.fixed_port_x_cells is None

def test_c4_compute_config_default_has_new_fields():
    cfg = ComputeConfig()
    assert all(isinstance(getattr(cfg, a), c) for a, c in (
        ('bc_A', PartialBCConfig), ('bc_B', PartialBCConfig), ('zones', ZoneInputConfig), ('flags', FeatureFlags), ('extrap', ExtrapPolicy)))

def test_c4_config_from_window_reads_partial_bc_widgets():
    window = _StubWindow()
    _attach_pipe(window, 'A', '+x', 0, '0.021', '0.020')
    _attach_pipe(window, 'B', '-y', 3, '0.091', '0.080')
    cfg = config_from_window(window)
    assert cfg.bc_A.dir == 0 and cfg.bc_A.in_ctr == pytest.approx(0.021) and cfg.bc_A.out_w == pytest.approx(0.020)
    assert cfg.bc_B.dir == 3 and cfg.bc_B.in_w == pytest.approx(0.080)
    assert cfg.bc_B.uniform_inlet_2d is True and cfg.bc_A.uniform_inlet_2d is True and cfg.bc_A.in_z_ctr is None and cfg.bc_B.in_z_w is None

@pytest.mark.parametrize('hidden', [False, True])
def test_c4_config_from_window_reads_partial_bc_z_in_3d(hidden):
    window = _StubWindow()
    _attach_pipe(window, 'A', '+x', 0, '0.02', '0.02', z_ctr='0.025', z_w='0.020', z_hidden=hidden)
    cfg = config_from_window(window, force_3d=True, strict=True)
    assert cfg.bc_A.in_z_ctr == pytest.approx(0.025) and cfg.bc_A.out_z_w == pytest.approx(0.020)

def test_c4_config_from_window_skips_partial_bc_z_in_2d():
    window = _StubWindow()
    _attach_pipe(window, 'A', '+x', 0, '0.02', '0.02', z_ctr='0.025', z_w='0.020', z_hidden=True)
    cfg = config_from_window(window, force_3d=False, strict=True)
    assert cfg.bc_A.in_z_ctr is None and cfg.bc_A.out_z_w is None

def test_c4_config_from_window_reads_zone_state():
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem
    window = _StubWindow()
    window.chk_zones, window.combo_zone_axis = _StubCheckBox(checked=True), _StubComboBox('grid', index=2)
    window.zone_table = QTableWidget(1, 6)
    for col, value in enumerate(('0', '100', '0', '100', '6', '0.3')):
        window.zone_table.setItem(0, col, QTableWidgetItem(value))
    window._pareto_x_decision, window._pareto_y_trans_inlet, window._pareto_y_trans_outlet = [0.1, 0.2, 0.3], 0.15, 0.18
    cfg = config_from_window(window)
    assert cfg.zones.enabled is True and cfg.zones.axis == 'grid' and cfg.zones.grid is not None
    assert cfg.zones.grid['tpms_type'] == 'Diamond' and cfg.zones.pareto_x_decision == [0.1, 0.2, 0.3]
    assert cfg.zones.pareto_y_trans_inlet == pytest.approx(0.15) and not hasattr(window, '_zone_grid') and cfg.zones.config is None
    window.zone_table.item(0, 4).setText('8')
    window._pareto_x_decision[0] = 9
    assert cfg.zones.grid['cells'][0]['L'] == 6 and cfg.zones.pareto_x_decision == [0.1, 0.2, 0.3]

@pytest.mark.parametrize('nz', ['1', '5'])
def test_headless_dimension_and_explicit_override(nz):
    window = _StubWindow(Nz=nz)
    assert config_from_window(window).is_3d == (nz == '5') and not config_from_window(window, force_3d=False).is_3d and window.le_Nz.text() == nz
    if nz == '1':
        with pytest.raises(ValueError, match='Nz'): config_from_window(window, force_3d=True)
    else:
        assert config_from_window(window, force_3d=True).is_3d

def test_headless_invalid_nz_is_not_silently_repaired():
    cfg = config_from_window(_StubWindow(Nz='0'))
    assert cfg.solver.Nz == 0
    with pytest.raises(ValueError, match='Nz'): cfg.validate()

def test_c4_config_from_window_zone_defaults_when_widgets_absent():
    zn = config_from_window(_StubWindow()).zones
    assert (zn.enabled, zn.axis, zn.grid, zn.pareto_x_decision) == (False, 'y', None, None)

def test_c4_config_from_window_reads_extrap_policy():
    w = _StubWindow(); w.chk_allow_extrap = _StubCheckBox(checked=True)
    assert config_from_window(w).extrap.allow is True

def test_c4_config_from_window_extrap_default_when_widget_absent():
    assert config_from_window(_StubWindow()).extrap.allow is False

def test_c4_config_from_window_reads_feature_flags():
    w = _StubWindow(); w._temp_unit = 'C'
    fl = config_from_window(w).flags
    assert fl.temp_unit == 'C'

def test_c4_feature_flags_default_when_widgets_absent():
    fl = config_from_window(_StubWindow()).flags
    assert fl.temp_unit == 'K'

def test_c4_json_roundtrip_includes_new_fields():
    cfg2 = _from_tmp_json(ComputeConfig(
        bc_A=PartialBCConfig(dir=0, in_ctr=0.021, in_w=0.02, out_ctr=0.021, out_w=0.02),
        bc_B=PartialBCConfig(dir=3, in_ctr=0.091, in_w=0.08, out_ctr=0.091, out_w=0.08, uniform_inlet_2d=True),
        zones=ZoneInputConfig(enabled=True, axis='x', pareto_y_trans_inlet=0.18),
        flags=FeatureFlags(temp_unit='C'), extrap=ExtrapPolicy(allow=True),
    ))
    assert (cfg2.bc_A.dir, cfg2.bc_B.dir, cfg2.bc_B.uniform_inlet_2d) == (0, 3, True)
    assert cfg2.bc_A.in_ctr == pytest.approx(0.021) and cfg2.zones.pareto_y_trans_inlet == pytest.approx(0.18)
    assert (cfg2.zones.enabled, cfg2.zones.axis, cfg2.flags.temp_unit, cfg2.extrap.allow) == (True, 'x', 'C', True)

def test_uniform_inlet_rejects_text_boolean():
    with pytest.raises(ValueError, match='uniform_inlet_2d must be boolean'): ComputeConfig(bc_B=PartialBCConfig(uniform_inlet_2d='false')).validate()

def test_c4_legacy_json_without_new_fields_keeps_defaults():
    cfg = _from_tmp_json({'fluid_A': {'type': 'air', 'u_mps': 5.0}, 'geometry': {'tpms': 'Gyroid', 'L_dom_m': 0.182}, 'solver': {'Nx': 30}})
    assert (cfg.bc_A.dir, cfg.zones.enabled, cfg.flags.temp_unit, cfg.extrap.allow) == (0, False, 'K', False)

def _small_2d_cfg(**solver_kw):
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=5.0, T_in_K=400.0), fluid_B=FluidConfig(type='air', u_mps=10.0, T_in_K=310.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0, L_dom_m=0.06, H_dom_m=0.03),
        solver=SolverConfig(Nx=8, Ny=8, **solver_kw), extrap=ExtrapPolicy(allow=True), flags=FeatureFlags(),
    )

@pytest.mark.slow
def test_2d_max_outer_knob_turns():
    from tm1.applications.result_adapter import compute_result
    Ta_def, Ta_capped, Ta_capped2 = (compute_result(_small_2d_cfg(**kw)).fields['Ta'] for kw in ({}, {'max_outer_ltne': 2}, {'max_outer_ltne': 2}))
    assert np.array_equal(Ta_capped, Ta_capped2), "determinism control failed — cannot attribute differences to the knob"
    assert not np.array_equal(Ta_def, Ta_capped), "max_outer_ltne=2 produced a bit-identical field to the default run — the knob is decorative again"

@pytest.mark.slow
def test_3d_knobs_turn():
    from tests.python.support.cases_3d import air_air_config
    from tm1.preprocess.api import prepare_case
    from tm1.solvers.api import run_case
    base = air_air_config()
    base.solver = replace(base.solver, Nx=8, Ny=6, Nz=6)
    r_def = run_case(prepare_case(base, case_id='outer-default')).metadata['diagnostics']
    base.solver.max_outer_ltne = 2
    r_knob = run_case(prepare_case(base, case_id='outer-cap')).metadata['diagnostics']
    assert len(r_knob['convergence_detail']['outer_dT']) == 2 and len(r_def['convergence_detail']['outer_dT']) > 2
