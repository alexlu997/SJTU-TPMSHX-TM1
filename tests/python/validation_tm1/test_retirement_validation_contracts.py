"""Current validation outputs and gates retain their physical/data contracts."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tm1.development.validation.cases import audit_3d_conservation as audit


def test_production_conservation_import_keeps_warning_policy_and_avoids_audit():
    import subprocess
    import sys
    from tm1.postprocess.conservation import compute_phase2a

    assert audit.compute_phase2a is compute_phase2a
    subprocess.run([sys.executable, '-c', '''
import sys, warnings
import numpy
import tm1.postprocess
before = warnings.filters[:]
from tm1.postprocess.conservation import compute_phase2a
assert warnings.filters == before
assert not any(name.startswith(('tm1.solvers', 'tm1.development.validation'))
               for name in sys.modules)
'''], check=True)


def _certificate_result(active_b=True):
    boundary = dict(physical_external_inward_W=-40., inlet_diffusion_inward_W=40.)
    return dict(
        Ta=np.ones((2, 2, 2)), _audit_fB={} if active_b else None,
        eps_A_strict=.001, eps_A_strict_cellmax=.002,
        eps_B_strict=.001 if active_b else None,
        eps_B_strict_cellmax=.002 if active_b else None,
        Q_sA=-100. if active_b else 0., Q_sB=100. if active_b else 0.,
        h_vB_field=np.ones((2, 2, 2)) if active_b else np.zeros((2, 2, 2)),
        model_h_balance=dict(physical_boundary_complete=True,
                             sides={'A': boundary, 'B': boundary}),
    )


def _certificate_fields(data):
    from tm1.data_types.field_result import FieldResult

    return FieldResult('audit-fixture', 'audit-case', 'test',
        fields={'Ta_display': data['Ta'], 'h_vB': data['h_vB_field']},
        run_status={'converged': data.get('solver_converged', True)},
        metadata={'diagnostics': data,
                  'parameters': {'fluid_B_cfg': data['_audit_fB']}})


@pytest.mark.parametrize('key', ['eps_A_strict', 'eps_A_strict_cellmax',
                                'eps_B_strict', 'eps_B_strict_cellmax'])
@pytest.mark.parametrize('value', [None, np.nan, np.inf, .01, .05, -.001])
def test_current_conservation_gate_rejects_missing_nonfinite_and_failed_certificates(key, value):
    result = _certificate_result()
    result[key] = value
    certificate = audit.compute_phase2a(_certificate_fields(result))
    assert not all(ok for _, ok in certificate['gates'])


def test_phase2a_source_floor_strict_threshold_and_disabled_fields():
    result = _certificate_result(False)
    result['model_h_balance'] = None
    for qa, passed in ((np.nextafter(.01, 0.), True), (.01, False), (np.nextafter(.01, 1.), False)):
        result['Q_sA'] = qa
        certificate = audit.compute_phase2a(_certificate_fields(result))
        assert certificate['source_normalization_W'] == 1.
        assert certificate['gates'][-1] == ('full-volume LTNE source balance < 1 %', passed)
    for key in ('eps_B_strict', 'eps_B_strict_cellmax', 'Q_sB'):
        # The zero scan rejects Boolean buffers when the native gate needs it.
        bad = dict(result, h_vB_field=np.zeros(2, dtype=bool), **{key: .001})
        disabled = audit.compute_phase2a(_certificate_fields(bad))['gates'][2]
        assert disabled == ('B disabled: no certificate and zero coupling', False)
    with pytest.raises(TypeError, match='real numeric data'):
        audit.compute_phase2a(_certificate_fields(dict(result, h_vB_field=np.zeros(2, dtype=bool))))


@pytest.mark.parametrize('active_b', [False, True])
def test_current_conservation_report_uses_full_cv_certificate(active_b):
    result = _certificate_result(active_b)
    if not active_b:
        result['model_h_balance'] = None  # T5 capacity-temperature path.
    # Retired interior-source diagnostics have no current gate semantics.
    result.update(Q_sA_interior=1e9, Q_sB_interior=-1e9)
    certificate = audit.compute_phase2a(_certificate_fields(result))
    cell = dict(net_out_total=0., net_out_abs=0., spurious_enthalpy_W=0.,
                net_out_max_cell=0., net_out_p99=0.)
    report, passed = audit.render_case('T1', _certificate_fields(result), certificate, dict(A=cell, B=None))
    assert passed
    assert 'strict global < 1 %' in report and 'strict cellmax < 1 %' in report
    assert 'half-cell inlet diffusion' in report
    if not active_b:
        assert certificate['sides']['B'] is None and 'N/A (disabled)' in report
        assert 'capacity-temperature path' in report
        result['h_vB_field'][0, 0, 0] = 1.
        assert not all(ok for _, ok in audit.compute_phase2a(_certificate_fields(result))['gates'])


@pytest.mark.parametrize('damage', ['boundary', 'source', 'missing_ledger'])
def test_current_conservation_requires_complete_boundary_and_source_balance(damage):
    result = _certificate_result()
    if damage == 'boundary':
        result['model_h_balance']['physical_boundary_complete'] = False
    elif damage == 'source':
        result['Q_sB'] *= .9
    else:
        del result['model_h_balance']
        with pytest.raises(KeyError):
            audit.compute_phase2a(_certificate_fields(result))
        return
    assert not all(ok for _, ok in audit.compute_phase2a(_certificate_fields(result))['gates'])


@pytest.mark.parametrize('damage', ['global', 'cellmax', 'missing'])
def test_failed_current_certificate_controls_cli_exit(monkeypatch, tmp_path, damage):
    result = _certificate_result()
    result['solver_converged'] = True
    if damage == 'missing':
        result.pop('eps_A_strict')
    else:
        result['eps_A_strict' + ('_cellmax' if damage == 'cellmax' else '')] = .02
    cell = dict(net_out_total=0., net_out_abs=0., spurious_enthalpy_W=0.,
                net_out_max_cell=0., net_out_p99=0.)
    monkeypatch.setattr(audit, 'run_case', lambda case: _certificate_fields(result))
    monkeypatch.setattr(audit, 'compute_phase2c_h3', lambda res: dict(A=cell, B=None))
    for name in ('compute_phase3', 'compute_phase4', 'compute_phase5'):
        monkeypatch.setattr(audit, name, lambda res: None)
    report = tmp_path / 'audit.md'
    monkeypatch.setattr('sys.argv', ['audit', '--cases', 'T1', '--out', str(report)])
    assert audit.main() == 1
    assert '**FAIL**' in report.read_text()


def test_grid_sweep_keeps_every_failed_certificate_member(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, 'run_case', lambda case: SimpleNamespace(
        run_status={'converged': True}, metadata={'diagnostics': {}}))
    report = tmp_path / 'audit.md'
    monkeypatch.setattr('sys.argv', ['audit', '--cases', 'T1', '--phase6_grid_convergence',
                                   '--out', str(report)])
    assert audit.main() == 1
    output = report.read_text()
    for grid in (12, 20, 30):
        assert f'error_g{grid}' in output and f"'certificate_pass_g{grid}': False" in output


def test_lumped_outputs_are_separate_attributable_and_do_not_touch_data(monkeypatch, tmp_path):
    from tm1.development.validation.cases import validate_shanghai_lumped_dual_nu as lumped
    from tm1.development.validation.harness import _harness, _provenance

    source = pd.DataFrame(np.zeros((16, 32)))
    for col, value in {5: .05, 7: .03, 24: 25., 25: 50., 28: 150.,
                       29: 100., 30: 1e5}.items():
        source.iloc[:, col] = value
    monkeypatch.setattr(_harness, 'load_cases_df', lambda *a: source)
    monkeypatch.setattr(_provenance, 'REPO_ROOT', tmp_path / 'package')
    for _ in range(2):
        lumped.main([])
    files = sorted((tmp_path / '.cache/validation').glob('*/shanghai_lumped_dual_nu.csv'))
    assert len(files) == 2
    for path in files:
        frame, metadata = _provenance.read_csv_with_provenance(path)
        assert len(frame) == 16 and frame['case'].tolist() == list(range(1, 17))
        assert (frame['Q_pred_xf'] > 0).all() and (frame['Q_pred_cf'] > 0).all()
        assert metadata['script'].endswith('validate_shanghai_lumped_dual_nu.py')
        assert metadata['rows'] == 16 and metadata['date']
    assert not (tmp_path / 'data').exists()
    with pytest.raises(SystemExit) as stopped:
        lumped.main(['--out-dir', str(_provenance.REFERENCE_DIR)])
    assert stopped.value.code == 2




@pytest.mark.parametrize('active_b', [False, True])
@pytest.mark.parametrize('residual,passed', [(1.57e-6, True), (0., True),
                                           (.01, False), (.02, False),
                                           (float('nan'), False), (float('inf'), False)])
def test_zero_duty_source_balance_keeps_one_percent_on_existing_one_watt_scale(
        active_b, residual, passed):
    result = _certificate_result(active_b)
    result.update(Q_sA=residual, Q_sB=0.)
    certificate = audit.compute_phase2a(_certificate_fields(result))
    assert dict(certificate['gates'])['full-volume LTNE source balance < 1 %'] is passed
    if np.isfinite(residual):
        assert certificate['source_normalization_W'] == 1.
        assert certificate['source_residual_W'] == abs(residual)


@pytest.mark.parametrize('residual,passed', [(.999, True), (1., False), (2., False)])
def test_nonzero_duty_source_balance_retains_original_relative_gate(residual, passed):
    result = _certificate_result()
    result.update(Q_sA=-100., Q_sB=100.-residual)
    certificate = audit.compute_phase2a(_certificate_fields(result))
    assert dict(certificate['gates'])['full-volume LTNE source balance < 1 %'] is passed
    assert certificate['source_normalization_W'] == 100.
