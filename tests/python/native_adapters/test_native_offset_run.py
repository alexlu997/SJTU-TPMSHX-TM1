"""Keep saved offset and discrete runs, their native evaluation and continuation exact."""
from dataclasses import replace
import json

import numpy as np
import pytest

from tm1.preprocess.api import prepare_case
from tests.python.native_adapters import test_native_run_adapter as adapter
from tests.python.native_adapters import test_native_prepare_spatial_adapter as spatial
from tests.python.native_adapters.test_native_prepare_adapter import _same
from tm1.file_io.case_io import load_case, save_case
from tm1.cpp_interface import full_2d_stage as stage
from tm1.solvers import full_2d
from tests.python import native_stage_support
from tests.python import result_stage_fixture


def _case(monkeypatch, tmp_path, mode='uniform', pair=('air', 'air'), delta=.1):
    config = (native_stage_support.plane_configuration(pair) if mode == 'uniform' else
              spatial.configuration(monkeypatch, tmp_path, mode))
    native_stage_support.bound_plane_controls(config)
    config.geometry.delta_levelset = delta
    return prepare_case(config, case_id='offset-run')


def _report(case, result):
    from tests.python.applicability_evidence import capture_applicability
    from tm1.solvers.execution_record import full_execution_record
    enriched = replace(result, metadata=dict(result.metadata,
        execution_record=full_execution_record(case, result),
        applicability_evidence=capture_applicability(case, result, {})))
    value = result_stage_fixture.python_report(enriched)
    value['source_result_id'] = case.case_id
    value['qualification']['source_result_id'] = case.case_id
    return value


@pytest.mark.parametrize('mode,pair,delta', [
    *[('uniform', pair, delta) for pair in (('air', 'air'), ('air', 'water'), ('water', 'air'), ('water', 'water'))
      for delta in (-.1, .1)],
    *[(mode, ('air', 'air'), delta) for mode in ('x', 'y', 'grid', 'sigmoid') for delta in (-.1, 0., .1)],
])
def test_complete_offset_and_discrete_result(monkeypatch, tmp_path, mode, pair, delta):
    case = _case(monkeypatch, tmp_path, mode, pair, delta)
    if mode in ('grid', 'sigmoid'):
        save_case(case, tmp_path / 'case.h5')
        case = load_case(tmp_path / 'case.h5')
    reports = []
    copy = stage.copy_result
    def capture(data, *args):
        evidence = data['evidence']
        reports.append(native_stage_support.evaluate_evidence(evidence))
        assert evidence['thermal_mode'] == 'temperature'
        assert evidence['temperature_transport'] == 'model_enthalpy_temperature_v1'
        assert 'model_h' not in evidence['thermal']
        assert not evidence['model_certificates']
        return copy(data, *args)
    monkeypatch.setattr(stage, 'copy_result', capture)
    actual = adapter._compare(case, tmp_path, monkeypatch)
    expected = _report(case, actual)
    _same(reports[0], expected, 'native evaluation')
    (tmp_path / 'native-report.json').write_text(json.dumps(reports[0]))
    (tmp_path / 'reference-report.json').write_text(json.dumps(expected))


@pytest.mark.parametrize('mode', ['uniform', 'x', 'grid', 'sigmoid'])
def test_offset_snapshot_restore_keeps_exact_inputs(monkeypatch, tmp_path, mode):
    case = _case(monkeypatch, tmp_path, mode)
    snapshots = []
    class Paused(Exception):
        pass
    def pause(snapshot):
        snapshots.append(snapshot)
        raise Paused
    for _ in range(2):
        with pytest.raises(Paused):
            full_2d.run_case(case, adapter._control([]), checkpoint=pause)
    native_stage_support.plane_state_equal(snapshots[1], snapshots[0])
    # The saved offset inputs reach the native state unchanged.
    assert snapshots[1]['input.asymmetric'][0] == 1
    assert snapshots[1]['input.split_a'][0] == case.parameters['thermal_geometry']['split_A']
    assert snapshots[1]['input.spatial_geometry'][0] == (mode != 'uniform')
    assert snapshots[1]['input.thermal_mode'][0] == 0
    complete = full_2d.run_case(case, adapter._control([]))
    actual = full_2d.run_case(case, adapter._control([]), resume_state=snapshots[1])
    adapter._checked_applicability(actual, actual, case)
    adapter._same_resumed(actual, complete, case)
    np.savez(tmp_path / 'state.npz', **snapshots[1])


@pytest.mark.parametrize('failure', ['mode', 'missing-sides', 'bad-side', 'cell-extent'])
def test_saved_plane_rejects_invalid_geometry(monkeypatch, tmp_path, failure):
    case = _case(monkeypatch, tmp_path, 'grid')
    module, args = native_stage_support.plane_arguments(case, adapter._control([]))
    saved = args[0]
    if failure == 'mode':
        saved['mode'] = 3
    elif failure == 'missing-sides':
        saved['side_geometry'] = None
    elif failure == 'bad-side':
        a, b = saved['side_geometry']
        saved['side_geometry'] = (a, (*b[:2], float('nan'), b[3]))
    else:
        saved['design']['L_field_m'] = saved['design']['L_field_m'][:-1]
    with pytest.raises(module.PlaneError) as caught:
        module.Run2D(*args)
    assert caught.value.args[0] == 1
