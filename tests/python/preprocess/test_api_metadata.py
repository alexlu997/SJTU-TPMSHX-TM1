"""Public preparation preserves case-owned metadata and warning scope."""
from importlib import import_module
from types import SimpleNamespace

import pytest

from tm1.data_types.case_data import CaseData
from tm1.data_types.compute_config import FluidConfig
from tm1.run_control.run_warnings import (
    current_warnings, record_warning, warning_messages, warning_scope,
)
from tm1.preprocess import _metadata, api


@pytest.mark.parametrize('entry,module,is_3d', [
    ('prepare_case', 'preprocess.two_d.preparation', False),
    ('prepare_case', 'preprocess.three_d.preparation', True),
    ('prepare_quick_design', 'preprocess.quick_design', False),
])
def test_public_preparation_keeps_metadata_and_warning_ownership(monkeypatch, entry, module, is_3d):
    # Stub only physical preparation; exercise each real public boundary.
    argument = SimpleNamespace(is_3d=is_3d, fluid_A=FluidConfig(), fluid_B=FluidConfig())
    args = (argument,) if entry == 'prepare_case' else (argument, object())
    kwargs = {'case_id': 'boundary'}
    original = CaseData('boundary', metadata={
        'mode_data': {'owned': 7}, 'provenance': {'origin': 'old'},
        'warnings': ('existing', 'duplicate'),
        # The Quick producer always writes its typed records, also an empty tuple.
        **({'diagnostic_records': ()} if entry == 'prepare_quick_design' else {}),
    })
    provenance = {'origin': 'this preparation'}
    events = []
    failure = ValueError('physical preparation failed')
    fail = False
    parent = {('parent',): 'parent notice'}
    enclosing = current_warnings()

    def source_context():
        assert current_warnings() is parent
        events.append('source')
        return provenance

    def prepare(*received_args, **received_kwargs):
        assert received_args == args and received_kwargs == kwargs
        assert current_warnings() is not parent
        assert not current_warnings()
        events.append('prepare')
        record_warning(('first',), 'new first')
        record_warning(('duplicate',), 'duplicate')
        record_warning(('last',), 'new last')
        if fail:
            raise failure
        return original

    monkeypatch.setattr(_metadata, 'source_context', source_context)
    monkeypatch.setattr(import_module('tm1.' + module), entry, prepare)
    with warning_scope(parent):
        result = getattr(api, entry)(*args, **kwargs)
        assert current_warnings() is parent
        assert list(warning_messages(parent)) == ['parent notice']
        assert events == ['source', 'prepare']
        assert result.metadata['mode_data'] == {'owned': 7}
        assert result.metadata['provenance'] == provenance
        assert result.metadata['warnings'] == ('existing', 'duplicate', 'new first', 'new last')
        assert original.metadata['provenance'] == {'origin': 'old'}
        assert original.metadata['warnings'] == ('existing', 'duplicate')

        # A failed preparation must restore its caller's scope and exception.
        fail = True
        events.clear()
        with pytest.raises(ValueError) as caught:
            getattr(api, entry)(*args, **kwargs)
        assert caught.value is failure
        assert events == ['source', 'prepare']
        assert current_warnings() is parent
        assert list(warning_messages(parent)) == ['parent notice']
    assert current_warnings() is enclosing


@pytest.mark.parametrize('mode', ['cfd_smooth', 'experimental'])
def test_preparation_selects_calibration_limits_only_for_the_active_resource(mode):
    from tm1.physical_models.range_policy import assess_range
    from tm1.data_types.compute_config import ComputeConfig, FluidConfig, SolverConfig, ExtrapPolicy
    from tm1.preprocess.api import prepare_case
    config = ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=8.1, T_in_K=350., P_in_Pa=2e5),
        fluid_B=FluidConfig(type='water', u_mps=.05, T_in_K=300., P_in_Pa=2e6),
        solver=SolverConfig(Nx=4, Ny=4), df_mode=mode, extrap=ExtrapPolicy(allow=True))
    case = prepare_case(config, case_id='selected-range-' + mode)
    rows = [row for row in case.metadata['applicability_inputs']
            if row['source'] == ('df-experimental', 'water', 'Gyroid')]
    if mode == 'experimental':
        assert rows and all(row['bounds'][0] == .10 for row in rows)
        assert all(assess_range(row)['within_limit'] is False for row in rows)
    else:
        assert rows == []
