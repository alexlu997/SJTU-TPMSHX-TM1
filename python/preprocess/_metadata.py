"""Collect provenance and warning records for a prepared case."""
from contextlib import ExitStack
from dataclasses import replace

from tm1.data_types.case_data import CaseData
from tm1.run_control.provenance import source_context
from tm1.run_control.run_warnings import (RangeRecord, range_diagnostics, range_observations, warning_messages,
                                          warning_scope)


def _finish_metadata(case, provenance, records) -> CaseData:
    warnings = tuple(dict.fromkeys((*case.metadata.get('warnings', ()),
                                    *warning_messages(records))))
    inlets = {side: case.config_snapshot.get('fluid_' + side, {}) for side in 'AB'}
    if any(fluid.get('mass_flow_kg_s') is not None for fluid in inlets.values()):
        case = replace(case, parameters={**case.parameters, 'inlet_inputs': {
            side: {name: fluid[name] for name in ('u_mps', 'mass_flow_kg_s')}
            for side, fluid in inlets.items()}})
    return replace(case, metadata={**case.metadata, 'provenance': provenance,
                                   'warnings': warnings, 'applicability_inputs': range_observations(records)})


def prepare_with_metadata(prepare, *args, **kwargs) -> CaseData:
    provenance = source_context()
    with warning_scope({}) as records:
        return _finish_metadata(prepare(*args, **kwargs), provenance, records)


def prepare_quick_with_metadata(prepare, *args, **kwargs) -> CaseData:
    """Also keep the typed preparation records, with the key that the full stages use."""
    provenance = source_context()
    with warning_scope({}) as records:
        case = _finish_metadata(prepare(*args, **kwargs), provenance, records)
    # The range records of the scope come first, as the stage observes the ranges before the pressures.
    ranges = range_diagnostics({key: value for key, value in records.items() if isinstance(value, RangeRecord)},
                               'quick_design')
    return replace(case, metadata={**case.metadata, 'diagnostic_records': (
        *ranges, *case.metadata.get('diagnostic_records', ()))})


def prepare_fixed_flow_with_metadata(prepare, config, targets, *, case_id) -> CaseData:
    with ExitStack() as scopes:
        provenance: dict
        records: dict

        # Start collection when the native stage checks its inputs.
        def start_observations() -> None:
            nonlocal provenance, records
            provenance = source_context()
            records = scopes.enter_context(warning_scope({}))

        case = prepare(config, targets, case_id=case_id, start_observations=start_observations)
        return _finish_metadata(case, provenance, records)
