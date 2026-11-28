"""Attach portable model references and effective settings to solver reports."""


from tm1.run_control.diagnostics import diagnostic_record
from tm1.run_control.run_warnings import range_diagnostics


def stage_notice(code, message, route, stage, source, **observed):
    return diagnostic_record(code, message, dict(severity='warning', route=route, stage=stage,
                                                 source=source, **observed))


def closure_diagnostics(route, ranges, notices, stage):
    records = list(range_diagnostics(ranges, route))
    for side, raw in zip('AB', notices):
        if raw is not None:
            records.append(stage_notice('nu.scope', raw.decode(), route, stage, ('nu-evidence', 'sco2'), side=side))
    return records


def link_execution(report, case, energy):
    """Attach portable model references to the completed solver report."""
    facts = report['facts']
    for side, record in facts['sides'].items():
        model = case.metadata['model_roles']['fluid_' + side]
        record['flow_and_exchange_model_ref'] = model
        record['energy']['model_ref'] = model if record['solved'] and 'fluid' not in record['energy'] else None
    index = report['last_main_model_h']
    rows = report['model_h_iterations']['records']
    facts['thermal']['effective_settings'] = (
        rows[index]['settings'] if index < len(rows) else
        energy['effective_settings'] if energy is not None else {})
    return facts
