import csv
import json
from pathlib import Path

import numpy as np

from tm1.file_io.file_set import staged_files


def _parametric_axis_labels(report):
    mode = report.get('objective_mode', 'pareto_q_dp')
    if mode == 'min_mass':
        return 'max constraint violation [1]', 'core_mass_kg [kg]'
    if mode == 'min_volume':
        return 'max constraint violation [1]', 'envelope_volume_m3 [m3]'
    req = report.get('parametric_requirements') or {}
    if req.get('has_q_min'):
        y = 'Q/Q_min (worst condition) [1]' if req.get('heat_aggregation', 'worst_ratio') == 'worst_ratio' else 'Q/Q_min (mean across conditions) [1]'
    else:
        y = 'Q [W]' if len(req.get('conditions') or {}) == 1 else 'mean Q [W]'
    return 'max normalized core dP ratio R [1]', y


def _write_table_export(path, sheets, meta_rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with staged_files([path]) as stage:
        target = stage / path.name
        if path.suffix.lower() == '.csv':
            cols, rows = sheets[0][1], sheets[0][2]
            with target.open('w', newline='', encoding='utf-8-sig') as out:
                w = csv.DictWriter(out, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        else:
            from openpyxl import Workbook
            wb = Workbook()
            try:
                for i, (title, cols, vals) in enumerate(sheets):
                    sh = wb.active if i == 0 else wb.create_sheet(title)
                    sh.title = title
                    sh.append(cols)
                    for row in vals:
                        sh.append([row[k] for k in cols])
                meta = wb.create_sheet('metadata')
                meta.append(['key', 'value'])
                for k, v in meta_rows:
                    meta.append([k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v])
                wb.save(target)
            finally:
                wb.close()


def _export_parametric_pareto_data(report, path, *, study_dir=None):
    from .parametric_fine_check import (
        FineCheckEvidenceError, RECOMMENDATION_TRACKS, VERIFICATION_COVERAGES,
        audit_fine_check_evidence, expected_study_recommendation_summary,
    )
    if study_dir is None:
        raise ValueError('optimization_parametric_v1 export requires study_dir to audit on-disk evidence')
    root = Path(study_dir).resolve()
    rpath, ipath = root / 'optimization.json', root / 'optimization-input.json'
    if not rpath.is_file() or not ipath.is_file():
        raise FineCheckEvidenceError('study_dir must contain optimization.json and optimization-input.json')
    disk_report = json.loads(rpath.read_text(encoding='utf-8'))
    disk_frozen = json.loads(ipath.read_text(encoding='utf-8'))
    if not isinstance(disk_report, dict) or disk_report.get('format') != 'optimization_parametric_v1':
        raise FineCheckEvidenceError('on-disk optimization.json is missing or not optimization_parametric_v1')
    audit = audit_fine_check_evidence(root, disk_report, frozen=disk_frozen, strict=True, allow_incomplete_study=(disk_report.get('status') != 'completed'))
    if report.get('recommendation_revision') != disk_report.get('recommendation_revision') or report != disk_report:
        raise FineCheckEvidenceError('caller optimization report disagrees with current on-disk optimization.json')
    history = disk_report.get('history')
    mode = disk_report.get('objective_mode')
    if not isinstance(history, list) or mode not in ('pareto_q_dp', 'min_mass', 'min_volume'):
        raise ValueError(f'Invalid parametric optimization report or mode: {mode!r}')

    audited_coarse = audit['audited_coarse_evidence']
    fine_checks = {str(k): v for k, v in audit['audited_fine_checks'].items()}
    rec = audit['recommendation_summary'] or expected_study_recommendation_summary(disk_report)
    cov = report.get('verification_coverage', rec['verification_coverage'])
    track = report.get('recommendation_track', rec['recommendation_track'])
    if cov not in VERIFICATION_COVERAGES or cov != rec['verification_coverage'] or track not in RECOMMENDATION_TRACKS or track != rec['recommendation_track']:
        raise ValueError(f'Inconsistent verification_coverage/recommendation_track: {cov!r}/{track!r}')

    coarse_front = set(report.get('coarse_pareto_indices', rec['coarse_pareto_indices']))
    formal_front = set(report.get('formal_coarse_pareto_indices', rec['formal_coarse_pareto_indices']))
    verified_front = set(report.get('verified_pareto_indices', rec['verified_pareto_indices']))
    recommended = set(report.get('recommended_indices', rec['recommended_indices']))
    param_keys = list(dict.fromkeys(
        k for c in history if isinstance(c, dict) and c.get('status') == 'completed' and isinstance(c.get('params'), dict) for k in c['params']
    ))

    def _cond_summary(checks):
        if not isinstance(checks, dict):
            return {}
        return {cid: {k: v[k] for k in ('Q_W', 'Q_hot_W', 'dP_A_Pa', 'dP_B_Pa', 'dP_A_ratio', 'dP_B_ratio', 'feasible') if k in v}
                for cid, v in checks.items() if isinstance(v, dict)}

    def _opt_float(src, key):
        return float(src[key]) if isinstance(src, dict) and src.get(key) is not None else None

    rows, rec_sheet_rows = [], []
    for index, cand in enumerate(history):
        if not isinstance(cand, dict) or cand.get('status') != 'completed':
            continue
        did = int(cand['index'])
        cev = audited_coarse.get(did)
        if not isinstance(cev, dict) or not isinstance(cev.get('objectives'), dict):
            raise ValueError(f'Completed design {did} is missing audited coarse evidence')
        obj = cev['objectives']
        numeric = {k: float(obj[k]) for k in ('U', 'R', 'core_mass_kg', 'envelope_volume_m3', 'max_violation')}
        if not np.isfinite(list(numeric.values())).all():
            raise ValueError(f'Design {did} has nonfinite objectives')
        pvals = {k: (float(v) if (v := (cand.get('params') or {}).get(k)) is not None else None) for k in param_keys}
        fc = fine_checks.get(str(did)) if isinstance(fine_checks, dict) else None
        fine_obj = fc.get('fine_objectives') if isinstance(fc, dict) else None
        rnd = fc.get('rounding') if isinstance(fc, dict) and isinstance(fc.get('rounding'), dict) else None
        rc_obj = rnd.get('rounded_coarse_objectives') if isinstance(rnd, dict) else None
        lr_rec = fc.get('low_re_heat_share') if isinstance(fc, dict) and isinstance(fc.get('low_re_heat_share'), dict) else None
        coarse_lr = {s: _opt_float(cev['stage_summary'].get('low_re_heat_share_max'), s) for s in 'AB'}
        rc_lr = {s: _opt_float((lr_rec or {}).get('coarse_max') or (fc or {}).get('coarse_summary', {}).get('low_re_heat_share_max'), s) for s in 'AB'}
        fine_lr = {s: _opt_float((lr_rec or {}).get('fine_max') or (fc or {}).get('fine_summary', {}).get('low_re_heat_share_max'), s) for s in 'AB'}
        fine_u, fine_r, fine_mass, fine_vol, fine_mv = (_opt_float(fine_obj, k) for k in ('U', 'R', 'core_mass_kg', 'envelope_volume_m3', 'max_violation'))
        is_rec = did in recommended
        cm, fcm = _cond_summary(cev.get('constraint_checks')), _cond_summary((fc or {}).get('fine_constraint_checks'))
        row = dict(
            history_index=index, design_id=did, **pvals, **numeric,
            heat_objective_unit=str(obj.get('heat_objective_unit', '1')),
            governing_heat_condition=str(obj.get('governing_heat_condition', '')),
            governing_dp_condition=str(obj.get('governing_dp_condition', '')),
            governing_dp_side=str(obj.get('governing_dp_side', '')),
            feasible=bool(cand.get('feasible')),
            coarse_formal_eligible=bool(cand.get('coarse_formal_eligible')),
            coarse_exploration_eligible=bool(cand.get('coarse_exploration_eligible')),
            coarse_low_re_heat_share_A=coarse_lr['A'], coarse_low_re_heat_share_B=coarse_lr['B'],
            point_verification_status=rec['point_statuses'].get(did, 'pending_fine_check'),
            is_coarse_pareto=did in coarse_front, is_formal_coarse_pareto=did in formal_front,
            is_verified_pareto=did in verified_front, is_recommended=is_rec, is_pareto=did in coarse_front,
            rounding_applied=bool(rnd.get('applied')) if rnd else False,
            rounding_same_as_raw=rnd.get('same_as_raw') if rnd else None,
            rounding_analytic_feasible=rnd.get('analytic_feasible') if rnd else None,
            rounding_bound_clamped=json.dumps(list(rnd.get('bound_clamped_variables') or ()), ensure_ascii=False) if rnd else '[]',
            rounded_params_json=json.dumps(rnd.get('rounded_params'), ensure_ascii=False) if rnd and rnd.get('rounded_params') is not None else '',
            rounded_port_lengths_mm_json=json.dumps(rnd.get('rounded_port_lengths_mm'), ensure_ascii=False) if rnd and rnd.get('rounded_port_lengths_mm') is not None else '',
            rounded_coarse_U=_opt_float(rc_obj, 'U'), rounded_coarse_R=_opt_float(rc_obj, 'R'),
            rounded_coarse_core_mass_kg=_opt_float(rc_obj, 'core_mass_kg'),
            rounded_coarse_envelope_volume_m3=_opt_float(rc_obj, 'envelope_volume_m3'),
            rounded_coarse_low_re_heat_share_A=rc_lr['A'], rounded_coarse_low_re_heat_share_B=rc_lr['B'],
            fine_U=fine_u, fine_R=fine_r, fine_core_mass_kg=fine_mass, fine_envelope_volume_m3=fine_vol,
            fine_low_re_heat_share_A=fine_lr['A'], fine_low_re_heat_share_B=fine_lr['B'],
            recommended_U=fine_u if is_rec else None, recommended_R=fine_r if is_rec else None,
            recommended_core_mass_kg=fine_mass if is_rec else None, recommended_envelope_volume_m3=fine_vol if is_rec else None,
            delta_U_coarse=_opt_float(rnd, 'delta_U_coarse'), delta_R_coarse=_opt_float(rnd, 'delta_R_coarse'),
            delta_U_fine=_opt_float(rnd, 'delta_U_fine'), delta_R_fine=_opt_float(rnd, 'delta_R_fine'),
            fine_max_rel_diff=_opt_float((fc or {}).get('comparison'), 'max_rel_diff'),
            fine_flip_reasons=json.dumps(list((fc or {}).get('flip_reasons') or ()), ensure_ascii=False),
            recommendation_track=track, verification_coverage=cov,
            condition_metrics_json=json.dumps(cm, ensure_ascii=False),
            fine_condition_metrics_json=json.dumps(fcm, ensure_ascii=False) if fcm else '',
            directory=str(cand['directory']), run_status=str(report['status']),
        )
        rows.append(row)
        if is_rec:
            rp = rnd.get('rounded_params') if rnd and isinstance(rnd.get('rounded_params'), dict) else {}
            rrow = dict(row, **{f'raw_{k}': pvals[k] for k in param_keys},
                        raw_U=numeric['U'], raw_R=numeric['R'], raw_core_mass_kg=numeric['core_mass_kg'], raw_envelope_volume_m3=numeric['envelope_volume_m3'])
            for k in param_keys:
                if k in rp and rp[k] is not None:
                    rrow[k] = float(rp[k])
            for dst, val in (('U', fine_u), ('R', fine_r), ('core_mass_kg', fine_mass), ('envelope_volume_m3', fine_vol), ('max_violation', fine_mv)):
                if val is not None:
                    rrow[dst] = val
            if isinstance(fine_obj, dict):
                for gk in ('governing_heat_condition', 'governing_dp_condition', 'governing_dp_side'):
                    rrow[gk] = str(fine_obj.get(gk, rrow[gk]))
            if fcm:
                rrow['condition_metrics_json'] = json.dumps(fcm, ensure_ascii=False)
            rec_sheet_rows.append(rrow)

    if not rows:
        raise ValueError('No completed, usable optimization observations to export')
    columns = list(rows[0])
    rec_cols = list(rec_sheet_rows[0]) if rec_sheet_rows else [*columns, *(f'raw_{k}' for k in param_keys), 'raw_U', 'raw_R', 'raw_core_mass_kg', 'raw_envelope_volume_m3']
    pareto_rows = sorted((r for r in rows if r['is_coarse_pareto']),
                         key=lambda r: (r['R'], -r['U'], r['design_id']) if mode == 'pareto_q_dp' else (r['core_mass_kg' if mode == 'min_mass' else 'envelope_volume_m3'], r['design_id']))
    rec_rows = sorted(rec_sheet_rows, key=lambda r: (
        (r['fine_R'] if r['fine_R'] is not None else r['R'], -(r['fine_U'] if r['fine_U'] is not None else r['U']), r['design_id']) if mode == 'pareto_q_dp'
        else (r['fine_core_mass_kg'] if r['fine_core_mass_kg'] is not None else r['core_mass_kg'], r['design_id']) if mode == 'min_mass'
        else (r['fine_envelope_volume_m3'] if r['fine_envelope_volume_m3'] is not None else r['envelope_volume_m3'], r['design_id'])
    ))
    x_axis, y_axis = _parametric_axis_labels(report)
    fallback = {'verification_coverage': cov, 'recommendation_track': track, 'recommendation_revision': int(report.get('recommendation_revision', 0)), **rec}
    meta_keys = (
        'format', 'status', 'method', 'dimension', 'objective_mode', 'objective_directions',
        'verification_coverage', 'recommendation_track', 'recommendation_revision',
        'coarse_pareto_indices', 'formal_coarse_pareto_indices', 'exploration_coarse_pareto_indices',
        'verified_pareto_indices', 'recommended_indices', 'verified_pareto_scope',
        'design_budget', 'n_evaluated', 'n_usable', 'n_failed', 'n_feasible', 'usable_fraction',
        'stop_reason', 'failure_counts', 'ref_point', 'hypervolume', 'formal_hypervolume',
        'exploration_hypervolume', 'hypervolume_status', 'allow_low_re_corners', 'max_low_re_heat_share',
        'allow_df_speed_admission', 'allow_calibration_transfer', 'allow_nu_re_extrapolation', 'per_side_accuracy_statement',
    )
    req = report.get('parametric_requirements') or {}
    meta_rows = [(k, report.get(k, fallback.get(k))) for k in meta_keys]
    meta_rows += [(k, req[k]) for k in ('solid_density_kg_m3', 'material_label') if k in req] + [('x_axis', x_axis), ('y_axis', y_axis)]
    _write_table_export(path, [('all_designs', columns, rows), ('pareto_front', columns, pareto_rows), ('recommended', rec_cols, rec_rows)], meta_rows)
    return dict(n_usable=len(rows), n_pareto=len(pareto_rows), n_recommended=len(rec_rows), verification_coverage=cov, recommendation_track=track)


def export_pareto_data(report, path, *, study_dir=None):
    path = Path(path)
    if path.suffix.lower() not in ('.csv', '.xlsx'):
        raise ValueError('Pareto data export requires .csv or .xlsx')
    if report.get('format') == 'optimization_parametric_v1':
        return _export_parametric_pareto_data(report, path, study_dir=study_dir)
    history, front, constrained = report['history'], set(report['pareto_indices']), 'mass_requirements' in report
    rows = []
    for index, cand in enumerate(history):
        if cand['status'] != 'completed':
            continue
        obj = cand['objectives']
        if constrained:
            from .mass_design import constraint_keys
            keys = constraint_keys(report['mass_requirements'])
            values = {k: float(obj[k]) for k in ('core_mass_kg', *keys)}
            feasible = all(values[k] <= 0 for k in keys)
            if cand['feasible'] != feasible or (index in front and not feasible):
                raise ValueError('Selected core-mass designs must meet every constraint')
            details = dict(feasible=feasible, constraint_checks=json.dumps(cand['constraint_checks'], ensure_ascii=False),
                           mass_requirements=json.dumps(report['mass_requirements'], ensure_ascii=False))
            if 'mass_lower_bound' in report:
                details.update(mass_lower_bound=json.dumps(report['mass_lower_bound']), stop_reason=report.get('stop_reason'),
                               design_budget=report['design_budget'], n_evaluated=report['n_evaluated'])
        else:
            values, details = {k: float(obj[k]) for k in ('pressure_ratio', 'heat_gain_percent')}, {}
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f'Design {cand["index"]} has nonfinite objectives')
        rows.append(dict(history_index=index, design_id=cand['index'], **values, **details,
                         is_pareto=index in front, directory=cand['directory'], run_status=report['status']))
    if not rows:
        raise ValueError('No completed, usable optimization observations to export')
    if not front <= {r['history_index'] for r in rows}:
        raise ValueError('Pareto indices must identify completed, usable observations')
    cols = list(rows[0])
    pareto_rows = sorted((r for r in rows if r['is_pareto']), key=lambda r: r['core_mass_kg' if constrained else 'pressure_ratio'])
    meta_rows = [(k, report.get(k)) for k in ('status', 'method', 'dimension', 'field_spec', 'objective_directions',
                                              'mass_requirements', 'mass_lower_bound', 'stop_reason', 'design_budget', 'n_evaluated')]
    meta_rows += [(k, report[k]) for k in ('allow_low_re_corners', 'max_low_re_heat_share') if k in report]
    meta_rows += [('x_axis', 'worst constraint residual [%]' if constrained else 'pressure_ratio [1]'),
                  ('y_axis', 'core_mass_kg [kg]' if constrained else 'heat_gain_percent [%]')]
    _write_table_export(path, [('all_designs', cols, rows), ('pareto_front', cols, pareto_rows)], meta_rows)
    return dict(n_usable=len(rows), n_pareto=len(pareto_rows))


def read_pareto_csv(path, decision_dim_expected=None):
    with open(path, newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        dim = len(header) - 2 if decision_dim_expected is None else decision_dim_expected
        cols = [f'x{i}' for i in range(dim)] + ['Q_W_per_m', 'dP_Pa']
        if dim < 1 or len(header) != len(cols) or set(header) != set(cols):
            raise ValueError(f'Pareto CSV must contain x0..x{dim - 1}, Q_W_per_m and dP_Pa')
        rows = []
        for index, row in enumerate(reader):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Pareto row {index} does not match the CSV columns')
            try:
                vals = np.asarray([row[n] for n in cols], dtype=float)
            except ValueError as exc:
                raise ValueError(f'Pareto row {index} contains nonnumeric values') from exc
            if not np.all(np.isfinite(vals)):
                raise ValueError(f'Pareto row {index} contains nonfinite values')
            rows.append(vals)
    return np.asarray(rows, dtype=float).reshape(-1, len(cols))
