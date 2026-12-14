"""Read legacy decision tables and export native optimization observations."""
import csv
import json
from pathlib import Path

import numpy as np

from tm1.file_io.file_set import staged_files


def _parametric_axis_labels(report):
    mode = report.get('objective_mode', 'pareto_q_dp')
    req = report.get('parametric_requirements') or {}
    conds = req.get('conditions') or {}
    if mode == 'min_mass':
        return 'max constraint violation [1]', 'core_mass_kg [kg]'
    if mode == 'min_volume':
        return 'max constraint violation [1]', 'envelope_volume_m3 [m3]'
    has_q_min = bool(req.get('has_q_min', False))
    agg = req.get('heat_aggregation', 'worst_ratio')
    x_label = 'max normalized core dP ratio R [1]'
    if has_q_min:
        y_label = (
            'Q/Q_min (worst condition) [1]'
            if agg == 'worst_ratio'
            else 'Q/Q_min (mean across conditions) [1]'
        )
    elif len(conds) == 1:
        y_label = 'Q [W]'
    else:
        y_label = 'mean Q [W]'
    return x_label, y_label


def _export_parametric_pareto_data(report, path):
    """Export optimization_parametric_v1 observations, four index sets, and verification labels."""
    from .parametric_fine_check import (
        RECOMMENDATION_TRACKS,
        VERIFICATION_COVERAGES,
        compute_parametric_recommendations,
    )

    history = report.get('history')
    if not isinstance(history, list):
        raise ValueError('Parametric optimization report requires a history list')
    mode = report.get('objective_mode')
    if mode not in ('pareto_q_dp', 'min_mass', 'min_volume'):
        raise ValueError(f'Unsupported parametric objective_mode: {mode!r}')

    fc_cfg = report.get('fine_check_config')
    rec = compute_parametric_recommendations(
        report,
        fine_check_enabled=(bool(fc_cfg['enabled']) if isinstance(fc_cfg, dict) and 'enabled' in fc_cfg else None),
    )
    cov = report.get('verification_coverage', rec['verification_coverage'])
    track = report.get('recommendation_track', rec['recommendation_track'])
    if cov not in VERIFICATION_COVERAGES or cov != rec['verification_coverage']:
        raise ValueError(f'Invalid or inconsistent verification_coverage: {cov!r}')
    if track not in RECOMMENDATION_TRACKS:
        raise ValueError(f'Invalid recommendation_track: {track!r}')
    if track != rec['recommendation_track']:
        if not (not report.get('fine_checks') and fc_cfg is None and track == 'not_final_checked'):
            raise ValueError(f'Inconsistent recommendation_track: {track!r} vs {rec["recommendation_track"]!r}')

    coarse_front = set(report.get('coarse_pareto_indices', rec['coarse_pareto_indices']))
    formal_front = set(report.get('formal_coarse_pareto_indices', rec['formal_coarse_pareto_indices']))
    verified_front = set(report.get('verified_pareto_indices', rec['verified_pareto_indices']))
    recommended = set(report.get('recommended_indices', rec['recommended_indices']))
    if (
        coarse_front != set(rec['coarse_pareto_indices'])
        or formal_front != set(rec['formal_coarse_pareto_indices'])
        or verified_front != set(rec['verified_pareto_indices'])
        or recommended != set(rec['recommended_indices'])
    ):
        raise ValueError('Saved Pareto or recommendation index sets disagree with study evidence')

    fine_checks = report.get('fine_checks') or {}
    param_keys = []
    for candidate in history:
        if isinstance(candidate, dict) and candidate.get('status') == 'completed' and isinstance(candidate.get('params'), dict):
            for k in candidate['params']:
                if k not in param_keys:
                    param_keys.append(k)

    rows = []
    for index, candidate in enumerate(history):
        if not isinstance(candidate, dict) or candidate.get('status') != 'completed':
            continue
        design_id = int(candidate['index'])
        objectives = candidate.get('objectives')
        if not isinstance(objectives, dict):
            raise ValueError(f'Completed design {design_id} is missing objectives')
        numeric = {
            'U': float(objectives['U']),
            'R': float(objectives['R']),
            'core_mass_kg': float(objectives['core_mass_kg']),
            'envelope_volume_m3': float(objectives['envelope_volume_m3']),
            'max_violation': float(objectives['max_violation']),
        }
        if not np.isfinite(list(numeric.values())).all():
            raise ValueError(f'Design {design_id} has nonfinite objectives')
        params = candidate.get('params') or {}
        param_vals = {}
        for k in param_keys:
            val = params.get(k)
            if val is not None:
                fval = float(val)
                if not np.isfinite(fval):
                    raise ValueError(f'Design {design_id} has nonfinite parameter {k}')
                param_vals[k] = fval
            else:
                param_vals[k] = None

        fc = fine_checks.get(str(design_id)) if isinstance(fine_checks, dict) else None
        fine_obj = fc.get('fine_objectives') if isinstance(fc, dict) else None
        fine_cmp = fc.get('comparison') if isinstance(fc, dict) else None
        rounding = fc.get('rounding') if isinstance(fc, dict) and isinstance(fc.get('rounding'), dict) else None
        low_re_rec = fc.get('low_re_heat_share') if isinstance(fc, dict) and isinstance(fc.get('low_re_heat_share'), dict) else None

        rc_obj = rounding.get('rounded_coarse_objectives') if isinstance(rounding, dict) else None
        rc_u = float(rc_obj['U']) if isinstance(rc_obj, dict) and 'U' in rc_obj else None
        rc_r = float(rc_obj['R']) if isinstance(rc_obj, dict) and 'R' in rc_obj else None
        fine_u = float(fine_obj['U']) if isinstance(fine_obj, dict) and 'U' in fine_obj else None
        fine_r = float(fine_obj['R']) if isinstance(fine_obj, dict) and 'R' in fine_obj else None
        delta_u_c = float(rounding['delta_U_coarse']) if isinstance(rounding, dict) and rounding.get('delta_U_coarse') is not None else None
        delta_r_c = float(rounding['delta_R_coarse']) if isinstance(rounding, dict) and rounding.get('delta_R_coarse') is not None else None
        delta_u_f = float(rounding['delta_U_fine']) if isinstance(rounding, dict) and rounding.get('delta_U_fine') is not None else None
        delta_r_f = float(rounding['delta_R_fine']) if isinstance(rounding, dict) and rounding.get('delta_R_fine') is not None else None
        fine_max_diff = (
            float(fine_cmp['max_rel_diff'])
            if isinstance(fine_cmp, dict) and fine_cmp.get('max_rel_diff') is not None
            else None
        )

        # Per-side low-Re heat shares: raw coarse, rounded coarse, and fine.
        cond_elig = candidate.get('condition_eligibility') if isinstance(candidate.get('condition_eligibility'), dict) else {}
        coarse_lr: dict[str, float | None] = {}
        for side in ('A', 'B'):
            vals = [
                float(c_el['low_re_heat_share'][side])
                for c_el in cond_elig.values()
                if isinstance(c_el, dict)
                and isinstance(c_el.get('low_re_heat_share'), dict)
                and c_el['low_re_heat_share'].get(side) is not None
            ]
            coarse_lr[side] = max(vals) if vals else None
        if isinstance(low_re_rec, dict) and isinstance(low_re_rec.get('raw_coarse_max'), dict):
            for side in ('A', 'B'):
                if coarse_lr[side] is None and low_re_rec['raw_coarse_max'].get(side) is not None:
                    coarse_lr[side] = float(low_re_rec['raw_coarse_max'][side])

        rc_lr_src = (
            low_re_rec.get('coarse_max')
            if isinstance(low_re_rec, dict) and isinstance(low_re_rec.get('coarse_max'), dict)
            else (
                fc['coarse_summary'].get('low_re_heat_share_max')
                if isinstance(fc, dict) and isinstance(fc.get('coarse_summary'), dict)
                else None
            )
        )
        fine_lr_src = (
            low_re_rec.get('fine_max')
            if isinstance(low_re_rec, dict) and isinstance(low_re_rec.get('fine_max'), dict)
            else (
                fc['fine_summary'].get('low_re_heat_share_max')
                if isinstance(fc, dict) and isinstance(fc.get('fine_summary'), dict)
                else None
            )
        )
        rc_lr = {
            side: (float(rc_lr_src[side]) if isinstance(rc_lr_src, dict) and rc_lr_src.get(side) is not None else None)
            for side in ('A', 'B')
        }
        fine_lr = {
            side: (float(fine_lr_src[side]) if isinstance(fine_lr_src, dict) and fine_lr_src.get(side) is not None else None)
            for side in ('A', 'B')
        }

        for name, val in (
            ('rounded_coarse_U', rc_u),
            ('rounded_coarse_R', rc_r),
            ('fine_U', fine_u),
            ('fine_R', fine_r),
            ('delta_U_coarse', delta_u_c),
            ('delta_R_coarse', delta_r_c),
            ('delta_U_fine', delta_u_f),
            ('delta_R_fine', delta_r_f),
            ('fine_max_rel_diff', fine_max_diff),
            ('coarse_low_re_heat_share_A', coarse_lr['A']),
            ('coarse_low_re_heat_share_B', coarse_lr['B']),
            ('rounded_coarse_low_re_heat_share_A', rc_lr['A']),
            ('rounded_coarse_low_re_heat_share_B', rc_lr['B']),
            ('fine_low_re_heat_share_A', fine_lr['A']),
            ('fine_low_re_heat_share_B', fine_lr['B']),
        ):
            if val is not None and not np.isfinite(val):
                raise ValueError(f'Design {design_id} has nonfinite {name}')
        flip_reasons = list(fc.get('flip_reasons') or ()) if isinstance(fc, dict) else []
        pvs = rec['point_statuses'].get(design_id, 'pending_fine_check')

        cond_checks = candidate.get('constraint_checks') or {}
        cond_metrics = {
            cid: {
                k: cond_checks[cid][k]
                for k in ('Q_W', 'Q_hot_W', 'dP_A_Pa', 'dP_B_Pa', 'dP_A_ratio', 'dP_B_ratio', 'feasible')
                if k in cond_checks[cid]
            }
            for cid in cond_checks
            if isinstance(cond_checks[cid], dict)
        }

        row = dict(
            history_index=index,
            design_id=design_id,
            **param_vals,
            U=numeric['U'],
            R=numeric['R'],
            heat_objective_unit=str(objectives.get('heat_objective_unit', '1')),
            core_mass_kg=numeric['core_mass_kg'],
            envelope_volume_m3=numeric['envelope_volume_m3'],
            max_violation=numeric['max_violation'],
            governing_heat_condition=str(objectives.get('governing_heat_condition', '')),
            governing_dp_condition=str(objectives.get('governing_dp_condition', '')),
            governing_dp_side=str(objectives.get('governing_dp_side', '')),
            feasible=bool(candidate.get('feasible')),
            coarse_formal_eligible=bool(candidate.get('coarse_formal_eligible')),
            coarse_exploration_eligible=bool(candidate.get('coarse_exploration_eligible')),
            coarse_low_re_heat_share_A=coarse_lr['A'],
            coarse_low_re_heat_share_B=coarse_lr['B'],
            point_verification_status=pvs,
            is_coarse_pareto=design_id in coarse_front,
            is_formal_coarse_pareto=design_id in formal_front,
            is_verified_pareto=design_id in verified_front,
            is_recommended=design_id in recommended,
            is_pareto=design_id in coarse_front,
            rounding_applied=bool(rounding.get('applied')) if isinstance(rounding, dict) else False,
            rounding_same_as_raw=rounding.get('same_as_raw') if isinstance(rounding, dict) else None,
            rounding_analytic_feasible=rounding.get('analytic_feasible') if isinstance(rounding, dict) else None,
            rounding_bound_clamped=json.dumps(
                list(rounding.get('bound_clamped_variables') or ()), ensure_ascii=False,
            ) if isinstance(rounding, dict) else '[]',
            rounded_params_json=json.dumps(
                rounding.get('rounded_params'), ensure_ascii=False,
            ) if isinstance(rounding, dict) and rounding.get('rounded_params') is not None else '',
            rounded_port_lengths_mm_json=json.dumps(
                rounding.get('rounded_port_lengths_mm'), ensure_ascii=False,
            ) if isinstance(rounding, dict) and rounding.get('rounded_port_lengths_mm') is not None else '',
            rounded_coarse_U=rc_u,
            rounded_coarse_R=rc_r,
            rounded_coarse_low_re_heat_share_A=rc_lr['A'],
            rounded_coarse_low_re_heat_share_B=rc_lr['B'],
            fine_U=fine_u,
            fine_R=fine_r,
            fine_low_re_heat_share_A=fine_lr['A'],
            fine_low_re_heat_share_B=fine_lr['B'],
            delta_U_coarse=delta_u_c,
            delta_R_coarse=delta_r_c,
            delta_U_fine=delta_u_f,
            delta_R_fine=delta_r_f,
            fine_max_rel_diff=fine_max_diff,
            fine_flip_reasons=json.dumps(flip_reasons, ensure_ascii=False),
            recommendation_track=track,
            verification_coverage=cov,
            condition_metrics_json=json.dumps(cond_metrics, ensure_ascii=False),
            directory=str(candidate['directory']),
            run_status=str(report['status']),
        )
        rows.append(row)

    if not rows:
        raise ValueError('No completed, usable optimization observations to export')
    usable_ids = {row['design_id'] for row in rows}
    for name, idx_set in (
        ('coarse_pareto_indices', coarse_front),
        ('formal_coarse_pareto_indices', formal_front),
        ('verified_pareto_indices', verified_front),
        ('recommended_indices', recommended),
    ):
        if not idx_set <= usable_ids:
            raise ValueError(f'{name} must identify completed, usable observations')

    sort_key = (
        (lambda r: (r['R'], -r['U'], r['design_id']))
        if mode == 'pareto_q_dp'
        else (lambda r: (r['core_mass_kg' if mode == 'min_mass' else 'envelope_volume_m3'], r['design_id']))
    )
    rec_sort_key = (
        (lambda r: (r['fine_R'] if r['fine_R'] is not None else r['R'], -(r['fine_U'] if r['fine_U'] is not None else r['U']), r['design_id']))
        if mode == 'pareto_q_dp'
        else sort_key
    )
    columns = list(rows[0])
    pareto_rows = sorted((row for row in rows if row['is_coarse_pareto']), key=sort_key)
    recommended_rows = sorted((row for row in rows if row['is_recommended']), key=rec_sort_key)
    x_axis, y_axis = _parametric_axis_labels(report)

    path.parent.mkdir(parents=True, exist_ok=True)
    with staged_files([path]) as stage:
        target = stage / path.name
        if path.suffix.lower() == '.csv':
            with target.open('w', newline='', encoding='utf-8-sig') as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        else:
            from openpyxl import Workbook

            workbook = Workbook()
            try:
                all_sheet = workbook.active
                all_sheet.title = 'all_designs'
                front_sheet = workbook.create_sheet('pareto_front')
                rec_sheet = workbook.create_sheet('recommended')
                for sheet, values in ((all_sheet, rows), (front_sheet, pareto_rows), (rec_sheet, recommended_rows)):
                    sheet.append(columns)
                    for row in values:
                        sheet.append([row[key] for key in columns])
                metadata = workbook.create_sheet('metadata')
                metadata.append(['key', 'value'])
                meta_keys = (
                    'format', 'status', 'method', 'dimension', 'objective_mode', 'objective_directions',
                    'verification_coverage', 'recommendation_track', 'recommendation_revision',
                    'coarse_pareto_indices', 'formal_coarse_pareto_indices', 'exploration_coarse_pareto_indices',
                    'verified_pareto_indices', 'recommended_indices', 'verified_pareto_scope',
                    'design_budget', 'n_evaluated', 'n_usable', 'n_failed', 'n_feasible', 'usable_fraction',
                    'stop_reason', 'failure_counts', 'ref_point', 'hypervolume', 'formal_hypervolume',
                    'exploration_hypervolume', 'hypervolume_status',
                    'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission',
                    'allow_calibration_transfer', 'allow_nu_re_extrapolation',
                    'per_side_accuracy_statement',
                )
                computed_fallback = {
                    'verification_coverage': cov,
                    'recommendation_track': track,
                    'recommendation_revision': int(report.get('recommendation_revision', 0)),
                    'coarse_pareto_indices': rec['coarse_pareto_indices'],
                    'formal_coarse_pareto_indices': rec['formal_coarse_pareto_indices'],
                    'exploration_coarse_pareto_indices': rec['exploration_coarse_pareto_indices'],
                    'verified_pareto_indices': rec['verified_pareto_indices'],
                    'recommended_indices': rec['recommended_indices'],
                    'verified_pareto_scope': rec['verified_pareto_scope'],
                }
                for key in meta_keys:
                    value = report.get(key, computed_fallback.get(key))
                    metadata.append([
                        key,
                        json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value,
                    ])
                req = report.get('parametric_requirements') or {}
                for key in ('solid_density_kg_m3', 'material_label'):
                    if key in req:
                        metadata.append([key, req[key]])
                metadata.append(['x_axis', x_axis])
                metadata.append(['y_axis', y_axis])
                workbook.save(target)
            finally:
                workbook.close()
    return dict(
        n_usable=len(rows),
        n_pareto=len(pareto_rows),
        n_recommended=len(recommended_rows),
        verification_coverage=cov,
        recommendation_track=track,
    )


def export_pareto_data(report, path):
    """Export the plotted native objectives, keeping archive IDs and run status."""
    path = Path(path)
    if path.suffix.lower() not in ('.csv', '.xlsx'):
        raise ValueError('Pareto data export requires .csv or .xlsx')
    if report.get('format') == 'optimization_parametric_v1':
        return _export_parametric_pareto_data(report, path)
    history = report['history']
    front = set(report['pareto_indices'])
    constrained = 'mass_requirements' in report
    rows = []
    for index, candidate in enumerate(history):
        if candidate['status'] != 'completed':
            continue
        objectives = candidate['objectives']
        if constrained:
            from .mass_design import constraint_keys
            keys = constraint_keys(report['mass_requirements'])
            values = {key: float(objectives[key]) for key in ('core_mass_kg', *keys)}
            feasible = all(values[key] <= 0 for key in keys)
            if candidate['feasible'] != feasible or (index in front and not feasible):
                raise ValueError('Selected core-mass designs must meet every constraint')
            details = dict(feasible=feasible,
                           constraint_checks=json.dumps(candidate['constraint_checks'], ensure_ascii=False),
                           mass_requirements=json.dumps(report['mass_requirements'], ensure_ascii=False))
            if 'mass_lower_bound' in report:
                details.update(mass_lower_bound=json.dumps(report['mass_lower_bound']),
                               stop_reason=report.get('stop_reason'),
                               design_budget=report['design_budget'], n_evaluated=report['n_evaluated'])
        else:
            values = {key: float(objectives[key]) for key in ('pressure_ratio', 'heat_gain_percent')}
            details = {}
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f'Design {candidate["index"]} has nonfinite objectives')
        rows.append(dict(history_index=index, design_id=candidate['index'], **values, **details,
                         is_pareto=index in front, directory=candidate['directory'],
                         run_status=report['status']))
    if not rows:
        raise ValueError('No completed, usable optimization observations to export')
    if not front <= {row['history_index'] for row in rows}:
        raise ValueError('Pareto indices must identify completed, usable observations')
    columns = list(rows[0])
    pareto_rows = sorted((row for row in rows if row['is_pareto']),
                         key=lambda row: row['core_mass_kg' if constrained else 'pressure_ratio'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with staged_files([path]) as stage:
        target = stage / path.name
        if path.suffix.lower() == '.csv':
            with target.open('w', newline='', encoding='utf-8-sig') as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        else:
            from openpyxl import Workbook
            workbook = Workbook()
            try:
                sheet = workbook.active
                sheet.title = 'all_designs'
                front_sheet = workbook.create_sheet('pareto_front')
                for sheet, values in ((sheet, rows), (front_sheet, pareto_rows)):
                    sheet.append(columns)
                    for row in values:
                        sheet.append([row[key] for key in columns])
                metadata = workbook.create_sheet('metadata')
                metadata.append(['key', 'value'])
                for key in ('status', 'method', 'dimension', 'field_spec', 'objective_directions',
                            'mass_requirements', 'mass_lower_bound', 'stop_reason',
                            'design_budget', 'n_evaluated'):
                    value = report.get(key)
                    metadata.append([key, json.dumps(value, ensure_ascii=False)
                                     if isinstance(value, dict) else value])
                for key in ('allow_low_re_corners', 'max_low_re_heat_share'):
                    if key in report:
                        metadata.append([key, report[key]])
                metadata.append(['x_axis', 'worst constraint residual [%]' if constrained else 'pressure_ratio [1]'])
                metadata.append(['y_axis', 'core_mass_kg [kg]' if constrained else 'heat_gain_percent [%]'])
                workbook.save(target)
            finally:
                workbook.close()
    return dict(n_usable=len(rows), n_pareto=len(pareto_rows))


def read_pareto_csv(path, decision_dim_expected=None):
    with open(path, newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        dimension = len(header) - 2 if decision_dim_expected is None else decision_dim_expected
        columns = [f'x{i}' for i in range(dimension)] + ['Q_W_per_m', 'dP_Pa']
        if dimension < 1 or len(header) != len(columns) or set(header) != set(columns):
            raise ValueError(f'Pareto CSV must contain x0..x{dimension - 1}, '
                             'Q_W_per_m and dP_Pa for the configured field layout')
        rows = []
        for index, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Pareto row {index} does not match the CSV columns')
            try:
                values = np.asarray([row[name] for name in columns], dtype=float)
            except ValueError as exc:
                raise ValueError(f'Pareto row {index} contains nonnumeric values') from exc
            if not np.all(np.isfinite(values)):
                raise ValueError(f'Pareto row {index} contains nonfinite values')
            rows.append(values)
    return np.asarray(rows, dtype=float).reshape(-1, len(columns))
