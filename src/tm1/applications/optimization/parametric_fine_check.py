from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
from time import monotonic, perf_counter, sleep
from typing import Any
from uuid import uuid4

from tm1.data_types.numeric_inputs import reject_boolean
from tm1.file_io.file_snapshot import copy_saved_file
from tm1.file_io.output_lock import LockBusy, hold_lock
from tm1.file_io.text_file import write_text
from tm1.postprocess.verification_policy import (
    FINE_DP_METRIC_TOL,
    FINE_METRIC_TOL,
    PER_SIDE_ACCURACY_STATEMENT,
    validate_fine_dp_metric_tol,
    validate_fine_metric_tol,
)
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

from .multi_condition import (
    condition_worker_count,
    evaluate_compact_condition_batch,
)
from .parametric_rounding import (
    ROUNDING_RULES_SPEC as ROUNDING_RULES_SPEC,
    _round_paired_ports_edges_mm as _round_paired_ports_edges_mm,
    _round_single_port_edges_mm as _round_single_port_edges_mm,
)
from .parametric_space import (
    ParametricSpace,
    resolve_preparation_extrap_allow,
)
from .pareto_metrics import (
    DEFAULT_K_FINE as DEFAULT_K_FINE,
    _objective_matrix as _objective_matrix,
    _pareto_mask_max as _pareto_mask_max,
    _tie_key as _tie_key,
    select_representative_points as select_representative_points,
)
from .fine_check_policy import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP as DEFAULT_CONSECUTIVE_FAILURE_STOP,
    DEFAULT_FAILURE_EXCLUSION_RADIUS as DEFAULT_FAILURE_EXCLUSION_RADIUS,
    DEFAULT_FINE_MAX_CELLS as DEFAULT_FINE_MAX_CELLS,
    DEFAULT_MAX_EXTRA_AFTER_FLIPS as DEFAULT_MAX_EXTRA_AFTER_FLIPS,
    DEFAULT_POOL_GLOBAL as DEFAULT_POOL_GLOBAL,
    DEFAULT_POOL_LOCAL as DEFAULT_POOL_LOCAL,
    DEFAULT_POOL_MAX_GLOBAL as DEFAULT_POOL_MAX_GLOBAL,
    DEFERRAL_FORMAT as DEFERRAL_FORMAT,
    FINE_CHECK_FORMAT as FINE_CHECK_FORMAT,
    FINE_CHECK_WATER_PROP_BIAS_FLOOR_K as FINE_CHECK_WATER_PROP_BIAS_FLOOR_K,
    FINE_CHECK_WATER_SUBCOOLING_TIER_K as FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    MAX_AUTO_FINE_CHECKS as MAX_AUTO_FINE_CHECKS,
    MAX_EXTRA_AFTER_FLIPS as MAX_EXTRA_AFTER_FLIPS,
    MAX_K_FINE as MAX_K_FINE,
    PARAMETRIC_OPTIMIZATION_FORMAT as PARAMETRIC_OPTIMIZATION_FORMAT,
    POINT_VERIFICATION_STATUSES as POINT_VERIFICATION_STATUSES,
    RECOMMENDATION_LABELS_ZH as RECOMMENDATION_LABELS_ZH,
    RECOMMENDATION_TRACKS as RECOMMENDATION_TRACKS,
    VERIFICATION_COVERAGES as VERIFICATION_COVERAGES,
    VERIFIED_PARETO_SCOPE as VERIFIED_PARETO_SCOPE,
    FineCheckBudgetConflictError as FineCheckBudgetConflictError,
    FineCheckEvidenceError as FineCheckEvidenceError,
    StaleRecommendationError as StaleRecommendationError,
    _CHECKED_POINT_STATUSES as _CHECKED_POINT_STATUSES,
    _ELIMINATED_POINT_STATUSES as _ELIMINATED_POINT_STATUSES,
    _batch_has_fatal_failure as _batch_has_fatal_failure,
    _extract_space_kwargs as _extract_space_kwargs,
    _outside_saved_search as _outside_saved_search,
    _saved_conditions as _saved_conditions,
    _space_with_rounded_ports as _space_with_rounded_ports,
    _validate_saved_parametric_policy as _validate_saved_parametric_policy,
    build_fine_condition_configs as build_fine_condition_configs,
    default_fine_check_config as default_fine_check_config,
    normalize_fine_check_config as normalize_fine_check_config,
    resolve_parametric_fine_grid as resolve_parametric_fine_grid,
    round_parametric_design as round_parametric_design,
    verify_saved_condition_case as verify_saved_condition_case,
)
from .fine_check_evidence import (
    _build_low_re_record as _build_low_re_record,
    _build_water_subcooling_record as _build_water_subcooling_record,
    _check_runtime_preparation_extrap_policy as _check_runtime_preparation_extrap_policy,
    _compute_objective_deltas as _compute_objective_deltas,
    _effective_water_tier_thresholds as _effective_water_tier_thresholds,
    _evaluate_fine_vs_coarse as _evaluate_fine_vs_coarse,
    _extract_low_re_by_condition as _extract_low_re_by_condition,
    _extract_water_margins_from_batch_doc as _extract_water_margins_from_batch_doc,
    _load_batch_evidence as _load_batch_evidence,
    _reconstruct_space_and_policy as _reconstruct_space_and_policy,
    _rounding_coarse_flip_reasons as _rounding_coarse_flip_reasons,
    _sha256_bytes as _sha256_bytes,
    _sha256_file as _sha256_file,
    _study_coarse_fingerprint as _study_coarse_fingerprint,
    _study_water_pairs as _study_water_pairs,
    _water_prop_upper_K as _water_prop_upper_K,
    _water_tier_metrics as _water_tier_metrics,
)
from .fine_check_recommendations import (
    _auto_budget_state as _auto_budget_state,
    _bo_has_two_distinct_usable_initial_designs as _bo_has_two_distinct_usable_initial_designs,
    _consecutive_failure_streak as _consecutive_failure_streak,
    _enforce_water_prop_ceiling as _enforce_water_prop_ceiling,
    apply_parametric_recommendations as apply_parametric_recommendations,
    audit_fine_check_evidence as audit_fine_check_evidence,
    compute_parametric_recommendations as compute_parametric_recommendations,
    expected_study_recommendation_summary as expected_study_recommendation_summary,
    validate_analytic_prescreen_record as validate_analytic_prescreen_record,
    validate_exhaustion_preconditions as validate_exhaustion_preconditions,
)

@contextmanager
def _acquire_study_lock(study_dir: Path, *, timeout_s: float = 15.0):
    lock_path = study_dir / '.tm1-study.lock'
    deadline = monotonic() + timeout_s
    while True:
        try:
            with hold_lock(lock_path):
                yield
                return
        except LockBusy:
            if monotonic() >= deadline:
                raise
            sleep(0.05)

def _snapshot_study_readonly_to_staging(source_dir: Path, destination_dir: Path) -> tuple[Path, Path]:
    src = source_dir.resolve(strict=True)
    dst = _outside_saved_search(src, destination_dir, 'the fine-check output directory must be outside the source study')
    if dst.exists():
        raise FileExistsError(f'The fine-check output directory exists: {dst}')
    src_in = src / 'optimization-input.json'
    src_rep = src / 'optimization.json'
    if not src_in.is_file() or not src_rep.is_file():
        raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')

    dst.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = dst.parent / f'.staging_{dst.name}_{uuid4().hex[:12]}'
    in_before = src_in.read_bytes()
    rep_before = src_rep.read_bytes()
    try:
        shutil.copytree(
            src,
            stage_dir,
            copy_function=copy_saved_file,
            ignore=lambda directory, names: {'.tm1-study.lock'} if Path(directory) == src else set(),
        )
        in_after = src_in.read_bytes()
        rep_after = src_rep.read_bytes()
        if (
            in_before != in_after
            or rep_before != rep_after
            or (stage_dir / 'optimization-input.json').read_bytes() != in_before
            or (stage_dir / 'optimization.json').read_bytes() != rep_before
        ):
            raise FineCheckEvidenceError('source study changed during read-only snapshot copy')
        return stage_dir, dst
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

def _publish_staged_study_dir(stage_dir: Path, target_dir: Path, control: RunControl) -> None:
    control.check_cancelled()
    lock_file = stage_dir / '.tm1-study.lock'
    if lock_file.exists():
        try:
            lock_file.unlink()
        except OSError:
            pass
    if target_dir.exists():
        raise FileExistsError(f'The fine-check output directory exists: {target_dir}')
    os.replace(stage_dir, target_dir)

def _check_pause(pause_check, study_dir: Path) -> None:
    if pause_check is not None and pause_check():
        raise PausedRun(study_dir / 'optimization.json')

def _run_single_point_solve(
    *, study_dir: Path, design_index: int, row: Mapping[str, Any], space: ParametricSpace,
    requirements: Mapping[str, Any], policy: Mapping[str, Any], expected_cids: Sequence[str],
    fine_grid: tuple[int, int, int], fine_fixed_port_x_cells: tuple[int, ...] | None,
    fine_metric_tol: float, fine_dp_metric_tol: float = FINE_DP_METRIC_TOL, trigger: str,
    control: RunControl, workers: int | None, on_update=None, pause_check=None,
    allow_water_subcooling_deferral: bool = False, water_pairs: Sequence[tuple[str, str]] = (),
    water_tier_subcool_K: float = FINE_CHECK_WATER_SUBCOOLING_TIER_K,
    water_tier_prop_bias_K: float = FINE_CHECK_WATER_PROP_BIAS_FLOOR_K,
    water_bias_source_indices: Sequence[int] = (), enforce_water_prop_ceiling: bool | None = None,
) -> tuple[Path, dict[str, Any], str, bool]:
    control.check_cancelled()
    _check_pause(pause_check, study_dir)
    raw_coarse_inputs = space.build_condition_configs(row['x_decision'])
    raw_coarse_ev = _load_batch_evidence(
        study_dir / row['directory'], requirements, expected_cids, policy,
        label=f'coarse design {design_index}', expected_grid=space.coarse_grid,
        expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
        expected_inputs=raw_coarse_inputs, water_margin_mode='require',
    )
    rounding = round_parametric_design(space, row['x_decision'])
    fine_root = study_dir / 'fine_checks'
    fine_root.mkdir(parents=True, exist_ok=True)
    run_tag = uuid4().hex[:12]
    staging_dir = fine_root / f'.staging_design_{design_index:04d}_{run_tag}'
    rc_staging_dir = fine_root / f'.staging_coarse_{design_index:04d}_{run_tag}'
    final_rel_dir = f'fine_checks/design_{design_index:04d}_{run_tag}'
    started = perf_counter()
    coarse_fixed = list(space.base_config.flags.fixed_port_x_cells) if space.base_config.flags.fixed_port_x_cells is not None else None
    fine_fixed = list(fine_fixed_port_x_cells) if fine_fixed_port_x_cells is not None else None

    def _write_staged(record: dict[str, Any], filename: str, is_def: bool):
        rpath = staging_dir / filename
        write_text(rpath, json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        return staging_dir, record, _sha256_file(rpath), is_def

    def _make_fc(*, rc_ev, fine_ev, rc_dir, status, fail_kind, flips, comparison=None, diag_cmp=None,
                 fine_obj=None, fine_chk=None, phys_fail=(), qual_flips=(), du_c=None, dr_c=None, du_f=None, dr_f=None):
        return {
            'format': FINE_CHECK_FORMAT, 'design_index': design_index, 'trigger': trigger,
            'directory': final_rel_dir, 'record_file': f'{final_rel_dir}/fine_check.json',
            'coarse_grid': list(space.coarse_grid), 'fine_grid': list(fine_grid),
            'coarse_fixed_port_x_cells': coarse_fixed, 'fine_fixed_port_x_cells': fine_fixed,
            'fine_metric_tol': float(fine_metric_tol), 'fine_dp_metric_tol': float(fine_dp_metric_tol),
            'policy': deepcopy(policy),
            'rounding': {
                **rounding, 'coarse_rounded_directory': rc_dir,
                'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                'rounded_coarse_objectives': deepcopy(rc_ev['objectives']) if rc_ev else None,
                'fine_objectives': deepcopy(fine_obj),
                'delta_U_coarse': du_c, 'delta_R_coarse': dr_c, 'delta_U_fine': du_f, 'delta_R_fine': dr_f,
            },
            'low_re_heat_share': _build_low_re_record(raw_coarse_ev, rc_ev, fine_ev),
            'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rc_ev, fine_ev),
            'point_verification_status': status, 'failure_kind': fail_kind, 'flip_reasons': list(flips),
            'comparison': comparison, 'diagnostic_comparison': diag_cmp,
            'raw_coarse_summary': raw_coarse_ev['stage_summary'],
            'coarse_summary': rc_ev['stage_summary'] if rc_ev else None,
            'fine_summary': fine_ev['stage_summary'] if fine_ev else None,
            'fine_objectives': fine_obj, 'fine_constraint_checks': fine_chk,
            'physical_failures': list(phys_fail), 'qualification_flips': list(qual_flips),
            'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
            'elapsed_s': float(perf_counter() - started),
        }

    def _run_batch(inputs, out_dir, mid_ckpt):
        extra = {'pause_check': pause_check} if pause_check is not None else {}
        evaluate_compact_condition_batch(
            inputs, output_dir=out_dir, baseline=None, control=control, workers=worker_count,
            resume_saved=False, allow_nu_re_extrapolation=False,
            allow_low_re_corners=policy['allow_low_re_corners'],
            max_low_re_heat_share=policy['max_low_re_heat_share'],
            allow_df_speed_admission=policy['allow_df_speed_admission'],
            allow_calibration_transfer=policy['allow_calibration_transfer'],
            mid_solve_checkpoint=mid_ckpt, low_re_eligibility_cap=policy['max_low_re_heat_share'],
            include_low_re_margin=policy['allow_low_re_corners'],
            collect_water_subcooling_margin=True, on_update=on_update, **extra,
        )

    try:
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        if not rounding['analytic_feasible']:
            staging_dir.mkdir(parents=True, exist_ok=False)
            rec = _make_fc(rc_ev=None, fine_ev=None, rc_dir=None, status='flipped', fail_kind='rounding_analytic',
                           flips=[f'rounding_analytic_reject:{r}' for r in rounding['analytic_reasons']])
            return _write_staged(rec, 'fine_check.json', False)

        rounded_x = rounding['rounded_x_decision']
        assert rounded_x is not None
        rounded_space = _space_with_rounded_ports(space, rounding)
        worker_count = condition_worker_count(workers, len(expected_cids), control)
        if rounding['same_as_raw']:
            rounded_coarse_ev, rc_rel_dir = raw_coarse_ev, str(row['directory'])
        else:
            rc_inputs = rounded_space.build_condition_configs(rounded_x)
            _run_batch(rc_inputs, rc_staging_dir, False)
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            rounded_coarse_ev = _load_batch_evidence(
                rc_staging_dir, requirements, expected_cids, policy,
                label=f'rounded coarse design {design_index}', expected_grid=space.coarse_grid,
                expected_fixed_port_x_cells=space.base_config.flags.fixed_port_x_cells,
                expected_inputs=rc_inputs, require_completed_batch=True, water_margin_mode='require',
            )
            rc_rel_dir = f'{final_rel_dir}/coarse_rounded'

        du_c, dr_c = _compute_objective_deltas(raw_coarse_ev['objectives'], rounded_coarse_ev['objectives'])
        rc_flips = [] if rounded_coarse_ev['physical_failures'] else _rounding_coarse_flip_reasons(raw_coarse_ev, rounded_coarse_ev)
        if rounded_coarse_ev['physical_failures'] or rc_flips:
            staging_dir.mkdir(parents=True, exist_ok=False)
            if not rounding['same_as_raw']:
                os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
            if rounded_coarse_ev['physical_failures']:
                st, fk, fl = 'fine_failed_physical', str(rounded_coarse_ev['physical_failures'][0].get('failure_kind', 'other')), []
            else:
                st = 'flipped'
                fk = str(rounded_coarse_ev['qualification_flips'][0].get('failure_kind', 'applicability')) if rounded_coarse_ev['qualification_flips'] else None
                fl = rc_flips
            rec = _make_fc(rc_ev=rounded_coarse_ev, fine_ev=None, rc_dir=rc_rel_dir, status=st, fail_kind=fk, flips=fl,
                           phys_fail=rounded_coarse_ev['physical_failures'], qual_flips=rounded_coarse_ev['qualification_flips'],
                           du_c=du_c, dr_c=dr_c)
            return _write_staged(rec, 'fine_check.json', False)

        if allow_water_subcooling_deferral and water_pairs:
            enforce_prop = not resolve_preparation_extrap_allow(space.base_config) if enforce_water_prop_ceiling is None else bool(enforce_water_prop_ceiling)
            prop_upper_K = _water_prop_upper_K()
            t_kw = dict(b_subcool_K=float(water_tier_subcool_K), b_prop_K=float(water_tier_prop_bias_K),
                        prop_upper_K=prop_upper_K, enforce_prop_ceiling=enforce_prop)
            raw_t1, _, raw_mm, raw_tm = _water_tier_metrics(raw_coarse_ev.get('water_subcooling_margin'), water_pairs, **t_kw)
            rc_t1, _, rc_mm, rc_tm = _water_tier_metrics(rounded_coarse_ev.get('water_subcooling_margin'), water_pairs, **t_kw)
            if raw_t1 and not rc_t1:
                def_dir = f'fine_checks/deferral_design_{design_index:04d}_{run_tag}'
                staging_dir.mkdir(parents=True, exist_ok=False)
                if not rounding['same_as_raw']:
                    os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
                def_rec: dict[str, Any] = {
                    'format': DEFERRAL_FORMAT, 'design_index': design_index, 'trigger': 'automatic',
                    'directory': def_dir, 'record_file': f'{def_dir}/deferral.json',
                    'reason': 'rounded_coarse_water_subcooling_below_tier',
                    'tier_threshold_K': float(water_tier_subcool_K),
                    'water_prop_upper_K': float(prop_upper_K) if enforce_prop else None,
                    'water_tmax_bias_K': float(water_tier_prop_bias_K) if enforce_prop else None,
                    'bias_source_indices': sorted(int(v) for v in water_bias_source_indices),
                    'raw_coarse_min_margin_lo_K': float(raw_mm) if raw_mm is not None else None,
                    'rounded_coarse_min_margin_lo_K': float(rc_mm) if rc_mm is not None else None,
                    'raw_coarse_max_tmax_K': float(raw_tm) if raw_tm is not None else None,
                    'rounded_coarse_max_tmax_K': float(rc_tm) if rc_tm is not None else None,
                    'coarse_grid': list(space.coarse_grid), 'coarse_fixed_port_x_cells': coarse_fixed,
                    'policy': deepcopy(policy),
                    'rounding': {
                        **rounding,
                        'coarse_rounded_directory': str(row['directory']) if rounding['same_as_raw'] else f'{def_dir}/coarse_rounded',
                        'raw_coarse_objectives': deepcopy(raw_coarse_ev['objectives']),
                        'rounded_coarse_objectives': deepcopy(rounded_coarse_ev['objectives']),
                        'fine_objectives': None, 'delta_U_coarse': du_c, 'delta_R_coarse': dr_c,
                        'delta_U_fine': None, 'delta_R_fine': None,
                    },
                    'water_subcooling_margin': _build_water_subcooling_record(raw_coarse_ev, rounded_coarse_ev, None),
                    'raw_coarse_summary': raw_coarse_ev['stage_summary'],
                    'coarse_summary': rounded_coarse_ev['stage_summary'],
                    'elapsed_s': float(perf_counter() - started),
                }
                return _write_staged(def_rec, 'deferral.json', True)

        fine_inputs = build_fine_condition_configs(rounded_space, rounded_x, fine_grid, fine_fixed_port_x_cells)
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        _run_batch(fine_inputs, staging_dir, True)
        control.check_cancelled()
        _check_pause(pause_check, study_dir)
        if not rounding['same_as_raw']:
            os.replace(rc_staging_dir, staging_dir / 'coarse_rounded')
        fine_ev = _load_batch_evidence(
            staging_dir, requirements, expected_cids, policy,
            label=f'fine design {design_index}', expected_grid=fine_grid,
            expected_fixed_port_x_cells=fine_fixed_port_x_cells, expected_inputs=fine_inputs,
            require_completed_batch=True, water_margin_mode='require',
        )
        verdict = _evaluate_fine_vs_coarse(rounded_coarse_ev, fine_ev, fine_metric_tol=fine_metric_tol, fine_dp_metric_tol=fine_dp_metric_tol)
        du_f, dr_f = _compute_objective_deltas(raw_coarse_ev['objectives'], verdict['fine_objectives'])
        rec = _make_fc(
            rc_ev=rounded_coarse_ev, fine_ev=fine_ev, rc_dir=rc_rel_dir,
            status=verdict['point_verification_status'], fail_kind=verdict['failure_kind'], flips=verdict['flip_reasons'],
            comparison=verdict['comparison'], diag_cmp=verdict['diagnostic_comparison'],
            fine_obj=verdict['fine_objectives'], fine_chk=verdict['fine_constraint_checks'],
            phys_fail=verdict['physical_failures'], qual_flips=verdict['qualification_flips'],
            du_c=du_c, dr_c=dr_c, du_f=du_f, dr_f=dr_f,
        )
        return _write_staged(rec, 'fine_check.json', False)
    except PausedRun as exc:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise PausedRun(study_dir / 'optimization.json') from exc
    except BaseException:
        shutil.rmtree(rc_staging_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _check_study_tolerance_consistency(record: Mapping[str, Any], frozen: Mapping[str, Any], *, req_tol: float, req_dp_tol: float) -> None:
    raw_stored = record.get('fine_check_config') or frozen.get('fine_check')
    stored = normalize_fine_check_config(raw_stored) if raw_stored is not None else None
    if stored is not None and (float(stored['fine_metric_tol']) != req_tol or float(stored['fine_dp_metric_tol']) != req_dp_tol):
        raise FineCheckBudgetConflictError('requested fine-check tolerances differ from study stored tolerances')
    for key, entry in (record.get('fine_checks') or {}).items():
        if isinstance(entry, Mapping) and (entry.get('fine_metric_tol') != req_tol or entry.get('fine_dp_metric_tol') != req_dp_tol):
            raise FineCheckBudgetConflictError(f'design {key}: committed fine-check tolerances differ from requested')


def _commit_staged_entry(
    study_dir: Path, design_index: int, staging_dir: Path, record_doc: dict[str, Any], record_sha: str,
    *, is_deferral: bool, base_fingerprint: str, expected_revision: int | None = None,
    control: RunControl = RunControl(), pause_check=None, budget_cfg: Mapping[str, Any] | None = None,
    time_to_first_verified_s: float | None = None, auto_fine_check_elapsed_s: float | None = None,
) -> dict[str, Any]:
    input_path, report_path = study_dir / 'optimization-input.json', study_dir / 'optimization.json'
    final_dir = study_dir / Path(str(record_doc['directory']))
    filename = 'deferral.json' if is_deferral else 'fine_check.json'
    try:
        with _acquire_study_lock(study_dir):
            control.check_cancelled()
            _check_pause(pause_check, study_dir)
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study files disappeared before commit')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            latest = json.loads(report_path.read_text(encoding='utf-8'))
            if latest.get('status') != 'completed':
                raise ValueError(f'fine checks require a completed study, got status={latest.get("status")!r}')
            if _study_coarse_fingerprint(input_path, latest) != base_fingerprint:
                raise FineCheckEvidenceError('concurrent tamper detected before commit')
            audit_fine_check_evidence(study_dir, latest, frozen=frozen, strict=True)
            cur_rev = int(latest.get('recommendation_revision', 0))
            if expected_revision is not None and cur_rev != expected_revision:
                raise StaleRecommendationError(f'expected revision {expected_revision}, got {cur_rev}')
            checks = latest.setdefault('fine_checks', {})
            defs = latest.setdefault('auto_fine_check_deferrals', {})
            if str(design_index) in checks or (is_deferral and str(design_index) in defs):
                raise StaleRecommendationError(f'design {design_index} already committed at revision {cur_rev}')
            if not is_deferral:
                _check_study_tolerance_consistency(latest, frozen, req_tol=float(record_doc['fine_metric_tol']), req_dp_tol=float(record_doc['fine_dp_metric_tol']))
            if is_deferral or record_doc.get('trigger') == 'automatic':
                eff_cfg = latest.get('fine_check_config') or budget_cfg
                auto_att, _, allowed, _ = _auto_budget_state(latest, normalize_fine_check_config(eff_cfg) if eff_cfg is not None else None)
                need = auto_att + 1 if is_deferral else auto_att
                if need >= allowed or need >= MAX_AUTO_FINE_CHECKS:
                    raise StaleRecommendationError(f'automatic fine-check budget exhausted ({auto_att}/{allowed})')
            sbytes = (staging_dir / filename).read_bytes()
            if _sha256_bytes(sbytes) != record_sha:
                raise FineCheckEvidenceError(f'design {design_index}: staged {filename} SHA mismatch')
            staged_doc = json.loads(sbytes.decode('utf-8'))
            new_rev = cur_rev + 1
            entry = {**staged_doc, 'design_index': design_index, 'record_sha256': record_sha, 'published_revision': new_rev}
            entry.pop('format', None)
            entry.pop('policy', None)
            entry.pop('per_side_accuracy_statement', None)
            (defs if is_deferral else checks)[str(design_index)] = entry
            latest['recommendation_revision'] = new_rev
            fc_sum = latest.setdefault('fine_check_summary', {})
            if time_to_first_verified_s is not None and fc_sum.get('time_to_first_verified_s') is None:
                fc_sum['time_to_first_verified_s'] = float(time_to_first_verified_s)
            if auto_fine_check_elapsed_s is not None:
                fc_sum['auto_fine_check_elapsed_s'] = float(auto_fine_check_elapsed_s)
            apply_parametric_recommendations(latest)
            payload = json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
            os.replace(staging_dir, final_dir)
            try:
                write_text(report_path, payload)
            except BaseException:
                shutil.rmtree(final_dir, ignore_errors=True)
                raise
            return latest
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _select_next_auto_candidate(
    rec: Mapping[str, Any], space: ParametricSpace, *, k_fine: int, objective_mode: str,
    verified_water_margins: Mapping[int, Mapping[str, Any] | None] | None = None,
    enforce_water_prop_ceiling: bool | None = None,
) -> tuple[int | None, bool]:
    history = rec.get('history') or ()
    fine_checks = rec.get('fine_checks') or {}
    deferred_set = {int(k) for k in (rec.get('auto_fine_check_deferrals') or {}) if isinstance(k, str) and k.isdigit()}
    water_pairs = _study_water_pairs(space)
    enforce_prop = not resolve_preparation_extrap_allow(space.base_config) if enforce_water_prop_ceiling is None else bool(enforce_water_prop_ceiling)
    prop_upper_K = _water_prop_upper_K() if water_pairs else 0.0
    b_subcool_K, b_prop_K, _ = _effective_water_tier_thresholds(fine_checks, water_pairs)
    by_idx = {int(r['index']): r for r in history if isinstance(r, Mapping) and 'index' in r}

    f_active, f_passed, f_pending, e_active, e_passed = [], set(), 0, [], set()
    for row in history:
        if not isinstance(row, Mapping) or row.get('status') != 'completed' or not bool(row.get('feasible')):
            continue
        idx = int(row['index'])
        st = str((fine_checks.get(str(idx)) or {}).get('point_verification_status', 'pending_fine_check'))
        if row.get('coarse_formal_eligible'):
            if st == 'passed_formal':
                f_passed.add(idx); f_active.append(idx)
            elif st == 'pending_fine_check':
                f_pending += 1; f_active.append(idx)
        elif row.get('coarse_exploration_eligible'):
            if st == 'passed_exploration':
                e_passed.add(idx); e_active.append(idx)
            elif st == 'pending_fine_check':
                e_active.append(idx)

    def _pick(pool: list[int], passed: set[int]) -> tuple[int | None, bool]:
        if len(passed) >= k_fine:
            return None, False
        if not water_pairs:
            for idx in select_representative_points(history, pool, objective_mode=objective_mode, k_target=k_fine):
                if str(idx) not in fine_checks:
                    return idx, False
            return None, False
        rows = [by_idx[i] for i in sorted(set(pool)) if i in by_idx]
        if not rows:
            return None, False
        front = [int(r['index']) for r, keep in zip(rows, _pareto_mask_max(_objective_matrix(rows, objective_mode, use_fine=False))) if keep]
        t1_pass, t1_unk, t2_pass, t2_unk, headrooms = set(), [], set(), [], {}
        for idx in front:
            wm = verified_water_margins[idx] if verified_water_margins and idx in verified_water_margins else by_idx[idx].get('water_subcooling_margin')
            is_t1, hr, _, _ = _water_tier_metrics(wm, water_pairs, b_subcool_K=b_subcool_K, b_prop_K=b_prop_K, prop_upper_K=prop_upper_K, enforce_prop_ceiling=enforce_prop)
            headrooms[idx] = hr
            if idx in passed:
                (t1_pass if is_t1 else t2_pass).add(idx)
            elif str(idx) not in fine_checks and idx not in deferred_set:
                (t1_unk if is_t1 else t2_unk).append(idx)
        if t1_unk:
            for idx in select_representative_points(history, sorted(t1_pass | set(t1_unk)), objective_mode=objective_mode, k_target=k_fine):
                if str(idx) not in fine_checks and idx not in deferred_set:
                    rem = [i for i in t1_unk if i != idx]
                    has_other = bool(rem) and any(str(i) not in fine_checks and i not in deferred_set and i != idx for i in select_representative_points(history, sorted(t1_pass | set(rem)), objective_mode=objective_mode, k_target=k_fine))
                    return idx, has_other
            return None, False
        if t1_pass or not t2_unk:
            return None, False
        groups: dict[tuple[int, float], list[int]] = {}
        for idx in sorted(t2_pass | set(t2_unk)):
            hr = headrooms[idx]
            groups.setdefault((0, -float(hr)) if hr is not None else (1, 0.0), []).append(idx)
        higher = 0
        for gkey in sorted(groups):
            gm = groups[gkey]
            if not [i for i in gm if i not in t2_pass]:
                higher += len(gm)
                continue
            if k_fine - higher <= 0:
                return None, False
            for idx in select_representative_points(history, gm, objective_mode=objective_mode, k_target=k_fine - higher):
                if str(idx) not in fine_checks and idx not in deferred_set:
                    return idx, False
            higher += sum(1 for i in gm if i in t2_pass)
        return None, False

    if f_active:
        cand, other = _pick(f_active, f_passed)
        if cand is not None or f_passed or f_pending > 0:
            return cand, other
    return _pick(e_active, e_passed) if e_active else (None, False)


def verify_parametric_design(
    study_dir: str | Path, design_index: int, *, output_dir: str | Path | None = None,
    fine_grid: Sequence[int] | None = None, fine_fixed_port_x_cells: Sequence[int] | None = None,
    fine_metric_tol: float = FINE_METRIC_TOL, fine_dp_metric_tol: float = FINE_DP_METRIC_TOL,
    expected_revision: int | None = None, control: RunControl = RunControl(), workers: int | None = None, on_update=None,
) -> dict[str, Any]:
    reject_boolean(design_index)
    if type(design_index) is not int or design_index < 0:
        raise ValueError(f'design_index must be an integer >= 0, got {design_index!r}')
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    tol, dp_tol = validate_fine_metric_tol(fine_metric_tol), validate_fine_dp_metric_tol(fine_dp_metric_tol)
    control.check_cancelled()
    source_dir = Path(study_dir).resolve(strict=True)
    stage_dir, target_dir = _snapshot_study_readonly_to_staging(source_dir, Path(output_dir)) if output_dir is not None else (None, None)
    work_dir = stage_dir if stage_dir is not None else source_dir
    try:
        with _acquire_study_lock(work_dir):
            input_path, report_path = work_dir / 'optimization-input.json', work_dir / 'optimization.json'
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            record = json.loads(report_path.read_text(encoding='utf-8'))
            if record.get('status') != 'completed':
                raise ValueError(f'fine checks require a completed study, got status={record.get("status")!r}')
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen, check_runtime_extrap_drift=True)
            audit_fine_check_evidence(work_dir, record, frozen=frozen, strict=True)
            resolved_grid, resolved_fixed = resolve_parametric_fine_grid(space, fine_grid=fine_grid, fine_fixed_port_x_cells=fine_fixed_port_x_cells)
            history = record.get('history') or []
            if design_index >= len(history) or history[design_index].get('status') != 'completed':
                raise ValueError(f'design_index {design_index} is not a completed parametric design')
            cur_rev = int(record.get('recommendation_revision', 0))
            if expected_revision is not None and cur_rev != expected_revision:
                raise StaleRecommendationError(f'expected revision {expected_revision}, got {cur_rev}')
            if str(design_index) in (record.get('fine_checks') or {}):
                raise StaleRecommendationError(f'design {design_index} already has a committed fine check')
            _check_study_tolerance_consistency(record, frozen, req_tol=tol, req_dp_tol=dp_tol)
            base_fp = _study_coarse_fingerprint(input_path, record)
            row = deepcopy(history[design_index])

        staging_dir, fc_record, record_sha, _ = _run_single_point_solve(
            study_dir=work_dir, design_index=design_index, row=row, space=space, requirements=requirements,
            policy=policy, expected_cids=expected_cids, fine_grid=resolved_grid, fine_fixed_port_x_cells=resolved_fixed,
            fine_metric_tol=tol, fine_dp_metric_tol=dp_tol, trigger='on_demand', control=control, workers=workers, on_update=on_update,
        )
        result = _commit_staged_entry(
            work_dir, design_index, staging_dir, fc_record, record_sha, is_deferral=False,
            base_fingerprint=base_fp, expected_revision=expected_revision, control=control,
        )
        if stage_dir is not None and target_dir is not None:
            _publish_staged_study_dir(stage_dir, target_dir, control)
        return result
    except BaseException:
        if stage_dir is not None:
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def run_automatic_fine_checks(
    study_dir: str | Path, *, output_dir: str | Path | None = None, fine_check: Mapping[str, Any] | None = None,
    expected_revision: int | None = None, control: RunControl = RunControl(), workers: int | None = None,
    on_update=None, pause_check=None, _progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = normalize_fine_check_config(fine_check) if fine_check is not None else default_fine_check_config(enabled=True)
    assert cfg is not None
    if expected_revision is not None:
        reject_boolean(expected_revision)
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError(f'expected_revision must be an integer >= 0, got {expected_revision!r}')
    control.check_cancelled()
    source_dir = Path(study_dir).resolve(strict=True)
    _check_pause(pause_check, source_dir)
    stage_dir, publish_target = _snapshot_study_readonly_to_staging(source_dir, Path(output_dir)) if output_dir is not None else (None, None)
    work_dir = stage_dir if stage_dir is not None else source_dir
    try:
        with _acquire_study_lock(work_dir):
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            input_path, report_path = work_dir / 'optimization-input.json', work_dir / 'optimization.json'
            if not input_path.is_file() or not report_path.is_file():
                raise FineCheckEvidenceError('study_dir must contain optimization-input.json and optimization.json')
            frozen = json.loads(input_path.read_text(encoding='utf-8'))
            latest = json.loads(report_path.read_text(encoding='utf-8'))
            if latest.get('status') != 'completed':
                raise ValueError(f'fine checks require a completed study, got status={latest.get("status")!r}')
            space, requirements, policy, expected_cids = _reconstruct_space_and_policy(frozen, check_runtime_extrap_drift=True)
            verified_wm = audit_fine_check_evidence(work_dir, latest, frozen=frozen, strict=True)['audited_coarse_water_margins']
            resolved_grid, resolved_fixed = resolve_parametric_fine_grid(space, fine_grid=cfg['fine_grid'], fine_fixed_port_x_cells=cfg['fine_fixed_port_x_cells'])
            cur_rev = int(latest.get('recommendation_revision', 0))
            if expected_revision is not None and cur_rev != expected_revision:
                raise StaleRecommendationError(f'expected revision {expected_revision}, got {cur_rev}')
            _check_study_tolerance_consistency(latest, frozen, req_tol=float(cfg['fine_metric_tol']), req_dp_tol=float(cfg['fine_dp_metric_tol']))
            auto_att, _, allowed, max_chk = _auto_budget_state(latest, cfg)
            if auto_att > allowed or auto_att > max_chk:
                raise FineCheckBudgetConflictError(f'automatic fine_check budget smaller than already recorded ({auto_att})')
            base_fp = _study_coarse_fingerprint(input_path, latest)
            latest['fine_check_config'] = deepcopy(cfg)
            latest.setdefault('fine_checks', {})
            latest.setdefault('auto_fine_check_deferrals', {})
            latest.setdefault('recommendation_revision', cur_rev)
            apply_parametric_recommendations(latest, fine_check_config=cfg)
            write_text(report_path, json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
            if _progress is not None:
                _progress.update(revision=cur_rev, fine_check_config=deepcopy(cfg))

        if not cfg['enabled']:
            if stage_dir is not None and publish_target is not None:
                _publish_staged_study_dir(stage_dir, publish_target, control)
            return latest

        k_fine, tol, dp_tol = int(cfg['k_fine']), float(cfg['fine_metric_tol']), float(cfg['fine_dp_metric_tol'])
        obj_mode = str(latest.get('objective_mode', 'pareto_q_dp'))
        water_pairs = _study_water_pairs(space)
        enforce_prop = _enforce_water_prop_ceiling(frozen, space)
        auto_started, first_verified_s = perf_counter(), None

        while True:
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            auto_att, _, allowed, _ = _auto_budget_state(latest, cfg)
            if auto_att >= allowed or auto_att >= MAX_AUTO_FINE_CHECKS:
                break
            b_sub, b_prop, bias_src = _effective_water_tier_thresholds(latest.get('fine_checks') or {}, water_pairs)
            next_idx, has_other = _select_next_auto_candidate(
                latest, space, k_fine=k_fine, objective_mode=obj_mode,
                verified_water_margins=verified_wm, enforce_water_prop_ceiling=enforce_prop,
            )
            if next_idx is None:
                break
            allow_defer = bool(water_pairs and has_other and auto_att + 1 < allowed and auto_att + 1 < MAX_AUTO_FINE_CHECKS)
            staging_dir, staged_rec, record_sha, is_def = _run_single_point_solve(
                study_dir=work_dir, design_index=next_idx, row=deepcopy(latest['history'][next_idx]),
                space=space, requirements=requirements, policy=policy, expected_cids=expected_cids,
                fine_grid=resolved_grid, fine_fixed_port_x_cells=resolved_fixed,
                fine_metric_tol=tol, fine_dp_metric_tol=dp_tol, trigger='automatic', control=control,
                workers=workers, on_update=on_update, pause_check=pause_check,
                allow_water_subcooling_deferral=allow_defer, water_pairs=water_pairs,
                water_tier_subcool_K=b_sub, water_tier_prop_bias_K=b_prop,
                water_bias_source_indices=bias_src, enforce_water_prop_ceiling=enforce_prop,
            )
            elapsed_now = perf_counter() - auto_started
            if not is_def and first_verified_s is None and staged_rec['point_verification_status'] in ('passed_formal', 'passed_exploration'):
                first_verified_s = elapsed_now
            latest = _commit_staged_entry(
                work_dir, next_idx, staging_dir, staged_rec, record_sha, is_deferral=is_def,
                base_fingerprint=base_fp, expected_revision=int(latest.get('recommendation_revision', 0)),
                control=control, pause_check=pause_check, budget_cfg=cfg,
                time_to_first_verified_s=None if is_def else first_verified_s,
                auto_fine_check_elapsed_s=elapsed_now,
            )
            if _progress is not None:
                _progress.update(revision=int(latest.get('recommendation_revision', 0)), fine_check_config=deepcopy(latest.get('fine_check_config')))

        with _acquire_study_lock(work_dir):
            control.check_cancelled()
            _check_pause(pause_check, work_dir)
            latest = json.loads((work_dir / 'optimization.json').read_text(encoding='utf-8'))
            if _study_coarse_fingerprint(work_dir / 'optimization-input.json', latest) != base_fp:
                raise FineCheckEvidenceError('concurrent tamper detected before finalizing automatic fine checks')
            fc_sum = latest.get('fine_check_summary')
            if isinstance(fc_sum, dict):
                fc_sum['auto_fine_check_elapsed_s'] = float(perf_counter() - auto_started)
                if first_verified_s is not None and fc_sum.get('time_to_first_verified_s') is None:
                    fc_sum['time_to_first_verified_s'] = float(first_verified_s)
            write_text(work_dir / 'optimization.json', json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + '\n')

        if stage_dir is not None and publish_target is not None:
            _publish_staged_study_dir(stage_dir, publish_target, control)
        return latest
    except BaseException:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
