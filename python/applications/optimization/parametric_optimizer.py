from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil
from time import perf_counter
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version

from tm1.data_types.compute_config import ComputeConfig
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.file_io.text_file import write_text
from tm1.postprocess.verification_policy import (
    PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    PER_SIDE_ACCURACY_STATEMENT,
    validate_parametric_research_policy,
)
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.logutil import get_logger
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

from .bo_acquisition import (
    _make_checked_base_acquisition as _make_checked_base_acquisition,
    _propose_parametric_bo as _propose_parametric_bo,
    _propose_sobol_step as _propose_sobol_step,
    _select_guarded_discrete_candidates as _select_guarded_discrete_candidates,
)
from .bo_failure_model import (
    DEFAULT_ACQ_MAX_BATCH_SIZE as DEFAULT_ACQ_MAX_BATCH_SIZE,
    DEFAULT_BO_FAILURE_MODEL as DEFAULT_BO_FAILURE_MODEL,
    DEFAULT_FAILURE_LOG_P_MIN as DEFAULT_FAILURE_LOG_P_MIN,
    DEFAULT_FAILURE_P_MIN as DEFAULT_FAILURE_P_MIN,
    DEFAULT_MARGIN_MIN_SPREAD as DEFAULT_MARGIN_MIN_SPREAD,
    DEFAULT_WATER_SUBCOOLING_ACTIVATE_K as DEFAULT_WATER_SUBCOOLING_ACTIVATE_K,
    DEFAULT_WATER_SUBCOOLING_MIN_SPREAD_K as DEFAULT_WATER_SUBCOOLING_MIN_SPREAD_K,
    DEFAULT_WATER_SUBCOOLING_T_BUF_K as DEFAULT_WATER_SUBCOOLING_T_BUF_K,
    SOBOL_FAILURE_MODEL as SOBOL_FAILURE_MODEL,
    _ALLOWED_HISTORY_ROW_KEYS as _ALLOWED_HISTORY_ROW_KEYS,
    _BO_PROPOSAL_ONLY_KEYS as _BO_PROPOSAL_ONLY_KEYS,
    _FAILURE_GUARD_MODES as _FAILURE_GUARD_MODES,
    _FAILURE_KINDS as _FAILURE_KINDS,
    _FAILURE_MODEL_SEED_OFFSET as _FAILURE_MODEL_SEED_OFFSET,
    _FAILURE_MODEL_SUMMARY_KEYS as _FAILURE_MODEL_SUMMARY_KEYS,
    _MARGIN_MODEL_SEED_OFFSET as _MARGIN_MODEL_SEED_OFFSET,
    _NEW_FAILURE_PROPOSAL_KEYS as _NEW_FAILURE_PROPOSAL_KEYS,
    _POOL_P_USABLE_SUMMARY_KEYS as _POOL_P_USABLE_SUMMARY_KEYS,
    _batch_failure_kind as _batch_failure_kind,
    _bo_versions as _bo_versions,
    _check_saved_parametric_search as _check_saved_parametric_search,
    _expected_failure_model_for_method as _expected_failure_model_for_method,
    _extract_failure_channels_from_prefix as _extract_failure_channels_from_prefix,
    _finite_number as _finite_number,
    _fit_failure_models_from_prefix as _fit_failure_models_from_prefix,
    _fixed_parametric_input as _fixed_parametric_input,
    _summarize_coarse_qualification as _summarize_coarse_qualification,
    _summarize_design_drag_sources as _summarize_design_drag_sources,
    _summarize_failure_model as _summarize_failure_model,
    _validate_saved_parametric_policy as _validate_saved_parametric_policy,
)
from .candidate_sampling import (
    DEFAULT_DEDUPE_TOL as DEFAULT_DEDUPE_TOL,
    DEFAULT_LOCAL_SIGMA as DEFAULT_LOCAL_SIGMA,
    _CandidatePoolExhausted as _CandidatePoolExhausted,
    _dedupe_unit_pool as _dedupe_unit_pool,
    _empty_stage_rejection_counts as _empty_stage_rejection_counts,
    _generate_local_perturbations as _generate_local_perturbations,
    _linf_min_distances as _linf_min_distances,
    _next_power_of_two as _next_power_of_two,
    _normalize_x as _normalize_x,
    _sobol_block_unit as _sobol_block_unit,
    build_filtered_candidate_pool as build_filtered_candidate_pool,
    select_initial_designs as select_initial_designs,
)
from .multi_condition import (
    ConditionInput,
    condition_worker_count,
    evaluate_compact_condition_batch,
)
from .parametric_fine_check import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP,
    DEFAULT_FAILURE_EXCLUSION_RADIUS,
    PARAMETRIC_OPTIMIZATION_FORMAT,
    RECOMMENDATION_LABELS_ZH,
    VERIFIED_PARETO_SCOPE,
    StaleRecommendationError,
    _acquire_study_lock,
    _batch_has_fatal_failure,
    _bo_has_two_distinct_usable_initial_designs,
    _check_runtime_preparation_extrap_policy,
    _extract_space_kwargs,
    _extract_water_margins_from_batch_doc,
    _outside_saved_search,
    _saved_conditions,
    apply_parametric_recommendations,
    normalize_fine_check_config,
    resolve_parametric_fine_grid,
    run_automatic_fine_checks,
)
from .parametric_objectives import (
    evaluate_parametric_observation,
    parametric_model_observation,
    parametric_model_schema,
    parametric_reference_point,
    validate_parametric_requirements,
)
from .parametric_space import (
    DEFAULT_MIN_CELLS_PER_AXIS,
    DEFAULT_MIN_PORT_WIDTH_M,
    PORT_VARIABLES,
    PRESCREEN_REJECTION_STAGES,
    build_parametric_space,
    check_study_drag_basis_consistency,
)
from .pareto_metrics import (
    _pareto_mask_max as _pareto_mask_max,
    compute_hypervolume as compute_hypervolume,
)

_log = get_logger(__name__)

def run_parametric_optimization(
    conditions: Sequence[ConditionInput],
    *,
    output_dir: str | Path,
    variables: Sequence[str],
    bounds: Sequence[tuple[float, float]],
    parametric_requirements: Mapping[str, Any],
    port_template: str | Mapping[str, Any] = 'full_open',
    arrangement: str = 'cross',
    method: str = 'qlognehvi',
    n_init: int = 8,
    n_iter: int = 12,
    q_batch: int = 1,
    seed: int = 7,
    initial_candidates: Sequence[Sequence[float]] | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS,
    min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False,
    allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False,
    fine_check: Mapping[str, Any] | None = None,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
    on_output_created=None,
) -> dict[str, Any]:
    return _run_parametric_optimization(
        conditions,
        output_dir=output_dir,
        variables=variables,
        bounds=bounds,
        parametric_requirements=parametric_requirements,
        port_template=port_template,
        arrangement=arrangement,
        method=method,
        n_init=n_init,
        n_iter=n_iter,
        q_batch=q_batch,
        seed=seed,
        initial_candidates=initial_candidates,
        min_cells_per_axis=min_cells_per_axis,
        min_port_width_m=min_port_width_m,
        allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share,
        allow_df_speed_admission=allow_df_speed_admission,
        allow_calibration_transfer=allow_calibration_transfer,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation,
        fine_check=fine_check,
        control=control,
        workers=workers,
        on_update=on_update,
        pause_check=pause_check,
        on_output_created=on_output_created,
    )

def resume_parametric_optimization(
    checkpoint_file: str | Path,
    *,
    output_dir: str | Path,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
    on_output_created=None,
) -> dict[str, Any]:
    source = Path(checkpoint_file).resolve(strict=True)
    if source.name != 'optimization.json':
        raise ValueError('select optimization.json to continue a search')
    destination = _outside_saved_search(
        source.parent, output_dir, 'the recovery directory must be outside the saved search',
    )
    record = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(record, dict):
        raise ValueError('saved optimization.json must be a JSON object')
    _validate_saved_parametric_policy(record, 'optimization.json')
    frozen = _fixed_parametric_input(source.with_name('optimization-input.json'))
    space_kwargs = _extract_space_kwargs(frozen)
    return _run_parametric_optimization(
        _saved_conditions(frozen),
        output_dir=destination,
        parametric_requirements=frozen['parametric_requirements'],
        method=frozen['method'],
        n_init=frozen['n_init'],
        n_iter=frozen['n_iter'],
        q_batch=frozen['q_batch'],
        seed=frozen['seed'],
        initial_candidates=frozen.get('initial_candidates'),
        allow_low_re_corners=frozen['allow_low_re_corners'],
        max_low_re_heat_share=frozen['max_low_re_heat_share'],
        allow_df_speed_admission=frozen['allow_df_speed_admission'],
        allow_calibration_transfer=frozen['allow_calibration_transfer'],
        allow_nu_re_extrapolation=frozen['allow_nu_re_extrapolation'],
        fine_check=frozen.get('fine_check'),
        control=control,
        workers=workers,
        on_update=on_update,
        pause_check=pause_check,
        on_output_created=on_output_created,
        resume_from=(source.parent, record, frozen),
        **space_kwargs,
    )

def repeat_parametric_optimization(
    input_file: str | Path,
    *,
    output_dir: str | Path,
    on_output_created,
    control: RunControl = RunControl(),
    workers: int | None = None,
    on_update=None,
    pause_check=None,
) -> dict[str, Any]:
    given = Path(input_file).absolute()
    source = given.resolve(strict=True)
    if source.name != 'optimization-input.json':
        raise ValueError('select optimization-input.json to repeat a search')
    destination = Path(output_dir).resolve()
    for directory in (given.parent, source.parent):
        if (directory / 'optimization.json').exists():
            destination = _outside_saved_search(
                directory, output_dir, 'the new search directory must be outside the saved search',
            )
    frozen = _fixed_parametric_input(source)
    saved_conds = _saved_conditions(frozen)
    _check_runtime_preparation_extrap_policy(frozen, saved_conds, 'optimization-input.json')
    space_kwargs = _extract_space_kwargs(frozen)
    return _run_parametric_optimization(
        saved_conds,
        output_dir=destination,
        parametric_requirements=frozen['parametric_requirements'],
        method=frozen['method'],
        n_init=frozen['n_init'],
        n_iter=frozen['n_iter'],
        q_batch=frozen['q_batch'],
        seed=frozen['seed'],
        initial_candidates=frozen.get('initial_candidates'),
        allow_low_re_corners=frozen['allow_low_re_corners'],
        max_low_re_heat_share=frozen['max_low_re_heat_share'],
        allow_df_speed_admission=frozen['allow_df_speed_admission'],
        allow_calibration_transfer=frozen['allow_calibration_transfer'],
        allow_nu_re_extrapolation=frozen['allow_nu_re_extrapolation'],
        fine_check=frozen.get('fine_check'),
        control=control,
        workers=workers,
        on_update=on_update,
        pause_check=pause_check,
        on_output_created=on_output_created,
        **space_kwargs,
    )

def _run_parametric_optimization(
    conditions: Sequence[ConditionInput], *, output_dir: str | Path, variables: Sequence[str],
    bounds: Sequence[tuple[float, float]], parametric_requirements: Mapping[str, Any],
    port_template: Mapping[str, Any] | None = None, arrangement: str | None = None,
    method: str = 'qlognehvi', n_init: int = 8, n_iter: int = 12, q_batch: int = 1, seed: int = 7,
    initial_candidates: Sequence[Sequence[float]] | None = None,
    min_cells_per_axis: int = DEFAULT_MIN_CELLS_PER_AXIS, min_port_width_m: float = DEFAULT_MIN_PORT_WIDTH_M,
    allow_low_re_corners: bool = False, max_low_re_heat_share: float = PARAMETRIC_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission: bool = False, allow_calibration_transfer: bool | None = None,
    allow_nu_re_extrapolation: bool = False, fine_check: Mapping[str, Any] | None = None,
    control: RunControl = RunControl(), workers: int | None = None, on_update=None, pause_check=None,
    on_output_created=None, resume_from: tuple[Path, dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if method not in ('qlognehvi', 'qlognei', 'sobol'):
        raise ValueError(f'parametric_v1 supports method qlognehvi, qlognei, or sobol; got {method!r}')
    for name, value, minimum in (('n_init', n_init, 1), ('n_iter', n_iter, 0), ('q_batch', q_batch, 1), ('seed', seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    excl_radius, max_consecutive_failures = DEFAULT_FAILURE_EXCLUSION_RADIUS, DEFAULT_CONSECUTIVE_FAILURE_STOP

    raw_inputs = deepcopy(tuple(conditions))
    if not raw_inputs or len(raw_inputs) > 4:
        raise ValueError('parametric_v1 requires 1 to 4 operating conditions')
    for cid, cfg, _, _ in raw_inputs:
        if isinstance(cfg, ComputeConfig) and cfg.zones.enabled:
            raise ValueError(f'{cid}: parametric_v1 requires uniform cell geometry (zones disabled)')
    ids = tuple(row[0] for row in raw_inputs)
    requirements = validate_parametric_requirements(parametric_requirements, ids)
    mode = requirements['objective_mode']
    if (mode == 'pareto_q_dp' and method not in ('qlognehvi', 'sobol')) or (mode in ('min_mass', 'min_volume') and method not in ('qlognei', 'sobol')):
        raise ValueError(f'{mode} does not support method={method!r}')

    normalized_inputs = tuple(
        (cid, replace(cfg, fluid_A=replace(cfg.fluid_A, mass_flow_kg_s=float(a)), fluid_B=replace(cfg.fluid_B, mass_flow_kg_s=float(b))), float(a), float(b))
        for cid, cfg, a, b in raw_inputs
    )
    space = build_parametric_space(
        normalized_inputs, variables=variables, bounds=bounds, port_template=port_template, arrangement=arrangement,
        objective_mode=mode, allow_df_speed_admission=allow_df_speed_admission, allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share, allow_calibration_transfer=allow_calibration_transfer,
        allow_nu_re_extrapolation=allow_nu_re_extrapolation, solid_density_kg_m3=requirements['solid_density_kg_m3'],
        material_label=requirements['material_label'], M_max_kg=requirements.get('M_max_kg'),
        V_max_m3=requirements.get('V_max_m3'), min_cells_per_axis=min_cells_per_axis, min_port_width_m=min_port_width_m,
    )
    policy = validate_parametric_research_policy(
        space.allow_low_re_corners, space.max_low_re_heat_share, allow_nu_re_extrapolation=False,
        allow_df_speed_admission=space.allow_df_speed_admission, allow_calibration_transfer=space.allow_calibration_transfer,
    )
    fc_config = normalize_fine_check_config(fine_check)
    if fc_config is not None:
        resolve_parametric_fine_grid(space, fine_grid=fc_config['fine_grid'], fine_fixed_port_x_cells=fc_config['fine_fixed_port_x_cells'])
    workers = condition_worker_count(workers, len(normalized_inputs), control)
    versions = {'scipy': scipy_version, **(_bo_versions() if method != 'sobol' else {})}

    norm_initial_candidates: list[list[float]] | None = None
    if initial_candidates is not None:
        norm_initial_candidates = []
        for item in initial_candidates:
            vec = np.asarray(reject_boolean(item), dtype=np.float64)
            if vec.ndim != 1 or vec.size != space.dim or not np.all(np.isfinite(vec)):
                raise ValueError(f'each initial candidate must contain {space.dim} finite numbers')
            norm_initial_candidates.append(vec.tolist())

    cap_ref = space.build_capacity_reference()
    initial_designs, initial_sobol_cursor, init_prescreen, observed_port_masks = select_initial_designs(
        space, n_init=n_init, seed=seed, initial_candidates=norm_initial_candidates, capacity_reference=cap_ref,
    )
    budget = n_init + n_iter * q_batch
    schema = parametric_model_schema(requirements)
    model_cols = list(schema['objective_columns']) + list(schema['extra_constraint_columns'])
    obj_directions = {'pareto_q_dp': {'U': 'maximize', 'R': 'minimize'}, 'min_mass': {'core_mass_kg': 'minimize'}}.get(mode, {'envelope_volume_m3': 'minimize'})
    root = Path(output_dir).resolve()
    frozen: dict[str, Any] = {
        'format': PARAMETRIC_OPTIMIZATION_FORMAT, 'method': method,
        'failure_model': _expected_failure_model_for_method(method),
        'layer1_prescreen_policy': space.layer1_prescreen_policy(),
        'backend': control.backend, 'seed': seed, 'dimension': 3,
        'n_init': n_init, 'n_iter': n_iter, 'q_batch': q_batch,
        'failure_exclusion_radius': excl_radius, 'max_consecutive_failures': max_consecutive_failures,
        'allow_low_re_corners': policy['allow_low_re_corners'],
        'max_low_re_heat_share': policy['max_low_re_heat_share'],
        'allow_df_speed_admission': policy['allow_df_speed_admission'],
        'allow_calibration_transfer': policy['allow_calibration_transfer'],
        'allow_nu_re_extrapolation': False, 'software_versions': versions,
        'parametric_space': space.to_dict(), 'parametric_requirements': deepcopy(requirements),
        'initial_candidates': deepcopy(norm_initial_candidates),
        'conditions': [{'condition_id': cid, 'config': cfg.to_dict(), 'mass_flow_A_kg_s': a, 'mass_flow_B_kg_s': b} for cid, cfg, a, b in normalized_inputs],
    }
    if fc_config is not None:
        frozen['fine_check'] = deepcopy(fc_config)

    if resume_from is not None:
        source_root, saved, saved_input = resume_from
        if saved_input != frozen:
            raise ValueError('saved parametric input or software versions differ from this execution')
        _check_saved_parametric_search(saved, frozen, initial_designs, initial_sobol_cursor, space, requirements, source_root, verify_pending_failure_guard=True)
        from tm1.file_io.file_snapshot import copy_saved_file

        def copy_archive_file(src, dst):
            nonlocal on_output_created
            if on_output_created is not None:
                on_output_created(root); on_output_created = None
            return copy_saved_file(src, dst)

        shutil.copytree(source_root, root, copy_function=copy_archive_file,
                        ignore=lambda d, _: {'optimization.json', '.tm1-study.lock'} if Path(d) == source_root else set())
    else:
        root.mkdir(parents=True, exist_ok=False)
        if on_output_created is not None:
            on_output_created(root)
        write_text(root / 'optimization-input.json', json.dumps(frozen, ensure_ascii=False, allow_nan=False, indent=2) + '\n')

    history: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        **deepcopy(frozen), 'workers': workers, 'design_budget': budget, 'baseline_batches': 0,
        'status': 'running', 'stage': 'initial', 'reason': None, 'stop_reason': None, 'iteration': 0,
        'objective_mode': mode, 'objective_directions': obj_directions, 'model_objectives': model_cols,
        'derived_constraints': deepcopy(schema['derived_constraints']),
        'ref_point': None, 'hypervolume': None,
        'hypervolume_status': 'not_applicable' if mode != 'pareto_q_dp' else 'unavailable',
        'hypervolume_history': [], 'formal_hypervolume': None, 'exploration_hypervolume': None,
        'formal_hypervolume_history': [], 'exploration_hypervolume_history': [],
        'verification_coverage': 'none', 'recommendation_track': 'not_final_checked',
        'recommendation_label_zh': RECOMMENDATION_LABELS_ZH['not_final_checked'],
        'recommendation_revision': 0, 'fine_check_config': deepcopy(fc_config),
        'fine_checks': {}, 'auto_fine_check_deferrals': {},
        'verified_pareto_indices': [], 'formal_verified_pareto_indices': [],
        'exploration_verified_pareto_indices': [], 'recommended_indices': [],
        'verified_pareto_scope': VERIFIED_PARETO_SCOPE,
        'initial_designs': initial_designs.tolist(), 'initial_sobol_cursor': initial_sobol_cursor,
        'analytic_prescreen': {
            'initial': deepcopy(init_prescreen), 'iterations': [],
            'total_tested': init_prescreen['seed_tested'] + init_prescreen['sobol_tested'],
            'total_excluded_analytic': init_prescreen['seed_excluded_analytic'] + init_prescreen['sobol_excluded_analytic'],
            'rejection_counts': deepcopy(init_prescreen['rejection_counts']),
            'analytic_exclusion_ratio': init_prescreen['exclusion_ratio'],
        },
        'proposals': [], 'history': history, 'pareto_indices': [], 'coarse_pareto_indices': [],
        'formal_coarse_pareto_indices': [], 'exploration_coarse_pareto_indices': [],
        'nearest_infeasible_index': None, 'n_evaluated': 0, 'n_usable': 0, 'n_failed': 0,
        'n_feasible': 0, 'n_coarse_formal': 0, 'n_coarse_exploration': 0,
        'consecutive_non_analytic_failures': 0, 'failure_counts': {k: 0 for k in _FAILURE_KINDS},
        'failure_model_summary': _summarize_failure_model(method, ()), 'usable_fraction': None,
        'per_side_accuracy_statement': deepcopy(PER_SIDE_ACCURACY_STATEMENT),
    }
    resumed_exhausted_iteration: int | None = None
    if resume_from is not None:
        history = deepcopy(saved['history'])
        record.update(history=history, proposals=deepcopy(saved['proposals']), ref_point=deepcopy(saved.get('ref_point')),
                      elapsed_s=float(saved.get('elapsed_s', 0.0)), resumed_from=str(source_root))
        saved_ps = saved.get('analytic_prescreen')
        if isinstance(saved_ps, Mapping) and isinstance(saved_ps.get('iterations'), list):
            record['analytic_prescreen']['iterations'] = deepcopy(saved_ps['iterations'])
        if (saved.get('stop_reason') == 'candidate_pool_exhausted' and saved.get('stage') in ('fine_check', 'finished')
                and len(record['analytic_prescreen']['iterations']) == len(record['proposals']) + 1
                and saved.get('iteration') == len(record['proposals']) + 1
                and len(history) == n_init + len(record['proposals']) * q_batch):
            last_ps = record['analytic_prescreen']['iterations'][-1]
            if last_ps.get('iteration') == len(record['proposals']) + 1 and type(last_ps.get('pool_feasible')) is int and 0 <= last_ps['pool_feasible'] < q_batch:
                resumed_exhausted_iteration = len(record['proposals']) + 1
                record.update(stage='fine_check', iteration=resumed_exhausted_iteration, stop_reason='candidate_pool_exhausted',
                              reason=saved.get('reason') or 'Candidate pool exhausted')
        if isinstance(saved.get('fine_check_config'), Mapping):
            active_fc = normalize_fine_check_config(saved['fine_check_config'])
            if active_fc is not None:
                resolve_parametric_fine_grid(space, fine_grid=active_fc['fine_grid'], fine_fixed_port_x_cells=active_fc['fine_fixed_port_x_cells'])
                fc_config = deepcopy(active_fc)
                record['fine_check_config'] = deepcopy(active_fc)
        if isinstance(saved.get('fine_checks'), Mapping):
            record['fine_checks'] = deepcopy(dict(saved['fine_checks']))
        if isinstance(saved.get('auto_fine_check_deferrals'), Mapping):
            record['auto_fine_check_deferrals'] = deepcopy(dict(saved['auto_fine_check_deferrals']))
        if record['fine_checks'] or record['auto_fine_check_deferrals']:
            record['recommendation_revision'] = int(saved.get('recommendation_revision', 0))
            if isinstance(saved.get('fine_check_summary'), Mapping):
                record['fine_check_summary'] = deepcopy(dict(saved['fine_check_summary']))

    port_vars_active = bool(set(space.variables) & PORT_VARIABLES)
    if resume_from is not None and port_vars_active:
        for prop in record['proposals']:
            for x_vec in prop['x_decisions']:
                chk = space.check_analytic_feasibility(x_vec, observed_port_masks=observed_port_masks)
                if not chk['feasible']:
                    raise ValueError(f'resumed parametric proposal failed analytic feasibility: {chk["reasons"]}')
                if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                    observed_port_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))

    cursor = 0
    sobol_cursor = int(record['proposals'][-1]['sobol_cursor']) if method == 'sobol' and record['proposals'] and 'sobol_cursor' in record['proposals'][-1] else initial_sobol_cursor
    all_completed_condition_rows: list[dict[str, Any]] = []

    def observations() -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        rows = [r for r in history if r['status'] == 'completed']
        return (np.asarray([r['x_decision'] for r in rows], dtype=np.float64).reshape(-1, space.dim),
                np.asarray([r['model_y'] for r in rows], dtype=np.float64).reshape(-1, len(model_cols)), rows)

    def evaluated_and_failed_x() -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray([r['x_decision'] for r in history if r['status'] in ('completed', 'failed')], dtype=np.float64).reshape(-1, space.dim),
                np.asarray([r['x_decision'] for r in history if r['status'] == 'failed'], dtype=np.float64).reshape(-1, space.dim))

    def trailing_failures(limit: int | None = None) -> int:
        count = 0
        for row in reversed(history if limit is None else history[:limit]):
            if row['status'] == 'failed':
                count += 1
            elif row['status'] == 'completed':
                break
        return count

    def record_iteration_prescreen(entry: dict[str, Any]) -> None:
        iters_list = record['analytic_prescreen']['iterations']
        if iters_list and iters_list[-1].get('iteration') == entry['iteration']:
            iters_list[-1] = entry
        else:
            iters_list.append(entry)

    def refresh_prescreen_totals() -> None:
        init_p = record['analytic_prescreen']['initial']
        tested = int(init_p['seed_tested'] + init_p['sobol_tested'])
        excl = int(init_p['seed_excluded_analytic'] + init_p['sobol_excluded_analytic'])
        rej = _empty_stage_rejection_counts()
        for src in (init_p, *record['analytic_prescreen']['iterations']):
            if src is not init_p:
                tested += int(src['pool_total']); excl += int(src['excluded_analytic'])
            rc = src.get('rejection_counts')
            if isinstance(rc, Mapping):
                for stage in PRESCREEN_REJECTION_STAGES:
                    rej[stage] += int(rc.get(stage, 0))
        record['analytic_prescreen'].update(
            total_tested=tested, total_excluded_analytic=excl, rejection_counts=rej,
            analytic_exclusion_ratio=float(excl / tested) if tested > 0 else 0.0,
        )

    started, prior_elapsed = perf_counter(), float(record.get('elapsed_s', 0.0))
    batch_started: float | None = None
    proposal_started: float | None = None
    condition_states: list[dict[str, Any]] = []

    def notify() -> None:
        if on_update is None:
            return
        now = perf_counter()
        finished = [r for r in history if r['status'] in ('completed', 'failed') and 'elapsed_s' in r]
        proposals = record['proposals']
        pending_p = max(0, n_iter - len(proposals)) if method != 'sobol' else 0
        eta: float | None = None
        if finished and (not pending_p or proposals):
            mb = float(np.mean([r['elapsed_s'] for r in finished]))
            eta = max(0, budget - len(finished)) * mb - (min(now - batch_started, mb) if batch_started is not None else 0.0)
            if pending_p:
                mp = float(np.mean([r['elapsed_s'] for r in proposals]))
                eta += pending_p * mp - (min(now - proposal_started, mp) if proposal_started is not None else 0.0)
            eta = max(0.0, eta)
        if record['status'] != 'running':
            eta = 0.0 if record['status'] == 'completed' else None
        on_update(dict(report=deepcopy(record), conditions=deepcopy(condition_states), elapsed_s=prior_elapsed + now - started, eta_s=eta))

    def batch_update(states: list[dict[str, Any]]) -> None:
        nonlocal condition_states
        condition_states = states
        notify()

    notifications: dict[str, Any] = {**({'on_update': batch_update} if on_update is not None else {}), **({'pause_check': pause_check} if pause_check is not None else {})}

    def publish(primary_error: BaseException | None = None) -> None:
        try:
            _, values, rows = observations()
            n_obj = 2 if mode == 'pareto_q_dp' else 1
            feas_m = np.asarray([bool(r['feasible']) for r in rows], dtype=bool)
            formal_m = np.asarray([bool(r['feasible']) and bool(r.get('coarse_formal_eligible')) for r in rows], dtype=bool)
            expl_m = np.asarray([bool(r['feasible']) and bool(r.get('coarse_exploration_eligible')) and not bool(r.get('coarse_formal_eligible')) for r in rows], dtype=bool)
            obj_vals = values[:, :n_obj]
            c_idx = [r['index'] for r, k in zip(rows, _pareto_mask_max(obj_vals, valid=feas_m)) if k]
            f_idx = [r['index'] for r, k in zip(rows, _pareto_mask_max(obj_vals, valid=formal_m)) if k]
            e_idx = [r['index'] for r, k in zip(rows, _pareto_mask_max(obj_vals, valid=expl_m)) if k]
            failed_rows = [r for r in history if r['status'] == 'failed']
            n_eval, n_feas = len(rows) + len(failed_rows), int(np.count_nonzero(feas_m))
            counts = {k: 0 for k in _FAILURE_KINDS}
            for fr in failed_rows:
                k = str(fr.get('failure_kind', 'other'))
                counts[k if k in counts else 'other'] += 1
            record.update(
                pareto_indices=c_idx, coarse_pareto_indices=c_idx,
                formal_coarse_pareto_indices=f_idx, exploration_coarse_pareto_indices=e_idx,
                n_feasible=n_feas,
                n_coarse_formal=sum(bool(r.get('coarse_formal_eligible')) for r in rows),
                n_coarse_exploration=sum(bool(r.get('coarse_exploration_eligible')) for r in rows),
                nearest_infeasible_index=(int(min(rows, key=lambda r: (float(r['objectives']['max_violation']), int(r['index'])))['index']) if n_feas == 0 and rows else None),
                n_evaluated=n_eval, n_usable=len(rows), n_failed=len(failed_rows),
                usable_fraction=float(len(rows) / n_eval) if n_eval > 0 else None,
                consecutive_non_analytic_failures=trailing_failures(), failure_counts=counts,
            )
            if mode == 'pareto_q_dp':
                ref_pt = record.get('ref_point')
                if ref_pt is not None and rows:
                    record.update(
                        hypervolume=compute_hypervolume(obj_vals, ref_pt, feasible_mask=feas_m),
                        formal_hypervolume=compute_hypervolume(obj_vals, ref_pt, feasible_mask=formal_m),
                        exploration_hypervolume=compute_hypervolume(obj_vals, ref_pt, feasible_mask=expl_m),
                        hypervolume_status='available',
                    )
                else:
                    record.update(hypervolume=None, formal_hypervolume=None, exploration_hypervolume=None, hypervolume_status='unavailable')
                hv_h, fhv_h, ehv_h = [], [], []
                if ref_pt is not None:
                    sy, sf, sfo, sex = [], [], [], []
                    for r in history:
                        if r['status'] not in ('completed', 'failed'):
                            continue
                        if r['status'] == 'completed':
                            sy.append(r['model_y'][:2])
                            isf = bool(r['feasible']); isfo = isf and bool(r.get('coarse_formal_eligible'))
                            sf.append(isf); sfo.append(isfo); sex.append(isf and bool(r.get('coarse_exploration_eligible')) and not isfo)
                        hv_h.append(compute_hypervolume(sy, ref_pt, feasible_mask=sf))
                        fhv_h.append(compute_hypervolume(sy, ref_pt, feasible_mask=sfo))
                        ehv_h.append(compute_hypervolume(sy, ref_pt, feasible_mask=sex))
                record.update(hypervolume_history=hv_h, formal_hypervolume_history=fhv_h, exploration_hypervolume_history=ehv_h)
            else:
                record.update(ref_point=None, hypervolume=None, formal_hypervolume=None, exploration_hypervolume=None,
                              hypervolume_status='not_applicable', hypervolume_history=[], formal_hypervolume_history=[], exploration_hypervolume_history=[])
            refresh_prescreen_totals()
            record['failure_model_summary'] = _summarize_failure_model(method, record['proposals'])
            apply_parametric_recommendations(record, fine_check_config=fc_config)
            record['elapsed_s'] = prior_elapsed + perf_counter() - started
            with _acquire_study_lock(root):
                write_text(root / 'optimization.json', json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not save {root / "optimization.json"}: {save_error!r}')
            _log.exception('Could not save parametric optimization checkpoint')
            raise primary_error
        try:
            notify()
        except Exception as callback_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Search update failed: {callback_error}')
            raise primary_error

    def check_stop() -> None:
        control.check_cancelled()
        if pause_check is not None and pause_check():
            raise PausedRun(root / 'optimization.json')

    def set_stage(stage: str) -> None:
        record['stage'] = stage; publish(); check_stop()

    highest_progress = int(100 * sum(r['status'] in ('completed', 'failed') for r in history) / max(budget, 1))

    def batch_control(unit: int) -> RunControl:
        highest = 0
        def progress(percent: int) -> None:
            nonlocal highest, highest_progress
            highest = max(highest, percent)
            highest_progress = max(highest_progress, int(100 * (unit + highest / 100.0) / max(budget, 1)))
            control.report_progress(highest_progress)
        return replace(control, progress=progress if control.progress is not None else None)

    def evaluate_batch(conds: Sequence[ConditionInput], directory: str, unit: int) -> dict[str, Any]:
        return evaluate_compact_condition_batch(
            conds, output_dir=root / directory, baseline=None, control=batch_control(unit), workers=workers,
            resume_saved=resume_from is not None, allow_nu_re_extrapolation=False,
            allow_low_re_corners=policy['allow_low_re_corners'], max_low_re_heat_share=policy['max_low_re_heat_share'],
            allow_df_speed_admission=policy['allow_df_speed_admission'], allow_calibration_transfer=policy['allow_calibration_transfer'],
            mid_solve_checkpoint=False, low_re_eligibility_cap=policy['max_low_re_heat_share'],
            include_low_re_margin=policy['allow_low_re_corners'], collect_water_subcooling_margin=True, **notifications,
        )

    def evaluate_design(x: np.ndarray, iteration: int) -> bool:
        nonlocal batch_started, condition_states, cursor
        previous = deepcopy(history[cursor]) if cursor < len(history) else None
        if previous is None:
            x_list = np.asarray(x, dtype=np.float64).tolist()
            row: dict[str, Any] = {
                'index': cursor, 'iteration': iteration, 'phase': 'initial' if iteration == 0 else 'iteration',
                'x_decision': x_list, 'params': space.decode_decision(x_list), 'directory': f'design_{cursor:04d}',
                'status': 'running', 'reason': None, 'objectives': None, 'constraint_checks': None,
                'model_y': None, 'feasible': None, 'coarse_formal_eligible': None, 'coarse_exploration_eligible': None,
                'point_verification_status': None, 'condition_eligibility': None, 'drag_sources': None,
                'water_subcooling_margin': None,
            }
            history.append(row)
        else:
            row = history[cursor]
        cursor += 1
        check_stop()
        if row['status'] == 'failed':
            batch_control(row['index']).report_progress(100)
            return trailing_failures(cursor) >= max_consecutive_failures
        if row['status'] != 'completed':
            row.update(status='running', reason=None); row.pop('failure_kind', None)
        condition_states, batch_started = [], perf_counter()
        publish()
        primary_error: BaseException | None = None
        try:
            check_stop()
            result = evaluate_batch(space.build_condition_configs(row['x_decision']), row['directory'], row['index'])
            if result['status'] != 'completed':
                if previous is not None and previous['status'] == 'completed':
                    raise ValueError('retained parametric design no longer has a completed batch')
                if _batch_has_fatal_failure(result):
                    raise RuntimeError(f'fatal non-physical condition failure in {row["directory"]}: {result.get("reason")}')
                row.update(
                    status='failed', reason=result.get('reason') or 'condition batch failed',
                    failure_kind=_batch_failure_kind(result), objectives=None, constraint_checks=None,
                    model_y=None, feasible=None, coarse_formal_eligible=None, coarse_exploration_eligible=None,
                    point_verification_status=None,
                    condition_eligibility={c['condition_id']: c.get('eligibility') for c in result.get('conditions', ())},
                    drag_sources=None,
                    water_subcooling_margin=_extract_water_margins_from_batch_doc(result, ids, stage='raw_coarse', require_present=True),
                )
                return trailing_failures(cursor) >= max_consecutive_failures

            summaries = result['summaries']
            objectives, checks = evaluate_parametric_observation(summaries, requirements)
            y = parametric_model_observation(objectives, requirements)
            if not np.all(np.isfinite(y)):
                raise ValueError('completed parametric condition batch returned nonfinite objectives')
            cond_elig = {cid: summaries[cid].get('eligibility') for cid in ids}
            coarse_formal, coarse_expl = _summarize_coarse_qualification(cond_elig, ids)
            design_cond_rows = list(result.get('conditions', ()))
            basis_check = check_study_drag_basis_consistency([*all_completed_condition_rows, *design_cond_rows])
            if not basis_check['consistent']:
                raise ValueError('parametric study mixed incompatible per-side drag sources: ' + '; '.join(basis_check['signatures']))
            all_completed_condition_rows.extend(design_cond_rows)
            saved_fc = (record.get('fine_checks') or {}).get(str(row['index']))
            pvs = saved_fc.get('point_verification_status') if isinstance(saved_fc, Mapping) and saved_fc.get('point_verification_status') else 'pending_fine_check'
            row.pop('failure_kind', None)
            row.update(
                status='completed', reason=None, objectives=objectives, constraint_checks=checks, model_y=y,
                feasible=bool(objectives['feasible']), coarse_formal_eligible=coarse_formal,
                coarse_exploration_eligible=coarse_expl, point_verification_status=pvs,
                condition_eligibility=cond_elig, drag_sources=_summarize_design_drag_sources(design_cond_rows),
                water_subcooling_margin=_extract_water_margins_from_batch_doc(result, ids, stage='raw_coarse', require_present=True),
            )
            if mode == 'pareto_q_dp' and record.get('ref_point') is None:
                record['ref_point'] = parametric_reference_point(requirements, n_completed=1)
            return False
        except (CancelledError, PausedRun) as exc:
            primary_error = exc
            if previous is None or previous['status'] != 'completed':
                row.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=str(exc))
            raise
        except Exception as exc:
            primary_error = exc
            record.update(status='failed', stop_reason='fatal_error')
            if record.get('fine_checks') or record.get('auto_fine_check_deferrals'):
                record.update(fine_checks={}, auto_fine_check_deferrals={}, recommendation_revision=0)
                for hr in history:
                    if isinstance(hr, dict):
                        for fk in ('fine_check_directory', 'fine_objectives', 'rounded_x_decision', 'rounded_params',
                                   'rounded_coarse_objectives', 'rounding_delta_U', 'rounding_delta_R', 'fine_low_re_heat_share_max'):
                            hr.pop(fk, None)
                        if hr.get('status') == 'completed':
                            hr['point_verification_status'] = 'pending_fine_check'
            row.pop('failure_kind', None)
            row.update(status='error', reason=f'{type(exc).__name__}: {exc}', objectives=None, constraint_checks=None,
                       model_y=None, feasible=None, coarse_formal_eligible=None, coarse_exploration_eligible=None,
                       point_verification_status=None, drag_sources=None)
            raise
        finally:
            row['elapsed_s'] = float(previous['elapsed_s']) if previous is not None and previous['status'] == 'completed' else float((previous or {}).get('elapsed_s', 0.0)) + perf_counter() - batch_started
            batch_started = None
            try:
                publish(primary_error)
            finally:
                primary_error = None

    entered_fine_check = False
    fc_progress: dict[str, Any] = {'revision': int(record.get('recommendation_revision', 0)), 'fine_check_config': deepcopy(fc_config)}

    def finalize_after_fine_check(primary_error: BaseException | None = None) -> None:
        try:
            with _acquire_study_lock(root):
                report_path = root / 'optimization.json'
                on_disk = json.loads(report_path.read_text(encoding='utf-8'))
                disk_fc = normalize_fine_check_config(on_disk['fine_check_config']) if isinstance(on_disk.get('fine_check_config'), Mapping) else None
                eff_fc = disk_fc if disk_fc is not None else fc_config
                if primary_error is not None and (int(on_disk.get('recommendation_revision', 0)) != int(fc_progress['revision']) or (disk_fc is not None and disk_fc != fc_progress['fine_check_config'])):
                    history[:] = on_disk['history']; record.clear(); record.update(on_disk); record['history'] = history
                    return
                on_disk['elapsed_s'] = prior_elapsed + perf_counter() - started
                if primary_error is None:
                    on_disk['stage'] = 'finished'
                elif isinstance(primary_error, (CancelledError, PausedRun)):
                    on_disk.update(status='paused' if isinstance(primary_error, PausedRun) else 'cancelled', stage='fine_check', reason=str(primary_error))
                    apply_parametric_recommendations(on_disk, fine_check_config=eff_fc)
                else:
                    on_disk.update(status='failed', stop_reason='fatal_error', reason=f'{type(primary_error).__name__}: {primary_error}')
                    apply_parametric_recommendations(on_disk, fine_check_config=eff_fc)
                write_text(report_path, json.dumps(on_disk, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
                history[:] = on_disk['history']; record.clear(); record.update(on_disk); record['history'] = history
        except Exception as save_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Could not save {root / "optimization.json"}: {save_error!r}')
            raise primary_error
        try:
            notify()
        except Exception as callback_error:
            if primary_error is None:
                raise
            primary_error.add_note(f'Search update failed: {callback_error}')
            raise primary_error

    def maybe_run_auto_fine_checks() -> None:
        nonlocal entered_fine_check
        if record['status'] != 'completed' or fc_config is None:
            return
        if not fc_config['enabled']:
            apply_parametric_recommendations(record, fine_check_config=fc_config)
            return
        record['stage'] = 'fine_check'; publish()
        fc_progress.update(revision=int(record.get('recommendation_revision', 0)), fine_check_config=deepcopy(fc_config))
        entered_fine_check = True
        try:
            updated = run_automatic_fine_checks(
                root, output_dir=None, fine_check=fc_config, expected_revision=int(record.get('recommendation_revision', 0)),
                control=control, workers=workers, pause_check=pause_check, _progress=fc_progress,
            )
        except StaleRecommendationError as exc:
            _log.warning('Built-in automatic fine checks stopped after concurrent recommendation update: %s', exc)
            return
        history[:] = updated['history']; record.clear(); record.update(updated); record['history'] = history

    def _finish_early(stop_reason: str, reason: str) -> dict[str, Any]:
        n_usable_now = len(observations()[2])
        if stop_reason == 'consecutive_non_analytic_failures' and n_usable_now < 2 and mode == 'pareto_q_dp' and (n_iter > 0 and method != 'sobol' or n_usable_now == 0):
            record['ref_point'] = None
        record.update(status='completed' if n_usable_now > 0 else 'failed', stage='finished', stop_reason=stop_reason, reason=reason)
        maybe_run_auto_fine_checks()
        return record

    publish()
    primary_error: BaseException | None = None
    try:
        check_stop()
        if resumed_exhausted_iteration is None:
            record['stage'] = 'initial'
        for x in initial_designs:
            if evaluate_design(x, 0):
                return _finish_early('consecutive_non_analytic_failures', f'Stopped after {trailing_failures()} consecutive non-analytic design failures (limit K_fail_stop={max_consecutive_failures})')

        initial_rows = [r for r in history[:n_init] if r['status'] == 'completed']
        if mode == 'pareto_q_dp':
            record['ref_point'] = parametric_reference_point(requirements, n_completed=len(initial_rows))
        if n_iter > 0 and method != 'sobol' and not _bo_has_two_distinct_usable_initial_designs(history, n_init, space.dim):
            record.update(ref_point=None, status='failed', stage='finished', stop_reason='insufficient_usable_initial_designs',
                          reason='BO requires at least two distinct usable initial designs')
            return record

        publish()
        for iteration in range(1, n_iter + 1):
            check_stop()
            replaying = iteration <= len(record['proposals'])
            if resumed_exhausted_iteration is None:
                record.update(stage='evaluation' if replaying else 'proposal', iteration=iteration)
            condition_states, proposal_started = [], perf_counter()
            publish()
            if replaying:
                proposed = np.asarray(record['proposals'][iteration - 1]['x_decisions'], dtype=np.float64)
            elif resumed_exhausted_iteration == iteration:
                return _finish_early('candidate_pool_exhausted', saved.get('reason') or 'Candidate pool exhausted')
            elif method == 'sobol':
                eval_x, _ = evaluated_and_failed_x()
                try:
                    proposed, sobol_cursor, step_stats = _propose_sobol_step(
                        space, seed=seed, sobol_cursor=sobol_cursor, q_batch=q_batch,
                        evaluated_X=eval_x, observed_port_masks=observed_port_masks, capacity_reference=cap_ref,
                    )
                except _CandidatePoolExhausted as exc:
                    record_iteration_prescreen({'iteration': iteration, **exc.stats})
                    return _finish_early('candidate_pool_exhausted', str(exc))
                record_iteration_prescreen({'iteration': iteration, **step_stats})
                record['proposals'].append({
                    'iteration': iteration, 'x_decisions': proposed.tolist(), 'elapsed_s': perf_counter() - proposal_started,
                    'prescreen_elapsed_s': step_stats['prescreen_elapsed_s'], 'fit_elapsed_s': 0.0, 'acq_elapsed_s': 0.0, 'sobol_cursor': sobol_cursor,
                })
            else:
                X_obs, Y_obs, obs_rows = observations()
                eval_x, fail_x = evaluated_and_failed_x()
                prefix_rows = [r for r in history if r['status'] in ('completed', 'failed')]
                anchor_set = set(record['coarse_pareto_indices'])
                anchors_x = np.asarray([r['x_decision'] for r in obs_rows if r['index'] in anchor_set], dtype=np.float64).reshape(-1, space.dim)
                try:
                    proposed, ps = _propose_parametric_bo(
                        space, X_obs, Y_obs, requirements, record.get('ref_point'), method=method, q_batch=q_batch,
                        seed=seed + iteration, evaluated_X=eval_x, failed_X=fail_x, anchors_X=anchors_x,
                        history_prefix=prefix_rows, condition_ids=ids, allow_low_re_corners=allow_low_re_corners,
                        max_low_re_heat_share=max_low_re_heat_share, failure_exclusion_radius=excl_radius,
                        observed_port_masks=observed_port_masks, capacity_reference=cap_ref, on_stage=set_stage,
                    )
                except _CandidatePoolExhausted as exc:
                    record_iteration_prescreen({'iteration': iteration, **exc.stats})
                    return _finish_early('candidate_pool_exhausted', str(exc))
                record_iteration_prescreen({'iteration': iteration, **{k: ps[k] for k in ('pool_total', 'pool_feasible', 'excluded_dedupe', 'excluded_failure_radius', 'excluded_analytic', 'rejection_counts', 'replaced_feasible', 'rounds_used', 'rounds', 'has_feasible_anchors', 'exclusion_ratio')}})
                record['proposals'].append({
                    'iteration': iteration, 'x_decisions': proposed.tolist(), 'elapsed_s': perf_counter() - proposal_started,
                    **{k: ps[k] for k in ('prescreen_elapsed_s', 'fit_elapsed_s', 'acq_elapsed_s', 'acq_values', 'failure_model_active', 'failure_fit_elapsed_s', 'failure_eval_elapsed_s', 'failure_train_usable', 'failure_train_failed', 'failure_margin_channels', 'failure_residual_active', 'failure_guard_mode', 'failure_p_min', 'base_acq_values', 'selected_p_usable', 'selected_log_p_usable', 'pool_p_usable_summary')},
                })
            if not replaying and port_vars_active:
                for x_vec in proposed:
                    chk = space.check_analytic_feasibility(x_vec)
                    if chk['port_fraction_state'] is not None and chk['port_mask_signature'] is not None:
                        observed_port_masks.append((chk['port_fraction_state'], chk['port_mask_signature']))
            if proposed.shape != (q_batch, space.dim) or not np.all(np.isfinite(proposed)) or np.any(proposed < space.lower) or np.any(proposed > space.upper):
                raise ValueError('proposed parametric decisions must be finite and inside box bounds')
            proposal_started = None
            if resumed_exhausted_iteration is None:
                record['stage'] = 'evaluation'
            publish()
            for x in proposed:
                if evaluate_design(x, iteration):
                    return _finish_early('consecutive_non_analytic_failures', f'Stopped after {trailing_failures()} consecutive non-analytic design failures (limit K_fail_stop={max_consecutive_failures})')

        check_stop()
        usable_rows = observations()[2]
        if not usable_rows and mode == 'pareto_q_dp':
            record['ref_point'] = None
        record.update(status='completed' if usable_rows else 'failed', stage='finished', reason=None if usable_rows else 'No usable design observations')
        maybe_run_auto_fine_checks()
        if usable_rows:
            control.report_progress(100)
    except (CancelledError, PausedRun) as exc:
        primary_error = exc
        record.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=str(exc))
        raise
    except Exception as exc:
        primary_error = exc
        record.update(status='failed', stop_reason='fatal_error', reason=f'{type(exc).__name__}: {exc}')
        for row in history:
            if row['status'] == 'running':
                row.pop('failure_kind', None); row.update(status='error', reason=record['reason'])
        raise
    finally:
        try:
            if entered_fine_check:
                finalize_after_fine_check(primary_error)
            else:
                publish(primary_error)
        finally:
            primary_error = None
    return record
