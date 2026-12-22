from copy import deepcopy
from dataclasses import asdict, replace
from importlib import import_module
import json, shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.stats import qmc

from tm1.applications.optimization.mass_design import (
    constraint_keys, mass_lower_bound, mass_observation, model_observation, validate_mass_requirements,
)
from tm1.applications.optimization.multi_condition import (
    DEFAULT_MAX_LOW_RE_HEAT_SHARE, condition_worker_count, evaluate_compact_condition_batch,
    research_admission_settings, saved_condition_config, validate_inlet_temperatures,
)
from tm1.data_types.compute_config import ComputeConfig, ZoneInputConfig
from tm1.data_types.portable_data import mutable_data
from tm1.file_io.text_file import write_text
from tm1.physical_models.continuous_field import decision_bounds, decision_dim
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.logutil import get_logger
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun

_log = get_logger(__name__)
_FIXED_SETTINGS = ('method', 'n_init', 'n_iter', 'q_batch', 'seed', 'field_spec')

def _require(cond: bool, msg: str, err_cls=ValueError) -> None:
    if not cond: raise err_cls(msg)
def _write_json(path: Path, data) -> None: write_text(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
def _valid_proposals(v: np.ndarray, q: int, lo: np.ndarray, hi: np.ndarray) -> bool:
    return bool(v.shape == (q, len(lo)) and np.isfinite(v).all() and not np.any(v < lo) and not np.any(v > hi))
def _compute_ref_point(v: np.ndarray) -> np.ndarray: return v.min(axis=0) - .1 * np.maximum(np.ptp(v, axis=0), [1., .01])
def _batch_failure_kind(batch): return next((r['failure_kind'] for r in batch.get('conditions', ()) if r.get('failure_kind')), 'other')
def _bo_versions(): return {n: import_module(n).__version__ for n in ('torch', 'botorch', 'gpytorch')}

def _pareto_mask_max(Y: np.ndarray, *, valid=None) -> np.ndarray:
    mask = np.isfinite(Y).all(axis=1)
    if valid is not None: mask &= valid
    if (idx := np.flatnonzero(mask)).size > 1:
        v = Y[idx]
        mask[idx[(np.all(v[:, None, :] >= v[None, :, :], axis=2) & np.any(v[:, None, :] > v[None, :, :], axis=2)).any(axis=0)]] = False
    return mask

def _propose_bo(X, Y, lower, upper, ref_point, *, method, q_batch, seed, on_stage=None):
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.parego import qLogNParEGO
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import ExactMarginalLogLikelihood

    active = upper > lower
    train_X = torch.as_tensor((X[:, active] - lower[active]) / (upper[active] - lower[active]), dtype=torch.float64, device='cpu')
    train_Y = torch.as_tensor(Y, dtype=torch.float64, device='cpu')
    bounds = torch.stack((torch.zeros(int(active.sum()), dtype=torch.float64), torch.ones(int(active.sum()), dtype=torch.float64)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if on_stage is not None: on_stage('model_fit')
        model = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=Y.shape[1]))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        if on_stage is not None: on_stage('proposal')
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=seed)
        if method == 'qlognei':
            from botorch.acquisition.logei import qLogNoisyExpectedImprovement
            from botorch.acquisition.objective import GenericMCObjective
            acq = qLogNoisyExpectedImprovement(model, X_baseline=train_X, sampler=sampler, prune_baseline=True, objective=GenericMCObjective(lambda s, X=None: s[..., 0]), constraints=[lambda s, i=i: s[..., i] for i in range(1, Y.shape[1])])
        elif method == 'qlognehvi': acq = qLogNoisyExpectedHypervolumeImprovement(model, ref_point=ref_point.tolist(), X_baseline=train_X, sampler=sampler, prune_baseline=True)
        else: acq = qLogNParEGO(model, X_baseline=train_X, sampler=sampler, prune_baseline=True)
        cands, _ = optimize_acqf(acq, bounds=bounds, q=q_batch, num_restarts=5, raw_samples=128, options={'batch_limit': 5, 'maxiter': 100})
    full = np.tile(lower, (q_batch, 1))
    full[:, active] += cands.detach().cpu().numpy() * (upper[active] - lower[active])
    return full

def _check_saved_search(record, frozen, designs, lower, upper):
    for key in ('allow_low_re_corners', 'max_low_re_heat_share'):
        _require((key in record) == (key in frozen), f'saved search {key} differs from the fixed input')
    has_mass = 'mass_requirements' in frozen
    keys = constraint_keys(frozen['mass_requirements']) if has_mass else ()
    for key, value in frozen.items():
        if key == 'conditions':
            curr, saved = deepcopy(record[key]), deepcopy(value)
            for rows in (curr, saved):
                for row in rows:
                    for side in 'AB': row['config']['fluid_' + side].update(u_mps=None, mass_flow_kg_s=None)
            _require(curr == saved, 'saved search conditions differ from the fixed input')
        else: _require(record.get(key) == value, f'saved search {key} differs from the fixed input')
    n_init, q_batch = frozen['n_init'], frozen['q_batch']
    _require(record['design_budget'] == n_init + frozen['n_iter'] * q_batch and record['baseline']['directory'] == 'baseline'
             and record['initial_designs'] == designs[:n_init].tolist(), 'saved search budget, baseline or initial designs differ')
    decisions = [(0, x) for x in designs[:n_init].tolist()]
    _require(len(record['proposals']) <= frozen['n_iter'], 'saved search has too many proposals')
    for it, prop in enumerate(record['proposals'], 1):
        vals = np.asarray(prop['x_decisions'], dtype=float)
        _require(prop['iteration'] == it and _valid_proposals(vals, q_batch, lower, upper), 'saved proposal identity or bounds differ')
        if frozen['method'] == 'sobol':
            _require(bool(np.array_equal(vals, designs[n_init + (it - 1) * q_batch:n_init + it * q_batch])), 'saved Sobol proposals differ from the seeded sequence')
        decisions.extend((it, x) for x in vals.tolist())
    _require(len(record['history']) <= len(decisions), 'saved history exceeds the proposed design budget')
    states = {'not_run', 'running', 'completed', 'failed', 'paused', 'cancelled'}
    for idx, (row, (it, dec)) in enumerate(zip(record['history'], decisions)):
        _require(row['index'] == idx and row['directory'] == f'design_{idx:04d}' and row['iteration'] == it
                 and row['x_decision'] == dec and row['status'] in states, 'saved history differs from the proposed design sequence')
        if row['status'] == 'completed':
            y = model_observation(row['objectives'], constrained=has_mass, constraint_names=keys)
            if has_mass: _require(row.get('feasible') == all(v <= 0 for v in y[1:]), 'saved feasibility differs from the constraint observations')
            _require(row['model_y'] == y and bool(np.isfinite(y).all()), 'saved objectives differ from the model observations')
        else: _require(row['objectives'] is None and row['model_y'] is None, 'unfinished or failed design has usable observations')
    if record['ref_point'] is not None:
        vals = np.asarray([r['model_y'] for r in record['history'][:n_init] if r['status'] == 'completed'])
        _require(len(record['history']) >= n_init and bool(len(vals)) and record['ref_point'] == _compute_ref_point(vals).tolist(), 'saved reference point differs from the initial observations')

def _outside_saved_search(search_directory, output_dir, message):
    dest = Path(output_dir).resolve()
    _require(not any(p.exists() and p.samefile(search_directory) for p in (dest, *dest.parents)), message)
    return dest
def _fixed_input(path):
    frozen = json.loads(path.read_text(encoding='utf-8'))
    _require(frozen.get('format') == 'optimization_v1', 'saved search does not have a supported fixed input')
    return frozen
def _saved_conditions(frozen): return [(r['condition_id'], saved_condition_config(r), r['mass_flow_A_kg_s'], r['mass_flow_B_kg_s']) for r in frozen['conditions']]
def _frozen_run_kwargs(frozen):
    return dict(mass_requirements=frozen.get('mass_requirements'), allow_low_re_corners=frozen.get('allow_low_re_corners', False),
                max_low_re_heat_share=frozen.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE),
                allow_df_speed_admission=frozen.get('allow_df_speed_admission', False),
                allow_calibration_transfer=frozen.get('allow_calibration_transfer', False), **{k: frozen[k] for k in _FIXED_SETTINGS})

def run_multi_condition_optimization(
    conditions, *, output_dir, method='qlognehvi', n_init=16, n_iter=8, q_batch=1, seed=0, field_spec=None,
    control=RunControl(), workers=None, on_update=None, pause_check=None, mass_requirements=None, on_output_created=None,
    allow_low_re_corners=False, max_low_re_heat_share=DEFAULT_MAX_LOW_RE_HEAT_SHARE, allow_df_speed_admission=False, allow_calibration_transfer=False,
) -> dict:
    return _run_multi_condition_optimization(conditions, output_dir=output_dir, method=method, n_init=n_init, n_iter=n_iter, q_batch=q_batch, seed=seed,
        field_spec=field_spec, control=control, workers=workers, on_update=on_update, pause_check=pause_check, mass_requirements=mass_requirements,
        on_output_created=on_output_created, allow_low_re_corners=allow_low_re_corners, max_low_re_heat_share=max_low_re_heat_share,
        allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer)

def resume_multi_condition_optimization(checkpoint_file, *, output_dir, control=RunControl(), workers=None, on_update=None, pause_check=None, on_output_created=None):
    source = Path(checkpoint_file).resolve(strict=True)
    _require(source.name == 'optimization.json', 'select optimization.json to continue a search')
    dest = _outside_saved_search(source.parent, output_dir, 'the recovery directory must be outside the saved search')
    record, frozen = json.loads(source.read_text(encoding='utf-8')), _fixed_input(source.with_name('optimization-input.json'))
    for saved in (record, frozen):
        for row in saved['conditions']:
            if row['config']['flags'].get('wall_refine_3d') is False: del row['config']['flags']['wall_refine_3d']
    return _run_multi_condition_optimization(_saved_conditions(frozen), output_dir=dest, control=control, workers=workers, on_update=on_update,
        pause_check=pause_check, on_output_created=on_output_created, resume_from=(source.parent, record, frozen), **_frozen_run_kwargs(frozen))

def repeat_multi_condition_optimization(input_file, *, output_dir, on_output_created, control=RunControl(), workers=None, on_update=None, pause_check=None):
    given = Path(input_file).absolute(); source = given.resolve(strict=True)
    _require(source.name == 'optimization-input.json', 'select optimization-input.json to repeat a search')
    dest = Path(output_dir).resolve()
    for d in (given.parent, source.parent):
        if (d / 'optimization.json').exists(): dest = _outside_saved_search(d, output_dir, 'the new search directory must be outside the saved search')
    frozen = _fixed_input(source)
    return _run_multi_condition_optimization(_saved_conditions(frozen), output_dir=dest, control=control, workers=workers, on_update=on_update,
        pause_check=pause_check, on_output_created=on_output_created, **_frozen_run_kwargs(frozen))

def _run_multi_condition_optimization(
    conditions, *, output_dir, on_output_created, method='qlognehvi', n_init=16, n_iter=8, q_batch=1, seed=0,
    field_spec=None, control=RunControl(), workers=None, on_update=None, pause_check=None, resume_from=None,
    mass_requirements=None, allow_low_re_corners=False, max_low_re_heat_share=DEFAULT_MAX_LOW_RE_HEAT_SHARE,
    allow_df_speed_admission=False, allow_calibration_transfer=False,
) -> dict:
    _require(method in ('qlognehvi', 'qlognparego', 'qlognei', 'sobol'), 'method must be qlognehvi, qlognparego, qlognei or sobol')
    corner_policy = research_admission_settings(allow_low_re_corners, max_low_re_heat_share, allow_df_speed_admission=allow_df_speed_admission, allow_calibration_transfer=allow_calibration_transfer)
    constrained = mass_requirements is not None
    _require(not (method == 'qlognei' and not constrained) and not (constrained and method not in ('qlognei', 'sobol')), 'Core-mass requirements need qlognei or sobol; qlognei needs requirements')
    for name, val, lo in (('n_init', n_init, 1), ('n_iter', n_iter, 0), ('q_batch', q_batch, 1), ('seed', seed, 0)):
        _require(type(val) is int and val >= lo, f'{name} must be an integer >= {lo}')
    inputs = deepcopy(tuple(conditions))
    _require(bool(inputs), 'conditions must not be empty')
    workers, ids = condition_worker_count(workers, len(inputs), control), [r[0] for r in inputs]
    _require(all(isinstance(x, str) and x for x in ids) and len(set(ids)) == len(ids), 'conditions require unique nonempty IDs')
    if constrained: mass_requirements = validate_mass_requirements(mass_requirements, ids)
    keys = constraint_keys(mass_requirements) if constrained else ()
    for name, cfg, fa, fb in inputs:
        _require(isinstance(cfg, ComputeConfig), 'condition config must be ComputeConfig', TypeError)
        _require(not (cfg.flags.per_cell_hx_transfer or cfg.flags.graded_t_study or cfg.flags.graded_l_study or cfg.flags.graded_lt_sensitivity_study),
                 'multi_condition_optimizer does not permit per_cell_hx_transfer or graded_t_study, graded_l_study, or graded_lt_sensitivity_study')
        validate_inlet_temperatures(name, cfg.fluid_A.T_in_K, cfg.fluid_B.T_in_K)
        _require(bool(np.all(np.isfinite([fa, fb]))) and min(fa, fb) > 0, 'total mass flows must be finite and positive')
    inputs = tuple((n, replace(c, zones=ZoneInputConfig(), fluid_A=replace(c.fluid_A, mass_flow_kg_s=a), fluid_B=replace(c.fluid_B, mass_flow_kg_s=b)), a, b) for n, c, a, b in inputs)
    config, fkeys = inputs[0][1], ('geometry', 'solver', 'bc_A', 'bc_B', 'flags', 'df_mode', 'sco2_nu', 'extrap', 'envelope_mode')
    dimension, first = (3 if config.is_3d else 2), asdict(config)
    for _, curr, _, _ in inputs[1:]:
        cd = asdict(curr)
        _require(not any(cd[k] != first[k] for k in fkeys) and not any(cd['fluid_' + s]['type'] != first['fluid_' + s]['type'] for s in 'AB'), 'all conditions must use the same geometry and evaluation settings')

    spec = dict(n_ctrl_x=3, n_ctrl_y=3, symmetric_y=False, spline_order=2, L_bounds=[4., 8.], t_bounds=[.3, .6], **({'n_ctrl_z': 3} if dimension == 3 else {}))
    if field_spec is not None:
        _require('x_decision' not in field_spec, 'field_spec describes the search space; omit x_decision')
        spec.update(deepcopy(field_spec))
    dim_cnt = decision_dim(spec['n_ctrl_x'], spec['n_ctrl_y'], spec['symmetric_y'], n_ctrl_z=spec.get('n_ctrl_z'))
    _require(dim_cnt <= qmc.Sobol.MAXDIM, f'{method} initialization supports at most {qmc.Sobol.MAXDIM} variables; this control layout has {dim_cnt}')
    lower, upper = decision_bounds(spec['n_ctrl_x'], spec['n_ctrl_y'], spec['symmetric_y'], spec['L_bounds'], spec['t_bounds'], n_ctrl_z=spec.get('n_ctrl_z'))
    _require(bool(np.any(upper > lower)), 'A search needs at least one variable field; use a single calculation for fixed L/t')
    count = len(lower) // 2
    uniform_x = np.r_[np.full(count, config.geometry.L_cell_mm), np.full(count, config.geometry.t_wall_mm)]
    seed_zones = ZoneInputConfig(enabled=True, axis='continuous', config={**spec, 'x_decision': uniform_x.tolist()})
    for _, curr, _, _ in inputs: replace(curr, zones=seed_zones).validate_static_inputs()
    versions = {'scipy': scipy_version, **(_bo_versions() if method != 'sobol' else {})}

    budget = n_init + n_iter * q_batch
    sobol = qmc.Sobol(d=len(lower), scramble=True, seed=seed).random_base2((max(budget - 1, 1) - 1).bit_length())[:budget - 1]
    designs, bound = np.vstack((uniform_x, lower + sobol * (upper - lower))), None
    policy = resume_from[2].get('initial_design_policy') if resume_from is not None else ('mass_bound_v1' if constrained else None)
    if policy is not None:
        _require(policy == 'mass_bound_v1' and constrained, 'Unknown initialization policy for this search')
        bound = mass_lower_bound(config, spec, mass_requirements['solid_density_kg_m3'], count)
        if budget > 1 and bound['x_decision'] != uniform_x.tolist(): designs = np.vstack((uniform_x, bound['x_decision'], designs[1:]))[:budget]

    root = Path(output_dir).resolve()
    frozen = dict(
        format='optimization_v1', method=method, backend=control.backend, seed=seed, dimension=dimension, field_spec=spec,
        software_versions=versions, n_init=n_init, n_iter=n_iter, q_batch=q_batch,
        conditions=[dict(condition_id=n, config=c.to_dict(), mass_flow_A_kg_s=a, mass_flow_B_kg_s=b) for n, c, a, b in inputs],
        **corner_policy, **({'mass_requirements': mass_requirements} if constrained else {}),
        **({'initial_design_policy': policy, 'mass_lower_bound': bound} if bound is not None else {}),
    )
    if resume_from is not None:
        source_root, saved, saved_input = resume_from
        _require(saved_input == frozen, 'saved search input or software versions differ from this execution')
        _check_saved_search(saved, frozen, designs, lower, upper)
        from tm1.file_io.file_snapshot import copy_saved_file
        def copy_archive_file(src, dst):
            nonlocal on_output_created
            if on_output_created is not None: on_output_created(root); on_output_created = None
            return copy_saved_file(src, dst)
        shutil.copytree(source_root, root, copy_function=copy_archive_file, ignore=lambda d, _: {'optimization.json'} if Path(d) == source_root else set())
        record = deepcopy(saved)
        record.update(status='running', stage='baseline', iteration=0, reason=None, workers=workers, resumed_from=str(source_root))
        record.pop('stop_reason', None)
        history = record['history']
    else:
        root.mkdir(parents=True, exist_ok=False)
        if on_output_created is not None: on_output_created(root)
        _write_json(root / 'optimization-input.json', frozen)
        history = []
        record = dict(
            **deepcopy(frozen), workers=workers, design_budget=budget, baseline_batches=1, status='running', stage='baseline', reason=None, iteration=0,
            objective_directions={'core_mass_kg': 'minimize'} if constrained else {'heat_gain_percent': 'maximize', 'pressure_ratio': 'minimize'},
            model_objectives=['-core_mass_kg', *keys] if constrained else ['heat_gain_percent', '-pressure_ratio'],
            ref_point=None, baseline=dict(directory='baseline', status='not_run', reason=None), initial_designs=designs[:n_init].tolist(),
            proposals=[], history=history, pareto_indices=[], n_evaluated=0, n_usable=0, **({'n_feasible': 0} if constrained else {}),
        )

    cursor, started, prior_elapsed, batch_started, proposal_started, condition_states = 0, perf_counter(), record.get('elapsed_s', 0.), None, None, []

    def observations():
        rows = [r for r in history if r['status'] == 'completed']
        return np.asarray([r['x_decision'] for r in rows]).reshape(-1, len(lower)), np.asarray([r['model_y'] for r in rows]).reshape(-1, 1 + len(keys) if constrained else 2), rows

    def notify():
        if on_update is None: return
        now, proposals = perf_counter(), record['proposals']
        finished = [r for r in (record['baseline'], *history) if r['status'] in ('completed', 'failed') and 'elapsed_s' in r]
        pending_props, eta = (n_iter - len(proposals) if method != 'sobol' else 0), None
        if finished and (not pending_props or proposals):
            mean_b = float(np.mean([r['elapsed_s'] for r in finished]))
            eta = (budget + 1 - len(finished)) * mean_b - (min(now - batch_started, mean_b) if batch_started is not None else 0.)
            if pending_props:
                mean_p = float(np.mean([r['elapsed_s'] for r in proposals]))
                eta += pending_props * mean_p - (min(now - proposal_started, mean_p) if proposal_started is not None else 0.)
        if record['status'] != 'running': eta = 0. if record['status'] == 'completed' else None
        on_update(dict(report=deepcopy(record), conditions=deepcopy(condition_states), elapsed_s=prior_elapsed + now - started, eta_s=eta))

    def batch_update(states):
        nonlocal condition_states
        condition_states = states; notify()

    notifications = {**({'on_update': batch_update} if on_update is not None else {}), **({'pause_check': pause_check} if pause_check is not None else {})}

    def publish(primary_error=None):
        try:
            _, values, rows = observations()
            valid = np.all(values[:, 1:] <= 0, axis=1) if constrained else None
            record['pareto_indices'] = [r['index'] for r, keep in zip(rows, _pareto_mask_max(values[:, :1] if constrained else values, valid=valid)) if keep]
            if constrained: record['n_feasible'] = int(np.count_nonzero(valid))
            record.update(n_evaluated=sum(r['status'] in ('completed', 'failed') for r in history), n_usable=len(rows), elapsed_s=prior_elapsed + perf_counter() - started)
            _write_json(root / 'optimization.json', record)
        except Exception as err:
            if primary_error is None: raise
            primary_error.add_note(f'Could not save {root / "optimization.json"}: {err!r}'); _log.exception('Could not save optimization checkpoint'); raise primary_error
        try: notify()
        except Exception as err:
            if primary_error is None: raise
            primary_error.add_note(f'Search update failed: {err}'); raise primary_error

    def check_stop():
        control.check_cancelled()
        if pause_check is not None and pause_check(): raise PausedRun(root / 'optimization.json')
    def set_stage(stage): record['stage'] = stage; publish(); check_stop()
    def bound_attained():
        if bound is None or cursor != len(history): return False
        for r in history:
            if r.get('feasible') and r['status'] == 'completed' and np.isclose(r['objectives']['core_mass_kg'], bound['mass_kg'], rtol=1e-12, atol=0.):
                record.update(status='completed', stage='finished', reason=None, stop_reason='mass_lower_bound'); control.report_progress(100); return True
        return False
    highest_progress = int(100 * sum(r['status'] in ('completed', 'failed') for r in (record['baseline'], *history)) / (budget + 1))
    def batch_control(unit):
        highest = 0
        def progress(pct):
            nonlocal highest, highest_progress
            highest = max(highest, pct); highest_progress = max(highest_progress, int(100 * (unit + highest / 100) / (budget + 1))); control.report_progress(highest_progress)
        return replace(control, progress=progress if control.progress is not None else None)
    def evaluate_batch(conds, directory, unit, base=None):
        return evaluate_compact_condition_batch(conds, output_dir=root / directory, baseline=base, control=batch_control(unit), workers=workers, **notifications,
                                                resume_saved=resume_from is not None, **corner_policy, allow_nu_re_extrapolation=bool(constrained and mass_requirements.get('allow_nu_re_extrapolation', False)))

    def evaluate_design(x, iteration):
        nonlocal batch_started, condition_states, cursor
        previous = deepcopy(history[cursor]) if cursor < len(history) else None
        if previous is None:
            row = dict(index=cursor, iteration=iteration, phase='initial' if iteration == 0 else 'iteration', x_decision=np.asarray(x).tolist(),
                       directory=f'design_{cursor:04d}', status='running', reason=None, objectives=None, model_y=None)
            history.append(row)
        else: row = history[cursor]
        cursor += 1; check_stop()
        if row['status'] == 'failed': batch_control(row['index'] + 1).report_progress(100); return
        if row['status'] != 'completed': row.update(status='running', reason=None)
        condition_states, batch_started, primary_error = [], perf_counter(), None
        publish()
        try:
            check_stop()
            zones = ZoneInputConfig(enabled=True, axis='continuous', config={**spec, 'x_decision': row['x_decision']})
            result = evaluate_batch([(n, replace(c, zones=zones), a, b) for n, c, a, b in inputs], row['directory'], row['index'] + 1, baseline['summaries'])
            if result['status'] != 'completed':
                _require(not (previous is not None and previous['status'] == 'completed'), 'retained design no longer has a completed batch')
                row.update(status='failed', reason=result.get('reason') or 'condition batch failed', failure_kind=_batch_failure_kind(result)); return
            objectives = result['objectives']
            if constrained:
                objectives, checks = mass_observation(result['summaries'], mass_requirements)
                _require(not (previous is not None and previous['status'] == 'completed' and checks != previous['constraint_checks']), 'retained constraint checks differ from the saved observation')
                row['constraint_checks'] = checks
            _require(not (previous is not None and previous['status'] == 'completed' and objectives != previous['objectives']), 'retained design objectives differ from its saved observation')
            y = model_observation(objectives, constrained=constrained, constraint_names=keys)
            _require(bool(np.all(np.isfinite(y))), 'completed condition batch returned nonfinite objectives')
            row.update(status='completed', objectives=objectives, model_y=y, **({'feasible': all(v <= 0 for v in y[1:])} if constrained else {}))
        except (CancelledError, PausedRun) as exc:
            primary_error = exc
            if previous is None or previous['status'] != 'completed': row.update(status='paused' if isinstance(exc, PausedRun) else 'cancelled', reason=str(exc))
            raise
        except Exception as exc:
            primary_error = exc; row.update(status='failed', failure_kind='other', reason=f'{type(exc).__name__}: {exc}', objectives=None, model_y=None); raise
        finally:
            row['elapsed_s'] = previous['elapsed_s'] if (previous is not None and previous['status'] == 'completed') else ((previous or {}).get('elapsed_s', 0.) + perf_counter() - batch_started)
            batch_started = None
            try: publish(primary_error)
            finally: primary_error = None

    publish(); primary_error = None
    try:
        check_stop()
        if record['baseline']['status'] == 'failed': record.update(status='failed', reason='Uniform baseline batch failed'); return record
        if record['baseline']['status'] != 'completed': record['baseline']['status'] = 'running'
        publish(); batch_started = perf_counter()
        try: baseline = evaluate_batch(inputs, 'baseline', 0)
        finally: record['baseline']['elapsed_s'] = record['baseline'].get('elapsed_s', 0.) + perf_counter() - batch_started; batch_started = None
        record['baseline'].update(status=baseline['status'], reason=baseline.get('reason'))
        if baseline['status'] != 'completed':
            record['baseline']['failure_kind'] = _batch_failure_kind(baseline)
            record.update(status='failed', reason='Uniform baseline batch failed'); return record
        inputs = tuple((n, ComputeConfig.from_dict(mutable_data(baseline['summaries'][n]['config_snapshot'])), a, b) for n, _, a, b in inputs)
        for archived, (_, cfg, _, _) in zip(record['conditions'], inputs): archived['config'] = cfg.to_dict()
        record['stage'] = 'initial'
        for x in designs[:n_init]:
            evaluate_design(x, 0)
            if bound_attained(): return record
        initial = [r for r in history[:n_init] if r['status'] == 'completed']
        X, Y, reference = np.asarray([r['x_decision'] for r in initial]), np.asarray([r['model_y'] for r in initial]), None
        if len(Y) and not constrained: reference = _compute_ref_point(Y); record['ref_point'] = reference.tolist()
        if n_iter > 0 and method != 'sobol' and (len(X) < 2 or len(np.unique(X, axis=0)) < 2):
            record.update(status='failed', reason='BO requires at least two distinct usable initial designs'); return record
        publish()
        for it in range(1, n_iter + 1):
            check_stop(); record.update(stage='evaluation' if it <= len(record['proposals']) else 'proposal', iteration=it)
            condition_states, proposal_started = [], perf_counter(); publish()
            if it <= len(record['proposals']): proposed = record['proposals'][it - 1]['x_decisions']
            elif method == 'sobol': proposed = designs[n_init + (it - 1) * q_batch:n_init + it * q_batch]
            else: X, Y, _ = observations(); proposed = _propose_bo(X, Y, lower, upper, reference, method=method, q_batch=q_batch, seed=seed + it, on_stage=set_stage)
            proposed = np.asarray(proposed, dtype=float)
            _require(_valid_proposals(proposed, q_batch, lower, upper), 'proposed decisions must be finite and inside the complete field bounds')
            if it > len(record['proposals']): record['proposals'].append(dict(iteration=it, x_decisions=proposed.tolist(), elapsed_s=perf_counter() - proposal_started))
            proposal_started, record['stage'] = None, 'evaluation'; publish()
            for x in proposed:
                evaluate_design(x, it)
                if bound_attained(): return record
        check_stop()
        has_usable = bool(observations()[2])
        record.update(status='completed' if has_usable else 'failed', stage='finished', reason=None if has_usable else 'No usable design observations')
    except (CancelledError, PausedRun) as exc:
        primary_error, status = exc, ('paused' if isinstance(exc, PausedRun) else 'cancelled')
        if record['baseline']['status'] == 'running': record['baseline'].update(status=status, reason=str(exc))
        record.update(status=status, reason=str(exc)); raise
    except Exception as exc:
        primary_error, msg = exc, f'{type(exc).__name__}: {exc}'
        if record['baseline']['status'] == 'running': record['baseline'].update(status='failed', failure_kind='other', reason=msg)
        record.update(status='failed', reason=msg)
        for row in history:
            if row['status'] == 'running': row.update(status='failed', failure_kind='other', reason=msg)
        raise
    finally:
        try: publish(primary_error)
        finally: primary_error = None
    return record
