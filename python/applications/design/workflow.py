"""Run the shared Quick Design selection and refinement workflow."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from time import perf_counter

from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl
from tm1.run_control.provenance import source_context, study_source

from . import select, sizing
from .sizing import Design, K_STEEL, RHO_S

DEFAULT_ARRANGEMENT = 'cross'
DEFAULT_PROP_MODEL = 'mean'


# A study records the source context one time, also for the runs of its workers.
@study_source()
def run_design(
    cases,
    *,
    mode: str = 'auto',
    arrangement: str = DEFAULT_ARRANGEMENT,
    cell: tuple[str, float, float] | None = None,
    nodes: dict | None = None,
    refine: bool = False,
    rho_s: float = RHO_S,
    k_s: float = K_STEEL,
    prop_model: str = DEFAULT_PROP_MODEL,
    height: float | None = None,
    max_span_m: float | None = None,
    max_length_m: float | None = None,
    df_mode: str = 'cfd_smooth',
    n_jobs: int | None = 1,
    control: RunControl | None = None,
    completed: list | None = None,
    provenance: dict | None = None,
) -> tuple[list[Design], Design | None]:
    """Run fixed sizing or auto enumeration with optional warm-start refinement.

    Append completed candidates to ``completed`` when given. Callers keep
    finished work if an error or cancellation stops the run.
    Put the source snapshot of this study into ``provenance`` when given.
    n_jobs None selects the automatic process count (see select.enumerate_select).
    max_span_m and max_length_m override the default 0.450 m build envelope limits.
    """
    if provenance is not None:
        provenance.update(source_context())
    if mode not in ('auto', 'fixed'):
        raise ValueError(f'unsupported quick design mode: {mode!r}')
    for name, value in (('height', height), ('max_span_m', max_span_m), ('max_length_m', max_length_m)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f'{name} must be finite and positive')
    if completed:
        raise ValueError('completed must be empty for each design run')
    from .cases import validate_design_cases
    validate_design_cases(cases)
    results = [] if completed is None else completed
    control = RunControl() if control is None else control
    bound_kwargs = {}
    if max_span_m is not None:
        bound_kwargs['max_span_m'] = float(max_span_m)
    if max_length_m is not None:
        bound_kwargs['max_length_m'] = float(max_length_m)
    if df_mode != 'cfd_smooth':
        bound_kwargs['df_mode'] = df_mode

    if mode == 'fixed':
        if cell is None:
            raise ValueError('cell is required in fixed mode')
        control.check_cancelled()
        topo, l, t = cell
        design = sizing.size_fixed_cell(
            cases, topo, l, t, arrangement,
            rho_s=rho_s, k_s=k_s, prop_model=prop_model,
            height=height, control=control, **bound_kwargs,
        )
        results.append(design)
        control.check_cancelled()
        return results, (design if design.feasible else None)

    try:
        control.check_cancelled()
        study_kwargs = dict(bound_kwargs)
        if df_mode != 'cfd_smooth':
            from tm1.preprocess.quick_design import resolve_study_drag_basis
            nd = nodes or select.NODES
            combos = [(topo, l, t) for topo in nd["topo"] for l in nd["l"] for t in nd["t"]]
            study_kwargs['_study_drag_basis'] = resolve_study_drag_basis(cases, combos, df_mode=df_mode)
        selected, best = select.enumerate_select(
            cases, arrangement, nodes,
            rho_s=rho_s, n_jobs=n_jobs, k_s=k_s,
            prop_model=prop_model, height=height,
            control=control, completed=results, **study_kwargs,
        )
        if selected is not results:
            results[:] = selected
        if refine and best is not None:
            control.check_cancelled()
            from . import optimize
            refined = optimize.warm_start_joint(
                cases, best, arrangement,
                rho_s=rho_s, k_s=k_s, prop_model=prop_model,
                height=height, control=control, **study_kwargs,
            )
            if refined is not best and refined.feasible and refined.V < best.V:
                results.append(refined)
                best = refined
        control.check_cancelled()
    except select.SelectionCancelled as exc:
        if exc.results is not results:
            results[:] = exc.results
        raise
    except CancelledError as exc:
        raise select.SelectionCancelled(results) from exc
    return results, best


def _arguments(args):
    """Return the run_design options of the route arguments."""
    cell, nodes = args.get('cell'), args.get('nodes')
    values = dict(
        mode=args['mode'], arrangement=args['arrangement'],
        cell=None if cell is None else (cell['topology'], cell['L_cell_mm'], cell['t_wall_mm']),
        nodes=None if nodes is None else dict(topo=nodes['topologies'], l=nodes['L_cell_mm'], t=nodes['t_wall_mm']),
        refine=args['refine'], rho_s=args['rho_s_kg_m3'], k_s=args['k_s_W_mK'], prop_model=args['prop_model'],
        height=args.get('height_m'), n_jobs=args.get('jobs'))
    if args.get('max_span_m') is not None:
        values['max_span_m'] = args['max_span_m']
    if args.get('max_length_m') is not None:
        values['max_length_m'] = args['max_length_m']
    if args.get('df_mode') is not None:
        values['df_mode'] = args['df_mode']
    return values


def _failure(error):
    diagnostic = getattr(error, 'diagnostic', None)
    if diagnostic is not None:
        return diagnostic
    return dict(code='internal.error', message=str(error),
                details=dict(type=type(error).__name__, notes=getattr(error, '__notes__', [])))


def _publish_workbook(path, designs, best, cases, termination_reason, *, verification_3d=None):
    """Write the CLI workbook and print its summary lines. A cancelled search writes no workbook."""
    from collections import Counter
    from .report import cid, warning_text, write_xlsx
    if termination_reason == 'cancelled':
        return {}
    if termination_reason == 'failed':
        if not designs:
            return {}
        try:
            write_xlsx(path, designs, partial=True, termination_reason='failed')
        except Exception as report_error:
            print(f"部分结果导出失败: {report_error}", file=sys.stderr)
            return {}
        print(f"[partial written] {path} · 失败前 {len(designs)} 个已完成候选，"
              "不代表完整搜索最优", file=sys.stderr)
        return dict(workbook=str(path))
    xlsx_kwargs = {'verification_3d': verification_3d} if verification_3d is not None else {}
    n_total, n_feas, n_det = write_xlsx(path, designs, **xlsx_kwargs)
    sheets_label = '构型汇总 / 算例明细 / 3D 复核对照' if verification_3d is not None else '构型汇总 / 算例明细'
    print(f"[written] {path}  构型 {n_total} (可行 {n_feas}) × 算例 {len(cases)} "
          f"→ 算例明细 {n_det} 行 (sheet: {sheets_label})")
    if best is not None:
        best_h = getattr(best, "height", 0.0) or best.s
        print(f"best (min-V): {cid(best)}  "
              f"{best.s*1e3:.1f}×{best_h*1e3:.1f}×{best.Lx*1e3:.1f}mm  "
              f"V={best.V*1e3:.3f}L  wt={best.weight:.3f}kg")
        notices = warning_text(best)
        if notices:
            print(notices)
    else:
        reasons = Counter(d.reason or '未记录失败原因' for d in designs)
        detail = '；'.join(f'{reason} ({count})' for reason, count in reasons.items())
        print(f"无可行构型：{detail or '未生成候选构型'}", file=sys.stderr)
    if verification_3d is not None:
        rec_id = verification_3d.get('recommended_config_id')
        label = verification_3d.get('recommendation_label_zh', '')
        print(f"3D 复核结论: {label}" + (f" ({rec_id})" if rec_id else ''))
    return dict(workbook=str(path))


def _record_options(args):
    """Return the validated option mapping written into quick_design.json."""
    return {
        key: value for key, value in args.items()
        if key not in ('cases_file', 'output_dir', 'workbook_file', 'record_file')
    }


def _resolve_screening_drag_basis(designs, args) -> tuple[str, bool, str]:
    """Validate that all candidates in a screening record share one drag basis and return it."""
    requested_quick = args.get('df_mode') or 'cfd_smooth'
    if not designs:
        return requested_quick, False, ''

    effective_modes: list[str] = []
    side_sources: dict[str, set[tuple[str, str, str]]] = {'A': set(), 'B': set()}
    stayed_smooth = False
    stayed_reason = ''
    for idx, design in enumerate(designs):
        basis = getattr(design, 'drag_basis', None)
        if basis is None:
            mode = 'cfd_smooth'
        elif isinstance(basis, dict):
            mode = basis.get('effective_df_mode')
            if mode not in ('cfd_smooth', 'experimental'):
                raise ValueError(
                    f"candidate row {idx} has invalid drag_basis.effective_df_mode={mode!r}"
                )
            if basis.get('stayed_smooth'):
                stayed_smooth = True
                if not stayed_reason:
                    stayed_reason = str(basis.get('reason', ''))
            if mode == 'experimental' and isinstance(basis.get('sides'), dict):
                for side in ('A', 'B'):
                    side_info = basis['sides'].get(side)
                    if isinstance(side_info, dict):
                        side_sources[side].add((
                            str(side_info.get('fluid', '')),
                            str(side_info.get('campaign', '')),
                            str(side_info.get('scope', '')),
                        ))
        else:
            raise ValueError(f"candidate row {idx} has malformed drag_basis: {type(basis).__name__}")
        if mode not in effective_modes:
            effective_modes.append(mode)

    if len(effective_modes) > 1:
        raise ValueError(
            "cannot run 3D verification on a screening record that mixes drag bases across candidates "
            f"({', '.join(effective_modes)}); one study must use a single drag basis"
        )
    for side in ('A', 'B'):
        if len(side_sources[side]) > 1:
            labels = ', '.join(f'{f}/{c}/{s}' for f, c, s in sorted(side_sources[side]))
            raise ValueError(
                "cannot run 3D verification on a screening record that mixes experimental drag sources "
                f"on side {side} ([{labels}]); one study must use a single drag basis"
            )
    return effective_modes[0], stayed_smooth, stayed_reason


def _run_verification_3d(designs, cases, args, control, *, artifact_dir=None):
    """Execute optional Top-K 3D verification from validated route arguments."""
    spec = args.get('verify_3d')
    if not spec or not spec.get('enabled', True):
        return None
    from .verify_3d import DEFAULT_TOP_K, FINE_DP_METRIC_TOL, FINE_METRIC_TOL, verify_candidates_3d
    from tm1.postprocess.research_admission import DEFAULT_MAX_LOW_RE_HEAT_SHARE

    requested_quick = args.get('df_mode') or 'cfd_smooth'
    screening_effective, stayed_smooth, stayed_reason = _resolve_screening_drag_basis(designs, args)
    verify_df_mode = spec.get('df_mode')
    if verify_df_mode is None:
        if requested_quick == 'experimental' and stayed_smooth:
            raise ValueError(
                "cannot run 3D verification under df_mode='experimental' because Quick Design screening "
                f"stayed smooth ({stayed_reason}); restrict screening to one "
                "experimental drag basis"
            )
        verify_df_mode = screening_effective
    if verify_df_mode != screening_effective:
        if requested_quick == 'experimental' and stayed_smooth:
            raise ValueError(
                "cannot run 3D verification under df_mode='experimental' because Quick Design screening "
                f"stayed smooth ({stayed_reason}); restrict screening to one "
                "experimental drag basis"
            )
        raise ValueError(
            f"cannot run 3D verification with df_mode={verify_df_mode!r} after Quick Design screening "
            f"used effective df_mode={screening_effective!r}; screening and 3D verification must use the "
            "same drag basis"
        )

    return verify_candidates_3d(
        designs,
        cases,
        top_k=spec.get('top_k', DEFAULT_TOP_K),
        df_mode=verify_df_mode,
        port_template=spec.get('port_template', 'full_open'),
        port_wall_refine=spec.get('port_wall_refine', 'auto'),
        coarse_grid=spec.get('coarse_grid'),
        fine_grid=spec.get('fine_grid'),
        coarse_max_cells=spec.get('coarse_max_cells'),
        fine_max_cells=spec.get('fine_max_cells'),
        fine_check=spec.get('fine_check', True),
        max_fine_checks=spec.get('max_fine_checks'),
        fine_metric_tol=spec.get('fine_metric_tol', FINE_METRIC_TOL),
        fine_dp_metric_tol=spec.get('fine_dp_metric_tol', FINE_DP_METRIC_TOL),
        k_s=args['k_s_W_mK'],
        rho_s=args['rho_s_kg_m3'],
        allow_low_re_corners=spec.get('allow_low_re_corners', False),
        max_low_re_heat_share=spec.get('max_low_re_heat_share', DEFAULT_MAX_LOW_RE_HEAT_SHARE),
        allow_df_speed_admission=spec.get('allow_df_speed_admission', False),
        allow_calibration_transfer=spec.get('allow_calibration_transfer'),
        control=control,
        artifact_dir=artifact_dir,
    )


def _verify_screening(args, directory, control):
    """Verify the recorded shortlist without loading the case table or sizing the core again."""
    from . import record

    saved = record.read(args['screening_record'])
    if saved['termination_reason'] != 'completed':
        raise ValueError('3D 复核需要完整的快速设计记录')
    inputs = saved['inputs']
    designs = [record.design(row) for row in saved['rows']]
    cases = [record.design_case(row) for row in inputs['cases']]
    options = dict(inputs['options'], verify_3d=args['verify_3d'])
    result = _run_verification_3d(designs, cases, options, control, artifact_dir=directory / 'fields')
    control.check_cancelled()
    path = directory / record.FILE_NAME
    record.write(path, cases_file=inputs['cases_file'], cases=cases, options=options, designs=designs,
                 termination_reason='completed', elapsed_s=saved['elapsed_s'], provenance=saved['provenance'],
                 verification_3d=result)
    return dict(state='completed', outputs=dict(record=str(path)), summary={}, error=None)


def search(args, context):
    """Run the quick_design.search route and publish its record (worker) or workbook (CLI).

    The worker form creates the new output_dir and writes only quick_design.json there. The worker submit
    rejects the CLI form (workbook_file) before it registers the job. The stop points:
    no record before load_cases returns; after it, a partial record with the decoded cases, and with the
    source snapshot and the finished rows after run_design has taken its snapshot.
    """
    from . import record
    from .cases import load_cases
    started = perf_counter()
    control = context.control
    output_dir = args.get('output_dir')
    designs, provenance, cases, best, verification = [], {}, None, None, None
    state, error = 'completed', None
    if output_dir is not None:
        directory = Path(output_dir).resolve()
        try:
            directory.mkdir(parents=True)
        except FileExistsError as exists:
            context.cause = exists
            return dict(state='failed', outputs={}, summary={},
                        error=dict(code='job.output_exists', message=str(exists), details={}))
    try:
        control.check_cancelled()
        if 'screening_record' in args:
            return _verify_screening(args, directory, control)
        record_file = args.get('record_file')
        if output_dir is None and record_file is not None and Path(record_file).name != record.FILE_NAME:
            raise ValueError(
                f'record_file filename must be {record.FILE_NAME!r} so records.read_record can open it '
                f'(got {Path(record_file).name!r})'
            )
        cases = load_cases(args['cases_file'])
        spec = args.get('verify_3d')
        if spec and spec.get('enabled', True):
            req_quick = args.get('df_mode') or 'cfd_smooth'
            req_verify = spec.get('df_mode')
            if req_verify is not None and req_verify != req_quick:
                raise ValueError(
                    f"cannot pair Quick Design df_mode={req_quick!r} with verify_3d.df_mode={req_verify!r}; "
                    "screening and 3D verification must use the same drag basis"
                )
            from .verify_3d import _validate_unique_case_ids
            _validate_unique_case_ids(cases)
        control.check_cancelled()
        designs, best = run_design(cases, **_arguments(args), control=control, completed=designs,
                                   provenance=provenance)
        verification = _run_verification_3d(designs, cases, args, control)
    except CancelledError as stopped:
        context.cause, state = stopped, 'cancelled'
    except Exception as failure:
        context.cause, state, error = failure, 'failed', _failure(failure)
    outputs = {}
    if cases is not None:
        source = provenance or dict(status='not_recorded',
                                    reason='the search stopped before it took its source snapshot')
        if output_dir is None:
            outputs = _publish_workbook(
                args['workbook_file'], designs, best, cases, state, verification_3d=verification,
            )
            record_file = args.get('record_file')
            if record_file is not None and state != 'cancelled':
                rec_path = Path(record_file)
                rec_path.parent.mkdir(parents=True, exist_ok=True)
                record.write(
                    rec_path, cases_file=args['cases_file'], cases=cases, options=_record_options(args),
                    designs=designs, termination_reason=state, elapsed_s=perf_counter() - started,
                    provenance=source, verification_3d=verification,
                )
                outputs['record'] = str(rec_path)
        else:
            path = directory / record.FILE_NAME
            record.write(path, cases_file=args['cases_file'], cases=cases, options=_record_options(args),
                         designs=designs, termination_reason=state, elapsed_s=perf_counter() - started,
                         provenance=source, verification_3d=verification)
            outputs = dict(record=str(path))
    return dict(state=state, outputs=outputs, summary={}, error=error)
