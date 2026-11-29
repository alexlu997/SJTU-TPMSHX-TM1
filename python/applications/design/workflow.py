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
    """
    if provenance is not None:
        provenance.update(source_context())
    if mode not in ('auto', 'fixed'):
        raise ValueError(f'unsupported quick design mode: {mode!r}')
    if height is not None and (
        isinstance(height, bool)
        or not isinstance(height, (int, float))
        or not math.isfinite(height)
        or height <= 0
    ):
        raise ValueError('height must be finite and positive')
    if completed:
        raise ValueError('completed must be empty for each design run')
    results = [] if completed is None else completed
    control = RunControl() if control is None else control

    if mode == 'fixed':
        if cell is None:
            raise ValueError('cell is required in fixed mode')
        control.check_cancelled()
        topo, l, t = cell
        design = sizing.size_fixed_cell(
            cases, topo, l, t, arrangement,
            rho_s=rho_s, k_s=k_s, prop_model=prop_model,
            height=height, control=control,
        )
        results.append(design)
        control.check_cancelled()
        return results, (design if design.feasible else None)

    try:
        control.check_cancelled()
        selected, best = select.enumerate_select(
            cases, arrangement, nodes,
            rho_s=rho_s, n_jobs=n_jobs, k_s=k_s,
            prop_model=prop_model, height=height,
            control=control, completed=results,
        )
        if selected is not results:
            results[:] = selected
        if refine and best is not None:
            control.check_cancelled()
            from . import optimize
            refined = optimize.warm_start_joint(
                cases, best, arrangement,
                rho_s=rho_s, k_s=k_s, prop_model=prop_model,
                height=height, control=control,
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
    return dict(
        mode=args['mode'], arrangement=args['arrangement'],
        cell=None if cell is None else (cell['topology'], cell['L_cell_mm'], cell['t_wall_mm']),
        nodes=None if nodes is None else dict(topo=nodes['topologies'], l=nodes['L_cell_mm'], t=nodes['t_wall_mm']),
        refine=args['refine'], rho_s=args['rho_s_kg_m3'], k_s=args['k_s_W_mK'], prop_model=args['prop_model'],
        height=args.get('height_m'), n_jobs=args.get('jobs'))


def _failure(error):
    diagnostic = getattr(error, 'diagnostic', None)
    if diagnostic is not None:
        return diagnostic
    return dict(code='internal.error', message=str(error),
                details=dict(type=type(error).__name__, notes=getattr(error, '__notes__', [])))


def _publish_workbook(path, designs, best, cases, termination_reason):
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
    n_total, n_feas, n_det = write_xlsx(path, designs)
    print(f"[written] {path}  构型 {n_total} (可行 {n_feas}) × 算例 {len(cases)} "
          f"→ 算例明细 {n_det} 行 (sheet: 构型汇总 / 算例明细)")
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
    return dict(workbook=str(path))


def search(args, context):
    """Run the quick_design.search route and publish its record (worker) or workbook (CLI).

    The worker form creates the new output_dir and writes only quick_design.json there. Only the CLI
    form gives workbook_file; another pair of form and caller fails with input.invalid. The stop points:
    no record before load_cases returns; after it, a partial record with the decoded cases, and with the
    source snapshot and the finished rows after run_design has taken its snapshot.
    """
    from . import record
    from .cases import load_cases
    started = perf_counter()
    control = context.control
    output_dir = args.get('output_dir')
    designs, provenance, cases, best = [], {}, None, None
    state, error = 'completed', None
    if (output_dir is None) != context.cli:
        needed = 'workbook_file' if context.cli else 'output_dir'
        context.cause = ValueError(f'quick_design.search from the {"CLI" if context.cli else "worker"} needs {needed}')
        return dict(state='failed', outputs={}, summary={},
                    error=dict(code='input.invalid', message=str(context.cause), details={}))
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
        cases = load_cases(args['cases_file'])
        control.check_cancelled()
        designs, best = run_design(cases, **_arguments(args), control=control, completed=designs,
                                   provenance=provenance)
    except CancelledError as stopped:
        context.cause, state = stopped, 'cancelled'
    except Exception as failure:
        context.cause, state, error = failure, 'failed', _failure(failure)
    outputs = {}
    if cases is not None:
        if output_dir is None:
            outputs = _publish_workbook(args['workbook_file'], designs, best, cases, state)
        else:
            path = directory / record.FILE_NAME
            options = {key: value for key, value in args.items() if key not in ('cases_file', 'output_dir')}
            source = provenance or dict(status='not_recorded',
                                        reason='the search stopped before it took its source snapshot')
            record.write(path, cases_file=args['cases_file'], cases=cases, options=options, designs=designs,
                         termination_reason=state, elapsed_s=perf_counter() - started, provenance=source)
            outputs = dict(record=str(path))
    return dict(state=state, outputs=outputs, summary={}, error=error)
