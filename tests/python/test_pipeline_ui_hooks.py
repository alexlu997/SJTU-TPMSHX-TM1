"""The route keeps process-local host callbacks and reports overall progress."""
import pytest

from contextlib import ExitStack
from tm1.applications.worker.job_child import RouteContext
from tm1.run_control.cancellation import CancelledError
from tm1.data_types.compute_config import ComputeConfig
from tm1.run_control.module_ports import RunControl
from tm1.applications.execution.recovery import full


def test_cancelled_run_skips_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr('tm1.applications.execution.recovery.compute_run',
                        lambda *a, **k: pytest.fail('prepared cancelled run'))
    with ExitStack() as locks:
        ctx = RouteContext(RunControl(cancel_check=lambda: True), None, None, locks)
        outcome = full(dict(config=ComputeConfig().to_dict(), output_dir=str(tmp_path), checkpoint_interval_s=60.), ctx)
    assert outcome['state'] == 'cancelled' and isinstance(ctx.cause, CancelledError)


@pytest.mark.parametrize('nz', [1, 3])
@pytest.mark.parametrize('host_hooks', [False, True])
def test_gui_and_host_controls_reach_solver(tmp_path, monkeypatch, nz, host_hooks):
    gui_progress, host_progress, residuals, labels, outer = [], [], [], [], []
    requested = [False]
    host = RunControl(backend='cpp', native_library='/host/solver',
        native_table_directory='/host/tables',
        progress=host_progress.append if host_hooks else None,
        cancel_check=lambda: requested[0],
        iteration=labels.append if host_hooks else None,
        outer_iteration=(lambda k, n: outer.append((k, n))) if host_hooks else None,
        residual=(lambda *value: residuals.append(value)) if host_hooks else None)
    case = object()
    config = ComputeConfig()
    config.solver.Nz, config.geometry.Lz_m = nz, .03

    from tm1.compute import compute
    monkeypatch.setattr('tm1.applications.execution.recovery.compute_run',
                        lambda cfg, directory, *, control, progress_cb, **kwargs:
                        compute(cfg, control=control, progress_cb=progress_cb))

    def prepare(actual, *, case_id):
        assert actual.to_dict() == config.to_dict() and case_id
        return case

    def solve(actual, control):
        assert actual is case
        assert control.backend == host.backend
        assert control.native_library == host.native_library
        assert control.native_table_directory == host.native_table_directory
        assert control.residual is host.residual
        assert not control.cancel_check()
        control.report_progress(50)
        if control.iteration:
            control.iteration('iter 2/10')
        if control.outer_iteration:
            control.outer_iteration(2, 10)
        if control.residual:
            control.residual('A', 2, .01)
        requested[0] = True
        with pytest.raises(CancelledError):
            control.check_cancelled()
        return object()

    monkeypatch.setattr('tm1.preprocess.api.prepare_case', prepare)
    monkeypatch.setattr('tm1.solvers.api.run_case', solve)
    monkeypatch.setattr('tm1.postprocess.api.evaluate',
                        lambda *a: pytest.fail('evaluated cancelled result'))
    with ExitStack() as locks:
        ctx = RouteContext(host, None, lambda kind, data: gui_progress.append(data['percent']), locks)
        outcome = full(dict(config=config.to_dict(), output_dir=str(tmp_path), checkpoint_interval_s=60.), ctx)
    assert outcome['state'] == 'cancelled' and isinstance(ctx.cause, CancelledError)
    assert gui_progress == [20, 55, 90]
    assert host_progress == ([50] if host_hooks else [])
    assert labels == (['iter 2/10'] if host_hooks else [])
    assert outer == ([(2, 10)] if host_hooks else [])
    assert residuals == ([('A', 2, .01)] if host_hooks else [])
