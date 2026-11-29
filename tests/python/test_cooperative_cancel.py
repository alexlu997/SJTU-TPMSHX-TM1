"""Cancellation after real work starts; no timing-dependent sleeps."""

import pytest

from contextlib import ExitStack
from threading import Event
from tm1.applications.worker.job_child import RouteContext
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl
from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig,
)


def _cfg(nz=1, enthalpy=False):
    return ComputeConfig(
        fluid_A=FluidConfig(type='sco2' if enthalpy else 'air',
                            u_mps=0.8 if enthalpy else 5.0,
                            T_in_K=500.0 if enthalpy else 400.0,
                            P_in_Pa=12e6 if enthalpy else 101325.0),
        fluid_B=FluidConfig(type='water' if enthalpy else 'air',
                            u_mps=0.2 if enthalpy else 5.0, T_in_K=300.0,
                            P_in_Pa=2e6 if enthalpy else 101325.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6,
                                L_dom_m=0.06, H_dom_m=0.03, Lz_m=0.03),
        solver=SolverConfig(Nx=8, Ny=8, Nz=nz),
    )


@pytest.mark.parametrize('error_type', [CancelledError, InterruptedError, ValueError])
@pytest.mark.parametrize('requested', [False, True])
def test_ui_adapter_only_classifies_explicit_cancellation(tmp_path, monkeypatch, error_type, requested):
    from tm1.applications.execution.recovery import full
    token = Event()
    failure = error_type('solver stopped')

    def run(config, directory, **kwargs):
        if requested:
            token.set()
        raise failure

    monkeypatch.setattr('tm1.applications.execution.recovery.compute_run', run)
    with ExitStack() as locks:
        context = RouteContext(RunControl(cancel_check=token.is_set), None, None, locks)
        outcome = full(dict(config=_cfg(3).to_dict(), output_dir=str(tmp_path), checkpoint_interval_s=60.), context)
        assert context.cause is failure
    assert outcome['state'] == ('cancelled' if error_type is CancelledError else 'failed')


def test_cancel_during_finalize_does_not_return_result(monkeypatch):
    from tm1.data_types.compute_result import ComputeResult
    token = Event()
    progress = []
    from tm1.compute import compute

    def finalize(*args):
        token.set()
        return ComputeResult(Q_W=1.0)

    with pytest.raises(CancelledError):
        compute(_cfg(), control=RunControl(cancel_check=token.is_set), progress_cb=progress.append,
                prepare=lambda *a, **k: {}, solve=lambda *a: {}, evaluate=finalize)
    assert 100 not in progress
