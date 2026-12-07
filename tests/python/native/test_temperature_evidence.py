"""Full CC evidence survives owner release and portable archive replay."""
import os
from pathlib import Path

import numpy as np
import pytest


def test_full_3d_cc_captured_powers_survive_owner_release_and_portable_replay(monkeypatch, tmp_path):
    from tm1.file_io.result_io import save_result, load_result
    from tm1.postprocess.api import evaluate
    from tm1.solvers import full_3d
    from tm1.solvers.full_3d import run_case
    from dataclasses import replace
    from tests.python.native.test_cpp_full_3d import case, control

    path = os.environ.get('TPMSHX_NATIVE_SOLVER_EXTENSION')
    if path is None:
        pytest.skip('explicit native library required')
    capture = full_3d.capture_result
    returned = []

    def observe(case, cfg, prepared, raw, abi):
        returned.append(raw)
        return capture(case, cfg, prepared, raw, abi)

    monkeypatch.setattr(full_3d, 'capture_result', observe)
    prepared = case('air-air', cap=2)
    params = prepared.parameters
    prepared = replace(prepared, parameters=dict(params, max_iter_simple=1, variable_rho_cp=False,
        conservative_ltne=False, force_cc_ltne=True, model_h_max_iterations=1,
        _environment=dict(params['_environment'], TPMSHX_P_IN_SHOOT='0', TPMSHX_VAR_RHOCP=None),
        prepared=dict(params['prepared'], max_outer=1)))
    result = run_case(prepared, control(Path(path)))
    raw, = returned
    assert raw['mode'] == 'temperature'
    assert result.metadata['temperature_transport'] == 'model_enthalpy_temperature_v1'
    assert result.metadata['native']['algorithm'] == 'model_h_tface_sou_sou_strict_newton_gmres_ilut_v1'
    archive = save_result(result, tmp_path / 'full-cc3d.h5')
    before = evaluate(result).metrics
    for source in (result, load_result(archive)):
        ledger = source.boundary_fluxes['temperature']
        assert ledger['physical_dimension'] == 3 and ledger['power_units'] == 'W'
        assert source.run_status['converged'] is False
        actual = evaluate(source).metrics
        for phase in ('A', 'B', 'solid'):
            np.testing.assert_array_equal(ledger['residual'][phase], raw['temperature_evidence']['residual'][phase])
            for kind in ('advective_out', 'diffusive_out'):
                for face, values in ledger[kind][phase].items():
                    np.testing.assert_array_equal(values, raw['temperature_evidence'][kind][phase][face])
        for key in ('Q', 'Q_A', 'Q_B', 'T_out_A', 'T_out_B', 'mass_flow_A', 'mass_flow_B'):
            assert actual[key] == before[key]
        for index, side in enumerate('AB'):
            if ledger['physical_boundary_complete']:
                assert actual['Q_' + side].status == 'available'
                assert abs(actual['Q_' + side].value) == pytest.approx(raw['duty'][index], rel=1e-12, abs=1e-10)
            else:
                assert actual['Q_' + side].status == 'invalid'
                assert not np.isfinite(raw['duty'][index])
