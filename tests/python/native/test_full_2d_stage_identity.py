"""Capture each thermal grid's actual ordering without a numerical call."""
import numpy as np
import pytest

from tm1.cpp_interface.full_2d_stage import _set_native_metadata, pack_request
from tm1.data_types.compute_config import SolverConfig
from tm1.solvers.full_2d import _fine_evidence


def test_main_and_fine_ordering_survive_fine_capture():
    fine_shape = (6, 8)
    algorithm = 'model_h_tface_sou_fou_strict_v3'
    raw = dict(main=dict(temperature_evidence=dict(algorithm=algorithm)),
               fine=dict(temperature_evidence=dict(algorithm=algorithm)))
    _set_native_metadata(raw, 2, 'shared_fv_cc2d_tminmod_guarded_line_v1', (False, True))
    for stage, ordering in zip((raw['main'], raw['fine']), (False, True)):
        assert stage['native_metadata'] == dict(abi=2, algorithm=algorithm, red_black=ordering)
    assert raw['native_metadata'] == raw['main']['native_metadata']

    field = np.zeros(fine_shape)
    fine = dict(raw['fine'], temperature=(field, field, field),
                dx=np.ones(fine_shape[0]), dy=np.ones(fine_shape[1]), epsilon=field)
    for key in ('uc', 'vc', 'rho_cp'):
        fine[key] = (field, field)
    for key in ('inlet_profile', 'outlet_profile'):
        fine[key] = (np.ones(fine_shape[1]), np.ones(fine_shape[0]))
    fine['mass_x'] = tuple(np.zeros((fine_shape[0] + 1, fine_shape[1])) for _ in 'AB')
    fine['mass_y'] = tuple(np.zeros((fine_shape[0], fine_shape[1] + 1)) for _ in 'AB')
    captured = _fine_evidence(fine, None)
    assert captured['native'] == raw['fine']['native_metadata']
    assert captured['native']['red_black'] is True


def test_main_identity_without_a_refined_grid():
    raw = dict(main={}, fine=None)
    _set_native_metadata(raw, 2, 'shared_fv_model_h2d_tface_defect_v1', (True, False))
    assert raw['native_metadata']['red_black'] is True
    assert raw['fine'] is None


def test_saved_request_preserves_presence_and_environment_precedence(monkeypatch):
    solver = SolverConfig()
    cfg = dict(compute_cfg=dict(solver=solver), _environment={})
    monkeypatch.setenv('TPMSHX_P_IN_SHOOT', '0')
    monkeypatch.setenv('TPMSHX_CONV_MODE', 'legacy')
    default = pack_request(cfg)
    assert default.convergence_mode is None and default.envelope_mode is None
    assert not default.have_pressure_shooting and not default.mass_local_tol.present
    cfg.update(_environment={'TPMSHX_P_IN_SHOOT': 'true', 'TPMSHX_CONV_MODE': 'f2'},
               mom_tol=0., mass_local_tol=0.03, convergence_mode='legacy')
    solver.mass_local_tol = 0.02
    solver.ltne_enthalpy_nsweep = 0
    explicit = pack_request(cfg)
    assert explicit.convergence_mode == b'f2'
    assert explicit.mom_tol.present and explicit.mom_tol.value == 0.
    assert explicit.mass_local_tol.present and explicit.mass_local_tol.value == 0.02
    assert explicit.have_pressure_shooting and not explicit.pressure_shooting
    assert explicit.energy_sweeps.present and explicit.energy_sweeps.value == 0
    cfg['p_in_shooting'] = True
    assert pack_request(cfg).pressure_shooting == 1
    cfg['p_in_shooting'] = 2**32 + 1
    with pytest.raises(ValueError, match='stage run option flags require 0 or 1'):
        pack_request(cfg)
    cfg['p_in_shooting'] = True
    solver.require_enthalpy_update_on_temperature = 2**32 + 1
    with pytest.raises(ValueError, match='stage run option flags require 0 or 1'):
        pack_request(cfg)


def test_saved_request_rejects_a_count_that_cannot_fit_size_t():
    import ctypes
    solver = SolverConfig(max_outer_ltne=ctypes.c_size_t(-1).value + 3)
    with pytest.raises(ValueError, match='max_outer_ltne is outside native size_t bounds'):
        pack_request(dict(compute_cfg=dict(solver=solver)))
