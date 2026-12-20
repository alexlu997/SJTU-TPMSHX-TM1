from __future__ import annotations
from tm1.applications.result_adapter import compute_result

import time

import pytest

from tm1.data_types.compute_config import (
    ComputeConfig,
    ExtrapPolicy,
    FluidConfig,
    GeometryConfig,
    SolverConfig,
    PartialBCConfig,
)
from tm1.data_types.compute_result import ComputeResult

def _shanghai_like_cfg() -> ComputeConfig:
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=10.0, T_in_K=600.0,
                            P_in_Pa=101325.0),
        fluid_B=FluidConfig(type='air', u_mps=10.0, T_in_K=300.0,
                            P_in_Pa=101325.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0,
                                t_wall_mm=0.4, k_s_W_mK=16.0,
                                L_dom_m=0.182, H_dom_m=0.042),
        solver=SolverConfig(Nx=20, Ny=40, Nz=1),
        bc_A=PartialBCConfig(dir=0),
        bc_B=PartialBCConfig(dir=3),
    )

@pytest.mark.slow
def test_pipeline2d_run_returns_compute_result():
    cfg = _shanghai_like_cfg()
    t0 = time.time()
    result = compute_result(cfg)
    dt = time.time() - t0

    assert isinstance(result, ComputeResult)
    assert result.converged, result.diagnostics['convergence_detail']
    assert result.diagnostics['convergence_detail']['model_h_balance_ok']

    assert result.Q_W > 0, f"Q_W must be positive (got {result.Q_W})"
    assert result.Q_W < 1e6, (
        f"Q_W must be < 1 MW for 0.182×0.042 m domain "
        f"(got {result.Q_W:.0f})")
    assert result.dP_A_Pa > 0
    assert result.dP_B_Pa > 0
    assert 250 < result.T_out_A_K < 700
    assert 250 < result.T_out_B_K < 700

    assert result.T_out_A_K < cfg.fluid_A.T_in_K, (
        f"Hot side must cool: T_out_A={result.T_out_A_K:.1f} K "
        f"vs T_in_A={cfg.fluid_A.T_in_K} K")
    assert result.T_out_B_K > cfg.fluid_B.T_in_K, (
        f"Cold side must warm: T_out_B={result.T_out_B_K:.1f} K "
        f"vs T_in_B={cfg.fluid_B.T_in_K} K")

    assert 'Ta' in result.fields
    assert 'Tb' in result.fields
    assert 'Ts' in result.fields
    assert 'P_fA' in result.fields and 'P_fB' in result.fields
    ta_shape = result.fields['Ta'].shape
    assert len(ta_shape) == 2
    assert result.fields['Tb'].shape == ta_shape
    assert result.fields['Ts'].shape == ta_shape
    assert ta_shape[0] >= cfg.solver.Nx and ta_shape[1] >= cfg.solver.Ny

    assert result.coeffs['K_ss'] is not None
    assert result.props['rho_A'] is not None
    assert result.props['mu_A'] is not None
    assert 0 < result.props['eps_A'] < 1
    assert result.props['D_h_m'] > 0

    assert 'Q_A' in result.residuals
    assert 'Q_B' in result.residuals
    import math
    eir = result.residuals['energy_imbalance_rel']
    assert eir is not None
    assert math.isfinite(eir), f"energy_imbalance_rel is not finite: {eir!r}"
    assert eir < 0.05, f"Energy imbalance too large: {eir:.3f}"

    assert 'Q_richardson_warn' in result.diagnostics

    assert dt < 300, f"compute_result() took {dt:.1f}s — too slow"

@pytest.mark.slow
def test_pipeline2d_progress_cb_fires():
    cfg = _shanghai_like_cfg()
    seen = []
    compute_result(cfg, progress_cb=seen.append)
    assert len(seen) >= 5, f"progress_cb only fired {len(seen)} times"
    assert 20 in seen
    assert 90 in seen
    assert 100 in seen
    assert max(seen) == 100

@pytest.mark.slow
@pytest.mark.parametrize(
    'fluid_A,u_A,P_A,fluid_B,P_B',
    [('sco2', 0.3, 12e6, 'water', 2e6),
     ('air', 3.0, 2e5, 'sco2', 12e6)],
    ids=['sco2-water', 'air-sco2'],
)
def test_pipeline2d_mixed_sco2_custom_ports(fluid_A, u_A, P_A, fluid_B, P_B):
    cfg = ComputeConfig(
        fluid_A=FluidConfig(type=fluid_A, u_mps=u_A, T_in_K=500.0,
                            P_in_Pa=P_A),
        fluid_B=FluidConfig(type=fluid_B, u_mps=0.2, T_in_K=300.0,
                            P_in_Pa=P_B),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0,
                                t_wall_mm=0.6, k_s_W_mK=16.0,
                                L_dom_m=0.06, H_dom_m=0.03),
        solver=SolverConfig(Nx=8, Ny=6, Nz=1, max_outer_ltne=3,
                            max_iter_simple=500),
        bc_A=PartialBCConfig(dir=0, in_ctr=0.015, in_w=0.015,
                             out_ctr=0.015, out_w=0.015),
        bc_B=PartialBCConfig(dir=3, in_ctr=0.03, in_w=0.03,
                             out_ctr=0.03, out_w=0.03),
        extrap=ExtrapPolicy(allow=True),
    )
    result = compute_result(cfg)
    assert result.Q_W > 0
    assert result.T_out_A_K < cfg.fluid_A.T_in_K
    assert result.T_out_B_K > cfg.fluid_B.T_in_K
    assert result.residuals['enthalpy_imbalance_rel'] < 0.05
