import pytest

from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig,
    PartialBCConfig, ExtrapPolicy,
)
from tm1.preprocess.api import prepare_case
from tm1.solvers.api import run_case

def _air_water_cfg():
    cc = ComputeConfig(
        fluid_A=FluidConfig(type='air',   u_mps=10.0, T_in_K=420.0, P_in_Pa=190000.0),
        fluid_B=FluidConfig(type='water', u_mps=0.30, T_in_K=300.0, P_in_Pa=120000.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0, t_wall_mm=0.5,
                                k_s_W_mK=16.0, L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042),
        solver=SolverConfig(Nx=16, Ny=10, Nz=4),
        bc_A=PartialBCConfig(dir=0, in_ctr=0.021, in_w=0.042,
                             out_ctr=0.021, out_w=0.042),
        bc_B=PartialBCConfig(dir=2, in_ctr=0.091, in_w=0.182,
                             out_ctr=0.091, out_w=0.182),
        extrap=ExtrapPolicy(allow=True),
    )
    return prepare_case(cc, case_id='headline-air-side')

def test_headline_q_equals_air_side_enthalpy():
    res = run_case(_air_water_cfg()).metadata['diagnostics']
    Q = res['Q']
    Q_A = res['Q_enthalpy_A']
    Q_B = res['Q_enthalpy_B']

    assert Q_B > 0.0, "fixture must exercise a two-fluid case (Q_enthalpy_B>0)"

    assert Q == pytest.approx(Q_A, rel=1e-9), (
        f"headline Q={Q:.3f} must equal air-side Q_enthalpy_A={Q_A:.3f}, "
        f"not the 0.5*(Q_A+Q_B)={0.5*(Q_A+Q_B):.3f} average")
    if abs(Q_B - Q_A) > 1e-6 * Q_A:
        assert Q != pytest.approx(0.5 * (Q_A + Q_B), rel=1e-9), (
            f"headline Q={Q:.3f} must be the air-side duty, not the "
            f"0.5*(Q_A+Q_B)={0.5*(Q_A+Q_B):.3f} average")
