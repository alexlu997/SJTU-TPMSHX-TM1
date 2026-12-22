from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig,
    PartialBCConfig, ExtrapPolicy,
)
from tm1.preprocess.api import prepare_case
from tm1.solvers.api import run_case

_S = 0.042   # cube side (m)
_N = 6       # cube grid

def _cfg(dir_A, dir_B):
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=8.0, T_in_K=420.0, P_in_Pa=150000.0),
        fluid_B=FluidConfig(type='air', u_mps=10.0, T_in_K=320.0, P_in_Pa=101325.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0, t_wall_mm=0.6,
                                k_s_W_mK=16.0, L_dom_m=_S, H_dom_m=_S, Lz_m=_S),
        solver=SolverConfig(Nx=_N, Ny=_N, Nz=_N),
        bc_A=PartialBCConfig(dir=dir_A, in_ctr=_S / 2, in_w=_S,
                             out_ctr=_S / 2, out_w=_S),
        bc_B=PartialBCConfig(dir=dir_B, in_ctr=_S / 2, in_w=_S,
                             out_ctr=_S / 2, out_w=_S),
        extrap=ExtrapPolicy(allow=True),
    )

def _dP_A(dir_A, dir_B):
    raw = run_case(prepare_case(_cfg(dir_A, dir_B), case_id='direction')).metadata['diagnostics']
    return float(raw.get('dP_A', raw.get('dP')))

def test_face_extrap_dp_is_direction_invariant():
    dP_x = _dP_A(0, 3)   # A +x, B -y
    dP_y = _dP_A(2, 5)   # A +y, B -z
    dP_z = _dP_A(4, 1)   # A +z, B -x
    vals = {'x': dP_x, 'y': dP_y, 'z': dP_z}
    assert all(v > 0 for v in vals.values()), f"non-positive dP: {vals}"
    mean = (dP_x + dP_y + dP_z) / 3.0
    spread = max(abs(v - mean) for v in vals.values()) / mean
    assert spread < 0.05, (
        f"face-extrap dP_A is direction-dependent: x={dP_x:.2f} y={dP_y:.2f} "
        f"z={dP_z:.2f} Pa, spread={spread:.3%}")
