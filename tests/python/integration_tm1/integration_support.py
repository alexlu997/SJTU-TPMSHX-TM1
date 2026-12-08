"""Shared B20 air input and frozen full-solve results."""
from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig, PartialBCConfig,
)

# Main bf93eddd supplies the reference values with an explicit outer temperature tolerance of 0.01 K.
AIR_BASELINE_METRICS = [31153.647942494965, 1629.5933467691407, 1212.7081680337776,
                        303.2518026168786, 334.7925091486492]
AIR_NATIVE_Q = 31134.014170597024
AIR_PUBLIC_METRICS = {
    2: [AIR_NATIVE_Q, 1624.5338388615783, 1188.8537595330417, 303.25180261687854, 334.79250914864906],
    3: [338.32595411299025, 1944.1868053590333, 3038.3494332283094, 359.22541065603394, 344.9327658782076],
}


def baseline_config():
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=10., T_in_K=600., P_in_Pa=101325.),
        fluid_B=FluidConfig(type='air', u_mps=10., T_in_K=300., P_in_Pa=101325.),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7., t_wall_mm=.4,
                                k_s_W_mK=16., L_dom_m=.182, H_dom_m=.042),
        solver=SolverConfig(Nx=20, Ny=40, Nz=1),
        bc_A=PartialBCConfig(dir=0), bc_B=PartialBCConfig(dir=3))
