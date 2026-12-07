"""Shared B20 air input and its frozen public results."""
from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig, PartialBCConfig,
)

# Frozen 2D coupled Newton-GMRES/ILUT results (prior GS baseline from 23ea2cca:
# Q_total=31151.737386660214, Q=31131.514924465693; tight-reference agreement
# vs ffcee806 tight GS is 4.2e-12 rel on Q_total and 7.6e-13 rel on Q).
# The original relative and absolute comparison tolerances remain unchanged.
AIR_BASELINE_METRICS = [31151.163610148313, 1631.0883345895982, 1212.5731312411185,
                        303.27616453363623, 334.79003502284263]
AIR_NATIVE_Q = 31131.51404831197
AIR_PUBLIC_METRICS = [AIR_NATIVE_Q, 1626.0284551627556, 1188.81143411636,
                      303.27616453363623, 334.79003502284274]


def baseline_config():
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=10., T_in_K=600., P_in_Pa=101325.),
        fluid_B=FluidConfig(type='air', u_mps=10., T_in_K=300., P_in_Pa=101325.),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7., t_wall_mm=.4,
                                k_s_W_mK=16., L_dom_m=.182, H_dom_m=.042),
        solver=SolverConfig(Nx=20, Ny=40, Nz=1),
        bc_A=PartialBCConfig(dir=0), bc_B=PartialBCConfig(dir=3))
