from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig, PartialBCConfig,
)

AIR_BASELINE_METRICS = [31155.281527975825, 1518.5491332059175, 1157.142113708983,
                        303.4368050073411, 334.78093849250433]
AIR_NATIVE_Q = 31115.028707844132
AIR_PUBLIC_METRICS = {
    2: [AIR_NATIVE_Q, 1613.2944085721683, 1186.682356116813, 303.4368050073411, 334.78093849250433],
    3: [340.181544287588, 1943.797775132439, 3039.5013343218307, 358.87929428970324, 345.0584610856946],
}

def baseline_config():
    return ComputeConfig(
        fluid_A=FluidConfig(type='air', u_mps=10., T_in_K=600., P_in_Pa=101325.),
        fluid_B=FluidConfig(type='air', u_mps=10., T_in_K=300., P_in_Pa=101325.),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7., t_wall_mm=.4,
                                k_s_W_mK=16., L_dom_m=.182, H_dom_m=.042),
        solver=SolverConfig(Nx=20, Ny=40, Nz=1),
        bc_A=PartialBCConfig(dir=0), bc_B=PartialBCConfig(dir=3))
