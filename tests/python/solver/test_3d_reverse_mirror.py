import numpy as np

from tm1.data_types.compute_config import (
    ComputeConfig, FluidConfig, GeometryConfig, SolverConfig,
    PartialBCConfig, ExtrapPolicy,
)
from tm1.preprocess.api import prepare_case
from tm1.solvers.api import run_case

def _cfg(dir_B, in_ctr, out_ctr):
    cc = ComputeConfig(
        fluid_A=FluidConfig(type='air',   u_mps=12.0,  T_in_K=420.0, P_in_Pa=150000.0),
        fluid_B=FluidConfig(type='water', u_mps=0.30,  T_in_K=300.0, P_in_Pa=120000.0),
        geometry=GeometryConfig(tpms='Gyroid', L_cell_mm=7.0, t_wall_mm=0.5,
                                k_s_W_mK=16.0, L_dom_m=0.10, H_dom_m=0.042, Lz_m=0.030),
        solver=SolverConfig(Nx=12, Ny=12, Nz=4),
        bc_A=PartialBCConfig(dir=0, in_ctr=0.021, in_w=0.042,
                             out_ctr=0.021, out_w=0.042),
        bc_B=PartialBCConfig(dir=dir_B, in_ctr=in_ctr, in_w=0.042,
                             out_ctr=out_ctr, out_w=0.042),
        extrap=ExtrapPolicy(allow=True),
    )
    return prepare_case(cc, case_id=f'reverse-mirror-{dir_B}')

def test_reverse_y_is_mirror_of_forward_y():
    cfg_fwd = _cfg(dir_B=2, in_ctr=0.07, out_ctr=0.03)
    cfg_rev = _cfg(dir_B=3, in_ctr=0.07, out_ctr=0.03)

    res_fwd = run_case(cfg_fwd)
    res_rev = run_case(cfg_rev)

    Tb_fwd = res_fwd.fields['Tb_display']
    Tb_rev = res_rev.fields['Tb_display']
    Tb_fwd_mirrored = Tb_fwd[:, ::-1, :]

    span = float(Tb_fwd.max() - Tb_fwd.min())
    assert span > 1.0, "degenerate: no thermal variation to compare"
    rel = float(np.sqrt(np.mean((Tb_rev - Tb_fwd_mirrored) ** 2)) / span)
    assert rel < 0.05, (
        f"reverse(-y) B is NOT the y-mirror of forward(+y): "
        f"rel L2 = {rel:.4f} (gate 0.05; bug regime ≈ 0.54). "
        f"Tb_fwd[max/min]={Tb_fwd.max()-273.15:.1f}/{Tb_fwd.min()-273.15:.1f}C "
        f"Tb_rev[max/min]={Tb_rev.max()-273.15:.1f}/{Tb_rev.min()-273.15:.1f}C"
    )

    Pb_fwd = res_fwd.fields['P_fB_display']
    Pb_rev = res_rev.fields['P_fB_display']
    Pb_fwd_mirrored = Pb_fwd[:, ::-1, :]
    p_span = float(Pb_fwd.max() - Pb_fwd.min())
    assert p_span > 1.0, "degenerate: no pressure variation to compare"
    rel_p = float(np.sqrt(np.mean((Pb_rev - Pb_fwd_mirrored) ** 2)) / p_span)
    assert rel_p < 0.05, (
        f"Pressure-B reverse(-y) is NOT the y-mirror of forward(+y): "
        f"rel L2 = {rel_p:.4f} (gate 0.05; transpose-only bug ≈ 0.17). "
        f"P_real_B missing the is_reverse stream-axis np.flip (run_calc 3D)."
    )

    prof_rev = Pb_rev.mean(axis=(0, 2))
    assert prof_rev[-1] > prof_rev[0], (
        f"reverse(-y) B pressure inverted: inlet end (y=H)={prof_rev[-1]:.1f} Pa "
        f"<= outlet end (y=0)={prof_rev[0]:.1f} Pa — high pressure on the "
        f"WRONG (outlet) end, the un-flipped-pressure symptom."
    )

def test_displayed_pressure_is_absolute_matches_inlet():
    P_inA, P_inB = 150000.0, 120000.0   # must match _cfg() FluidConfig P_in_Pa
    res = run_case(_cfg(dir_B=2, in_ctr=0.07, out_ctr=0.03))
    P_A = np.asarray(res.fields['P_fA_display'])         # fluid A (air, +x)
    P_B = np.asarray(res.fields['P_fB_display'])       # fluid B (water, +y)

    assert P_A.max() > 0.5 * P_inA, (
        f"P_A looks like GAUGE not ABSOLUTE: max={P_A.max():.0f} Pa "
        f"<< P_inA={P_inA:.0f}")
    assert abs(P_A.max() - P_inA) < 0.03 * P_inA, (
        f"P_A inlet abs {P_A.max():.0f} Pa != input P_inA {P_inA:.0f} Pa")

    assert P_B.max() > 0.5 * P_inB, (
        f"P_B looks like GAUGE not ABSOLUTE: max={P_B.max():.0f} Pa "
        f"<< P_inB={P_inB:.0f}")
    assert abs(P_B.max() - P_inB) < 0.03 * P_inB, (
        f"P_B inlet abs {P_B.max():.0f} Pa != input P_inB {P_inB:.0f} Pa")
