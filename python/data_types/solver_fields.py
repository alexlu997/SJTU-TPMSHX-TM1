"""Portable field names captured by the full 2D and 3D solvers."""

FULL_2D_FIELDS = (
    'Ta', 'Tb', 'Ts', 'P_thermal_A', 'P_thermal_B', 'P_report_A', 'P_report_B',
    'h_vA', 'h_vB', 'K_ss', 'Ta_display', 'Tb_display', 'Ts_display', 'P_fA_display',
    'ucA', 'vcA', 'P_fB_display', 'ucB', 'vcB',
)

# An active 3D stream also has gauge pressure, the third velocity component and speed.
FULL_SOLVER_FIELDS = (*FULL_2D_FIELDS, 'P_gauge_A', 'P_gauge_B', 'wcA', 'wcB', 'vmag_A', 'vmag_B')
