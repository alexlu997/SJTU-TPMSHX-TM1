# 3D producer contract — implementation v1

[中文](three_d.zh-CN.md) | [English](three_d.md)

Preparation emits the actual SI grid: physical `(x,y,z)` cell widths and edges,
including refinement. `parameters.prepared` contains axis maps, opening
fractions, geometry and inlet properties. The backend validates these against
the supplied grid and consumes them without calling preprocessing. The
configuration snapshot is provenance only. Model roles resolve the same four
versioned resources as 2D. Unknown versions fail before execution.

Design fields have `(Nx,Ny,Nz)` shape: `L_field_m/t_field_m` in m, `K_m2` in
m², `cF_per_m` in 1/m, `K_ss` in W/(m K), and dimensionless total/per-side
porosity. Uniform geometry must agree with scalar inputs. Discrete grid zones
use `design_mode="xy_extruded"` and cannot introduce z variation. Discrete zone bounds select physical x/y cell centres on the prepared mesh,
including refined grids, rather than a fraction of cell indices. Existing
default values, later-zone overwrite order and sigma=2 smoothing are kept.

For `zones.axis="continuous"`, the original spline controls stay in
`parameters.continuous_field`. XY controls produce
`design_mode="continuous_xy_extruded"`. Adding `n_ctrl_z` produces true
L(x,y,z)/t(x,y,z) with `design_mode="continuous_xyz"`. The spline is sampled at
final physical cell centres, including refined grids, without the discrete-zone
Gaussian filter. The executor rejects z variation in XY-extruded geometry and
requires recorded `n_ctrl_z` for XYZ mode. Continuous-field applicability and
calibration limits stay those in the [architecture](../../architecture.md).

FieldResult contains the last raw thermal temperatures and input heat-transfer
coefficients, with field units, physical axes and state. True-h thermal
pressure is captured separately from final SIMPLE gauge and property/report
pressure. Final gauge pressure is kept in solver coordinates together with
widths, true opening fractions and the axis map for exact face extrapolation.

Presentation temperatures (`Ta/Tb/Ts_display`) and `P_fA/P_fB_display` are
copied from the existing display return, without substituting property-pressure
fields. Cell velocities `uc/vc/wc` for each side and `vmag_A/B` use m/s in
physical axes. `chi_B` is dimensionless. Each has explicit field metadata and
survives the same result archive. These display fields never determine metrics.

Thermal mass faces use physical axes, signed along positive x/y/z, kg/s, with
full face area and per-side porosity already included. Model-h evidence stores
six outward boundary energy arrays per side in W, captured from the existing
thermal face operator. True-h evidence stores native h, inlet h (J/kg) and the
actual last thermal mass faces.

Current `thermal_mode="conservative_energy"` results also store six outward
physical boundary powers in `true_h.boundary_power`.
`energy_algorithm`, `energy_algorithm_version`, `boundary_power_units`, and
`physical_boundary_complete` identify and qualify that evidence.
The offline reader accepts `temperature_fou` version 1 and `temperature_sou`
versions 1 and 2. Current execution uses T-SOU; reading an older result does
not enable its retired algorithm. The reader checks the algorithm/version
pair, W units, completeness, finite planes, and matching physical-grid shapes.
Signed duty is minus the sum of those outward powers. Current SOU outlet
power cannot be reconstructed from adjacent cell enthalpies.

For `thermal_mode="temperature"`, the declaration
`metadata.temperature_transport="model_enthalpy_temperature_v1"` selects
captured `boundary_fluxes.temperature` evidence. Signed duty is minus the
sum of `advective_out`; Fourier power stays separate in `diffusive_out`.
The reader checks the definition, physical dimension, W units, complete
matching faces, and whether that side was solved.
Historical single-A sCO2 temperature results and undeclared legacy 3D
temperature results still have no supported complete enthalpy duty.

Formal `Q=abs(Q_A)` uses the last thermal state (`native_boundary_v1`).
Conservative energy and declared temperature results use the recorded powers
described above. Historical `thermal_mode="true_h"` results use saved native
h, inlet h, and thermal mass faces. Model-h duty integrates the native outward
energy arrays and keeps
the boundary-completeness check in `diagnostics.model_h_balance.sides`.
Tout uses raw thermal temperature and positive outward thermal mass at the
configured outlet. Neither Q nor Tout is reconstructed from the final flow's
property-pressure state. Formal dP separately uses final SIMPLE pressure,
physical-face extrapolation and geometric open-area weights (`pressure_face_v1`).

The backend's historical final-report summaries and `reporting_reference`
stay available to their existing consumers. They are distinct from formal
offline metrics. Kept report metadata supplies outlet direction without
requiring a second mass or enthalpy reconstruction.

All dimensional duties here are W and mass flows kg/s. No division by depth
occurs. Numerical convergence stays independent from metric availability.
Solid mass requires an explicit density. Conductivity cannot supply it.

## Fixed port segments for 3D studies

Set `flags.fixed_port_x_cells` explicitly to select this grid for a parametric study.
Omit it for existing grids. Set `flags.port_wall_refine` to `false`.
The five integers count cells from x = 0 through the first gap, left port,
middle gap, right port and last gap. Each count must be at least 2.
Their sum must equal `Nx`. Keep the counts and port order fixed as the width changes.
For example, use `[2, 12, 24, 12, 2]` with `52 × 24 × 9` and
`[4, 24, 48, 24, 4]` with `104 × 32 × 18` for the Shanghai width study.

Only one side has partial ports. Its flow direction is ±y or ±z.
Its two windows must span the full second transverse axis.
The other side uses full faces. Each x segment must exceed 0.1% of the domain length.
Preparation rejects an invalid layout. It divides each segment into equal cells
and closes the last cell at the port edge or wall.
The port indices stay fixed. Compare physical edges and openings to identify a design.

The y and z widths scale with the domain from a 42 mm wall profile.
Each end has four layers. The first layer is 0.056 mm and the growth factor is 3.24.
Use `Ny >= 10` and `Nz >= 9`. Below 18 z cells, sample the 18-cell edges
at equal steps in cell index. For 9 cells, add each adjacent pair of widths.
All counts include the wall layers.

The input snapshot and `parameters.fixed_port_x_cells` store the five counts.
A desktop study preset uses `combos.combo_grid = 2` and the same five
`fixed_port_x_cells` values at the top level. Only such a preset adds this choice.
The solver reads the saved widths and openings directly. The grid does not
change the outlet treatment or activate the port/wall energy option.

Check admission again on the fine grid. The low-Re heat share depends on the grid.
In the metre-scale staggered-port study at a width fraction of 0.1923,
the water share rose from 4.958% to 5.812%. The coarse grid passed the 5% limit.
The fine grid failed it. Agreement of the six metrics alone cannot qualify a design.

## Saved flow controls and warnings

The saved 3D stage selects the sCO₂ Nu coefficient from the validated model and topology.
Smooth CFD uses 1. Experimental mode uses the saved `alpha_D` for Diamond or `alpha_G` for Gyroid.
The SIMPLE predictor uses red-black ordering when the physical cell count meets or exceeds the parallel threshold.
An absent or zero F2 tolerance selects the 3D default for that tolerance.
Python reads the saved environment switches and the process value of `TPMSHX_PARALLEL_THRESHOLD`.

The stage reports a final SIMPLE failure before a nonfinite-field warning.
A successful final flow can still have a warning about a superseded initial solve.
The result keeps the failed solve labels and the original warning order through checkpoint recovery.

## Fixed thermal geometry and calibration

`parameters.thermal_geometry` records uniform geometry and (for zoned cases)
A_0 (1/m), D_h (m) and epsilon fields on physical x/y/z cells. It includes the
asymmetric split and side/reference A_0/D_h values from the existing 128-point
geometry calculation. Preparation keeps inlet-range observations without
storing redundant initial h_v arrays. Current velocity/temperature-dependent
Nu and property evaluations stay in execution. Older optional
`air_bulk_hv.A/B` fields are still validated when reading a saved Case but are
not consumed by execution.

The solver does not invoke tpms_compute again. Missing prepared execution fields fail explicitly. Previous intermediate Case files
must be prepared again rather than silently rebuilt inside the solver.

Experimental `df_application.A/B` records the resolved positive scalar
correction factors and campaign/applicability metadata, or is null in CFD mode.
Runtime applies those fixed factors to the supplied K/cF fields and reports the
actual base and applied coefficients. It does not reselect or reevaluate
calibration. Changing a valid K field stays an effective numerical input.

Both existing grid zones
and continuous designs keep complete local K/cF arrays for both fluid sides.
Coefficient means are used only for pressure initialization. All SIMPLE grids
receive the actual prepared widths, including uniform grids. Physical fields
are permuted into each side's solver axes. Negative flow also reverses the
streamwise widths, porosity and local K/cF arrays. Thus, local inlet index zero
corresponds to the physical inlet face.

Supported experimental continuous-field
transfer applies each side's fixed factors to its local CFD arrays and records
`continuous-field-extrapolation`. This stays exploratory trend prediction,
not shown gradient accuracy. Saved historical results are not rewritten.
