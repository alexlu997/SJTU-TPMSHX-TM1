# Native stage interfaces

[中文](native-stages.zh-CN.md) | [English](native-stages.md)

## Active C ABI

Preparation ABI 5, Quick Design preparation v3, Quick Design run v3, 2D saved stage ABI 6, and 3D saved stage ABI 4 define the active computation C interfaces.
Result ABI 3 defines the independent evaluation interface.
All preparation and saved-run descriptors are flat structs with one top-level `(abi_version, struct_size)` header and no nested `values` chain.
All stage numeric buffers use `float64`, and zone labels use `int32`.
The libraries export no earlier version of these stage operations.

| Stage | Active C entries |
| --- | --- |
| 2D preparation (ABI 5) | `tpmshx_preparation_2d_{uniform,continuous,zoned,sigmoid}_{capacities,resolve_flow,prepare_case}_v1`, `tpmshx_preparation_2d_stripe_prepare_case_v1`, `tpmshx_query_inlet_properties_v2`, `tpmshx_preparation_cached_inlet_v1`, `tpmshx_preparation_cached_inlet_release_v1`, `tpmshx_preparation_sigmoid_lut_{create,release}_v7`, `tpmshx_preparation_sigmoid_{table,sample}_v1`, `tpmshx_preparation_df_experiment_scope_v1`, `tpmshx_preparation_collect_range_v1` |
| 3D preparation (ABI 5) | `tpmshx_preparation_3d_{continuous,spatial}_{capacities,resolve_flow,prepare_case}_v1` |
| Quick Design preparation | `tpmshx_prepare_quick_design_v3`, `tpmshx_quick_pressure_fractions_v3`, `tpmshx_quick_prepared_release_v2` |
| 2D stage run (saved ABI 6) | `tpmshx_stage_run_2d_abi_version`, `tpmshx_run_saved_case_2d_v6`, `tpmshx_stage_run_2d_{create,restore}_saved_v6`, `tpmshx_stage_run_2d_{advance_step,drive,finish,phase,snapshot,take_result,release_run,release}_v1`, `tpmshx_stage_run_2d_{records,execution_view,get_capture,zone_temperatures,report}_v1`, `tpmshx_stage_borrow_mesh_v1`, `tpmshx_stage_port_windows_fit_2d_v1`, `tpmshx_stage_ports_complete_v1`, `tpmshx_stage_run_2d_admit_experiment_v1` |
| 3D stage run (saved ABI 4, capture ABI 2) | `tpmshx_stage_run_3d_abi_version`, `tpmshx_stage_capture_3d_abi_version`, `tpmshx_run_saved_case_3d_v4`, `tpmshx_stage_run_3d_{create,restore}_saved_v4`, `tpmshx_stage_run_3d_{advance_step,drive,finish,phase,snapshot,take_result,release_run,release}_v1`, `tpmshx_stage_run_3d_{admit_flow,records,execution_view,get_capture,report}_v1` |
| Raw stage-result queries | `tpmshx_full_{2,3}d_abi_version`, `tpmshx_full_2d_get_{energy_evidence,energy_update_scale,energy_effective_settings,model_enthalpy_evidence,last_closure_ranges,physical_heat_ledger,property_sampling,model_h_iterations,flow_methods}_v1`, `tpmshx_full_3d_get_{energy_evidence,energy_update_scale,energy_effective_settings,bootstrap_trace,model_enthalpy_evidence,last_closure_ranges,physical_heat_ledger,property_sampling,model_h_iterations,model_h_acceleration}_v1`, `tpmshx_run_state_release_v1` |
| Recipe identity and defaults | `tpmshx_temperature_algorithm_v1`, `tpmshx_model_h_algorithm_v1`, `tpmshx_energy_algorithm_version_v1`, `tpmshx_full_enthalpy_defaults_v1` |
| Quick Design run | `tpmshx_solver_abi_version`, `tpmshx_run_quick_design_v3`, `tpmshx_quick_run_ranges_v2`, `tpmshx_quick_run_temperature_algorithm_v1`, `tpmshx_quick_run_report_v1`, `tpmshx_quick_run_release_v1` |
| Result stage (ABI 3) | `tpmshx_result_stage_query_v3`, `tpmshx_result_stage_{evaluate,applicability,physical_balance,qualification,release}_v1`, `tpmshx_result_ports_complete_v1`, `tpmshx_result_saved_gate_name_v1`, `tpmshx_result_phase2a_v1`, `tpmshx_result_final_condition_v2` |

Each preparation family also exports its matching `*_flow_release_v1` and `*_case_release_v1` functions.
A library missing a required active entry is a deployment error; Python does not select an archived runtime or fallback route.
Saved-stage entries define the active C SDK, for Python and for C and C++ callers.
Raw stage-result queries read the `raw` result that a stage result borrows. Release only the stage result.
The solver library exports no direct full-solve, run-continuation, or per-driver C entry.
See [C++ migration history](history/cpp-migration-history.md) for retired `v1`–`v11` ABI records.

## Stage pipeline, ownership, and units

The C++ call sequence in `native/include/tpmshx/stages.hpp` is `prepare_case`, `run_case`, then `evaluate`.
Preparation computes physical grids, ports, fields, and model evidence.
The solver runs that prepared state, and the result library evaluates recorded evidence independently.

Store the prepared owner in a variable before you pass it to `saved_case`, `SavedCase2D`, or `SavedPreparedCase3D`.
Use `const auto saved = saved_case(prepared);` to keep the complete descriptor.
Pass `saved` when you start or restore a `Run2D` or `Run3D`.
A copy of the raw C record or the C++ `SavedCase3D` base still borrows storage from the complete descriptor.
If an external adapter supplies a reference to its descriptor, keep the adapter alive while you use the copy.
Keep the prepared owner and original descriptor alive and unchanged until successful result transfer or run release.
Keep the callback functions and their context valid until you release the run.
The one-shot `run_case` accepts a temporary prepared owner or saved descriptor.
For example, `run_case(prepare_case(input, options), control)` transfers the result before the temporary owner expires.

`RunControl` (2D) and `RunControl3D` set `cpu_threads` to the number of logical CPUs the host reports, up to eight.
If the host reports zero, the default is one thread.
You can set a positive `cpu_threads` value, including a value above eight, when you start or restore a run.

- **Units**: design inputs (`cell_length_mm`, `wall_thickness_mm`) use mm; saved physical design fields use m. Keep the mm-to-m-to-mm order when forming transport and closure ratios. Heat uses W/m in 2D and W in 3D; mass flow uses kg/s; temperature uses K; pressure uses Pa(abs).
- **Array layout**: requested and actual grid counts stay distinct fields. Physical 2D fields use shape `(nx, ny)` in C order; 3D fields use `(nx, ny, nz)` in C order; flow fields use `(cross, stream)` order per side.
- **Single-owner release**: every owned output has one outer `owner` pointer; nested views have null owners. Release each owned result through the library that created it after the last view use. Scalar-only queries (`tpmshx_query_inlet_properties_v2`, `tpmshx_quick_pressure_fractions_v3`) return values and need no release.
- **Disjoint buffers**: output, failure, diagnostic, and error buffers must not overlap inputs, callbacks, or any live view owned by a result. Overlapping calls return invalid status without mutating result or diagnostic storage.
- **Library boundaries**: preparation and solver link their separate locked CoolProp static libraries; the result library links no preparation, solver, CoolProp, or Qt code.
- **Result ABI 3 queries**: `tpmshx_result_stage_query_v3` accepts flat `tpmshx_stage_input_v3` with borrowed `float64` arrays, `int32` labels, and raw C-string mode/unit labels. It delivers floating-point events before returning, and the Python adapter emits `RuntimeWarning` for divide-by-zero, overflow, and invalid values.

After a completed 2D or 3D stage run, copy evidence from the live result before releasing it:

- `tpmshx_stage_run_{2d,3d}_records_v1`: property samples, last closure ranges, temperature model records, energy relations, SIMPLE stop reasons, and 3D drag summaries.
- `tpmshx_stage_run_{2d,3d}_execution_view_v1`: applied thermal controls, energy evidence, update scale, model-h records, and sCO2 runtime notices.
- `tpmshx_stage_run_{2d,3d}_report_v1`: JSON execution report with resolved grid, fluids, executed states, property samples, `effective_settings`, and model-h balances. The 2D report adds `solver_notices`, and the 3D report adds `solver_warnings` and `cfd` labels.

Python combines case notices and run `nu-evidence` warnings into `scope_notes` in order without duplicates.
The independent result stage decides metric availability and qualification.

For mass on physical faces, use `tpmshx_stage_ports_complete_v1` in the solver or `tpmshx_result_ports_complete_v1` in the independent result library.
Supply the staggered arrays in physical axis order and both opening masks in transverse axis order.
Live 2D capture uses the loaded solver. A standalone capture uses `TPMSHX_NATIVE_SOLVER_LIBRARY`, then the published solver path if the variable is absent.
Saved results retain an unknown boundary status.

`tpmshx_result_saved_gate_name_v1` gives the saved convergence gate names in evaluation order.
The host uses the recorded integer, number and text pointers for values that fit.
It can restore a value that the ABI cannot represent when the result includes that gate.
`tpmshx_result_phase2a_v1` returns the ordered conservation gates, absolute source residual, normalization and relative residual.
`tpmshx_result_final_condition_v2` returns ordered Quick rejection codes and independent Reynolds number and pressure warnings for each side.
For a pressure rejection, it also identifies each side that is above its limit. It also identifies each nonfinite metric.

## Inlet-property query

`InletPropertyQuery` and `query_inlet_properties` in `stages.hpp` expose the scalar inlet-property combination through `tpmshx_query_inlet_properties_v2` in `preparation_case_c_api.h`.
Pass topology, `L` and `t` in mm, inlet velocity, temperature, pressure, hydraulic diameter in m, single-stream porosity, and optional sCO2 Nu selection.
The query calculates no geometry, grid, ports, or solver fields.
It evaluates four-fluid properties, Nu, and fixed CFD drag in their production order; `exact_co2_drag` selects fixed CO2 drag factors independently of supplied geometry.

| Index | Value | Unit |
| --- | --- | --- |
| 0 | `rho` | kg/m³ |
| 1 | `mu` | Pa·s |
| 2 | `k_f` | W/(m·K) |
| 3 | `cp` | J/(kg·K) |
| 4 | `Pr` | dimensionless |
| 5 | `Re` | dimensionless |
| 6 | `Nu` | dimensionless |
| 7 | `K_df` | m² |
| 8 | `cF_df` | 1/m |
| 9 | `dP_per_L` | Pa/m |
| 10 | `H_sf` | W/(m²·K) |
| 11 | `K_ff` | W/(m·K) |

`tpmshx_preparation_inlet_query_result_v1` (`abi_version = 1`, `struct_size = sizeof(tpmshx_preparation_inlet_query_result_v1)`) returns 12 `float64` values (`double values[12]`).
This query allocates no owner and requires no release call.
Pass optional `tpmshx_preparation_callbacks_v3` with `validate_grid_stage = 0` to record range, notice, and floating-point events synchronously.
Standalone `tpms_calc.compute` selects the registered fluid, calculates `K_ss` for each call and handles warnings.
It calls `tpmshx_preparation_cached_inlet_v1` in the preparation image, which owns the shared inlet cache.
The binding copies the source records before it releases the native result.
The optional keyword `df_mode` defaults to `cfd_smooth`. With `experimental`, the query applies the selected correction to the returned permeability, inertial coefficient and pressure gradient.
The shared cache contains the base values. CO₂ uses its fixed correction for either mode.

## Spatial total mass flow

Preparation ABI 5 has `capacities`, `resolve_flow`, and `prepare_case` entries across all four 2D geometry families (`uniform`, `continuous`, `zoned`, `sigmoid`).
`tpmshx_preparation_2d_stripe_prepare_case_v1` also returns per-stripe A-side hydraulic radius:

- **Uniform (`FlowInput2D`)**: both topologies and all 16 ordered air/water/sCO2/CO2 fluid pairs, with CFD or eligible experimental D-F.
- **Continuous XY (`ContinuousInput2D`)**: takes spline controls (`n_ctrl_x`, `n_ctrl_y`, order 1–3, `symmetric_y`, bounds, and `L`/`t` decisions in mm) sampled at physical cell centres. It returns pore porosity, area density, hydraulic diameter, fluid conductivities, and full local `(cross, stream)` K/cF fields. Supports all 16 fluid pairs in CFD mode, CO2/CO2 fixed factors, and Shanghai Gyroid air-A/water-B continuous transfer in experimental mode.
- **Discrete zones (`ZonedFlowInput2D`)**: air/air stripes (`axis = 0` or `1`, sorted intervals) and rectangles (`axis = 2`, input order) with CFD drag. It projects raw `L`/`t` with transverse widths before predicting row D-F. It applies Gaussian smoothing (`sigma = 2`, `radius = 8`, reflect) to design porosity, conductivities, and volumetric transfer fields while keeping thermal geometry unsmoothed.
- **Sigmoid fields (`SigmoidFlowInput2D`)**: air/air CFD drag with 36 interleaved `L`/`t` controls and inlet/outlet transitions, without Gaussian smoothing. `build_sigmoid_lut` (`tpmshx_preparation_sigmoid_lut_create_v7` / `release_v7`) builds a reusable native 41×31 LUT at voxel resolution 256 from raw geometry.

Total mass-flow targets use kg/s and require a positive physical depth in m; 2D solver fields keep their per-unit-depth basis.
`capacities` integrates inlet design porosity, opening profile, physical widths, inlet density, and physical depth without evaluating obsolete speeds or Nu.
`resolve_flow` divides selected targets by capacities and validates resolved speeds; without targets, it copies the input without physical preparation.
`prepare_case` builds the physical grid and geometry once, resolves speeds before transfer calculations, and separates preliminary flow records (`flow.evidence`) from final preparation records (`prepared`).
`tpmshx_preparation_df_experiment_scope_v1` validates experimental D-F layout eligibility and HX campaign domain matching for both 2D and 3D preparation.
The caller must pass 0 (Diamond) or 1 (Gyroid) for `topology`.
This interface defines the result only for these two codes.

## Preparation caches and observations

The 2D and 3D preparation entries accept `tpmshx_preparation_callbacks_v3` (`PreparationCallbacks` in `stages.hpp`).
Set `abi_version = TPMSHX_PREPARATION_CALLBACK_ABI_VERSION` and `struct_size = sizeof(tpmshx_preparation_callbacks_v3)`.
The caller can receive events, range observations and notices synchronously.
A nonzero observer return stops the operation.
Set `validate_grid_stage` to zero for 3D or direct inlet queries.
The 2D grid check requires a host validation function.

The preparation library owns 32,768 scalar geometry entries and 4,096 inlet entries.
The scalar geometry key contains the topology, cell length and wall thickness in mm, and voxel resolution.
The preparation library keeps the N=128 voxel index for each topology for the life of the process. Other resolutions share two index entries.
The inlet key includes topology, dimensions, actual velocity, temperature, absolute pressure, fluid, the complete optional Nu selection and the CO₂ geometry flag.
Each inlet stores five geometry scalars, twelve properties and source records.
Preparation applies the current material and binds source records to the current side and layout.
Each complete 2D result exposes both sides in `property_geometry`.

The library owns sigmoid tables indexed by topology, voxel resolution and both axes.
C and C++ callers can supply a table or generate it in memory.
Set `defer_default_lut` to request host file access on a default-table miss.
At its first table request, preparation returns the axes, resolution and an owned `prefix`.
Import or build the table with `tpmshx_preparation_sigmoid_table_v1`.
Pass the prefix and table to the same entry with a fresh result.
Release both results and the table with the creating library.
Python verifies the NPZ and atomically replaces a missing or invalid file before it resumes preparation.
Imported file fields retain their original dtype and bytes when they differ from native float64.
The two interpolation flags apply independently to porosity and area density.
The SDK example supplies a private table and reads native inlet statistics. [Spatial preparation example](../examples/cpp/prepare_spatial_cache_2d.cpp)

## Existing offset geometry

Nonzero level-set offset (`delta_levelset != 0`) is supported at prescribed inlet speeds for uniform air/water pairs and air/air uniform, stripe, rectangle, and sigmoid modes.
Continuous fields, CO2/sCO2 fluids, experimental D-F models, capacity queries, and prescribed total mass flow reject nonzero `delta_levelset`.

When `delta_levelset != 0`, the N128 asymmetric geometry core computes `split_a` and sets `thermal.have_side_geometry = 1`.
It fills two four-value `side_geometry` tuples: side area density, side hydraulic diameter, and their nominal reference values.
Nominal thermal-side geometry stays separate from design porosity, solid conductivity, and cell thermal fields; the stage does not calculate a separate offset model per zone.
The [offset example](../examples/cpp/offset_2d.cpp) prepares, runs, and evaluates uniform, stripe, rectangle, and sigmoid offset cases end to end.

## Uniform 3D preparation

`preparation_case_3d_c_api.h` has two flat 3D preparation families covering all supported 3D geometries:

- **Spatial and uniform 3D (`SpatialInput3D`, `tpmshx_preparation_3d_spatial_{capacities,resolve_flow,prepare_case}_v1`)**: `geometry_mode = 0` prepares uniform 3D cases (both topologies, all 16 fluid pairs, CFD or eligible experimental D-F). `geometry_mode = 2` prepares XY grid rectangles with optional global `delta_levelset` (air/water CFD scope). Rectangles use domain fractions, later rectangles replace earlier matches, and uncovered cells use nominal `L`/`t`. Gaussian smoothing applies to `L` and `t` in grid-index units, and fields extrude along z.
- **Continuous 3D (`ContinuousInput3D`, `tpmshx_preparation_3d_continuous_{capacities,resolve_flow,prepare_case}_v1`)**: `have_ctrl_z = 0` prepares XY extrusion controls. `have_ctrl_z = 1` prepares true XYZ controls (`L` values then `t` values, z fastest), sampled at physical cell centres with optional y symmetry.

`CaseInput3D` requires three positive lengths, three grid counts (`Nz >= 2`), active ports on both sides, and an explicit cell cap.
The C++ default cap is 2,000,000 cells; memory checks near that cap and real 3D BO stay separate acceptance gates.
The host resolves configuration and environment limits before calling C++.
All six flow directions (`±x`, `±y`, `±z`), full faces, partial ports, optional second transverse windows, uniform grids, and `port_wall_refine` grids are supported.
Physical fields have `(nx, ny, nz)` C-order shape; opening masks use `(cross1, cross2)` order; each side records its axis permutation and reverse flag without reversing physical widths.

Side porosity is already split in the prepared output (do not halve it again).
For nonzero `delta_levelset`, local total porosity is multiplied by each side's global split fraction, and nominal thermal side/reference tuples are stored separately.
Returned K/cF fields keep unscaled CFD values while side evidence records CO2 or experimental application factors separately.
Capacity integrates each side's actual inlet porosity, open area, and density; complete fixed-flow preparation builds geometry once and resolves speeds before speed/model checks.
Air-field scalar range observations keep at most eight selected samples per side (original notices, extrema, and last sample) while full raw-array records keep all cells.
`python/cpp_interface/native_preparation.py` and `python/cpp_interface/_native_preparation_3d.py` pack 3D inputs, copy native arrays into immutable buffers, and release the native owner through `preparation_host.py`. `python/preprocess/three_d/preparation.py` builds immutable `CaseData` from those detached values.

## Run continuation

The 2D and 3D drive entries advance the run to completion or a requested checkpoint.
They call the optional predicate only at safe transitions after joined work.
Return values are 0 for completion, −1 for a checkpoint, −2 for cancellation, and a positive status for failure.
The host can detach and write the checkpoint before it enters the drive again.
A cancelled 3D run can retain a partial bootstrap trace.

`stage_run_c_api.h` connects flat `SavedCase2D` (`tpmshx_stage_saved_case_2d_v6`, ABI 6) and `RunRequest2D` (`tpmshx_stage_run_request_2d_v4`) to `Full2DRun`.
Confirm `tpmshx_stage_run_2d_abi_version() == 6` before calling any 2D saved-stage entry.
`SavedCase2D` borrows a validated prepared view, flow grids, design fields, model references, nominal thermal-side tuples, and experimental settings without preparing the case again.

- **One-shot run**: `tpmshx_run_saved_case_2d_v6` runs to completion in C++ and transfers an owned `tpmshx_stage_run_result_2d_v1` (release with `tpmshx_stage_run_2d_release_v1`).
- **Step and checkpoint lifecycle**: `tpmshx_stage_run_2d_create_saved_v6`, `restore_saved_v6`, `advance_step_v1`, `drive_v1`, `finish_v1`, `phase_v1`, `snapshot_v1`, `take_result_v1`, and `release_run_v1`. Snapshots (`tpmshx_run_state_v1`, release with `tpmshx_run_state_release_v1`) own independent storage. Restoration requires the exact same build, prepared inputs, and numerical controls; only positive `cpu_threads` can change.
- **Validation and capture helpers**: `tpmshx_stage_borrow_mesh_v1` validates and borrows aligned `float64` widths and thermal geometry. `tpmshx_stage_port_windows_fit_2d_v1` validates cross-axis port windows, and `tpmshx_stage_run_2d_admit_experiment_v1` validates experimental D-F applicability. `tpmshx_stage_run_2d_get_capture_v1` (`capture_summary`) returns copied thermal, Nu, duty, and pressure-clip scalars. `tpmshx_stage_run_2d_zone_temperatures_v1` summarizes main-grid zone temperatures without loading the result library.

A null `energy` pointer in `RunRequest2D` selects the default T-SOU recipe (`temperature_sou`, `1e-8 K` from `model_parameters_v1.json`).
Optional energy controls cannot be combined with `explicit_energy` or active `model_h` controls.
Cancellation returns status 6 and cannot publish a successful stage result; status 4 reports a solver envelope failure.
Python full 2D execution validates saved cases, replays closure warnings, and builds `FieldResult` in `python/solvers/full_2d.py`. `python/cpp_interface/full_2d_stage.py` packs saved options and environment switches, binds this lifecycle, copies native outputs before release, and shares capture readers in `python/cpp_interface/solver_library/stage_capture.py`. The binding selects the public exception from the diagnostic catalog with the native operation, status, and cause.

## Native 3D execution

`stage_run_3d_c_api.h` connects flat `SavedCase3D` (`tpmshx_stage_saved_case_3d_v4`, ABI 4) and `RunRequest3D` (`tpmshx_stage_run_request_3d_v2`) to `Full3DRun`.
Confirm `tpmshx_stage_run_3d_abi_version() == 4` and `tpmshx_stage_capture_3d_abi_version() == 2` before calling any 3D saved-stage entry.
`SavedCase3D` validates physical domain lengths, axis maps, port masks, model resources, and cell design fields before the first step without calling raw preparation.

- **One-shot run**: `tpmshx_run_saved_case_3d_v4` advances to completion in C++ and transfers an owned `tpmshx_stage_run_result_3d_v1` (release with `tpmshx_stage_run_3d_release_v1`).
- **Step and checkpoint lifecycle**: `tpmshx_stage_run_3d_create_saved_v4`, `restore_saved_v4`, `advance_step_v1`, `drive_v1`, `finish_v1`, `phase_v1`, `snapshot_v1`, `take_result_v1`, and `release_run_v1`. Safe checkpoint phases are 1, 2, 6, 7, 8, 9, and 10 in thermal-first order. Restore requires the same build, prepared inputs, and numerical controls; positive `cpu_threads` can change.
- **Control defaults**: initial and warm SIMPLE budgets default to 2,000 and 600; thermal budget defaults to 20,000. Supply an explicit SIMPLE budget to override both flow budgets (for example 50,000 for full validation). Model-h and EOS control conflicts are rejected before flow.
- **Result ownership and evaluation**: the transferred result owns `raw`, generic `evidence`, and `evaluation` (`tpmshx_stage_input_v3`), which passes directly to `tpmshx_result_stage_query_v3`. Final SIMPLE fields supply pressure and display; the last completed thermal state supplies mass, thermal pressure, and energy (W and kg/s). `tpmshx_stage_run_3d_get_capture_v1` (`capture_summary(result, include_audit)`) returns cell counts, heat-source sum, pressure-clip count, Nu statistics, and optional audit outlet arrays.
  With an explicit `include_audit` flag, use a 3D result lvalue whose storage stays valid while you use the `audit_outlet` spans.
  A temporary 3D result requires the scalar call `capture_summary(result)` because even an explicit `false` flag causes a compile error.

C status codes are 0 (result transferred), 1 (invalid input), 2 (water state error), 3 (arithmetic error), and 4 (native failure).
Status 0 does not imply convergence.
A cancelled result keeps raw diagnostics with `raw.stop = 2` and no completed evaluation evidence.
Python full 3D execution validates saved cases and builds `FieldResult` in `python/solvers/full_3d.py`, and binds this lifecycle only in `python/cpp_interface/full_3d_stage.py`.

## Quick Design stage

`quick_design_stage_c_api.h` has Quick Design preparation v3 and run v3 as flat `float64` C interfaces.
Quick Design is a prescribed-flow LTNE sizing approximation (`physical_validation=not_established`), not a SIMPLE solve.

### Preparation v3 and pressure query

`tpmshx_prepare_quick_design_v3` and `tpmshx_quick_pressure_fractions_v3` accept `tpmshx_quick_input_v2` (`abi_version = 2`, exact `struct_size`) with 13 `float64` scalar slots (`TPMSHX_QUICK_VALUE_COUNT`).
These slots hold cell length (mm), wall thickness (mm), span (m), length (m), height (m), solid conductivity (W/(m·K)), and tolerance.
The remaining slots hold two mass flows (kg/s), two temperatures (K), and two pressures (Pa(abs)).
Setting `have_height = 0` uses span as height.
Text fields (`topology`, `arrangement`, `property_mode`, `fluids[2]`) use explicit byte lengths.
Default grid counts (`(60, 40, 1)` crossflow, `(60, 1, 2)` counterflow), conductivity (`16 W/(m·K)`), tolerance (`1e-5`), and geometry resolution (`128`) come from `model_parameters_v1.json` and generated C++ constants.
Absent counterflow `q_relative_tolerance` and `chunk_iterations` stay marked absent (`0` in C, `None` in `CaseData`).

- Full preparation validates warm-start inputs, labels, positive scalars, shape, geometry/material, grids, inlet properties, cross-sections, analytical D-F pressure fractions, and SI design fields. Release `tpmshx_quick_prepared_v2` with `tpmshx_quick_prepared_release_v2`.
- `tpmshx_quick_pressure_fractions_v3` skips thermal grids and design-field arrays, treats every non-`cross` arrangement as counterflow, and returns `tpmshx_quick_pressure_v2` by value (no release needed).
- Both outputs record ordered `floating_events[4]` (A properties, A Prandtl, B properties, B Prandtl) and fitted empirical property `ranges`.
- Both operations share the preparation library’s scalar geometry and EOS caches. The optional `geometry_reason` output identifies a scalar geometry failure.
- `tpmshx_preparation_cached_co2_v1` returns D/V/L/C/H together. `tpmshx_preparation_cached_sco2_v1` returns one named property. Each EOS cache holds 4,096 entries.
- `tpmshx_preparation_cached_geometry_v1` returns the five geometry scalars. Use `tpmshx_preparation_read_cache_info_v1` and `tpmshx_preparation_clear_cache_v1` with the cache ID from `property_c_api.h`.

### Prepared execution and evaluation

`tpmshx_run_quick_design_v3` runs const (one pass) or mean (two passes) thermal iterations on supplied prepared fields with fixed analytical pressure fractions.
The returned `tpmshx_quick_run_result_v1` (release with `tpmshx_quick_run_release_v1`) owns all 15 fields, physical grid widths, pressure evidence, final-pass scalars, and pass range records (`tpmshx_quick_run_ranges_v2`).
`tpmshx_quick_run_temperature_algorithm_v1` returns the executed temperature recipe name.
Cancellation returns status 6 and publishes no result.
On a water-field error the saved caller receives the pass, side, cell index, K, Pa and the original water-state error.
The caller owns this storage on failure.
Each successful route exposes its native numerical choices through `FieldResult.metadata.effective_settings` and source observations through `diagnostic_records`.
Full-stage `thermal.main` and the 2D `thermal.fine` report the controls for each completed thermal call. The 3D `relaxation` applies to the active temperature fields. A separate `solid_relaxation` records a different value for the solid.
After a successful checkpoint write, `run.json` can contain partial `effective_settings_v1` with `status="partial"`, scalar `checkpoint_controls`, `main_thermal=null` and `reason="completed_thermal_report_unavailable"`. A failed write preserves the settings of the last published checkpoint.
`tpmshx_quick_run_report_v1` gives `effective_settings`, per-pass convergence in `passes`, and stage `notices`. `effective_settings.execution.completed_passes` and `effective_settings.execution.stop` record the completed pass count and the final stop.
The preparation host in `python/preprocess/quick_design.py` builds the case and supplies the sizing pressure query. The binding in `python/cpp_interface/quick_preparation.py` copies prepared arrays before release. The Quick Design host in `python/solvers/quick_design.py` reads the saved case and builds its `FieldResult`. The binding in `python/cpp_interface/quick_design.py` copies the native solver output before release. Quick Design metrics use Result ABI 3 (`tpmshx_result_stage_query_v3`).

## Installed public headers

Each component selection installs the headers in this table. The default location is `include/tpmshx/`.
The selected components determine which libraries are available for linking.
Use an empty installation prefix for this exact set. CMake keeps files from previous installations in a reused prefix.

<a id="sdk-public-headers"></a>

| Interface | Headers |
| --- | --- |
| Diagnostic identifiers | `diagnostic_codes.hpp` |
| Stage calls and run state | `stages.hpp`, `stage_run_c_api.h`, `stage_run_3d_c_api.h`, `quick_design_stage_c_api.h`, `run_state_c_api.h` |
| Geometry and grids | `geometry_c_api.h`, `grid_c_api.h`, `zones_c_api.h`, `field_continuous_c_api.h`, `field_lut_c_api.h`, `field_sigmoid_c_api.h` |
| Preparation and properties | `preparation_c_api.h`, `preparation_case_c_api.h`, `preparation_case_3d_c_api.h`, `preparation_df_c_api.h`, `preparation_flow_c_api.h`, `property_c_api.h` |
| Solver and flow | `solver_c_api.h`, `full_2d_c_api.h`, `full_2d_run_c_api.h`, `full_3d_c_api.h`, `full_3d_run_c_api.h`, `simple_c_api_types.h`, `simple_2d_c_api.h`, `simple_3d_c_api.h` |
| Thermal models | `thermal_c_api.h`, `enthalpy_driver_c_api.h`, `model_h_c_api.h`, `temperature_driver_c_api.h` |
| Physical and numerical evidence | `closure_evidence_c_api.h`, `physical_ledger_c_api.h`, `property_sampling_c_api.h`, `temperature_evidence_c_api.h` |
| Result evaluation | `result_c_api.h`, `result_balance_c_api.h`, `result_checks_c_api.h`, `result_metrics_c_api.h`, `result_stage_c_api.h` |

## Build, install, and SDK examples

The root CMake project builds and installs the stage SDK from prepared local dependencies without fetching sources or replacing published Python runtime libraries.
First generate the two model headers with the interpreter from `.venv-path`:

```sh
"$PYTHON" -m engineering.scripts.generate_native_model_coefficients \
  --output .cache/stages-sdk/generated/tpmshx/model_coefficients.hpp \
  --df-output .cache/stages-sdk/generated/tpmshx/preparation_df_data.hpp
```

Configure, build, and install with locked CMake on macOS (use `-A x64` and `Release/CoolProp.lib` for both CoolProp arguments on Windows):

```sh
"$CMAKE" -S . -B .cache/stages-sdk/build \
  -DTPMSHX_NATIVE_DEPS_ROOT="$PWD/.cache/native-deps" \
  -DTPMSHX_MODEL_INCLUDE_DIR="$PWD/.cache/stages-sdk/generated" \
  -DTPMSHX_PREPARATION_COOLPROP_LIBRARY="$PWD/.cache/native-deps/build/coolprop-preparation-macos-arm64/libCoolProp.a" \
  -DTPMSHX_SOLVER_COOLPROP_LIBRARY="$PWD/.cache/native-deps/build/coolprop-macos-arm64/libCoolProp.a" \
  -DCMAKE_INSTALL_PREFIX="$PWD/.cache/stages-sdk/install"
"$CMAKE" --build .cache/stages-sdk/build --config Release --parallel 1
"$CMAKE" --install .cache/stages-sdk/build --config Release
```

Pass `-DTPMSHX_COMPONENTS=result` for an independent result-only SDK (the only supported component on Linux x86_64).
External C++ projects consume the installed package with CMake:

```cmake
find_package(tpmshx CONFIG REQUIRED COMPONENTS result)
target_link_libraries(my_program PRIVATE tpmshx::result)
```

Build and test the installed SDK examples under `examples/cpp/` (`air_2d.cpp`, `uniform_2d.cpp`, `continuous_2d.cpp`, `offset_2d.cpp`, `resume_2d.cpp`, `prepare_spatial_cache_2d.cpp`, `run_3d.cpp`, `prepare_continuous_3d.cpp`, `prepare_spatial_3d.cpp`, `quick_design.cpp`, `prepare_quick_design.cpp`, `result_client.cpp`):

```sh
"$CMAKE" -S examples/cpp -B .cache/stages-sdk/examples \
  -DCMAKE_PREFIX_PATH="$PWD/.cache/stages-sdk/install"
"$CMAKE" --build .cache/stages-sdk/examples --config Release
"$CTEST" --test-dir .cache/stages-sdk/examples -C Release --output-on-failure --no-tests=error
```

To run the automated out-of-tree SDK check after a dependency build:

```sh
"$PYTHON" engineering/scripts/build_native_dependencies.py check-stages
```

Add `--python-lock` for BO environments, or `--component result --python-lock engineering/requirements/postprocess.txt` on Linux.
The SDK check validates installed C/C++ interfaces; Python integration, checkpoint recovery, cell-cap memory checks, real 3D BO, and desktop acceptance remain separate gates.
