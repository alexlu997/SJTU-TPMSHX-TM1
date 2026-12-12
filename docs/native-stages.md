# Native stage interfaces

[中文](native-stages.zh-CN.md) | [English](native-stages.md)

## Active native interfaces

All four native stages use pure nanobind extensions: geometry interface 3 (`_tm1_geometry`), preparation interface 3 (`_tm1_preparation`), solver interface 2 (`_tm1_solver`), and result interface 3 (`_tm1_result`).
All stage numeric buffers use `float64`, and zone labels use `int32`.
Every extension exports only `PyInit__tm1_<stage>` (plus the locked nanobind runtime exports on Windows) and no C ABI entry.

| Stage | Active nanobind entries (`_tm1_preparation`) |
| --- | --- |
| 2D preparation (interface 3) | `prepare_2d_{uniform,continuous,zoned,sigmoid}_{capacities,resolve_flow,case}`, `prepare_2d_stripe_case` |
| 3D preparation (interface 3) | `prepare_3d_{continuous,spatial}_{capacities,resolve_flow,case}` |
| Quick Design preparation | `prepare_quick_design`, `quick_pressure_fractions` |

Owned results return handle objects (`PreparedFlow2D`, `PreparedCase2D`, `SigmoidPrefix`, `PreparedFlow3D`, `PreparedCase3D`, `QuickPrepared`) closed deterministically via `.close()` after copying or detaching data.
A library missing a required active entry is a deployment error; Python does not select an archived runtime or fallback route.
See [C++ migration history](history/cpp-migration-history.md) for retired `v1`–`v11` ABI records.

## Stage pipeline, ownership, and units

Preparation computes physical grids, ports, fields, and model evidence.
The solver runs that prepared state, and the result extension evaluates recorded evidence independently.

Preparation entries unpack Python inputs while holding the GIL, release the GIL during native work, and re-acquire it only to invoke callbacks.
Call `.close()` deterministically on every returned preparation handle after copying (2D, Quick) or detaching `bytes`-backed arrays (3D).
`Run2D` and `Run3D` hold references to their input arrays and callbacks until `close()` or garbage collection.

- **Units**: design inputs (`cell_length_mm`, `wall_thickness_mm`) use mm; saved physical design fields use m. Keep the mm-to-m-to-mm order when forming transport and closure ratios. Heat uses W/m in 2D and W in 3D; mass flow uses kg/s; temperature uses K; pressure uses Pa(abs).
- **Array layout**: requested and actual grid counts stay distinct fields. Physical 2D fields use shape `(nx, ny)` in C order; 3D fields use `(nx, ny, nz)` in C order; flow fields use `(cross, stream)` order per side.
- **Single-owner handles**: owned preparation handles hold only C++ data (zero Python references) and expose `.closed` and idempotent `.close()`. Value-only queries (`quick_pressure_fractions`, `query_inlet_properties`) return values directly and need no release.
- **Disjoint buffers**: writable output buffers must not overlap inputs or other outputs; overlapping calls return invalid status without mutating outputs.
- **Library boundaries**: preparation and solver link their separate locked CoolProp static libraries; the result extension links no preparation, solver, CoolProp, or Qt code.
- The Python host passes recorded evidence and callbacks to `_tm1_result.query`. The extension reads `float64` arrays and `int32` labels. The host issues `RuntimeWarning` for divide-by-zero, overflow and invalid operations.

Completed `Run2D` and `Run3D` objects return detached execution records, fields, applicability evidence, and a JSON execution report with `solver_notices` (including resolved grid, fluids, executed states, property samples, `effective_settings`, model-h balances, `solver_warnings`, and `cfd` labels) before releasing native state.

Python combines case notices and run `nu-evidence` warnings into `scope_notes` in order without duplicates.
The independent result stage decides metric availability and qualification.

For mass on physical faces, use `_tm1_solver.ports_complete` in the solver.
Supply the staggered arrays in physical axis order and both opening masks in transverse axis order.
Live 2D capture uses the loaded solver. A standalone capture uses `TPMSHX_NATIVE_SOLVER_EXTENSION`, then the published solver path if the variable is absent.
Saved results retain an unknown boundary status.

The extension supplies `saved_gate_names` in evaluation order. The Python host restores borrowed gate values
when the report includes the corresponding gate. The `phase2a` function returns conservation gates, the
absolute source residual, its normalization and the relative residual. The `final_condition` function returns
ordered Quick rejection codes, Reynolds number and pressure warnings, sides over the pressure limit and nonfinite metrics.

## Inlet-property query

`_tm1_preparation.query_inlet_properties` in `native/bindings/preparation_inlet_lut.cpp` exposes the scalar inlet-property combination.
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

`_tm1_preparation.query_inlet_properties` returns a 4-tuple `(status, message, failure, payload)` with no release call.
On success (`status == 0`), `payload` is a 12-element Python `list` of `float64` values; on failure (`status != 0`), `payload` is `None` and `failure` carries structured diagnostic fields.
The Python adapter `python/cpp_interface/inlet_properties.py` unpacks that result, raises on nonzero status, and returns the 12 `float64` values as a 12-element Python `list`.
Optional Python callbacks receive range, notice, and floating-point events synchronously while the extension releases the GIL for native calculations.
Standalone `tpms_calc.compute` selects the registered fluid, calculates `K_ss` for each call and handles warnings.
It calls `_tm1_preparation.query_cached_inlet` in the preparation extension, which owns the shared inlet cache.
The extension returns detached Python values and source records.
The optional keyword `df_mode` defaults to `cfd_smooth`. With `experimental`, the query applies the selected correction to the returned permeability, inertial coefficient and pressure gradient.
The shared cache contains the base values. CO₂ uses its fixed correction for either mode.

## Spatial total mass flow

`_tm1_preparation` provides `capacities`, `resolve_flow`, and `case` entries across all four 2D geometry families (`uniform`, `continuous`, `zoned`, `sigmoid`).
`prepare_2d_stripe_case` also returns per-stripe A-side hydraulic radius:

- **Uniform (`prepare_2d_uniform_*`)**: both topologies and all 16 ordered air/water/sCO2/CO2 fluid pairs, with CFD or eligible experimental D-F.
- **Continuous XY (`prepare_2d_continuous_*`)**: takes spline controls (`n_ctrl_x`, `n_ctrl_y`, order 1–3, `symmetric_y`, bounds, and `L`/`t` decisions in mm) sampled at physical cell centres. It returns pore porosity, area density, hydraulic diameter, fluid conductivities, and full local `(cross, stream)` K/cF fields. Supports all 16 fluid pairs in CFD mode, CO2/CO2 fixed factors, and Shanghai Gyroid air-A/water-B continuous transfer in experimental mode.
- **Discrete zones (`prepare_2d_zoned_*`, `prepare_2d_stripe_case`)**: air/air stripes (`axis = 0` or `1`, sorted intervals) and rectangles (`axis = 2`, input order) with CFD drag. It projects raw `L`/`t` with transverse widths before predicting row D-F. It applies Gaussian smoothing (`sigma = 2`, `radius = 8`, reflect) to design porosity, conductivities, and volumetric transfer fields while keeping thermal geometry unsmoothed.
- **Sigmoid fields (`prepare_2d_sigmoid_*`)**: air/air CFD drag with 36 interleaved `L`/`t` controls and inlet/outlet transitions, without Gaussian smoothing. `_tm1_preparation.sigmoid_table` returns a `SigmoidTable` handle (call `.close()` when done) for the shared or private sigmoid LUT. The caller supplies the topology, voxel resolution, and axis arrays. A published table matches only if it has the same topology, resolution, and axis coordinates. If a table matches, the call returns it. That table can come from a file or from the geometry kernel. If no table matches, `get_or_build` builds the table from raw geometry and publishes it. If `load_default_lut` is set, the preparation path uses 41 cell nodes, 31 wall nodes, and voxel resolution 256.

Total mass-flow targets use kg/s and require a positive physical depth in m; 2D solver fields keep their per-unit-depth basis.
`capacities` integrates inlet design porosity, opening profile, physical widths, inlet density, and physical depth without evaluating obsolete speeds or Nu.
`resolve_flow` divides selected targets by capacities and validates resolved speeds; without targets, it copies the input without physical preparation.
`prepare_case` builds the physical grid and geometry once, resolves speeds before transfer calculations, and separates preliminary flow records (`flow.evidence`) from final preparation records (`prepared`).
`_tm1_preparation.df_experiment_scope` validates experimental D-F layout eligibility and HX campaign domain matching for both 2D and 3D preparation.
The caller must pass 0 (Diamond) or 1 (Gyroid) for `topology`.
This interface defines the result only for these two codes.

## Preparation caches and observations

The 2D and 3D preparation entries accept an optional Python callback tuple `(on_event, on_validate, on_range, on_notice, validate_grid_stage)`.
The caller receives events, range observations, and notices synchronously with the GIL held only during callback invocation.
Any `BaseException` raised by a callback stops native execution immediately; the first exception wins and is re-raised unchanged after GIL re-acquisition.
Set `validate_grid_stage` to `False` for 3D or direct inlet queries.
The 2D grid check requires `on_validate`.

The preparation library owns 32,768 scalar geometry entries and 4,096 inlet entries.
The scalar geometry key contains the topology, cell length and wall thickness in mm, and voxel resolution.
The preparation library keeps the N=128 voxel index for each topology for the life of the process. Other resolutions share two index entries.
The inlet key includes topology, dimensions, actual velocity, temperature, absolute pressure, fluid, the complete optional Nu selection and the CO₂ geometry flag.
Each inlet stores five geometry scalars, twelve properties and source records.
Preparation applies the current material and binds source records to the current side and layout.
Each complete 2D result exposes both sides in `property_geometry`.

The library owns sigmoid tables indexed by topology, voxel resolution and both axes.
The caller can supply a table or generate it in memory.
Set `defer_default_lut=True` to request host file access on a default-table miss.
At its first table request, preparation returns an owned `SigmoidPrefix` handle with the requested axes and resolution (`256`).
Import or build the table with `_tm1_preparation.sigmoid_table`, then call `prefix.resume_table(table, callbacks)` (or `prefix.resume_raw(...)`) to finish preparation without extra copies.
Close the `SigmoidPrefix`, the resumed result handle, and the `SigmoidTable` handle deterministically.
Python verifies the NPZ and atomically replaces a missing or invalid file before it resumes preparation.
Imported file fields retain their original dtype and bytes when they differ from native float64.
The two interpolation flags apply independently to porosity and area density.

## Existing offset geometry

Nonzero level-set offset (`delta_levelset != 0`) is supported at prescribed inlet speeds for uniform air/water pairs and air/air uniform, stripe, rectangle, and sigmoid modes.
Continuous fields, CO2/sCO2 fluids, experimental D-F models, capacity queries, and prescribed total mass flow reject nonzero `delta_levelset`.

When `delta_levelset != 0`, the N128 asymmetric geometry core computes `split_a` and sets `thermal.have_side_geometry = 1`.
It fills two four-value `side_geometry` tuples: side area density, side hydraulic diameter, and their nominal reference values.
Nominal thermal-side geometry stays separate from design porosity, solid conductivity, and cell thermal fields; the stage does not calculate a separate offset model per zone.

## Uniform 3D preparation

`_tm1_preparation` provides two 3D preparation families covering all supported 3D geometries:

- **Spatial and uniform 3D (`prepare_3d_spatial_{capacities,resolve_flow,case}`)**: `geometry_mode = 0` prepares uniform 3D cases (both topologies, all 16 fluid pairs, CFD or eligible experimental D-F). `geometry_mode = 2` prepares XY grid rectangles with optional global `delta_levelset` (air/water CFD scope). Rectangles use domain fractions, later rectangles replace earlier matches, and uncovered cells use nominal `L`/`t`. Gaussian smoothing applies to `L` and `t` in grid-index units, and fields extrude along z.
- **Continuous 3D (`prepare_3d_continuous_{capacities,resolve_flow,case}`)**: omitting `n_ctrl_z` prepares XY extrusion controls; supplying `n_ctrl_z` prepares true XYZ controls (`L` values then `t` values, z fastest), sampled at physical cell centres with optional y symmetry.

3D preparation requires three positive lengths, three grid counts (`Nz >= 2`), active ports on both sides, and an explicit cell cap.
The Python host supplies the cap from `TPMSHX_MAX_CELLS_3D` (default 2,000,000 cells). Memory checks near that cap and real 3D BO stay separate acceptance gates.
The host resolves configuration and environment limits before calling C++.
All six flow directions (`±x`, `±y`, `±z`), full faces, partial ports, optional second transverse windows, uniform grids, and `port_wall_refine` grids are supported.
The optional 14th field of the 3D preparation tuple holds the five `fixed_port_x_cells` counts.
It selects [fixed x segments and graded y and z walls](contracts/three_module_v1/three_d.md#fixed-port-segments-for-3d-studies).
The preview, inlet capacity and case preparation use the same native grid function.
Existing 13-field calls retain their grid selection.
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

The solver extension exposes `Run2D` for ordinary execution and checkpoint recovery. The run owns its native state and retains the prepared arrays and callbacks. Both routes use `drive`. It returns 0 at completion, −1 at a requested checkpoint, and −2 at cancellation. Use `advance` for one step and `phase` to read its phase.

`snapshot()` returns an independent dictionary of typed arrays and UTF-8 text. Restore a snapshot with the same build, prepared inputs and numerical controls. The positive CPU thread limit can change. After completion, `take_result()` transfers the result once. It detaches the fields, execution report, physical ledgers and applicability evidence before release. The returned arrays survive `close()`. An early call preserves the result. A failure after transfer consumes it.

`check_plane_mesh` validates grid widths, edges and thermal geometry. `plane_port_windows_fit` checks the transverse port bounds. `admit_plane_experiment` checks experimental D-F applicability. `plane_zones` returns zone temperatures and positions. The default conservative energy recipe is `temperature_sou` with a temperature update tolerance of `1e-8 K`. The C++ stage checks energy controls against the selected model-h route.

`python/solvers/full_2d.py` validates saved cases, replays warnings and builds `FieldResult`. The Python binding translates native statuses and nested causes through the diagnostic catalog. Cancellation has status 6 and a solver envelope failure has status 4.

## Native 3D execution

The solver extension exposes `Run3D`, `admit_volume_flow`, and `check_volume_mesh` for saved 3D cases (`native/solver/saved_volume.hpp` and `native/solver/stage_run_3d.cpp`).
`Run3D` validates physical domain lengths, axis maps, port masks, model resources, and cell design fields before the first step without calling raw preparation.

- **Execution and checkpoint lifecycle**: `Run3D` owns its native state and retains the prepared arrays and callbacks. Ordinary runs and checkpoint runs both call `drive`. It returns `0` at completion, `-1` at a requested checkpoint, and `-2` at cancellation. Use `advance` for one step and `phase` to read the current phase. Safe checkpoint phases are 1, 2, 6, 7, 8, 9, and 10 in thermal-first order. `snapshot()` returns an independent dictionary of typed arrays and UTF-8 text. Restore requires the same build, prepared inputs, and numerical controls; positive `cpu_threads` can change.
- **Control defaults**: initial and warm SIMPLE budgets default to 2,000 and 600. Coupled model-h routes (3D normal, 3D strict cell-centered, and `Nz = 1` delegate) default to 100 coupled Newton steps and ignore old sweep counts and relaxation. Staggered temperature routes keep the 20,000 sweep default. Full 3D conservative EOS routes set the temperature pre-sweep budget to 0 and use separate enthalpy outer iterations (3D default: 1,500 steps). Supply an explicit SIMPLE budget to override both flow budgets (for example 50,000 for full validation). Model-h and EOS control conflicts are rejected before flow. `admit_volume_flow` rejects retired `use_anderson=True`. `check_volume_mesh` validates grid widths, edges, thermal geometry, and axis maps.
- **Result ownership**: `take_result(emit_audit=False)` transfers the result once and detaches the arrays, execution report, summary scalars, closure records, physical ledgers, and applicability evidence before native release. Returned arrays survive `close()`. An early call preserves the result; a failure after transfer consumes it. Final SIMPLE fields supply pressure and display; the last completed thermal state supplies mass, thermal pressure, and energy (W and kg/s). When `emit_audit=True`, `take_result` also detaches the audit flow arrays and outlet factors.

`VolumeError` carries the native status code: 1 (invalid input), 2 (water state error), 3 (arithmetic error), and 4 (native failure).
A cancelled result returns `stop = 2` with its partial `bootstrap` trace and no completed evaluation evidence.
Python full 3D execution validates saved cases and builds `FieldResult` in `python/solvers/full_3d.py`, and binds this lifecycle only in `python/cpp_interface/full_3d_stage.py`.

## Quick Design stage

`native/preprocess/quick_design_prepare.cpp` and `native/bindings/preparation_quick.cpp` provide Quick Design preparation on `_tm1_preparation`.
Quick Design is a prescribed-flow LTNE sizing approximation (`physical_validation=not_established`), not a SIMPLE solve.

### Preparation and pressure query

`_tm1_preparation.prepare_quick_design` and `_tm1_preparation.quick_pressure_fractions` accept 13 `float64` scalars: cell length (mm), wall thickness (mm), span (m), length (m), height (m), solid conductivity (W/(m·K)), tolerance, two mass flows (kg/s), two temperatures (K), and two pressures (Pa(abs)), plus `topology`, `arrangement`, `property_mode`, `fluids`, `have_height`, optional `chi`, `strict`, and optional 3-field warm-start buffers.
Setting `have_height=False` uses span as height.
Default grid counts (`(60, 40, 1)` crossflow, `(60, 1, 2)` counterflow), conductivity (`16 W/(m·K)`), tolerance (`1e-5`), and geometry resolution (`128`) come from `model_parameters_v1.json` and generated C++ constants.
Absent counterflow `q_relative_tolerance` and `chunk_iterations` stay marked absent (`False` in C++, `None` in `CaseData`).

- Full preparation validates warm-start inputs, labels, positive scalars, shape, geometry/material, grids, inlet properties, cross-sections, analytical D-F pressure fractions, and SI design fields, returning an owned `QuickPrepared` handle closed via `.close()`.
- `_tm1_preparation.quick_pressure_fractions` skips thermal grids and design-field arrays, treats every non-`cross` arrangement as counterflow, and returns values directly (no release needed).
- Both outputs record ordered `floating_events` (4 entries: A properties, A Prandtl, B properties, B Prandtl) and fitted empirical property `ranges`.
- Both operations share the preparation extension’s scalar geometry and EOS caches and return a `geometry_reason` code on scalar geometry failure.
- `_tm1_preparation.cached_co2` fills a required 5-element writable `out` buffer with D/V/L/C/H and returns `(status, message, failure, None)`. `_tm1_preparation.cached_sco2` returns `(status, message, failure, value)` with one named `float64` property in `value` on success. Each EOS cache holds 4,096 entries.
- `_tm1_preparation.cached_geometry` takes a required 5-element writable `out` buffer, fills the five geometry scalars in place, and returns `(status, message, failure, None)` (`(0, '', None, None)` on success; `_native_properties.cached_geometry` returns the 5-element NumPy array or raises on failure). Use `_tm1_preparation.read_cache_info` and `_tm1_preparation.clear_cache` with the cache ID defined in `native/include/tpmshx/preparation_types.hpp`.

### Prepared execution and evaluation

`_tm1_solver.run_quick` runs one const-property pass or two mean-property passes on saved fields with fixed analytical pressure fractions.
Its `QuickRun` owns the computed fields, pressure evidence, pass data, temperature algorithm name, range records, and execution report.
The binding detaches the output and retains the saved `K_ss` and `eps` arrays. A cancellation raises `CancelledError`. A callback exception retains its original identity.
A water-field error gives the pass, side, cell index, temperature (K), absolute pressure (Pa), and original cause. The diagnostic catalog uses the operation ID `tpmshx_run_quick_design_v3`.
Each successful route exposes its native numerical choices through `FieldResult.metadata.effective_settings` and source observations through `diagnostic_records`.
Full-stage `thermal.main` and the 2D `thermal.fine` report the controls for each completed thermal call. The 3D `relaxation` applies to the active temperature fields. A separate `solid_relaxation` records a different value for the solid.
After a successful checkpoint write, `run.json` can contain partial `effective_settings_v1` with `status="partial"`, scalar `checkpoint_controls`, `main_thermal=null` and `reason="completed_thermal_report_unavailable"`. A failed write preserves the settings of the last published checkpoint.
`QuickRun.report` gives `effective_settings`, per-pass convergence in `passes`, and stage `notices`. `effective_settings.execution.completed_passes` and `effective_settings.execution.stop` record the completed pass count and the final stop.
The preparation host in `python/preprocess/quick_design.py` builds the case and supplies the sizing pressure query. The binding in `python/cpp_interface/quick_preparation.py` copies prepared arrays before release. The Quick Design host in `python/solvers/quick_design.py` reads the saved case and builds its `FieldResult`. The binding in `python/cpp_interface/quick_design.py` copies the native solver output before release. Quick Design metrics use `_tm1_result.query`.
