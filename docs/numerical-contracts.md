# SJTU-TPMSHX-TM1 numerical and runtime contracts

[中文](numerical-contracts.zh-CN.md) | [English](numerical-contracts.md)

This page contains the detailed numerical, runtime, UI, and physical contracts moved from [architecture](architecture.md).
See [architecture](architecture.md) for the system map, package name map, and cross-directory C++ edges.

<a id="retained-python-responsibilities"></a>

## Retained Python responsibilities

Python owns public APIs, configuration, immutable DTOs, file I/O, caches, warning formatting, and application workflows under [python](../python/).
Numerical code stays free of Qt; GUI code lives only in `python/applications/gui/ui/` and `python/applications/gui/controllers/`.
The import-layering check maps source modules to their dependency owners and enforces these boundaries.

- **Public entry points**: `compute` ([python/compute.py](../python/compute.py)) runs `prepare_case`, `run_case`, and `evaluate`, and manages progress, cancellation, stage timings, and warnings. `applications/result_adapter.compute_result` and `to_compute_result` map `FieldResult` and `PerformanceResult` for GUI, CLI, and validation tools.
- **Input normalization and caches**: `python/cpp_interface/` loads the four native images on demand. Geometry and result numeric inputs reject Boolean values before conversion, including values in a list or tuple. It normalizes real inputs to `float64` and labels to `int32`, and emits fixed `RuntimeWarning` diagnostics. The preparation library owns 32,768 scalar geometry entries and 4,096 entries each for CO₂ and sCO₂ properties. The same library owns 4,096 inlet entries and the sigmoid tables. Each call applies its current material conductivity and chi.
- **Configuration, I/O, and models**: `python/data_types/` owns `ComputeConfig`, `CaseData`, `FieldResult`, `PerformanceResult`, and `metric_spec`. `python/file_io/` owns YAML, HDF5, JSON, VTK, and checkpoint I/O. `python/physical_models/` and `python/model_configs/` own model queries, `zone_units.py`, and versioned resources.
- **Conservation gates** use the result image for both `compute_phase2a` and qualification. The raw pressure query stays in `python/postprocess/result_math.py`.
- **Physical port checks** use the selected solver image during capture.
- **Applications and research**: `python/applications/` owns GUI, CLI, Quick Design sizing, multi-condition BO, and run recovery. `python/preprocess/offline/` and `python/development/` own explicit offline fitting, validation, and diagnostic tools.
- **Independent test oracles**: pure-formula references (such as `tests/python/water_nu_reference.py`, `geometry_reference.py`, and `preparation_flow_reference.py`) stay under [tests/python](../tests/python/) and are excluded from runtime wheels.

Missing native libraries, ABI mismatches, or missing active symbols fail explicitly with no numerical fallback.

<a id="native-grids-and-design-fields"></a>

## Native grids and design fields

The geometry extension (`_tm1_geometry`) owns grid generation, physical ports, level-set cell geometry, and spatial design fields.
See [geometry build and deployment](cpp-migration.md#native-geometry-core) for build paths and publication, and [fields-sources.md](../native/geometry/fields-sources.md) for fixed sources and BSD notices.

| Owner | Numerical contract |
| --- | --- |
| `grid.cpp`, `ports.cpp` | Uniform, aligned, wall, and port widths; GUI adaptive counts and 3D suggestions; six-direction axis maps; physical port overlap and profiles. |
| `field_continuous.cpp`, `continuous/xy_fitpack.c` | Nondegenerate XY splines using the restricted SciPy 1.18.1 FITPACK first-fit (`s = 0`) route. |
| `continuous/tensor_spline.cpp` | XYZ splines and singleton XY axes using sequential 1D fits and samples in x, y, z order. |
| `field_sigmoid.cpp`, `field_lut.cpp` | Ordered sigmoid blending, final clipping, and linear LUT interpolation (not a spline route). |
| `zones.cpp` | Ordered discrete zone assignment and `sigma = 2`, `radius = 8`, reflect Gaussian filtering in grid-index units. |

Each bound geometry operation returns one status. The geometry and field families use distinct status codes:

| Protocol | Status 1 | Status 2 | Status 3 |
| --- | --- | --- | --- |
| Geometry, grids, and zones | Invalid input | Domain error (`ZeroDivisionError`) | Runtime error |
| Continuous splines, sigmoid, and LUT | Invalid input | Allocation failure (`MemoryError`) | Numerical or runtime error |

- **Level-set count index**: `geometry.cpp` and `asym_geometry.cpp` build an exact sorted-`|phi|` voxel and exposed-face count index. The cache holds two topology/resolution pairs (32 MiB plus 16 MiB `phi` grid at `N = 128`). Standard symmetric fields batch L/t arrays through the same formulas as scalar queries. Solid conductivity resolves explicit `chi`, then `TPMSHX_CHI_S`, then the native fit on each call.
- **Continuous fields (`zones.axis = "continuous"`)**: accept `x_decision` (`L` controls then `t` controls in mm), `n_ctrl_x`, `n_ctrl_y`, and optional `n_ctrl_z` (3D only). They also accept `symmetric_y`, `spline_order` (1–3), `L_bounds`, and `t_bounds` within `L = 4..8 mm`, `t = 0.3..0.6 mm`. XY controls in 3D extrude along z. Splines sample final physical cell centres without Gaussian smoothing. Continuous fields require symmetric channels (`delta = 0`). Both fluid sides consume full local K/cF arrays in SIMPLE coordinates.
- **Discrete zones (`x`, `y`, `grid`)**: stripe intervals must be finite and cover `[0, 1]` without gaps or overlaps (`1e-9` tolerance). In 2D, stripes and rectangles project raw L/t with transverse cell widths before row D-F prediction. They apply Gaussian smoothing to design fields while keeping thermal geometry unsmoothed. In 3D, XY grid rectangles smooth L and t separately and extrude along z.
- **CO2 model**: `co2_segment2_v1.json` supplies symmetric geometry for both sides when either side is CO2. Only CO2 sides apply fixed factors `K = K0 / 2.5`, `cF = 2.5 * cF0`, and Nu factor `1.28` (including the Nu floor), independently of `df_mode`. Standalone inlet calculations use the same CO2 geometry and drag factors for every name that the fluid registry resolves to `co2`.
- **Prescribed total mass flow**: `preprocess.api.prepare_fixed_mass_flow_case` and `prepare_inlet_mass_capacities` integrate local single-channel porosity times the normalized inlet velocity profile over the physical opening. Preparation multiplies that integral by inlet density, then divides prescribed `mass_flow_kg_s` by that capacity. 2D total-flow inputs require an explicit physical depth in m while keeping per-unit-depth solver units.

## Native preparation, solver, and evaluation stages

### Preparation and inlet queries

`native/preprocess/preparation_case.cpp` owns 2D and 3D case preparation (`_tm1_preparation.prepare_2d_*`, `_tm1_preparation.prepare_3d_*`) and the scalar inlet query (`_tm1_preparation.query_inlet_properties`).
`python/cpp_interface/preparation_host.py` shares unified nanobind callback observers, range-record decoding, and D-F application decoding across 2D and 3D.
`_tm1_preparation.df_experiment_scope` shares experimental D-F layout and HX campaign-domain checks between 2D/3D preparation and static Python preflight.
See [preparation builds](cpp-migration.md#native-preparation-core) and [inlet-property query](native-stages.md#inlet-property-query).

### Full 2D, full 3D, and Quick Design execution

Python binds only the saved-stage lifecycle in `full_2d_stage.py` (solver extension interface 2, `Run2D`), `full_3d_stage.py` (solver extension interface 2, `Run3D`), and `quick_design.py` (solver extension interface 2).
Both full bindings validate and borrow aligned `float64` case arrays through one C++ mesh validator.
They pass unset tolerances as absent so C++ resolves defaults from `model_parameters_v1.json`.
Before native release, `take_result()` copies captured fields, records, execution views, and scalar reports.

- **SIMPLE flow (`Simple2DSolver`, `Simple3DSolver`)**: all fluids use the native F2 monitor (consecutive momentum, fresh-density local/global mass, and zero outlet-backflow checks). Explicit `convergence_mode = "legacy"` is rejected. Momentum faces use continuity's signed mass fluxes; transverse viscous faces use series half-cell resistance. Optional `SolverConfig.simple_velocity_relaxation` in `(0, 1]` defaults to `0.7` (2D) and `0.5` (3D).
- **2D fixed-density Anderson**: full 2D fixed-density sides use `simple_2d_fixed_density_anderson_v1`. Proposals consume one budget step and are accepted only when momentum residual does not increase, both mass gates pass, and outlet backflow is zero.
- **3D return certificate and coarse bootstrap**: 3D closes outlet fluxes after the final density update and retests all four F2 gates. `post_closure` rejects a failed final step. Coarse bootstrap is disabled by default in formal 3D runs; when enabled, `Run3D.take_result()` publishes per-layer shapes, caps, and charged iterations into `diagnostics.coarse_bootstrap_trace`.
- **Internal 3D runtime owners**: `full_3d.cpp` separates `FlowRun`, `ThermalRun`, `TransportProperties`, `RangeRecorder`, and `SidePhysics`. Raw inlet-pressure transport properties are reused per cell only when temperature is unchanged (48 bytes per sampled side and cell).
- **Thermal routes**:

| Route | Implementation and scope |
| --- | --- |
| True enthalpy (T-SOU) | Default `temperature_sou` for any ordered pair containing CO2 or sCO2 in uniform or continuous geometry. Uses guarded HEOS PT updates, `0.6` whole-block Picard damping, and SOU recipe 2 six-sample Anderson proposals. Defaults: 2D `12000` (water) / `5000` (other) iterations; 3D `1500` iterations; `5` sweeps, `omega = 0.2`, `1e-8 K` update gate, `0.001` coupled and equation gates. Air/water sides use integral `h(T)` and CO2/sCO2 sides use HEOS `h(T,P)`. Full 3D runs zero temperature sweeps before each EOS solve. |
| Model enthalpy (model-h) | Air/water integral `h(T)` transport with signed mass faces and minmod SOU on both sides. Both 2D (including symmetric unzoned water/water and Richardson fine level, `shared_fv_model_h_2d_sou_newton_gmres_ilut_v1`) and 3D (`Nz > 1`, `shared_fv_model_h_3d_sou_newton_gmres_ilut_v1`, or `model_h_tface_sou_sou_strict_newton_gmres_ilut_v1` for water/water and asymmetric geometry) use coupled full-field Newton steps (`iteration_unit = "coupled_field_step"`, default `100` steps) with row-equilibrated natural-order FOU-ILUT right-preconditioned restarted GMRES (`m = 30`, cumulative cap `1200` in 2D and `500` in 3D, unscaled true residual `<= 1e-8`) and backtracking line search on the direct `m*h(T_face)` energy balance. Model-h routes ignore old sweep settings (`ltne_max_iter`, `ltne_alpha_T`, `accelerate`, `red_black`, `chunk`, `alpha_*`) and use `model_h_max_iterations` when set. 3D outer 0 water retries use single-step damped handoffs down to `alpha_min = 2^-12`. |
| Strict fullCC temperature | Air/water full 2D and full 3D `Nz = 1` (`model_h_tface_sou_fou_strict_newton_gmres_ilut_v1`) reuse strict 2D coupled Newton-GMRES model-h; full 3D `Nz > 1` (`model_h_tface_sou_sou_strict_newton_gmres_ilut_v1`) reuses strict 3D coupled Newton-GMRES model-h (`<= 1e-7` complete-boundary ledgers). See [shared finite-volume consumers](cpp-migration.md#shared-finite-volume-temperature-consumers). |
| Quick Design | Prescribed-flow LTNE approximation (`quick_design_prepare.cpp`, `quick_design_run.cpp`) with fixed analytical inlet pressure fractions, one const pass or two mean passes, and liquid-water guards after each pass. Plane crossflow uses [coupled GMRES/ILUT field steps](contracts/three_module_v1/quick_design.md#plane-crossflow-temperature-solution). Length search (`solve_Lx`) accepts only cold-start converged feasible candidates. |

- **Result evaluation (`native/postprocess/result_stage.cpp`)**: `python/postprocess/api.py` routes full 2D/3D and Quick Design evaluation, applicability, physical balance, and qualification queries to `_tm1_result.query`. Postprocessing reads only recorded evidence and never reruns a solver.

### Completed execution records

Completed full solves record `metadata.execution_record` (`full_execution_v1`), `input_resolution` (`prepared_input_v1`), `property_sampling` (`full_sampling_v1`), `model_h_iterations` (`model_h_iterations_v1`), and `enthalpy_update_normalization`.
Each record separates each side's flow/heat-transfer resource from its energy relation (`eos_h_TP`, `integral_cp_T`, `capacity_temperature`, or `prescribed_temperature`).
It also keeps thermal state labels separate from post-update final flow state labels.
`enthalpy_update_normalization` scales each fluid's h update by `max(cp_in * abs(dT_in), 1 J/kg)` independently of enthalpy origins.
Historical result files keep their original metadata without rewriting.

<a id="result-qualification-by-route"></a>

## Result qualification by route

Execution completion, solver convergence, metric availability, and optimization eligibility are separate facts.
`run_case` records native convergence; `evaluate` validates whether recorded evidence supports each metric.

| Route | Native convergence and final evidence | Additional consumer requirements |
| --- | --- | --- |
| 2D model-h | SIMPLE, outer coupling, main/fine thermal convergence and energy certificates, Richardson eligibility, and pressure envelope. | Multi-condition batches require both physical-boundary ledgers and main/fine gates. `Q` uses W/m; total-flow studies need an explicit depth. |
| 3D model-h | Final SIMPLE checks, thermal/outer convergence, finite fields, and pressure envelope. Source-free passes require strict energy gates. | Multi-condition batches independently validate `compute_phase2a` global/cell, source, and boundary certificates. |
| 2D/3D true-h | The T-SOU solver uses the run's energy tolerances, temperature update limit in K, and property checks. After a failed final flow update, read `convergence_detail` separately from the thermal evidence. | Each energy ratio in `true_h_balance` (coupled and equation) must be at or below the smaller of its recorded tolerance and `0.001`. The air/water model-h optimizer uses separate checks. |
| Native full-compute CC | Strict model-h on accepted thermal mass faces with integral `h(T_face)` advective and Fourier powers, complete-boundary ratio `<= 1e-7`. | `model_enthalpy_temperature_v1` supports captured heat in W/m (2D) or W (3D). Distinct from product model-h optimizer eligibility. |
| Other temperature and research routes | Route-specific stopping rules, coefficient sampling, and recorded state. | Fixed-coefficient capacity transport and staggered/MAC research do not inherit fullCC integral-h qualification. |
| Quick Design | Explicit prescribed-flow sizing approximation. | Metrics and feasibility checks do not establish a full SIMPLE solve. |

Full 2D and 3D solves require the temperature change in every cell of fluids A and B and the solid
to be less than `solver.outer_tol_K` between consecutive outer iterations. The default is 0.01 K.
The default outer iteration limits are 15 for 2D and 12 for 3D.
In 2D model-h, stable heat and temperature changes trigger nonlinear A/B/solid cell balances.
Each phase's max cell residual normalized by average cell exchange (floor `1 W/m`) must be `<= 1%`.
In source-free 3D model-h, stable changes trigger the strict certificate (`<= 1%` global/cellmax residual and LTNE source imbalance over `max(abs(Q_sA), abs(Q_sB), 1 W)`).
The first 2D water model-h pass yields to flow after at most 250 sweeps and halves the trial interval if water leaves the liquid range; the first 3D water model-h pass runs coupled Newton-GMRES and, if water leaves the liquid range, restores the initial field, halves the step limit down to `2^-12`, and tests single-step damped handoff within the total Newton budget.
Outer field stability cannot end the loop while the last thermal pass is unconverged.
See [capabilities](capabilities.en.md), [model applicability](model-resources.en.md), and [data provenance](data-catalog.en.md) for separate physical scope.

## Physical balance evidence

Full results store physical heat audits under `boundary_fluxes.energy` (`physical_heat_ledger_v1`), `boundary_fluxes.temperature`, and `boundary_fluxes.fine` (2D refined grid).
Records keep signed outward advection and diffusion, source integrals, phase residuals (`RHS - diag * state`), solved-phase flags, and prescribed-B reservoir power in W/m (2D) or W (3D).
`postprocess.api.evaluate_physical_balance` evaluates mass inflow/outflow/divergence, phase residual norms, signed external power, and residual-minus-external-power mismatch without solver or EOS calls.
Missing or cancelled evidence stays unavailable; readers never create a zero balance.

<a id="captured-parameter-limits"></a>

## Captured parameter limits

Prepared cases store original model bounds and inlet samples in `applicability_inputs`; completed full solves store `applicability_evidence_v1`.
Saved 2D and 3D runs copy native applicability groups and required records before release, and combine case notices with run `nu-evidence` warnings into `scope_notes`.
3D air-field scalar observations select at most eight samples per side (original notices, extrema, and last sample) while full raw-array records keep every cell.

`postprocess.api.evaluate_applicability(result)` validates inlet and last local correlation inputs (including `Re` before its floor) without solver or EOS calls:

- For positive original bounds `[L, U]`, the allowed parameter interval is `[0.9 * L, 1.1 * U]`.
- Any sample outside that interval fails the range check (the rule is not a fraction of cells).
- Geometry bounds stay fixed; water HX lower speed `0.10 m/s` permits `0.09 m/s`.
- Missing required evidence returns `unverified`; old files without evidence return `unavailable`.

## Common result verdict

`postprocess.api.evaluate` writes `result_qualification_v1` into `PerformanceResult.qualification`; `evaluate_qualification(result, metrics)` reproduces it from saved evidence.
Execution, convergence (including finite checks on raw main `Ta`/`Tb`/`Ts` and recorded fine temperatures), physical balance, parameter limits, metric availability, and design eligibility have separate states.

A diagnostic T-SOU run can converge with a relaxed energy tolerance. If a ratio exceeds `0.001` but meets its recorded tolerance, its physical energy check is `unverified`.
When all other checks pass, `physical`, `design`, and `optimization` then report `unverified`.
A ratio above its recorded tolerance fails its physical energy check. A failed requirement takes precedence over `unverified`.

The `design` conclusion requires all recorded gates to pass; unresolved joint sCO2 P/T/Pr and wall heating/cooling coverage keeps `model_scope` and `design` as `unverified`.
The separate `optimization` verdict permits sCO2 studies by postponing only that known sCO2 model-scope gap when execution, convergence, physical, parameter, and metric gates pass.
Any recorded calibration transfer flag (`size_transfer`, `port_transfer`, `geometry_extrapolation`, or `transfer_policy`) forces strict `design.eligible = False`, `design.status = "rejected"`, and `optimization.passed = False` in `native/postprocess/result_stage.cpp` with reason `calibration_transfer` and the recorded `transfer_flags`, independent of the numeric gates.
Any recorded D-F velocity-extrapolation flag (`extrapolated`) independently forces strict `design.eligible = False`, `design.status = "rejected"`, and `optimization.passed = False` with reason `speed_extrapolation` and `speed_extrapolation_flags` (without labeling un-transferred rig cases as `calibration_transfer`).
`experimental_validation` stays `not_established`.

## Persistent interfaces and physical state

- **`CaseData`, `FieldResult`, `PerformanceResult`**: arrays crossing stage contracts are detached and immutable; metadata-only updates can share contiguous immutable byte buffers with separate headers. `data_types.metric_spec` enforces metric families, units, and definition versions across JSON, GUI, and multi-condition aggregation.
- **Display contract (`postprocess.result_display`)**: Qt-free module owning field units, axes, 2D display aliases, zone statistics, extrapolation watermark formatting, and `RESULT_FIELD_SPECS` (canonical scalar keys, quantities, phases, symbols, stored/display units, and default colormaps: `coolwarm` for temperature, `viridis` for speed and pressure, and `turbo` for design geometry). Temperature and pressure aliases keep raw cell values; 3D display aliases share immutable buffers. Absolute pressure fields convert from Pa to kPa at the GUI display boundary while ΔP, raw arrays, and export keys stay unchanged.
- **Public thermal and pressure definitions**: full thermal metrics use `native_boundary_v1`. `Q` is `abs(Q_A)` on the main grid, `Q_A`/`Q_B` are signed heat loss, and outlet temperature is mass-flux weighted. 2D Richardson duties stay separate as `Q_richardson_A/B`. Full pressure drop uses `pressure_face_v1` (extrapolated final SIMPLE pressure at physical inlet/outlet faces, weighted by geometric open area).
- **Air inlet-pressure shooting (`native/numerics/pressure_reference.cpp`)**: iterates the outlet-cell anchor with a bounded `P^2` update until physical inlet open-area mean pressure matches `P_in` within `1e-4` relative error. Explicit `p_in_shooting = False` / `TPMSHX_P_IN_SHOOT = 0` is a diagnostic override that cannot establish convergence. Incompressible routes anchor the physical inlet-face open-area mean directly to `P_in`.
- **2D inlet profile (`PartialBCConfig.uniform_inlet_2d`)**: selects geometric overlap without the historical four-cell taper. Desktop fixes this flag to `True`; scripted API configs keep the historical taper when `False`.

<a id="native-3d-continuation"></a>

## Native 2D and 3D continuation

`Full2DRun.advance_step` and `Full3DRun.advance_step` expose inner SIMPLE, thermal, and controller step boundaries using the shared typed archive in `full_run_state.cpp` (native state format 2).
Snapshots cover initial and post-update SIMPLE calls, model-h selections (including 2D Anderson history, 3D ILUT anchor state, and water startup retries), temperature chunks, EOS Picard iterations, and 2D refinement grids.
Restore rebuilds derived matrices and views without repeating charged iterations; it requires the exact same native build, platform, prepared inputs, and numerical controls.

- **CPU thread limit (`RunControl.cpu_threads`)** is an optional runtime limit. The native default uses up to eight logical CPUs. The solver records the limit in `runtime_resources`. The limit can change on restore. It applies to T-SOU EOS evaluation and two-fluid sweeps, 3D staggered wavefront line sweeps, and paired 2D SIMPLE workers. In a full 3D solve with two active sides and a limit of at least two, the driver advances side A and one worker can advance side B. With checkpoints, the driver checks each A boundary before the B boundaries. The driver takes over B at a complete step. An earlier B checkpoint can require a repeat of its completed steps. A checkpoint at or after the transfer uses the live state. An inner SIMPLE progress callback or a limit of one selects serial flow execution.
- **Checkpoints and recovery**: `SolverCheckpoint` (`full_2d_continuation_v1` / `full_3d_continuation_v1`) writes atomically through `python/file_io/solver_checkpoint_io.py`. `applications.execution.recovery` owns run directories, fixed-snapshot hard-link sharing (`file_io.file_snapshot`), `PausedRun` (CLI Ctrl+C exit code 3; GUI 60 s interval), and `failed-result.h5` preservation if postprocessing fails.

### Cooperative cancellation

Full native entry points test cancellation before packing inputs or loading a native library (`run_control.cancellation.CancelledError`).
2D polls each SIMPLE iteration and LTNE chunk (including Richardson); 3D polls each SIMPLE iteration, momentum/pressure sub-step, and LTNE chunk; T-SOU polls each Picard iteration.
Active linear solves or chunks finish before returning; there is no forced thread kill, and cancelled runs never publish results.

### Multi-condition batches and Bayesian optimization

`applications.optimization.multi_condition` evaluates ordered condition batches using `compute_prepared_run` with 60 s checkpoints and `resume_condition_batch` for recovery into a new directory.
The optimizer uses `evaluate_compact_condition_batch`, which returns compact summaries and continues a saved batch in place. It reuses completed members and keeps failed members without running them again.
Before each field is released, `multi_condition.py` saves full `eligibility`, `scope`, `claims`, `df_application`, `df_metadata`, and per-side `drag_sources` records in `batch.json` and in compact `summaries`. Prepared rows that fail during solve retain their prepared `df_application`, resolved inlet speeds, per-side `drag_sources`, failed `eligibility`, and `scope`.
Default `workers = None` selects at most 4 native worker processes with at least 2 CPU slots each.
It splits the total CPU limit, keeps input order, and uses one manager process for pause and cancel.
If a worker exits unexpectedly during a normal parallel solve, the parent records the failed batch and raises `BrokenProcessPool`.
The last complete checkpoints stay available. If the pool rejects a submission, the parent sets the status of that condition to `failed`.
In a new batch, a condition that the parent does not select stays `not_run`.
During in-place continuation, a saved `paused` condition stays `paused` if the parent does not select it.
When a batch uses one worker, as with one CPU slot, the calling process runs one condition at a time without a manager process.
`run_multi_condition_optimization` supports `qLogNEHVI`, `qLogNParEGO`, and `Sobol` to maximize `(heat_gain_percent, -pressure_ratio)` from complete accepted batches.
With `mass_requirements`, it runs `qLogNEI` or `Sobol` for constrained core-mass minimization, including optional per-condition `T_out`/`P_out` limits and `allow_nu_re_extrapolation`.
The batch accepts air/air, water/water, and either air/water order. Side A must have the hotter inlet for the signed `-Q_B` objective. The preparation stage checks the selected drag model and port layout.
A physical or solver rejection sets the condition and candidate status to `failed`. Only failed rows get `failure_kind` (`preparation`, `choked_flow`, `water_state`, `not_converged`, `applicability`, or `other`). Later candidates can run. An archive I/O or file validation error stops the study and raises the error.

Set the study argument `allow_low_re_corners=true` to check final low-Re cells in a full 3D study or Quick Design 3D verification with air or water on each side (shared helper in `python/postprocess/research_admission.py`). The default is false. For each side, sum `abs(h_v * (T_s - T_f) * V)` over cells below the original Re limit (air 400, water 90). Divide by the sum over all cells on that side. Each fraction must be at most `max_low_re_heat_share`. Continuous-field studies (`optimization_v1`) and Quick Design 3D verification default `max_low_re_heat_share` to `0.05`.
Parametric studies (`optimization_parametric_v1`) default `max_low_re_heat_share` to `1.0` and still require explicit `allow_low_re_corners=true`.
On the parametric path, the check also covers final cells in the lower 10% margin band: `[81, 90)` for water and `[360, 400)` for air.
High-Re extrapolations on the same side stay rejected for exploration, including `(16000, 17600]` for air and `(51000, 56100]` for water.
Use the prepared local diameter, cell length, and area density for a continuous field. The check compares the reconstructed Re counts and extrema with the native final `nu_raw` sample and compares every predicted `h_v` with the saved field. Missing evidence, an inlet outside its allowed range, or an upper Re violation (air above 17,600, water above 56,100) rejects this exception.
The batch retains the strict qualification, range checks, and separate low-Re decision under `acceptance.low_re_corners` when it evaluates an exception. Strict design eligibility still comes from `qualification.design.eligible`. The independent mass-study expert switch can accept inlet or high-Re extrapolation in 2D or 3D. Its acceptance alone does not satisfy the low-Re corner check.
In research and optimization mode (`python/postprocess/research_admission.py`), `allow_df_speed_admission=true` admits an inlet speed inside the preparation window (`application_u_mps`) but outside the strict admission gate `[0.9 * L, 1.1 * U]`. It preserves the strict speed rejection reason and adds the note `"no measured data at this speed"`. Preparation still rejects speeds outside `application_u_mps`. `allow_calibration_transfer=true` admits approved size and port transfers for air or water. It also admits cell geometry transfers for water and Gyroid air.
In Quick Design 3D verification (`python/applications/design/verify_3d.py`), formal recommendations require strict `design_eligible` and compliance with all fine-grid constraints.
Shared verification policy lives in `python/postprocess/verification_policy.py` and depends only on postprocess evidence (no `DesignCase`, GUI, or BO imports).
Quick Design compares five metrics under `mode='quick'`: `Q`, `T_out_A`, and `T_out_B` within `fine_metric_tol` (`<= 1%`), and `dP_A` and `dP_B` within `fine_dp_metric_tol` (`<= 2%`, default `0.02`).
Quick Design keeps its original flip reasons, condition-matching behavior, and ignores attached `metric_specs` metadata.
Parametric BO fine-grid checks run under `mode='bo'`.
They compare six metrics: `Q_A`, `-Q_B`, `T_out_A`, and `T_out_B` within `fine_metric_tol` (`<= 1%`, so `max(rel_diff(Q_A), rel_diff(-Q_B)) <= fine_metric_tol`), and `dP_A` and `dP_B` within `fine_dp_metric_tol` (`<= 2%`, default `0.02`).
Callers can tighten either tolerance and cannot exceed `0.01` for `Q` and `T_out` or `0.02` for `dP`.
Parametric BO checks require current 3D native `metric_specs` (`W`, `Pa`, `K`) on both grids and exact condition-set equality.
They also enforce strict 3-axis grid refinement and explicit `worst_margin_norm` sign-flip detection.
Outlet temperature comparisons (`T_out_A` and `T_out_B`) use absolute temperature in K as the relative-difference denominator.
Any constraint flip, eligibility flip, drag-source change, nonfinite metric, or tolerance exceedance rejects the candidate.
Parametric BO also rejects any margin sign flip, extra fine condition, or missing or stale 3D metric definition.
No transfer, extrapolation or research exception flag is permitted for a formal recommendation.
An exploration recommendation is possible only if there is no formal recommendation.
It requires compliance with all fine-grid constraints and research admission.
Quick Design permits low-Re corners up to 5% and speed admission inside `application_u_mps`.
Under the temporary assumption [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.en.md#assump-parametric-low-re-nu), parametric 3D studies (`optimization_parametric_v1`) remove the 5% low-Re heat-share cap on both sides (`max_low_re_heat_share` default `1.0`).
They still compute and record per-side low-Re shares, including lower-margin cells, and keep low-Re points in the exploration track.
The user also permits size and unknown-port transfers for air and water.
Cell geometry transfers are possible for water and Gyroid air with symmetric channels.
For Gyroid air, the HX calibration and rule C cover only `delta_levelset = 0`.
Experimental mode rejects a nonzero offset even within the specimen table. Smooth CFD mode (`cfd_smooth`) remains available.
Any unapproved transfer, extrapolation or rejection prevents a recommendation.
Records and workbooks report air-side and water-side accuracy separately.
They state that water-side heat duty still has no physical validation to 10%.

`python/applications/optimization/parametric_space.py` defines the `parametric_v1` 3D design space.
It supports 2 to 8 active variables across core dimensions, uniform cell geometry inside the CFD domain, and controlled partial-port ratios on symmetric channels (`delta_levelset = 0`).
The recommended default parametric study keeps the outer envelope (`L_dom_m`, `H_dom_m`, `Lz_m`) fixed.
It optimizes the five cell and port variables (`L_cell_mm`, `t_wall_mm`, `w_frac`, `in_ctr_frac`, `out_ctr_frac`).
Variable-envelope optimization (`L_dom_m`, `H_dom_m`, `Lz_m` active) remains available as an advanced option.
In `experimental` mode, `resolve_parametric_drag_basis` queries `_native_df.quick_side_selection` across the cell box without copying ratio or table constants.
It rejects boxes that cross different real drag rules.
In `cfd_smooth` mode, plain `co2` sides resolve their real `CO2-user-fixed` source (`co2-fixed-factors-20261009-v1`), while smooth sides resolve `CFD-smooth-wall` (`water-sco2-cfd-fixed-v2`).
Under [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.en.md#assump-parametric-low-re-nu), the parametric path removes the 5% low-Re heat-share cap (`max_low_re_heat_share` in `[0, 1]`, default `1.0`).
When `allow_low_re_corners = true`, it records per-side low-Re shares with full field, Re, and `h_v` checks, including lower-margin cells (water `[81, 90)`, air `[360, 400)`).
Low-Re points stay in the exploration track and never receive formal eligibility.
High-Re violations, inlet-window violations, and `allow_nu_re_extrapolation=true` remain rejected.
Read-only archive checks still accept PR 4b parametric archives frozen at `max_low_re_heat_share = 0.05`.
`check_analytic_feasibility` runs the ordered Layer 1 pre-screen (`layer1_v1`, recorded under `layer1_prescreen_policy` and ordered `analytic_prescreen.rejection_counts`):
1. `bounds_cell_grid_mass_vol`: checks box bounds, minimum cells per axis, port bounds, minimum physical width, discrete coarse-grid port mask span (`>= 2` cells on both transverse axes), and optional `M_max_kg` and `V_max_m3`.
   It computes dimensionless port ratio keys directly from normalized templates and active variables.
   It distinguishes full discrete mask values from nonzero cell support to detect discrete mask degeneration across distinct port ratios (`check_port_mask_degeneration`).
   For `flags.fixed_port_x_cells`, the check uses the same widths as 3D preparation, and the full mask signature includes the x widths because edges can move while opening fractions stay constant.
   The study record stores `fixed_port_x_cells` only for this grid.
2. `speed`: checks per-side inlet speeds via `prepare_inlet_mass_capacities`.
   On `HX-effective` experimental sides, the speed pre-screen uses `runtime_u_mps` when `allow_df_speed_admission=false` and `application_u_mps` when `allow_df_speed_admission=true`.
3. `l1c_inlet_re`: when `effective_preparation_extrap_allow = false` (matching `three_d/preparation.py`: `config.extrap.allow` or lowercase `TPMSHX_ALLOW_EXTRAP` in `('1', 'true', 'yes')`), rejects any inlet `Re` outside the fluid Nu window (`air`, `water`, `sco2`, `co2`) and any plain `co2` inlet `Pr` outside `co2_correlations` bounds, even when `allow_low_re_corners = true`.
4. `l1a_air_df`: rejects every air side (full-open and partial-port) where native 1D compressible Darcy-Forchheimer (`_native_df.pressure(..., compressible=True, strict=False)` at `T_min = min(T_in_A, T_in_B)` with `scale_F` from `_native_df.quick_side_selection` in `experimental` mode or `1.0` in `cfd_smooth` mode) returns `no_positive_outlet`; non-air sides skip this check.
5. `l1b_rounded`: applies pure deterministic geometry rounding (`python/applications/optimization/parametric_rounding.py`) to `x` and runs Stages 1 through 4 on the rounded design `x_round` (`screen_rounded = true`, including Sobol and studies without fine checks), rejecting zero-grid-step intervals and analytically infeasible rounded designs while keeping BO search continuous.
`python/applications/optimization/parametric_objectives.py` computes `pareto_q_dp` model columns `[U, -R]`.
`R` is the maximum normalized core pressure drop across all conditions and sides.
When every condition provides `Q_min_W`, `U` defaults to the worst-condition ratio `min_c(Q_c / Q_min_c)` with fixed reference point `[0.95, -1.05]`.
When every condition omits `Q_min_W`, `U` is the mean cold-side uptake `-Q_B` in W with fixed reference point `[Q_ref_W, -1.05]` (`Q_ref_W = 0.0` by default).
Mixed `Q_min_W` inputs are rejected.
Observation evaluation reads current native `Q_A` (W), `Q_B` (W), `dP_A` (Pa), `dP_B` (Pa), and `energy_imbalance_rel` (`1`) directly without falling back to unsigned `Q`.
Single-objective `min_mass` (`-core_mass_kg`) and `min_volume` (`-envelope_volume_m3`) modes share the space and require active degrees of freedom.
Core solid mass uses total porosity `epsilon` and native `box_solid_mass` with editable default solid density `7900 kg/m3` (304 stainless steel reference).
Core mass geometry follows native preparation: `co2_correlations` applies only when a side uses plain `co2`, while `sco2`, `air`, and `water` use `tpms_geometry`.
`python/applications/optimization/multi_condition.py` retains prepared `df_application`, per-side drag sources, transfer/extrapolation flags, and inlet range scope on solve-failure rows, and captures full field evidence before releasing completed fields.
When `collect_water_subcooling_margin = true` (keyword-only, default `false` so `optimization_v1` stays unchanged; parametric coarse and fine paths enable it), it extracts per-side water subcooling margins `min_j(T_sat(P_j) - T_j)` from completed converged water fields via two-stage native `paired_state('water_pt')` bracketing (`1 K` coarse sweep up to `647.2 K`, `0.01 K` fine sweep, `bracket_width_K <= 0.01 K`), falling back to `fluid_B.P_in_Pa` when `solve_b = false`.
Unconverged runs skip extraction (`{'A': None, 'B': None}`), and non-boiling water state errors (supercritical pressure or freezing) stay in-band diagnostics (`status = diagnostic_unavailable`).
`python/applications/optimization/parametric_optimizer.py` runs `optimization_parametric_v1` studies independently of `multi_condition_optimizer.py`.
It selects and freezes `n_init` distinct analytically feasible initial designs before any 3D solve.
It runs no separate uniform baseline batch.
Each BO iteration builds a pre-filtered discrete candidate pool from 2,048 global scrambled Sobol points.
When feasible coarse-front anchors exist, it adds 512 truncated-Gaussian local perturbations without boundary clipping.
The filter removes duplicate points (`L_inf <= 1e-6`), points within the locked failure radius `0.02`, and analytically infeasible points.
If too few candidates survive, the pool expands deterministically in up to two rounds to 16,384 global points.
Inactive BO iterations and `no_fittable_channel` iterations use BoTorch `optimize_acqf_discrete` on the surviving pool, and active failure-aware iterations use the guarded two-stage discrete selector (`G-1`, `p_min = 0.70`) directly on the surviving pool with no off-pool fallback.
`qLogNEHVI` maximizes `[U, -R]` through `IdentityMCMultiOutputObjective(outcomes=[0, 1])`.
Under `worst_ratio`, it derives the heat and pressure-drop constraints and appends optional extra constraint columns.
`qLogNEI` minimizes core mass or envelope volume under explicit performance constraints.
Non-analytic failures (`choked_flow`, `water_state`, `not_converged`, `applicability`, `preparation`, `other`) never enter the objective or performance-constraint GP, receive no imputed residuals, and receive no fabricated objective coordinates.
Instead, parametric BO locks the decoupled two-channel failure model (`gp_failure_handling_v1`) on normalized unit inputs (`sobol` locks `failure_model = none`).
Its trigger activates (`trigger_active = true`) when `n_failed >= 1` or when any converged water condition records `margin_min_lo_K < water_subcooling_activate_K = 15.0` (0-failure proactive trigger); if no margin or residual channel is fittable, it records `failure_guard_mode = no_fittable_channel` and leaves acquisition unweighted.
Channel 1 builds active continuous margin channels keyed by `(kind, condition_id, side)` (`water_subcooling` before `low_re_heat_share`), each fitted in an isolated Torch CPU RNG context (`step_seed + 2_000_003 + channel_index`) with a default BoTorch `SingleTaskGP(U_obs, g, outcome_transform=Standardize(m=1))` and evaluated with `observation_noise = true` via `torch.special.log_ndtr(-mu_g / max(std_pred, 1e-12))`:
- `water_subcooling`: active when `>= 2` finite converged observations exist with spread `> 1e-3 K` and (`n_failed >= 1` or `min_margin < 15.0 K`); target `g = T_buf - margin_min_lo_K` with `T_buf = 5.0 K` (never exempts failures from Channel 2).
- `low_re_heat_share`: active only when `n_failed >= 1`, `allow_low_re_corners = true`, `max_low_re_heat_share < 1.0` (dormant at default `1.0`), `>= 2` finite observations, and spread `> 1e-6`; target `g = share - max_low_re_heat_share`.
Channel 2 classifies every failed prefix row against all study conditions: any failed row not fully explained by active `low_re_heat_share` channels (matching unrounded `share > max_low_re_heat_share` and allowed low-Re companion tokens without same-side high-Re `outside the permitted range` or `unapproved_nu_re_extrapolation`) enters the orthogonal residual binary GP (`y_res = 0` vs `1` for all other evaluated rows).
When at least one residual failure exists, Channel 2 fits the locked S4b `SingleTaskGP` (`ConstantMean`, `ScaleKernel(MaternKernel(nu=2.5, ard, GammaPrior(3, 6), GreaterThan(0.15, transform=None, initial_value=0.35)), GammaPrior(2, 0.15))`, `GaussianLikelihood(LogNormalPrior(-4, 1), Interval(1e-4, 0.05, transform=None, initial_value=min(mode, 0.02)))`, `Standardize(m=1)`) in an isolated Torch CPU RNG context (`step_seed + 1_000_003`) and evaluates `torch.special.log_ndtr((mu_res - 0.5) / max(std_res, 1e-12))` with `observation_noise = false`.
The joint usability log-score sums all active margin channels plus the optional residual channel in log space without changing `X_baseline`, the reference point, or the MC sampler; failure-model GP fitting and pool evaluation run in a deterministic 1-thread Torch CPU context (saving and restoring caller thread count) so pending proposal re-verification on resume is invariant to Torch thread count; scores are uncalibrated risk proxies.
Candidate selection uses a fresh single-batch base acquisition instance per iteration and applies the locked `G-1` guard (`p_min = 0.70`, exact float64 `log_p >= math.log(0.70)`): when `k >= q_batch` candidates meet the floor (`floor_active`), sequential greedy selection maximizes `base_acq(X | pending) + log_p` inside the safe subset; when `k < q_batch` (`feasibility_first_fallback`), an explicit sequential greedy loop preserves and restores `X_pending`, picks the safe prefix by `base_acq + log_p`, and fills remaining slots by `(log_p desc, base_acq desc, pool_index asc)`.
Non-finite acquisition or failure-model scores raise `ValueError` before `argmax`, and a margin or residual GP `ModelFittingError` stops the study with `stop_reason = fatal_error`.
Only failed rows carry `failure_kind`.
After `K_fail_stop = 5` consecutive non-analytic failures, the search stops with `stop_reason = consecutive_non_analytic_failures` and never falls back to Sobol.
Fatal I/O, archive, model-fitting, or verification errors set study `status = failed` and `stop_reason = fatal_error`; proposal and model-fitting fatal errors preserve prior completed and failed rows and mark only currently `running` rows as `error`.
Fatal errors do not enter failure counts, exclusion radius checks, usability GP training, Pareto fronts, or consecutive-failure limits.
BO requires at least two distinct usable initial designs.
Fewer than two stops BO with `ref_point = null` and `hypervolume_status = unavailable`.
When all usable designs are infeasible, `coarse_pareto_indices` is empty and `nearest_infeasible_index` records the minimum-violation row.
Design qualification follows the shared verification policy: mixed formal and approved-exploration conditions classify as exploration.
The record reports overall hypervolume and separate formal and exploration hypervolumes on the same frozen reference point.
`optimization_parametric_v1` supports automatic and on-demand single-point fine-grid checks through `python/applications/optimization/parametric_fine_check.py`.
When a request omits `fine_check`, the study runs the coarse search only and records `verification_coverage = none` and `recommendation_track = not_final_checked`.
When a request sets `fine_check.enabled = false`, the study also runs the coarse search only.
In that disabled mode, every completed design stays `pending_fine_check`, `verification_coverage = none`, and `recommendation_track = pending_fine_check` when feasible coarse candidates exist (`none` otherwise).
Paused, cancelled, or running studies with no committed fine checks record `verification_coverage = none` and `recommendation_track = not_final_checked`.

Automatic fine checks follow a formal-first study-wide budget:
1. Allowed limits are `1 <= k_fine <= 3`, `0 <= max_extra_after_flips <= 2`, and `max_fine_checks = k_fine + max_extra_after_flips <= 5`.
2. Deduplicate identical `(U, R)` pairs on the coarse formal front `P(F)` by `(core_mass_kg, envelope_volume_m3, index)`.
3. Select up to `k_fine` deterministic representative points: lowest `R`, highest `U`, and normalized nearest-ideal point (tie-broken by mass, volume, and index).
4. After an automatic flip or physical failure, remove that point, re-rank remaining formal candidates, and check replacements up to `min(k_fine + min(auto_flips, max_extra_after_flips), max_fine_checks)`.
5. Repeated or resumed automatic runs count prior `automatic` checks and `auto_fine_check_deferrals` on disk (`auto_attempted = len(auto fine_checks) + len(auto_fine_check_deferrals)`) and never reset or exceed this study-wide budget; `on_demand` checks are counted separately.
6. Automatic budget moves to the exploration front `P(E)` only after `F` has zero pending points and zero passing points.
7. On water studies, automatic selection applies online coarse-to-fine water bias thresholds and deferral (non-water studies stay unchanged):
   - Start from floor thresholds `b_subcool >= 15.0 K` (`fine_check_water_subcooling_tier_K = 15.0`) and `b_prop >= 6.0 K` (`FINE_CHECK_WATER_PROP_BIAS_FLOOR_K = 6.0`, giving `363.15 - 6.0 = 357.15 K` initial strictness against the `363.15 K` water property upper limit).
   - After each committed fine check with paired coarse and fine water margins, update both thresholds monotonically upward from the observed coarse-to-fine shifts: `b_subcool = max(15.0, max(coarse_margin - fine_margin))` and `b_prop = max(6.0, max(fine_T_max - coarse_T_max))`.
   - Compute the active priority front first (deferred points remain in the dominance pool). Enforce the property headroom ceiling (`363.15 - coarse_T_max >= b_prop`) when preparation forbids water property extrapolation (`effective_preparation_extrap_allow = false`). Split front members into Tier 1 (`min raw_coarse.margin_min_lo_K >= b_subcool` and, when enforced, `363.15 - max raw_coarse.T_max_K >= b_prop`) and Tier 2 (below either threshold, or missing; missing sorts last).
   - Rank Tier-1 representatives over all non-deferred Tier-1 front points including already-passed Tier-1 points, then pick the first unchecked representative.
   - After `rounded_coarse` solves (with `collect_water_subcooling_margin = true`), enforce strict priority: physical failure -> `fine_failed_physical` (+1 flip budget); qualification/metric flip -> `flipped` (+1 flip budget); clean `rounded_coarse` that falls below `b_subcool`, below `b_prop` property headroom when enforced, or has missing water data -> defer the fine solve only if another unchecked non-deferred Tier-1 front member remains AND `auto_attempted + 1 < allowed_total` (the final remaining budget slot always executes the fine solve).
   - Each deferral commits atomically under `.tm1-study.lock` in `auto_fine_check_deferrals` (`fine_checks/deferral_design_{index:04d}_{run_tag}/deferral.json`, recording `tier_threshold_K`, `water_prop_upper_K`, `water_tmax_bias_K`, `raw_coarse_max_tmax_K`, `rounded_coarse_max_tmax_K`, and `bias_source_indices`), bumps `recommendation_revision`, consumes 1 automatic budget slot with 0 extra flip budget, keeps `point_verification_status = pending_fine_check`, leaves the automatic candidate pool permanently across pause/resume, and stays eligible for on-demand `verify_parametric_design`.
   - Automatic selection enters Tier 2 only when 0 Tier-1 points passed fine and 0 unchecked non-deferred Tier-1 points remain. Tier 2 sorts by descending worst predicted headroom (`min(margin - b_subcool, (363.15 - T_max) - b_prop)` when the property ceiling applies, else `margin - b_subcool`), missing last, then PR 4c tie-breaks.

| Field | States and rules |
| --- | --- |
| `point_verification_status` | `pending_fine_check`, `passed_formal`, `passed_exploration`, `flipped`, `fine_failed_physical`, or `fine_missing_or_corrupt` (aborts verification with an error). |
| `verification_coverage` | `none` (no fine check ran), `partial` (at least one fine check ran and the current priority pool still has pending points), or `complete` (otherwise). |
| `recommendation_track` | `formal` (at least one formal design passed), `exploration` (`F` has zero pending and zero passing points, and at least one exploration design passed), `not_final_checked` or `pending_fine_check` (priority candidates remain unchecked), or `none` (no eligible candidates remain). |

The study persists four separate index sets: `coarse_pareto_indices`, `formal_coarse_pareto_indices`, `verified_pareto_indices` (checked subset only, not all designs), and `recommended_indices`.

Fine-grid checks run only on completed studies (`status = completed`).
Standalone checks run as cancelable worker jobs (`optimization.fine_check`).
Standalone checks do not support pause.
All writers to `optimization.json` share one exclusive study lock (`.tm1-study.lock`).
Each fine check solves in an isolated staging directory with a unique attempt name.
Before any automatic budget write, the lock holder checks the requested budget.
It rejects any budget smaller than the count of recorded automatic checks.
Before commit, the writer audits all coarse batches, existing fine checks, and staged files on disk.
Each case audit checks the saved `CaseData` config, physical flows (`rtol = 1e-12, atol = 0`), and `results.h5` header identity.
Inside the lock, the writer checks `expected_revision` (in both `single` and `auto`), config consistency, and cancellation.
Then it replaces `optimization.json` atomically.
If `optimization.json` fails to write, the writer deletes the uncommitted attempt directory.
When `output_dir` is set, the runner copies `study_dir` read-only into a sibling staging directory.
That copy does not lock `study_dir`.
The runner verifies snapshot consistency before it moves the staging directory to `output_dir` on final success.
Built-in automatic fine checks run at the end of `optimization.study`, `optimization.resume`, and `optimization.repeat` (`stage = fine_check`).
They honor cancel and pause at safe point and batch boundaries.
A pause during a built-in fine batch saves the checkpoint path as the study `optimization.json`.
Committed fine checks stay on disk, and `optimization.resume` continues within the remaining automatic budget.
An optimistic revision conflict during built-in fine checks stops that pass without marking the completed study failed.
The study finalizer updates only its own lifecycle fields under the study lock.
It never overwrites a newer recommendation.

Before a fine check solves a selected design, it rounds manufacturable dimensions while the BO box stays continuous:
1. Round active outer dimensions (`L_dom_m`, `H_dom_m`, `Lz_m`) to `1 mm` (`0.001 m`) with exact decimal half-up rounding.
   Round `L_cell_mm` to `0.1 mm` and `t_wall_mm` to `0.05 mm` with exact decimal half-up rounding.
2. On every local (non-`full_open`) port, round both physical port edges to `1 mm` on the rounded transverse span.
   This rule applies to fixed-envelope and variable-envelope modes.
   Each rounded port width is an integer millimeter, and each port center lies on a `0.5 mm` step.
   `full_open` studies perform no port rounding.
3. First, round each physical port edge to `1 mm` independently with decimal half-up rounding.
   If that result leaves the BO box (or breaks equal width on paired ports), select the nearest in-box integer edge pair.
   If no integer edge pair fits inside the BO box, reject the design analytically.
4. Run `check_analytic_feasibility` on the rounded geometry and rounded port template.
   If an analytic check fails, mark the point `flipped` (`rounding_analytic_reject`) and skip all solves.
5. Solve the rounded design on the coarse grid first.
   If the rounded coarse batch fails physically or flips constraints, eligibility tier, or drag basis, record that result.
   Then skip the fine solve.
6. Otherwise solve the same rounded geometry on the fine grid.
   Compare rounded coarse against rounded fine under the split metric gate (`fine_metric_tol <= 1%` for `Q_A`, `-Q_B`, `T_out_A`, and `T_out_B`; `fine_dp_metric_tol <= 2%` for `dP_A` and `dP_B`).
   Recommend the rounded design, and record raw and rounded values with `delta_U` and `delta_R`.

Fine checks enforce the study's saved research policy (`max_low_re_heat_share` in `[0, 1]`).
The parametric default is `1.0` under [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.en.md#assump-parametric-low-re-nu).
PR 4b archives keep frozen `0.05`.
Fine checks keep `allow_nu_re_extrapolation = false`, high-Re rejection, inlet-window checks, and physical conservation checks.
Low-Re designs stay in the exploration track and never enter the formal track.
Fine-check evidence and exports record per-side low-Re heat shares on both grids.
Results that use much low-Re heat transfer depend on [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.en.md#assump-parametric-low-re-nu) (fixed-envelope runs had water low-Re shares up to 61%).
`optimization.load_design` audits disk evidence and loads one parametric design for an explicit `condition_id` and `grid` (`coarse` or `fine`).
It loads the verified rounded geometry on `fine`, and on `coarse` when a completed rounded coarse batch exists.
It fills all archived geometry, port, grid, fluid, and solver fields.
It clears stale fields (`zones`, `fixed_port_x_cells`, `mass_flow_kg_s`) and checks both mass flows (`rtol = 1e-12, atol = 0`).
`pareto_io.export_pareto_data` requires `study_dir` for `optimization_parametric_v1`.
It reads the current on-disk `optimization.json`, audits all disk evidence, and refuses stale or mismatched report objects.
It derives per-condition export values directly from audited disk evidence.
Legacy `optimization_v1` export calls remain unchanged.
Both `pareto_io.export_pareto_data` and `records.read_record` keep verification, rounding, per-side low-Re share, and recommendation labels.
`records.read_record` reopens fatal-error (`status = failed`, `stop_reason = fatal_error`) diagnostics cleanly.
It excludes `status = error` rows from recommendations.
Exports report raw, rounded-coarse, and fine mass, volume, and objectives.
The XLSX `recommended` sheet shows rounded fine values directly.
Exports never invent coordinates for failed designs.
Coarse-grid parametric batches omit mid-solve solver checkpoints (`checkpoint.h5`).
Pause checks run at condition and design boundaries, and cancellation is checked through `cancel_check` callbacks.
On recovery, an interrupted coarse batch reruns its unfinished condition from the start.
`optimization_v1` batches and fine checks keep mid-solve checkpoints.
Standalone runs follow their configured checkpoint interval.
Quick calls `run_case` directly.
`resume_parametric_optimization` writes to a new directory outside the source study.
It rejects tampered policy switches, locked failure-policy or `failure_model` or `layer1_prescreen_policy` changes, missing or inconsistent proposal failure diagnostics, pending active BO proposals whose coordinates disagree with the reconstructed discrete pool or failure-model guard scores, invalid pending proposals, mismatched batch evidence, pre-4d archives, and fatal-error archives before copying or evaluating.
`repeat_parametric_optimization` reads standalone `optimization-input.json` (which must carry `failure_model` and `layer1_prescreen_policy` and does not read an adjacent `optimization.json`), writes to a new directory, and rejects tampered policy switches or pre-4d inputs.
`validate_completed_parametric_archive` performs read-only scalar and JSON archive validation without Torch, verifying terminal stop-reason evidence, `layer1_prescreen_policy`, `auto_fine_check_deferrals`, `analytic_prescreen` stage counts, per-row `water_subcooling_margin` against `batch.json`, and recomputed counts, fronts, and hypervolumes from `history` (invoking full `audit_fine_check_evidence` whenever `fine_checks` or `auto_fine_check_deferrals` are present). Full on-disk evidence auditing across every coarse/fine `results.h5` header (including missing-`.h5` rejection) is owned by `audit_fine_check_evidence(..., strict=True)`. Only explicit `allow_pre_4d_archive=True` accepts uniform pre-4d completed archives read-only (using legacy raw screening; mixed shapes and retired `gp_usability_v1`/`gp_margin_usability_v2` records are always rejected, and `resume`/`repeat` never enable it).

`resume_multi_condition_optimization` copies the archive to a new directory and validates `optimization-input.json`, Sobol sequences, and saved proposals before continuing.
Each nTop scalar point map has four numeric columns (`X,Y,Z,S`) and no header.
Coordinates and the scalar value use mm. XY maps use Z = 0 mm. XYZ maps use the sampled Z.
The export writes up to 17 significant digits (`%.17g`), with x varying fastest, then y and z.
The combined geometry table and the original control table retain their named XY or XYZ columns.

<a id="ui-structure"></a>

## UI structure

- **User storage and startup**: `python/applications/gui/controllers/user_storage.py` stores preferences, sessions, and history in platform user directories through atomic temp-file replacement. `python/applications/gui/main.py` configures writable caches before it imports Matplotlib. Existing sessions restore full input snapshots; Shanghai defaults apply only to new workspaces.
- **Preflight and retired settings**: Compute captures one `ComputeConfig` before grid preflight, speed advice, 3D size confirmation, and worker launch. [preflight_config](../python/preprocess/preflight.py) uses the captured ports and shares the [grid constructors](../python/physical_models/grid.py) with preparation. It adds geometry findings to the grid report. The single-run dialog shows errors and asks for confirmation of warnings. Retired `wall_refine_3d` (extra six-wall layers) is rejected when enabled for new preparation; `ComputeConfig.from_dict(..., prepared_grid=True)` supports replay, continuation, and geometry export ([retirement record](history/README.en.md#six-wall-grid-retirement)). Saved polygon presets are rejected.
- **Preset and partial import**: Copy-as-Python, reproducible links, saved-input menus, and drag-and-drop share one preset decoder. Unwrapped `line_edits` and legacy flat configs merge only supplied fields into the captured current inputs before cross-field validation.
- **Workbench modules**: `builders_canvas.py` assembles the workbench, `workbench.py` owns tab routing, and `panel_vis_3d.py` (with `volume_toolbar.py` and `volume_overlays.py`) owns PyVista 3D rendering (cell centres plus boundary points, outer-surface default, three orthogonal slices, ray-cast volume opacity, floating colorbar and port chips, and one composited capture used by `result_export.py` for Copy and Save). `background_tasks.py` prepares 3D modules in one workbench-owned QThread while keeping widget, Matplotlib, and OpenGL work on the GUI thread. `field_factory.py` owns value labels, `fmt.py` formats qualification reasons, and `typography.py` selects native Qt and publication Matplotlib/VTK fonts.
- **Result cache and exports**: `ResultCache` owns one published `ComputeResult` for the active dimension; failed or cancelled runs keep the prior accepted result. 3D NPZ exports write temperatures (K), velocity components/magnitudes (m/s), display pressures `P_fA`/`P_fB` (Pa), `L_mm`/`t_mm` (mm), `dx`/`dy`/`dz` (m), and legacy `vmag`/`P_kPa` aliases.
- **Resumable validation CLI**: `development.validation.cases.validate_sco2_exp_q` freezes selected members and publishes `partial.csv` and `state.json` atomically after each member. It supports `--resume-run` on identical validated inputs and exits 130 on cancellation.

## Physical invariants

Change these constraints only as an explicit physical-model revision with direct validation:

1. **Compressible air**: air uses the ideal-gas density path; never use a constant-density or isothermal shortcut.
2. **Porosity is split one time**: symmetric callers pass full porosity and the solver forms half-porosity streams. For nonzero `delta_levelset`, `native/preprocess/preparation_case.cpp` computes `eps_A` and `eps_B` summing to full porosity; kernels do not halve them again. Effective fluid conductivity is `K_ff_i = eps_i * k_i` (`eps_total/2 * k_i` when symmetric; offset factor `2 * split_i` applies once).
3. **Mass-flux inlet**: compressible air uses the mass-flux inlet in 2D and 3D; solver velocities are interstitial, not superficial.
4. **Darcy-Forchheimer ownership**: `physical_models.df_surrogate.predict.predict_K_cF()` is the pure geometry baseline (bilinear interpolation on `4..8 mm` by `0.3..0.6 mm` from water+sCO2 CFD, independent of Re or fluid). Production exposes only **CFD smooth-wall** (generic default) and **Experiment calibration** (one fixed reviewed factor per side applied before SIMPLE). Retired `gamma_df` and `rbf` modes raise an error ([legacy models](history/legacy-models.md)).
5. **Nusselt ownership**: full runs evaluate Nu in [fluid_nusselt_ratio](../native/numerics/fluid_properties.cpp#L171) and [nu_point](../native/numerics/fluid_properties.cpp#L301), wrapped by [nu_correlations.py](../python/physical_models/nu_correlations.py). `python/model_configs/sco2_effective_nu.json` (`sco2_effective_nu_config()`) is the only sCO2 effective-Nu resource (`alpha_D`/`alpha_G` as total `Ceff` applied once before the Nu floor; see [model resources](model-resources.en.md#sco2-有效-nu-系数)). The [2D](../native/solver/full_2d.cpp#L539) and [3D](../native/solver/full_3d.cpp#L877) solvers compute local Re and Nu from cell-centered pore velocity magnitude `sqrt(uc^2 + vc^2 [+ wc^2])`.
6. **Compressible envelope**: `python/physical_models/envelope.py` rejects nonfinite states, pressure `<= 1000 Pa`, and `Mach >= 1`. Positive subsonic fields must also satisfy the inlet-pressure gate to converge.
7. **Pressure reference**: on ideal-gas sides, `P_ref_abs` anchors outlet cells and local absolute pressure is `P_ref_abs + P`. Use geometric open-area means at physical port faces for inlet-pressure correction and diagnostics.
8. **Units**: prepared contracts use K, Pa, and m; closures expecting mm receive explicit boundary conversions without changing persisted SI fields.
9. **Port boundary**: 2D supports `±x`/`±y` and 3D adds `±z`. Non-opening exterior faces are stationary no-slip walls with half-cell viscous wall flux (including `z±` in 3D). Primary and staggered opening fractions come directly from raw rectangle overlap on the actual grid.
10. **True-enthalpy ownership**: any pair containing CO2 or sCO2 uses conservative T-SOU with signed staggered face mass fluxes and boundary enthalpy duties. Each sCO2 side uses **280–700 K, 7.9–16 MPa absolute** at inlets and local states. The off-by-default `TPMSHX_SCO2_COMPRESSIBLE` research switch updates local-pressure properties only on the 3D A side and does not qualify a two-sided compressible model.
11. **Current TM1 limit**: CO2 and sCO2 reject discrete zones and nonzero `delta_levelset`; symmetric continuous fields are supported. For `Nz > 1`, end cells impose `T_in` at open inlet faces with half-cell conduction and zero gradient at outlets.
12. **Experiment-correction applicability**: Air specimen calibration covers `L = 6..8 mm`, `t = 0.3..0.5 mm`. Diamond air outside this table requires `7/0.6 mm`. Gyroid air HX designs use the clamped specimen table times the HX/specimen ratio. See [ASSUMP-AIR-SF-GEOM-TRANSFER](model-resources.en.md#assump-air-sf-geom-transfer). Each cell geometry other than `7/0.6 mm` sets `geometry_extrapolation` for Gyroid air. HX-effective mode (`delta = 0`, fixed `K = K0`) uses frozen `sF` values from `preparation_df_v1.json`: sCO2 `6.313005350332494` (D) / `7.608907691857889` (G), water `4.892779870412083` (D, 6.84% RMSRE) / `4.198913430360186` (G, 0.93% RMSRE, `u >= 0.10 m/s` fit), and air `1.8024228153853061` (D) / `2.8475190` (G, `shanghai-air-straight-3d-20260401-v2`, runtime calibration window `8.009702850800005..22.44565081891314 m/s`). sCO2 HX stays restricted to `7/0.6 mm` and `0.182 x 0.042 x 0.042 m`. Air and water `7/0.6 mm` HX factors transfer to any core size and to custom or unknown port layouts with separate `size_transfer` and `port_transfer` flags and the note `"core drag only, no manifold loss, no physical validation at this size or port layout"`. Water non-`7/0.6 mm` Gyroid or Diamond geometries transfer that topology's water HX factor with `geometry_extrapolation = True` and the note `"geometry transfer of drag calibration (water, single geometry source)"`. Approved application windows (`hx_application_velocity_bounds()`, D/G, m/s): water `0.0139648..0.254055` / `0.0162341..0.225876`; air `3.88324..22.7599` / `3.91282..24.5492`; sCO2 `0.434925..2.53961` / `0.381408..2.47046`. The runtime calibration and application windows use an absolute tolerance of 1e-12 m/s at both ends. An inlet speed outside the runtime calibration window by more than this tolerance gives an extrapolation notice. See [model resources](model-resources.en.md).

## Local data

Raw experiment and CFD data live outside Git under `data/raw_data/`:

```text
data/raw_data/
├── experiments/{air,water_air,sco2}/
├── cfd/
│   ├── water/
│   └── sco2/{Diamond,Gyroid}/
├── archive/{co2,water_air,sco2}/
└── plans/water/
```

Do not rename dataset directories or workbooks without updating their loader registry and caller tests together.
See the [data catalog](data-catalog.en.md) for filename mappings and water pressure conventions.
