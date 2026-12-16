# Quick-design mode in the current v1 draft

[中文](quick_design.zh-CN.md) | [English](quick_design.md)

Mode: `metadata.mode=quick_design`, composite model
`plug_ltne_analytic_dp_v1`. Version 0.2 executes capability `quick_design_v1` with C++ only.
New results record `FieldResult.backend_id=cpp`. Historical results retain their original
`python` or `cpp` identifier and remain readable.
This is the existing prescribed-velocity LTNE sizing approximation with analytical
inlet-state D-F pressure loss. It does not run SIMPLE. The original sCO2
representative-Pr caveat stays part of the emitted source warnings.

## Prepared input

`preprocess.api.prepare_quick_design` accepts an existing DesignCase plus
geometry and sizing options. It calls `_tm1_preparation.prepare_quick_design` and copies its owned fields into CaseData.
C++ owns the numerical sequence and the shared scalar geometry and EOS caches. Python applies the object protocols, reports warnings and records the snapshot in order.
`config_snapshot` records the original DesignCase and is not used by execution.
The saved schema, units and ModelRef versions stay unchanged.

Quick defaults come from `python/model_configs/model_parameters_v1.json` through the Python loader and generated C++ constants.
The separate `_tm1_preparation.quick_pressure_fractions` query serves sizing without creating a thermal grid or design-field arrays.
It keeps its narrower validation sequence. Every non-`cross` arrangement uses counterflow sections in that query only.
This behavior does not expand the accepted labels of complete preparation or the supported fluids of execution.
The prepared data has:

- Physical `grid`: dimension 3, x/y/z axes, widths and cumulative edges in m.
  Crossflow uses 60 × 40 × 1 cells. Counterflow uses 60 × 1 × 2 cells.
  Both routes retain the physical height and report total heat duty in W.
- `design_fields`: uniform full porosity `eps`, one-side `eps_A=eps/2`, and
  effective solid conductivity `K_ss` in W/(m K), each on the prepared grid.
  Nonuniform or unconsumed fields are rejected in this mode.
- `parameters.operating_point`: fluid identifiers, inlet T in K, absolute P
  in Pa and prescribed mass rates in kg/s for the hot/cold streams.
- Geometry: `L_cell_m`, `t_wall_m`, `Lx`, `s`, `height`, `D_h` in m.
  `A_0` in 1/m and `k_s` in W/(m K). The existing geometry resolution is 128.
- `controls` stores the direction, maximum iterations and heat-duty tolerance.
  Plane crossflow defaults to 8000 field steps per property pass and a relative duty tolerance of 1e-4.
  The saved alpha (0.7) and chunk (100) identify the prepared input. The coupled method selects
  a step length and checks every step. Counterflow uses alpha 0.3 and 20000 sweeps.
  It resolves saved `qtol=None` and `chunk=None` at execution. The requested thermal `tol` is separate.
- `initial_fields`: absent or three finite cell temperature arrays in K.
  Copies cross the contract boundary. The receiving solve uses their values.
- `df_options`: the resolved `method` (`cfd_full_core_3cell_fixed_v2`) only. It takes precedence over the receiving-process environment without process-global replay. Former override and residual-correction flags are retired.
- `df_mode` and `drag_basis` (top-level `parameters` fields, present only when `df_mode="experimental"` is requested): Quick Design reads `preparation_df_v1.json` through the native selector without copied constants. It scales only the inertial coefficient `cF`, leaving `K0` and `Nu` unchanged. Sizing (`quick_pressure_fractions`) and final forward (`prepare_quick_design`) apply the same factor under the 3D selection rules. The rules include air and water size and port transfers and the `application_u_mps` speed window. Water and Gyroid air also permit cell geometry transfers. Gyroid air uses one HX basis throughout refinement under [ASSUMP-AIR-SF-GEOM-TRANSFER](../../model-resources.en.md#assump-air-sf-geom-transfer). If an inlet speed falls outside `application_u_mps`, Quick Design rejects that candidate with `quick.df_velocity_window`. It never switches that rejected candidate to `cfd_smooth`. Each candidate's persisted `drag_basis` records its own per-side `scale_F` and `geometry_transfer`. Quick Design stays on `cfd_smooth` for the whole study and records the reason if candidates would mix drag bases. It also stays smooth if the study includes sCO2, CO2, or Diamond air geometries outside `6..8 mm / 0.3..0.5 mm` and `7/0.6 mm`. Continuous refinement (`refine=True`) inherits the resolved study drag basis and bounds. Screening and 3D verification must use the same drag basis in both directions. CLI, protocol, and saved-record entry points reject mismatched `cfd_smooth` and `experimental` pairs.
- `inlet_pressure_fractions`: prepared A/B analytical dP/P_in, dimensionless,
  finite and nonnegative. The producer evaluates the existing inlet-state D-F
  calculation with `df_options`. Execution cannot start calibration or reload
  training data. These fixed values must be prepared again when changing inlet
  conditions or geometry. Older intermediate Cases lacking them are rejected.
- `prop_model`: const (one inlet-property pass) or mean (one additional pass
  evaluated at inlet/outlet mean temperatures). Runtime property evaluation is
  part of the model's execution. No geometry or grid is rebuilt at execution.

In both property modes, the water Nu correlation uses Pr at **320 K / 0.2 MPa**. The mean pass updates rho, mu, k and cp at each stream's mean temperature and
original inlet pressure. Re and volumetric heat transfer change accordingly,
but Nu's representative water Pr does not. Each pass uses spatially uniform
properties. Mean is a two-pass approximation, not a locally varying or
iteratively converged property field. Result `metadata.properties.Pr` describes
the actual pass property state, not the representative Pr used by water Nu.

The separate sCO2 Nu convention stays 480 K / 9 MPa. These conventions do not
show experimental accuracy or extend the fluid/correlation validity limits.

The Quick Design ModelRef `v2-5f1cafb` identifies the composite closure. Each fluid has its own ModelRef.
The stage rejects unknown model versions and mismatched fluid identities.
A saved Case uses the current solution method when you run it again. A saved FieldResult retains
the algorithm, settings and results recorded by its solver.

### Plane crossflow temperature solution

For Quick crossflow with `nz=1`, one step updates both fluid temperatures and the solid temperature together.
The pass uses the current minmod face slopes and solves the linear correction with restarted GMRES and ILUT.
It recomputes the relative residual of the original linear equations, `‖r − JΔT‖₂ / ‖r‖₂`.
Each nonzero right-hand side must meet 1e-8 within 120 Krylov steps in total, including residual corrections.
A zero right-hand side gives a zero increment.
The field step starts at full length and halves until the finite-volume energy defect decreases or the update is zero.
A failed linear correction or a failed step search raises the numerical error `numeric.floating_point`.

Each property pass has its own field-step budget. After two or more steps a pass can converge if all three conditions hold.

- The change in cold-side heat duty divided by `max(|Q_B|, |previous Q_B|, 1)` is below the requested relative tolerance.
- The maximum cell temperature change across all three fields is below 0.01 K. The pass reports this change as `residual` in K.
- The independent finite-volume equations have a complete boundary. The largest of the three phase sums of absolute cell defects
  and the absolute boundary energy defect, divided by `max(|Q_A|, |Q_B|, 1)`, is at most 1e-7.

The last property pass sets the result status. A completed solve that exhausts its final pass returns its fields
and `quick.thermal_budget`. CLI `solve` saves the result and exits with 2. It exits with 0 for a converged solve.
The desktop Quick table shows each case's convergence. A completed `quick_design.search` worker job reports
`completed` with an empty summary. Its candidate record carries the status and any rejection.
The final cold solve must still pass the water, convergence and design qualification checks.
The result identifies `quick_fv_cc2d_tminmod_newton_gmres_ilut_v1` and `iteration_unit=coupled_field_step`.
In `metadata.effective_settings.execution.passes`, each pass records its Krylov steps and ILUT factorizations.

## Native result and independent evaluation

Execution passes saved CaseData to `_tm1_solver.run_quick` without new preparation.
The stage returns owned fields and their unit/state declarations. The host
copies them before release. It keeps the original grid, `K_ss` and `eps` dtypes,
mass rates and inlet-temperature scalars in FieldResult.
Preparation and metrics use native stages. Preparation uses fixed named host operations; metric evaluation uses `float64` operands and fixed `RuntimeWarning` diagnostics.

Temperature, prescribed velocity, fluid/solid conductivity, volumetric coupling
and porosity fields have explicit units, x/y/z cell placement and final-pass
state metadata. `boundary_fluxes.A/B` keep prescribed mass rates (kg/s), inlet
T (K), pass cp (J/(kg K)), density (kg/m3) and velocity (m/s). The original
outlet arithmetic mean over the applicable full face is kept.
`pressure_evidence` contains inlet/outlet absolute pressure states from the
analytical D-F solve, its model identity and the existing choked-pressure
rescue flag. These are analytical boundary states, not a fabricated pressure
PDE field. All resolved model inputs stay in result metadata.

The independent postprocessor computes hot/cold duty from prescribed mass
rate × final-pass cp × native outlet/inlet temperature difference. Q means
hot-side heat release in W. It subtracts the analytical boundary pressure
states for dP in Pa and computes Re from recorded properties/velocity/geometry. The design application divides dP by each original absolute inlet pressure to
keep its fraction output. No model/EOS/solver call is needed offline. The energy comparison is |Q_hot−Q_cold| / max(|Q_hot|, |Q_cold|, 1e-30).

ForwardResult carries this diagnostic's value, status and reason separately
from the required forward metrics. Final per-case records, the GUI diagnostic
tab and Excel keep both duties and the diagnostic, including cases that
fail final acceptance. Missing diagnostics stay unavailable, not zero. This
display does not add an energy-balance acceptance threshold or change sizing
feasibility. Numerical convergence and physical validation stay separate. Mass and full boundary mass-imbalance metrics are explicitly unsupported here.

Execution/convergence, each pass's native info and unestablished physical
validation stay separate. A finite metric from an unconverged completed solve
stays available with that original run status. ForwardResult adds run_status
and warnings. Sizing's final per-case records and report keep them. Source
messages also enter any active legacy warning scope.

They are returned as data
rather than emitted again for each intermediate standalone search evaluation. Nonfinite thermal returns still raise before outlet/duty/pressure reporting.

## Native decisions and candidate records

The native stage owns the decisions of a saved Quick case. It does a check of the saved closure and fluid ModelRefs,
of the flow direction against the arrangement and of the number of completed passes.
It decides the convergence of each pass. If the last pass stops before convergence, it gives the
`quick.thermal_budget` notice with the stop, the pass and the iteration count.
The host keeps the type and size checks of the saved values. It packs a flow direction only if uint32 holds the value without loss.
A 0-d numeric value that equals 1 or 2 without loss is a valid scalar.
It packs a ModelRef name, version or fluid value only if the value is text.
For a value of a different type, the host gives the error that the native check gives for that field.
It also rejects a saved case without ModelRefs, because the native stage uses its installed models when the model count is zero.

If one saved case has two errors, the host structure and type checks come first.
Then the native stage does a check of the ModelRefs in their order: the closure, then the hot fluid, then the cold fluid.
This order is a coordinator-approved change in version 0.2.
Single structure, scalar ModelRef, and direction-mismatch errors keep their exception type and message.
A malformed saved `dirB` (also a numeric array with one or more dimensions) fails and never becomes a valid direction.
Its exact exception type and text are not a contract.

Sizing gives each rejected candidate reason a record `{code, message, details}` from the shared diagnostic catalog.
`Design.code` is the code of the first record, or `None` for a feasible design.
`Design.details` is the ordered tuple of all records. The original `Design.reason` text does not change.
Each final condition row adds `acceptance_records` in the order of `acceptance_reasons`.
It also adds `warning_records`: all typed warning records of the final forward run, in source order.
One warning text can have more than one record, for example one record for each side and pass.
Each record has `details.condition_id` when it applies to one condition.
The records are plain dictionaries and tuples. They cross the loky process boundary and encode as strict JSON.
The worker route `quick_design.search` saves these records unchanged in the candidate record `quick_design.json`
(format `quick_design_record_v1`, see the [protocol guide](../../protocol.md#routes-and-stop-requests)).
Its reader gives the same codes, records, float values and warning order.

A parallel search shares the CPU budget B of the run (`RunControl.native_cpu_threads`). It uses
W = min(requested processes, B, candidates) loky processes. The `RunControl` of each candidate in a process gets
the budget B // W, so the budgets of all processes together are at most B. A serial search gives each candidate
the budget B. The Quick Design native call does not take a thread count. Thus the budget limits the number of
processes and does not set the number of native threads in a candidate.

### Two-phase fixed-cell sizing search

`sizing.size_fixed_cell` searches the allowed width interval `[a, s_hi]` in two phases.

- **Phase 1 (analytical pressure-bound certificate)**: Phase 1 runs only inside an input-only gated range: every raw fluid label is in the native Quick list (`air`, `water`, `sco2`); `prop_model == "mean"` does not include `sco2` on any side; every air inlet temperature is inside the fitted `cp` range (250–1000 K from `model_parameters_v1.json`); `cross` arrangement uses the validated default solid conductivity `k_s` (`16 W/(m·K)` from `quick_design.k_s` in `python/model_configs/model_parameters_v1.json`); and every condition side has upper-bound inlet Reynolds number `Re_max = m_dot * D_h / (eps_A * A_min * mu_in)` at the smallest allowed frontal area `A_min` at or above that fluid's Nu fit lower bound (air 400, water 90, sCO2 2600 from `model_parameters_v1.json`). Outside this range, Phase 1 is skipped directly to Phase 2. Inside this range, golden-section search over `[a, s_hi]` plus the upper endpoint `s_hi` minimizes the analytical pressure-bound volume `V_dp(s) = V(s, Lx_dp(s))`, where `Lx_dp(s)` is the shortest length at least `lo_lx` that meets both inlet pressure limits for all conditions. If a feasible candidate `(s_dp, Lx_dp)` exists, Phase 1 checks final acceptance at `(s_dp, Lx_dp)` starting with the dominant cooling condition `cool_gov` and then the remaining conditions in input order, stopping on the first acceptance failure or `QuickDesignWaterFieldError` (without building grid-point rejection records). If all conditions pass, Phase 1 assembles `percase` in the original condition order and returns that `Design` directly without thermal search trials.
- **Phase 2 (full thermal span search)**: If Phase 1 is skipped by an input gate, finds no analytical candidate, encounters a calculation error in an analytical pressure probe, fails final acceptance on any condition, or meets `QuickDesignWaterFieldError`, Phase 2 runs the full thermal span search and all-condition bracket, then runs a fresh `_finalize` at the selected `(s_star, Lx_star)`.
- **Geometry contract**: Phase 1 tests `(s_dp, Lx_dp)` directly without the thermal-root margin `TOL` (`1e-4 m`). When `(s_dp, Lx_dp)` already meets the thermal target, Phase 1 can return a slightly shorter feasible length and smaller volume than a thermal-first search (for example, the 68.6 kW cross-flow air rectangular case).
- **Warnings and progress callbacks**: When Phase 1 certifies, intermediate thermal search trials do not run. Thus an active outer `warning_scope` receives no search-trial records, `RunControl.progress` receives only the finalization callbacks, and search-phase analytical pressure-limit notices are not replayed into the caller scope or standalone warning registry. Phase 1 analytical probes and inlet viscosity gates run under a thread-local `warning_scope` and `np.errstate(all='ignore')` without changing Python's warning filters or capturing warnings from other threads, so extra probes do not add warnings, mutate process-level warning registries, or change underflow warning counts under `always`, `default`, `once`, or `module`. Final per-case `warnings` and `warning_records` on the returned `Design` stay isolated in each condition's own final `warning_scope` and match Phase 2 ownership.
- **Cancellation and error priority**: `CancelledError` always stops sizing immediately, including if raised inside an analytical probe. On the fixed and serial paths, if cancellation is seen during the single thermal solve of a certified candidate or after its feasible `Design` is built before publication, that in-flight candidate is discarded while candidates completed before it remain intact. Phase 2 never reuses an uncertified Phase 1 trial, and parallel `loky` wave cancellation stays unchanged. Analytical pressure probes (`_pressure_length`) fall back to Phase 2 on calculation errors (`ValueError`, `ArithmeticError`, `RuntimeError`, excluding `CancelledError`) and never invoke caller `RunControl` callbacks. Ordered certification checks `cool_gov` first and stops on the first failed condition, preserving rejection priority for gated inputs whose governing or earlier condition fails acceptance (such as `quick.cooling_unreachable`). Inside the gated range, a point-dependent native numerical failure (for example, a Krylov residual failure) can still differ between Phase 1 at `(s_dp, Lx_dp)` and any sample of the thermal-first search in either direction. Phase 1 can return a feasible design where the thermal-first search fails (measured at the default 450 mm limit for Diamond 6/0.4 mm square cross-flow, `const`, `k_s=16 W/(m·K)`, air inlets 350/290 K at 0.8 MPa, 1.00/0.40 g/s, 1 W target, 0.05 pressure-drop limits: the thermal-first search raises a Krylov `FloatingPointError` at solve 37 at `(0.45, 0.45) m` with 0 rows, whereas Phase 1 returns a feasible design at solve 1 at `(0.02532299412645043, 0.012) m` with 13.17918 W that passes the final check). Conversely, if only the certificate point `(s_dp, Lx_dp)` raises a native numerical error while the thermal-first search can complete, Phase 1 can fail where the thermal-first search returns a design (from the exception propagation path; not measured). `QuickDesignWaterFieldError` follows the existing water-search fallback semantics (dropping the Phase 1 candidate immediately to Phase 2); other exceptions from caller `RunControl` callbacks (`cancel_check`, `progress`, `iteration`, `outer_iteration`, `residual`) propagate directly as the original exception object with its explicit `__cause__` intact.

A pressure record of the search keeps the evidence of the search sample that rejects the width.
The evidence has the sample length `Lx_m` and each side above its limit. For each side that the sample measures,
it also has the governing condition, its pressure fraction and its limit. A measured zero is also evidence.
A record of the span search also has the sample width `sample_span_m`.
The hot-side screen at the shortest length measures only side A. Its record also has `pressure_limit_ratio`.
If the span search finds no width, `span_limit_pressure` tells if a pressure sample rejected the span limit
(`rejected`) or if the span limit had no pressure check (`not_checked`).
For `not_checked`, the record keeps the last pressure sample of a narrower width, if one exists.

| Reason text | Code | Main details |
| --- | --- | --- |
| `dP>lim@s_max` | `quick.pressure_at_max_span` | Span limit, arrangement, search stage and the pressure evidence of the rejecting sample |
| `cooling-unreachable` | `quick.cooling_unreachable` | Condition, target kind, tested Lx and span bounds |
| `water-state-search-exhausted ...` | `quick.water_search_exhausted` | Searched condition, cold evaluations, Lx bounds and the last `quick.water_field` cause |
| `dP>lim@final` | `quick.pressure_final` | Limiting sides. The all-condition bracket records the pressure evidence of its sample. The final forward check records both pressure fractions and limits |
| `water-state-invalid@final: ...` | `quick.water_invalid_final` | Pass, side, cell index, `T_K`, `P_abs_Pa` and the `quick.water_field` cause |
| `not-converged@final` | `quick.not_converged_final` | Native stop, pass and iterations |
| `nonfinite@final` | `quick.nonfinite_final` | Names of the nonfinite metrics |
| `T_out>target@final` | `quick.outlet_above_target` | `T_out_hot_K` and `T_target_K` |
| `Q<target@final` | `quick.duty_below_target` | `Q_W` and `Q_target_W` |
| `df-velocity-window: ...` | `quick.df_velocity_window` | Side, fluid, `inlet_u_mps`, and `application_u_mps` window from `preparation_df_v1.json` |

The result extension query `_tm1_result.final_condition` gives the final rejection codes.
It also identifies each side above its pressure limit and each nonfinite metric.
The prepared CaseData metadata `diagnostic_records` holds the typed preparation records.
First come the range records of the preparation warning scope. Then comes one `df.pressure_limit` notice for each side without a positive D-F outlet pressure.
Each notice has the side, the actual cell size and wall thickness in mm, the strict mode and `P_out_squared_Pa2`.
The displayed notice text and its deduplication do not change, so one displayed notice can have two records.
`ForwardResult.diagnostic_records` holds the preparation records, then the solver records.
The workbook adds the columns `失败代码` (code of the candidate) and `终验代码` (codes of each final condition).

## Meter-scale bounds and Top-K 3D verification

`sizing.size_fixed_cell`, `select.enumerate_select`, `optimize.warm_start_joint`, and `workflow.run_design` accept optional `max_span_m` and `max_length_m` limits in meters.
Both limits default to `0.450 m` (`S_MAX` and `LX_MAX`) so existing default runs keep bit-identical results.
Both serial and `loky` parallel paths forward explicit limits unchanged.
The CLI `main.py design` adds `--max-span-mm`, `--max-length-mm`, `--record`, and `--verify-3d` options.
The `--record` filename must be `quick_design.json` so `records.read_record` can open it directly.

`python/applications/design/verify_3d.py` verifies up to Top-K feasible screening candidates with the full 3D solver.
Default `K` is `3`, sorted deterministically by volume, weight, and configuration ID.
3D verification rejects duplicate condition IDs before it starts.

- **Mass-flow and drag-basis contract**: Each candidate maps `Lx`, `s`, and `height` (or `s`) to 3D `(L_dom_m, H_dom_m, Lz_m)`. The hot stream is on side A, and the cold stream is on side B. Preparation calls `prepare_fixed_mass_flow_case` to keep prescribed total mass flows constant across geometry and port changes. One study uses one `df_mode` (`cfd_smooth` or `experimental`) and one actual per-side drag source. Real per-side corrections from `df_application`, such as plain `co2` factors, override generic smooth labels from `df_metadata`. Custom `partial_template` layouts are supported in `experimental` mode only when each side with a custom port uses `air` or `water` (`sCO2` and `CO2` stay rejected); such sides record `port_transfer` (blocking strict `design_eligible`). Study consistency checks every condition row, including failed rows and prepared sources after a solve failure. If candidates resolve different per-side drag sources, verification records all real sources and gives no recommendation.
- **Port templates and grid tiers**: Supported port templates are `full_open`, `shanghai_staggered`, and fractional `partial_template`. Verified Shanghai staggered tiers use `92x14x10` / `156x26x18` with `port_wall_refine=true`. Verified 1.0 x 0.5 x 0.5 m full-open tiers use `32x16x16` / `64x32x32` with `port_wall_refine=false`. Other geometries call `suggest_grid_3d` and inspect `port_wall_refine` first-cell and stretch ratios. Explicit cell budgets (`coarse_max_cells`, `fine_max_cells`) are enforced strictly. Fine-grid selection and `fine_max_cells` apply only when a shortlisted candidate needs a fine check. When `fine_check=false`, the coarse stage finishes cleanly. Every fine grid must refine the coarse grid in all three directions (`Nx`, `Ny`, `Nz`). If a shortlisted candidate cannot fit the fine budget, verification keeps its coarse results with the exact reason. It then checks the next candidate or marks `not_final_checked`. `measure_three_grid_levels` requires at least three distinct valid grids with distinct cell counts. Its finest reference grid must be at least as fine on every axis.
- **Two-track recommendation and fine-grid check**: Coarse 3D results re-rank candidates by eligibility and volume, then run a fine-grid check on the shortlist through the shared policy in `python/postprocess/verification_policy.py`. The check compares five metrics (outlet temperatures use absolute K as the denominator): `Q`, `T_out_A`, and `T_out_B` must stay within `fine_metric_tol` (`<= 1%`), and `dP_A` and `dP_B` must stay within `fine_dp_metric_tol` (`<= 2%`, default `0.02`). Callers can only tighten either tolerance. Any constraint flip, eligibility flip in either direction, drag-source flip, or tolerance exceedance removes the candidate. Verification then checks the next shortlisted candidate or marks the study `not_final_checked`. Skipping the fine-grid check marks shortlisted results `pending_fine_check`.
  - **Formal recommendation**: All conditions pass the original constraints and strict `design_eligible` on the fine grid. Deferred items, transfer or extrapolation flags, and research exceptions must all be empty.
  - **Exploration recommendation**: Used only when no formal recommendation exists. Every design rejection, deferred item, transfer flag, and extrapolation flag must match an enabled and passed exception in `python/postprocess/research_admission.py`. Three user-approved exceptions exist. 3D `allow_low_re_corners` enforces a hard 5% per-side unsigned heat-share cap. `allow_calibration_transfer` covers air and water `size_transfer` and `port_transfer`, and `geometry_extrapolation` for water or Gyroid air. Each transfer requires an approved HX source. `allow_df_speed_admission` covers speeds inside `application_u_mps` with an approved HX source and a real `df-experimental` check row. It keeps the strict speed rejection reason and the `"no measured data at this speed"` note. Any unmatched rejection, deferred gate, unapproved transfer flag, unapproved `within_margin` extrapolation, or high-Re exceedance gives `none`.
- **Records, claims, and per-side accuracy**: Verification writes `verification_3d` (`quick_design_verify_3d_v1`) into `quick_design.json` through `record.py`. When one metric is missing, the failed row keeps `result_id`, available partial metrics, and every evaluable constraint violation. Verification attaches `claims.py` fields (`experimental_validation = not_established`) and adds a `"3D 复核对照"` sheet to the Excel workbook. That sheet uses physical side A/B labels and lists per-side drag sources and failure or rejection reasons. Records and Excel report air-side and water-side accuracy separately. Straight air accuracy applies to that rig only and never represents both sides. Straight water high-flow pressure drop is noted as `9/10` computable and `9/9` within 10%. Water-side heat duty has no 10% physical validation yet.
