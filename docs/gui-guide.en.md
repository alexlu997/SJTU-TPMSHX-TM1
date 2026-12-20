# Use the graphical interface

[中文](gui-guide.md) · [English](gui-guide.en.md) · [Project home](../README.en.md)

## Load a case, run it and view results

1. Start the GUI with `python main.py` from the repository root. Select Load in the left navigation rail to choose a preset or file. Press `Ctrl+\` to expand the 232 px navigation rail for workspaces and recent runs. The right push inspector drawer shows Geometry, Boundary, and Solver tabs on the Case page. Toggle it with the header control or `Ctrl+]`; each page remembers its own open state and selected tab.
   For 3D, each inlet can prescribe velocity or total mass flow in kg/s.
   In mass-flow mode, velocity is read-only and shows its last resolved value.
   Auto-fill or the next compute resolves it from current inlet state,
   porosity, and actual openings. Geometry edits keep the prescribed kg/s.
   The 2D interface keeps velocity inputs. Imported optimization conditions
   independently prescribe each condition's total flows.
   Port coordinates display in mm and inlet pressures display in kPa when unfocused, and show exact m / Pa values while editing; explicit units such as `21 mm` convert to `0.021 m`.
   An inlet flow accepts `g/s` or `kg/s`. Solid conductivity accepts `W/(m·K)`.
   Press Enter to convert an input to the field unit.
2. Select Start Compute in the header, or press `Ctrl+R`. The status card below the canvas shows elapsed time. Expand Details for actual solver iterations and notices. Its separate Cancel control stays available when the inspector is closed.

Cancellation waits for the current native computation step. 3D coarse-grid initialization also responds.
There is no forced thread termination or fixed cancellation delay. The card does not predict remaining time.

   The main window shows neither live residual curves nor empty placeholders. Solvers still execute and record convergence/conservation checks. Terminal states distinguish completion, notices, nonconvergence, failure, and cancellation. Captured complete logs become available through Computation Log afterward. Nonconvergence or an unavailable 3D view is not styled as normal success.
3. Open Results (`Ctrl+2`) after computation. Select temperature, velocity, or pressure, choose Fluid A, Fluid B, Solid, or All, and adjust colormaps from Colormap. Move the z-slice slider for 3D fields.

   Field/3D (`Ctrl+4`) changes display mode only. Case parameters determine computation dimension. Press `Ctrl+5` to open Quick Design.

   The first 3D view prepares its modules while the interface remains responsive. Result display and optimization previews share this preparation.
   Compute controls stay locked until result display finishes. Closing waits for preparation to finish.
   Font setup, widget creation, and drawing can still cause a short pause on first use.

   The bottom readout strip shows duty, both pressure drops, outlet temperatures, and extrapolation notices. Summary toggles the strip. The Result drawer shows status, checks, click-sampled per-point three-phase readouts, and canvas actions. Open diagnostics from the header run-info badge, the Result drawer, or rail Settings → Diagnostics. Focus or `F` hides the inspector and bottom strip to enlarge the current canvas. Toggle again to restore previous states.

   Editing the next configuration keeps current-result provenance and units, and flags the bottom strip with an edited-inputs badge. Displayable values do not show acceptance.
4. Select Save in the left rail to store configuration. Select Export to store results or the current image. 2D results use CSV. 3D results use CSV plus field NPZ. Phase/slice choices affect display and image export only.

   The 3D NPZ stores available complete XYZ temperatures. It also stores both sides' three velocity components and magnitudes in m/s, and display `P_fA/P_fB` in Pa. Other arrays are `L_mm/t_mm` in mm and `dx/dy/dz` in m. Previous A-side `vmag/P_kPa` keys stay. Display pressure uses the current result's reference.

   `results.h5` keeps complete native thermal states and flux evidence. GUI sessions keep interface state. Formal module handoff uses `case.yaml` with HDF5 and `results.h5`. These serve different purposes. The command palette's Copy Inputs as Python Code uses the same complete case snapshot. It includes temperature scale, fluids/boundaries, zones, and model parameters.

   Execute it in a Python session with an existing `window` to restore inputs. The snippet neither starts a solve nor acts as a CLI ComputeConfig file.

Existing sessions restore custom fluids, directions, grids, and ports without Shanghai defaults overwriting them. Shanghai defaults apply only at first startup, in workspaces without saved sessions, or after explicit reset/preset loading. Each workspace saves its own zone axis, zone table, and continuous controls. Previous sessions without this data clear and disable zones. If the original enabled zones, a notice requests reconfiguration to prevent reuse of another workspace's zones.

Shanghai presets use the recorded flows and full temperature/pressure values of April 1 Gyroid case 8.
The 3D preset specifies total mass flow. Preparation calculates speed from the actual inlet pore area.
The 2D preset uses the corresponding speed at the 42 mm specimen depth.
Temperature-unit changes do not round inputs to two decimal places.
See the [preset input table](data-catalog.en.md#shanghai-case8-recorded-inputs) for sources, conversions and material assumptions.
Saved sessions keep their inputs. Load the Shanghai preset explicitly to use the corrected baseline.
The Diamond Shanghai preset had no corresponding experimental record and was removed. Manual Diamond models and saved configurations remain supported.

Startup displays all temperature inputs in K. The conversion keeps their physical temperatures.

Parameter-page changes, rail expansion, and computation-detail expansion use an approximately 200 ms fade. Text stays clear. Repeated actions replace previous animation, and inputs stay editable. First window display also fades the parameter area one time. Effects are initialized beforehand to reduce first-navigation delay.

UI animation and preset 3D views use independent precise timers for high-refresh interaction. Slow frames advance by actual elapsed time without a backlog. Actual 3D frame rate also depends on rendering load. Rotation and view transitions can reduce volume sampling detail adaptively. Static quality returns after motion.

This affects interactive display only. Computation fields and complete exports stay unchanged. Set the saved `reduced_motion` preference or `QT_REDUCED_MOTION=1` to disable these transitions and 3D view animations.

After computation, the visible field is drawn first. Other plots are generated and cached on first display or export. Phase/slice changes update the visible plot. New results clear previous plot caches. High-resolution 3D volumes are likewise generated per field on demand.

Original fields, static quality, and shared color scales stay. Ordinary solve notices stay in the status card and Diagnostics Details, without synchronous dialogs blocking results.

Diagnostics Details reports preparation, solve, postprocessing, and display times. Successful total time includes background work and result display. Compare terminal and GUI speed with matched configuration, threads, and cache state. Separate native builds and property-table initialization from later runs. Daily execution does not compile the solver.

More selects dark/light themes, effective after restart, and K/°C. The interface and on-screen charts use system sans-serif fonts: macOS system Latin/PingFang, Windows Segoe UI/Microsoft YaHei, and available Linux Noto Sans/system fallbacks. Body text and inputs use regular weight. Headings and primary actions use emphasis. Exported figures (PNG, SVG, and PDF) apply Times New Roman for Latin text, math, and ticks with Microsoft YaHei / PingFang Chinese fallback at export time, while keeping the color scales and layout consistent. macOS can register matching installed Office fonts in the current process without copying or distributing them.

Missing export fonts produce a notice and use available fonts. Interface and on-screen chart fonts are unaffected.

<a id="settings"></a>

## Grid, fluid and solver settings

For ordinary computation, set threads under Solver → Compute Resources. Grid settings select regular or port/wall refinement. Refined input counts include all refined cells. Assess accuracy against the actual grid and convergence after changing the scheme. Grid counts follow the physical coordinate axes. Mean cell widths are `Lx/Nx`, `Ly/Ny` and `Lz/Nz`.
If only the x length doubles, start with twice Nx and keep Ny and Nz. Then compare refined results.
For example, a checked 16×16×16 grid can suggest a 32×16×16 starting grid for the longer domain.
This rule does not guarantee accuracy. Port/wall refinement uses nonuniform widths. Check actual widths, port positions and both flow directions.
The 3D geometry calculation suggests counts from dimensions, hydraulic diameter, ports and a total cell limit. It keeps manual grid settings.
The cell limit controls resource use. For new geometry, compare Q, both pressure drops, outlet temperatures and peak solid temperature.
Keep the original convergence and physical checks. Check changed directions first. A case result applies only to its checked range.

The desktop uses a default outer temperature tolerance of 0.01 K for full 2D and 3D solves.
The default limit is 15 outer iterations in 2D and 12 in 3D.
The GUI uses uniform velocity inside openings and enables local-density thermal transport.

It no longer offers historical inlet smoothing or a local-density switch.
Extra 3D six-wall layers are retired from GUI and script inputs. Port/wall refinement stays supported.
Config import accepts an old disabled value. An enabled value requires an explicit choice of the current mesh scheme and total counts.
Prepared cases replay and resume on their saved grids. Historical results remain readable; see the [retirement record](history/README.en.md#six-wall-grid-retirement).
Local density also affects transport-route selection for limited air/water cases. It is not a general sCO₂ variable-property switch. Loading GUI configurations with different previous settings reports the update. Subsequent saves use current settings. Allowing inlet Nu extrapolation changes only inlet-Re rejection/warning behavior.

It does not relax property or geometry limits. The next calculation receives the thread setting.
C++ limits its pointwise property workers and paired 2D flow calls. In a full 3D solve, a limit of at least two lets the two active flow sides run at the same time. A desktop single run checks for a save every 60 seconds. It reports each A step before the B steps for the same stage. A pause during the first B steps can repeat those steps to save the exact state. A limit of one selects serial execution.
Small grids can use fewer threads. This setting does not limit the application, external math libraries, or the number of optimization tasks.
The CLI accepts `--cpu-threads N`. The API accepts `RunControl(cpu_threads=N)`. Both require a positive integer.
Without a setting, C++ uses at most eight logical CPUs on the host.
The thread count is not part of `CaseData`. It does not change physical models, iteration budgets, or stop conditions.
Resume can use a different thread count with the same native build.
Libraries retained by old runs keep their existing entries. Omit the thread setting if that library lacks a thread limit.
Select Auto in the GUI. An explicit limit is never silently ignored.

Fluid cards emphasize inlet conditions. Autofill expands the property preview. Collapsing it keeps values. sCO₂ heat-transfer options follow fluid selection. A selected experimental mode stays visible for review or switching. Use Current Effective Coefficients explicitly loads `sco2-effective-nu-20260920-v1`.

The separate single-phase CO₂ model supports either side of full 2D/3D uniform
and continuous-field calculations. It uses HEOS properties and the supplied CO₂
CFD geometry and Nu resource. Fixed factors give `K=K0/2.5`, `cF=2.5cF0`, and
`Nu=1.28Nu_base`. Each factor applies once within its closure, only on CO₂ sides,
independently of the global D-F mode. Both streams use the common symmetric CO₂
geometry. Results record the model versions and factors. These are specified
empirical inputs, not a new experimental fit. CO₂ and sCO₂ remain separate model
selections. State, Nu/Re/Pr, and geometry checks remain active. Extrapolation is
not enabled automatically. Two-phase states, the critical point, discrete zones,
nonzero level-set offset, and CO₂ Quick Design are outside this added path.

Custom or historical parameters can be imported with provenance, version, and applicability. Current `alpha_D=4.1064` and `alpha_G=2.4824` are total Nu amplitudes, applied one time without another historical multiplier. Generic `cfd_smooth` stays the default. Loading saved inputs does not silently replace their parameters. See [model resources](model-resources.en.md#sco2-有效-nu-系数) for selection, Gyroid calibration, and Diamond transfer limits.

The Optimization page supports Parametric (3D) and Continuous-Field (D1) modes. The original discrete zone table stays for single-case computation.

The built-in Shanghai preset selects experimental D-F calibration by default. For Gyroid 7/0.6 mm, the 3D local-property straight-air fit gives `sF=2.849716742132993`. The 3D local-property straight-water fit gives `4.143566571631879`. The solver calculates the core pressure drop. The taps on the external pipes also measure losses outside the core. Complete saved configurations keep the selected mode. Older sessions or presets without a resistance mode still use smooth CFD. Generic API/CLI defaults are unchanged.

Experimental corrections have geometry, operating, and calibration limits. They do not remove each pressure-drop error. [Model resources](model-resources.en.md) records coefficients and low-flow extrapolation rules. [History](history/README.en.md) keeps 2D/3D validation of both channel arrangements.

<a id="quick-design"></a>

## Quick Design

Quick Design opens in the main window. You can change pages while it runs. Complete and partial results record the case IDs, both pressure-drop limits and the elapsed time for this job. The canvas defaults to a full-width 13-column feasible-design table and switches to a ranked volume-versus-pressure-drop dot plot. The right inspector drawer (Input and Selected Design) stays closed by default; when closed, a floating peek card at the bottom left of the chart summarizes the selected design and opens Selected Design on click. The bottom readout strip shows feasible count, minimum volume, lightest mass, and elapsed time.

Quick Design screens dimensions against fluid conditions, heat duty, and pressure-drop constraints using a prescribed-velocity approximation. Automatic Search / Fixed Cell map to `auto/fixed`. Crossflow / Counterflow map to `cross/counter`. Case tables use K, absolute kPa, kg/s, and kW. Pressure limits are fractions: enter `0.05` for 5%.

Since 2026-11-25, the GUI and the CLI (`python main.py design`) use the same defaults: `cross` flow, `mean` properties, and a square face. Default CLI and GUI results change when you omit these options. On 2026-11-25, the CLI default changed from `prop_model` `const` to `mean` (arrangement stays `cross`). The GUI default changed from Counterflow (`counter`) to Crossflow (`cross`), and its property model stays `mean`. To get the previous CLI default result, pass `--prop-model const`. To get the previous GUI default result, select Counterflow (`逆流`). Both flow and property options stay available in both interfaces (`--arrangement counter` on the CLI, and `const` in the GUI). To set a fixed rectangular face on the CLI, pass a positive finite `--height` value in mm. To set a fixed rectangular face in the GUI, select the fixed-height option.

Set the maximum width and flow length in mm under **材料与迎风面**. For example, enter 2000 for a 2 m limit. Empty fields use the displayed defaults. To use the current case, select **从当前算例导入工况**. Enter the required hot-side heat duty or temperature drop and each pressure-drop limit in percent. For a 2D case, enter its physical depth. The import identifies the hot side by inlet temperature and preserves each total mass flow. For a velocity inlet it uses the current opening and fluid properties to obtain the total flow. The case file shown in the drawer contains this operating point.

Select the drag model (**CFD 光滑壁面** or **实验标定**) under **模式与物性** before screening. Run screening again after you change the drag model so screening and 3D verification share one basis.

Open **所选设计** after a completed search. The verification panel displays the screening drag basis as read-only text. Select the number of feasible candidates in order of increasing volume and the port layout. Select **一键 3D 复核**. The worker reads the saved screening inputs and verifies in that same drag basis. For each condition, the drawer compares the quick estimate, the coarse and fine 3D values, and the fine-grid constraint margins. With **细网终验** off the status is **待核**. A formal recommendation requires strict qualification and the fine check. An exploration recommendation has a highlighted label and lists the research exceptions used. For the low-Reynolds-number exception, the drawer shows the maximum heat share for each side across all conditions. The accuracy notes give each side's validation scope. Water-side heat duty has no 10% physical validation.

Select a verified candidate and condition, then **载入到三维算例** to load its inputs and field. The page uses the fine grid when the check produced a fine result. A coarse-only result opens its coarse field. Return to Quick Design and select **导出 xlsx** to save the comparison sheet with the search report.

Result tables place volume near the front for comparison. Selection/refinement errors stop immediately and keep completed candidates. Parallel execution keeps only complete preceding batches. GUI and Excel distinguish failure from cancellation. Best labels apply only to the completed set.

If candidates exist, Quick Design CLI saves a partial report to `--out`, then raises the original error and exits nonzero. Failure of the first candidate does not overwrite a previous report.

<a id="optimization"></a>

## Bayesian optimization

Optimization supports air A / water B and two-fluid pairs with a CO₂ or sCO₂ side. It searches continuous fields in the active dimension: L(x,y)/t(x,y) for 2D and L(x,y,z)/t(x,y,z) for 3D. The default objectives compare B-side heat-uptake improvement and equally weighted two-side relative pressure drop. Core-mass mode uses absolute per-condition limits instead. The heat metric stays `-Q_B`; the baseline must be positive. All conditions keep the same A/B fluid models. Pareto designs keep complete controls. The default mode supports Sobol, qLogNEHVI, and qLogNParEGO. Core-mass mode supports qLogNEI and Sobol. BO requires its separate locked environment.

The Optimization view switch selects between the Pareto Front, Size / Wall Field, and 3D Field views. The Pareto plot shows the uniform baseline #0 crosshair, the better quadrant, and the attainment step front. Clicking a Pareto point selects and previews that design in the Selected Design drawer without changing the active case; only Load applies it to the case. If the uniform baseline fails, a centered card shows the recorded failed condition, stage, and reason while Search Setup stays visible in the inspector drawer. Set the 2D total-flow depth in the study. Optimization plots support separate copy and export.

The right inspector drawer contains Search Setup and Selected Design tabs. Search Setup shows common geometry, fluids, grid, objective mode (current condition, N-condition mean, or per-condition limits), variable count, and solve count, with an Edit action that returns to the Case page. The header keeps Resume Existing Task and Start Search visible, including at 1280x720.
An active ordinary calculation keeps its progress and Cancel control visible.

The Run page shows the current stage, condition, evaluated candidates, usable candidates, and failures.
It separates model fitting, candidate selection, preparation, native solving, and saving.
The Results page updates its Pareto plot during the search. Design selection becomes available when the search stops.
The remaining time estimate uses observed batch and proposal durations.
The first BO proposal must finish before an estimate is available. Later candidates can take a different time.
Cancel keeps its pending state until the worker reaches a safe stop point and saves the record.
Select Pause and Save on the Run page to save active native checkpoints and the search state.
After a program restart, select Continue Existing Task on the configuration page and open `optimization.json`.
Recovery uses the saved conditions, design space, budget, method, and seed. It keeps the complete evidence in a new directory.
Completed candidates do not run again. Failed candidates keep their used budget. Saved proposals continue in their original order.
An unfinished condition continues from its native checkpoint. A condition with only prepared input starts again from that input.
The source directory stays unchanged. Cancel remains available while a pause request is pending.
Recovery requires the associated `optimization-input.json` and the same search dependency versions.
Older reports remain readable and exportable. A report without that fixed input cannot continue the search.

Set X/Y/Z control counts in the search space. Each axis defaults to 3 controls.
One control makes that axis constant; two controls use linear interpolation.
The interface shows the decision count. Sobol initialization rejects more than 21201 variables.
Export Pareto Data writes CSV or XLSX with usable points, original design IDs,
front membership, and run status. Select a front point to export modeling coordinates.
In nTop, open **Import Scalar Point Map** and select `Lfield.csv` for cell size or
`tfield.csv` for wall thickness. Set the point units to mm. Each file starts with
data and contains four comma-separated numbers per row (`X,Y,Z,S`). The coordinates
and the scalar value are in mm. XY studies use Z = 0 mm. XYZ studies use the sampled
Z coordinate. [nTop point map instructions](https://support.ntop.com/hc/en-us/articles/1500008558501-How-to-import-and-use-a-Point-Map)

`geometry.csv` contains both sampled fields. `controls.csv` contains the original
control points. Both tables have column headers. `provenance.json` records the source.
Rows vary x first, then y and z. The GUI samples the domain boundaries and uses
the midplane for an axis with one sample. The limit is one million sample points.
Export uses the archived design configuration. The API samples cell centers by default.
When you use an XY field to construct a 3D body, specify its physical depth.
The fields do not define a complete TPMS body. Specify the cell-map phase, thickness meaning, outer trim, and selective port seals.
Check solid connectivity, both fluid networks, and actual wall thickness on the constructed body.

The 3D viewport uses one unified floating bottom toolbar (with no cut-away view).
In simplified geometry mode, Outer Surface (`外表面`) is the default view.
Switch to Slices (`截面`) to inspect three orthogonal x/y/z planes snapped to physical cell centres,
or Volume (`体渲染`) for ray-cast volume rendering with an opacity slider.
Camera presets (`xy`, `xz`, `yz`, `等轴`) obey the shared reduced-motion preference (`reduced_motion` or `QT_REDUCED_MOTION=1`).
Floating Qt overlays show the ISO 80000-1 colorbar card and camera-projected port chips (`A 入口/出口`, `B 入口/出口`).
Copy and Save PNG in Export use one composited capture of the 3D scene and its visible overlays.

Geometry (`几何`) selects Simplified (`简化`) or Lattice (`晶格`).
Lattice draws the closed TPMS phase domain of the active field from the level-set equation.
It uses the recorded topology, cell size *L*, wall thickness *t* and level-set offset *δ*.
The phase selector (`相`) selects fluid A (*φ* < *δ* − *C*), fluid B (*φ* > *δ* + *C*) or the solid wall (|*φ* − *δ*| ≤ *C*).
The design fields *L* and *t* use the solid wall.
Detail (`细节` `低` / `中` / `高`) sets 4.5, 8 or 12 samples for each cell length. The default is `中`.
A worker thread builds the mesh. The previous scene stays on the screen during the build.
A progress card shows the domain and the stage, for example `流体 A 域 · 壁面 2/5`.
Click `取消` on the card to stop the build and keep the current scene.
After the build, a domain card shows the phase rule, the triangle count and `已缓存` if the cache keeps the mesh.
The cache holds a maximum of 512 MB, or 256 MB on a computer with 8 GiB of memory or less.
Graded *L* disables `晶格` with a tooltip, because the phase rule for graded *L* is not defined.
The optimization preview shows only the simplified geometry. A new result opens in simplified geometry.
CO₂ results also show the lattice. Run information gives the CO₂ CFD table as the source of the geometry parameters.
Exported images do not include the progress card or the domain card.

In a 3D view, the Colormap (`色阶`) popover shows the row `范围` (`全场` / `截面` / `自定义`). The Min/Max inputs show only for `自定义`. They use the displayed unit. `恢复默认色阶` also sets the range to `全场`.
Saved per-field 3D color ranges persist with the workspace session and apply to the 3D scene,
colorbar card, and exported PNG images without changing field data.
Both limits must be finite and Max must exceed Min.

For 3D designs, the 3D Size / Wall Thickness Field tab shows the full XYZ parameter field. Rotate, zoom, inspect `L`/`t` on outer surfaces, three orthogonal slices, or ray-cast volume with adjustable opacity. This samples the continuous design without another solve. It displays spatial cell size and wall thickness, not a CAD preview of the TPMS surface. Temperature maps default to `coolwarm`, speed and pressure maps default to `viridis`, and design size/wall and sensitivity maps default to `turbo`; per-quantity colormap choices (`coolwarm`, `turbo`, `viridis`, `cividis`) persist with appearance settings.
Speed uses each fluid's complete field range. Pressure shares the A/B range by default.
Clear the pressure shared-scale checkbox to use each fluid's range. These ranges stay fixed between slices.
With the temperature shared-scale checkbox selected, all three phases use the same complete field range, contour levels, and ticks.
The K/°C selector changes temperature units only.
Field plots use original cell values, with no Gaussian filter at partial ports.
Hover and Coordinate Inspector show original cell values. Contour colors interpolate between cell centres.
The 3D view uses the physical cell centres on both uniform and nonuniform grids.
Exterior half cells keep the nearest centre value. Each field's display data loads on first selection.
3D orthogonal slices snap each coordinate to the nearest physical cell centre.
Historical display arrays stay unchanged in saved files. The current GUI reads the original temperature, velocity, and report pressure fields.
Both 2D and 3D views use the active per-quantity colormaps and show absolute pressure fields in kPa, while pressure drops (ΔP), raw pressure arrays, and CSV/NPZ exports keep Pa (with the existing `P_kPa` key in kPa).
After a solve, the selected field appears first. The volume loads when you first select 3D.
Drag with the left mouse button anywhere on the geometry canvas to rotate it. Use the wheel to zoom.
The thread control accepts Auto or an explicit limit on macOS and Windows.
A rejected design shows its reason in the summary. Diagnostics show the recorded range evidence.
Permission to exceed inlet Nu limits does not change the design verdict.

Defaults are 16 initial designs and 8 rounds of 1 new design. Each design is evaluated across all conditions before forming one aggregate sample. Imported JSON contains a `conditions` list. Each row has `condition_id` and side-specific `T_in_A_K`, `P_in_A_Pa`, `mass_flow_A_kg_s`. Replace A with B for side B. Without import, the interface explicitly uses the current single condition.

<a id="parametric-optimization"></a>

### Parametric optimization (3D uniform cell)

Open the **Search Setup** drawer on the Optimization page. Select **参数优化 (3D)** (`optimization_parametric_v1`) from the mode switch at the top. The continuous-field (**D1**) mode stays unchanged. Parametric optimization targets 3D uniform-cell geometry with zones disabled, 2 to 8 active variables, and 1 to 4 operating conditions:

- **Objectives and material**: Select **Pareto 换热-压降** (`pareto_q_dp`, qLogNEHVI or Sobol), **最小质量** (`min_mass`, qLogNEI or Sobol), or **最小体积** (`min_volume`, qLogNEI or Sobol). For multi-condition studies with `Q_min`, select worst-condition `Q/Q_min` or mean `Q/Q_min`. Solid density defaults to `7900 kg/m³` (304 stainless steel) and accepts any positive finite value. Leave `M_max` and `V_max` empty when unused.
- **Conditions and limits (1–4)**: **使用当前** validates Case inputs before it replaces the table. It converts a velocity inlet to mass flow once and stores a case snapshot signature. Snapshot rows do not auto-follow later Case edits; if Case inputs change, submission stops and asks you to update the row. Manual rows from **添加**, **导入 JSON…**, or Quick Design carry no snapshot signature and do not auto-follow Case edits. **添加** appends a row with empty pressure-drop limits. **导入 JSON…** validates all conditions and limits before replacement and rejects non-editable backend fields. Both pressure-drop limits (`dP_A_max_Pa`, `dP_B_max_Pa`) are required. Set `Q_min_W` on all rows or on none (required for `min_mass` and `min_volume`). Air inlet pressure must be below 10 MPa.
- **Search space and extrapolation**: Fixed envelope is the default mode (`L_cell_mm`, `t_wall_mm`, and optional port ratios). Variable envelope (`L_dom_m`, `H_dom_m`, `Lz_m`) is an advanced option; `min_volume` requires at least one macro dimension. Port templates support full open, Shanghai staggered (crossflow only), and partial template. Cell and wall bounds come from backend calibration limits. Extrapolation toggles cover low-Re corners, DF speed admission (1c-A), and calibration transfer (1a / 1b-C). Parametric low-Re corners lift the 5% cap as a temporary Nu assumption. The GUI displays the recorded heat share for each side. High-Re main-flow extrapolation stays off (`allow_nu_re_extrapolation=false`).
- **Progress, failures, and fine checks**: Live updates show usable fraction, the `fine_check` stage, Layer 1 prescreen exclusion ratio, Layer 2 failure-model status, and failure counts. Axes switch automatically for single-condition, multi-condition, mass, and volume modes. Failed candidates get no synthetic coordinates; inspect them in the collapsible **失败候选** list. Zero-usable runs separate failure stops from pause and cancel states. Pause/save and **继续已有任务…** support parametric checkpoints in a new output directory.
- **Recommendations and on-demand fine check**: Badges follow backend `recommended_indices` and `recommendation_track` (**正式推荐**, bold **探索推荐**, **待核**, **已核（未入选推荐）**, **细网翻转**, **细网求解失败**). Fine-check tolerances (default 1% for Q/T_out and 2% for dP) and per-side accuracy notes come from the record or backend policy. Only one job runs per study directory at a time. Select a `pending_fine_check` row in a completed study. Click **单点细网复核**. On-demand fine check supports **取消** only (hides **暂停并保存**) and sends `expected_revision`. On a stale revision (`optimization.stale_recommendation`), the GUI reloads the latest record without overwriting disk files.
- **3D single-run load and audited export**: Select a condition in **所选方案**. Select the grid. The fine grid is available only if the fine calculation for that condition is complete. Otherwise, only the coarse grid is available. Click **载入三维算例** to populate the 3D Case page (including `fixed_port_x_cells`), clear stale single-run results, and open **算例计算**. **导出 Pareto 数据** reads raw on-disk `optimization.json`, verifies matching `recommendation_revision`, and exports `.xlsx` or `.csv` with `study_dir`. If the on-disk revision changed, export stops without writing a file and reloads the latest record. Click **导出 Pareto 数据** again after reload.
- **Quick Design to parametric BO**: Open **快速设计 → 所选设计**. Click **转入参数优化**. Before changing widgets, the GUI verifies fluid match (hot/cold to Case A/B), conditions, cell bounds, and port-template grid compatibility through backend validators. It passes initial values only (`initial_candidates`) with displayed bounds, keeps the current port template and `M_max`/`V_max`, and creates manual rows. Per-side `dPlim` fractions convert with same-side inlet pressure (`dPlim × P_in`) and display both `%` and `Pa`. Cold-side `Q_min_W` stays empty without converting `dT_h_K` or hot `Q_kW`.

<a id="mass"></a>

## Core mass with operating constraints

Core-mass optimization minimizes one objective. Every condition must meet its minimum heat duty and both pressure-drop limits.
Add `mass_requirements` to the condition JSON. Import selects qLogNEI; Sobol is also available.
Supply the material density as `solid_density_kg_m3`. Give three positive limits for each condition ID in `conditions`.
Each condition can also specify lower or upper outlet temperature and absolute-pressure limits for either side.
This example shows the input format. Its values are not acceptance limits for the water-air experiment:

```json
{
  "conditions": [{"condition_id": "one", "T_in_A_K": 400, "P_in_A_Pa": 130000,
    "mass_flow_A_kg_s": 0.003, "T_in_B_K": 295, "P_in_B_Pa": 120000,
    "mass_flow_B_kg_s": 0.015}],
  "mass_requirements": {
    "solid_density_kg_m3": 8000,
    "conditions": {"one": {"Q_min_W": 100, "dP_A_max_Pa": 2000, "dP_B_max_Pa": 500,
      "T_out_B_min_K": 296, "T_out_B_max_K": 310, "P_out_A_min_Pa": 128000}}
  }
}
```

Optional temperature fields are `T_out_A_min_K` and `T_out_A_max_K`. Replace A with B for side B.
Optional absolute-pressure fields are `P_out_A_min_Pa` and `P_out_A_max_Pa`. The same rule applies to side B.
Limits must be finite and positive. A lower limit must not exceed its upper limit. Omitted limits do not apply.
For a target with an allowed deviation, supply the resulting lower and upper limits.
These limits check results. They do not change inlet states, fixed mass flows or solver boundaries.
Outlet temperature uses positive outward native mass flux as weights. Outlet absolute pressure uses physical opening areas as weights.

Mass uses the porosity and grid integral from the full result. It includes TPMS core solid only, without the casing or manifolds.
Multiply 2D heat and mass by the specified physical depth to obtain W and kg. Pressure drop uses Pa.
A failure at one condition cannot be offset by another condition or the other pressure drop.
Numerically valid candidates that exceed limits train the search model. Only the lightest feasible candidates can be selected for geometry export.
The plot shows core mass and the worst relative constraint residual. A residual at or below zero meets the limits.
Zero feasible candidates remains an explicit result. Completion of the search budget does not guarantee a feasible design.
Sessions, search recovery, and exports retain density, per-condition requirements, and checks.
By default, every condition must pass the strict model-range checks.
Set `mass_requirements.allow_nu_re_extrapolation` to `true` only for a study that permits Nu Re extrapolation.
This accepts finite, nonnegative Re outside the air/water Gyroid or Diamond Nu range. All other required checks remain active.
The interface labels this choice. Saved results and exports retain the strict verdict and each accepted range observation.
This setting does not establish experimental accuracy. Recovery keeps the saved choice.

For continuous-field (`optimization_v1`) studies, the `optimization.study` route also accepts `allow_low_re_corners` for 3D research. The default is false. Its independent `max_low_re_heat_share` limit defaults to 0.05 per side. The batch retains the strict verdict and the low-Re decision. The KPI caption, Pareto title and final status show the active study policy. Excel metadata includes the saved switch and heat-share limit. See the [numerical contract](numerical-contracts.md#multi-condition-batches-and-bayesian-optimization).

The API accepts the same `mass_requirements` object with `method='qlognei'` or `'sobol'`.
Set both L bounds to 7 mm to optimize only wall thickness at a fixed cell size. Saved sessions retain these bounds.
Search pure Diamond and pure Gyroid separately. Compare them with the same conditions, limits, material, and closure settings.
Model limits, numerical gates, and final solid connectivity, wall thickness, and fluid separation require separate checks.

2D requires an actual conversion depth. Frozen Shanghai Gyroid 7/.6 exchanger corrections can support explicit continuous-field trend exploration. Search results still require all-condition and mesh review. This is not experimental validation of graded structures.

Command-palette `Sensitivity sweep` is a local trend map for two A-side parameters, available only when A is air. It uses a fixed 40 K temperature difference and uncorrected CFD pressure-drop baseline. Fluid B does not enter this estimate. It neither resolves the complete current case nor replaces final computation. Fixed temperature, pressure, and unscanned inputs must be valid.

Empty A-side pressure uses 101325 Pa, matching the compute page. Invalid nonempty pressure blocks the sweep. Changed fixed inputs require another sweep. A previous map cannot be applied.

<a id="import"></a>

## Import configurations and sessions

There are three input families: CLI configurations such as `air_2d.json`/`air_3d.json`, GUI sessions/presets, and Quick Design `DesignCase`. Their fields and units differ. They are not interchangeable. See [tool examples](tools.en.md#公开模块扩展示例) for a minimal DesignCase and extensions.

GUI format 1 saves the case without a solid-density input. Loading an older GUI case discards `le_rho_s` or its flat-file key `rho_s`.
Quick Design and core-mass optimization use their own density inputs.

When the GUI imports `line_edits` JSON without `config_format` wrapping, only supplied fields change. The same rule applies to previous flat parameter files. Omitted temperature scale, resistance mode, grid, model parameters, continuous field, and optimization conditions keep current values. An explicit K/°C change converts omitted temperatures from their current physical values. It does not merely relabel unchanged text. Formal complete configurations, preset libraries, and startup sessions keep their own restoration rules.

In a previous flat file, `u_A` and `u_B` specify inlet velocity. Each supplied velocity selects that side's velocity input mode. A side without a supplied velocity keeps its current input mode.
