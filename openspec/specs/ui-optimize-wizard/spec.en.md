# Spec: ui-optimize-wizard

[中文](spec.md) | [English](spec.en.md)

## Purpose
The optimization wizard has Configure, Run, and Results pages. Stage buttons select pages. Parameters are inline. Cancellation keeps samples.

## Requirements

### Requirement: Three-page wizard
Optimization MUST use a three-page QStackedWidget: Configure, Run, and Results. Stage indicators MUST allow page selection. `OptimizationPage.set_stage(key,'active')` MUST select the corresponding page. Existing engine transitions control navigation: start selects Run, completion selects Results, and errors select Configure.

#### Scenario: Engine drives pages
- **WHEN** `OptimizationPage.set_stage('running','active')` runs
- **THEN** the current stack page is 1, Run

### Requirement: Inline BO parameters
The configuration page MUST contain the optimization method and n_init/n_iter/q_batch/seed controls. Methods are qLogNEHVI, qLogNParEGO, qLogNEI, and Sobol. The default n_init is 16. Its allowed range is 1–256. The optimizer MUST inherit numerical settings from the current computation configuration. Start MUST read the inline values without the former modal parameter dialog. The planned solve count MUST include the uniform baseline and each condition for each candidate. Remaining time MUST use only measured durations of completed samples from this run.

#### Scenario: Launch consumes inline values
- **WHEN** the user selects Start
- **THEN** inline spinbox values construct the worker, without a popup

### Requirement: Search space on page 1
The Search Space card MUST give continuous-field L/t ranges and show the current control grid. 2D uses 3×3 control points. 3D uses 3×3×3 independent control points. The current GUI applies no y-symmetry constraint. The single-case zone panel MUST occupy a separate collapsible card labeled as excluded from optimization search. The former zones|canvas splitter MUST be retired. Results MUST give Pareto Front, Size / Wall Thickness Field, and 3D Size / Wall Thickness Field tabs. Parameter-field tabs MUST be available when their corresponding field data exists.

#### Scenario: Zone panel relocated
- **WHEN** the configuration page is inspected
- **THEN** `_zone_panel` is in the single-case zone card. Optimization search space is separate, and Start is visible without scrolling.

### Requirement: Design selection and baseline evidence

Selecting a Pareto point MUST select the design and preview its continuous field. Only Load Selected Design applies it to the case. Results MUST show the reason for a failed baseline. The 2D study MUST have its own total-flow depth.

### Requirement: Constrained core mass
Imported condition JSON can supply `mass_requirements`: solid density, minimum heat duty, and both maximum pressure drops for every condition.
The interface MUST select qLogNEI and show the core-mass objective. Sobol can use the same constraints.
Sessions and recovery MUST retain the requirements. Results MUST distinguish numerical validity from constraint feasibility.
The lightest feasible designs can be selected for geometry export. No feasible designs MUST remain an explicit zero result.
Result tables and geometry provenance MUST retain mass, limits, and per-condition checks.

An explicit `mass_requirements.allow_nu_re_extrapolation` setting can permit air/water Nu Re extrapolation for the study.
The interface MUST label this choice. Saved results, recovery, and exports MUST retain the strict verdict and range evidence.
The default is false. All other required checks MUST remain active.

The study API also accepts `allow_low_re_corners` for full 3D calculations with air or water on each side. This option defaults to false.
Use the unsigned heat fraction on each side and the study's `max_low_re_heat_share` (default 0.05).
Keep its independent decision, field evidence, strict verdict, and all range violations in the batch record.
An inlet violation or a final Re above the upper margin MUST reject the low-Re exception, including when the expert option permits the run.

#### Scenario: One condition exceeds a limit
- **WHEN** a numerically valid candidate exceeds any limit at any condition
- **THEN** it stays in the observations but cannot be selected as a minimum-mass feasible design
