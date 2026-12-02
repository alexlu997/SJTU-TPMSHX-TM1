# Contributor extension guide

[中文](extending.zh-CN.md) | [English](extending.md)

Use this guide to find where an extension starts, which interfaces it changes, and which checks apply.
It maps the code on `main` across C++ numerical owners, Python bindings, saved data, and the GUI.
See [architecture](architecture.md) for the three-stage flow and physical invariants, and [verification](verification.en.md) for local and CI commands.

## Quick route index

| Question | First file to open | Key downstream layers | Existing tests | Route |
| --- | --- | --- | --- | --- |
| Add a fluid or Nu closure | [compute_config.py](../python/data_types/compute_config.py) (`FluidType`, `Sco2NuConfig`) — owns public fluid names and validated Nu config | [model_configs/](../python/model_configs/), [generate_native_model_coefficients.py](../engineering/scripts/generate_native_model_coefficients.py), [fluid_props.py](../python/physical_models/fluid_props.py), [fluid_properties.cpp](../native/numerics/fluid_properties.cpp), Stage-1/2 adapters, [builders_fluids.py](../python/applications/gui/ui/builders_fluids.py), [stage_saved_models.hpp](../native/solver/stage_saved_models.hpp) | [test_fluid_properties.py](../tests/python/native/test_fluid_properties.py), [test_fluid_props.py](../tests/python/models_tm1/test_fluid_props.py), [test_nu_correlations.py](../tests/python/models_tm1/test_nu_correlations.py), [test_sco2_nu_modes.py](../tests/python/test_sco2_nu_modes.py), [test_catalog.py](../tests/python/models_tm1/test_catalog.py) | [New fluid or Nu closure](#new-fluid-or-nu-closure) |
| Add a GUI panel or dialog | Card: [builders_canvas.py](../python/applications/gui/ui/builders_canvas.py) (`build_canvas_area`); Page: [quick_design_panel.py](../python/applications/gui/ui/quick_design_panel.py) (`QuickDesignPage`); Results: [result_cache.py](../python/applications/gui/controllers/result_cache.py) (`ResultCache`) | [ui_builders.py](../python/applications/gui/ui/ui_builders.py), [quick_design_panel.py](../python/applications/gui/ui/quick_design_panel.py), [background_tasks.py](../python/applications/gui/ui/background_tasks.py), [main_window.py](../python/applications/gui/ui/main_window.py), [session_manager.py](../python/applications/gui/controllers/session_manager.py), [OpenSpec `ui-*`](../openspec/specs/) | [conftest.py](../tests/python/conftest.py), [test_quick_design_panel_wiring.py](../tests/python/test_quick_design_panel_wiring.py), [test_optimize_panel_wiring.py](../tests/python/test_optimize_panel_wiring.py), [test_result_snapshot_lifecycle.py](../tests/python/test_result_snapshot_lifecycle.py), [test_ui_layout_hygiene.py](../tests/python/test_ui_layout_hygiene.py) | [New GUI panel or dialog](#new-gui-panel-or-dialog) |
| Add a third TPMS topology | [compute_config.py](../python/data_types/compute_config.py) (`TPMSType`) — Qt-free supported topology list read by config and GUI validators | [_native_values.py](../python/cpp_interface/_native_values.py), [geometry.cpp](../native/geometry/geometry.cpp), [generate_native_model_coefficients.py](../engineering/scripts/generate_native_model_coefficients.py), [preparation_df.cpp](../native/preprocess/preparation_df.cpp), [stage_saved_models.hpp](../native/solver/stage_saved_models.hpp), [builders_domain.py](../python/applications/gui/ui/builders_domain.py) | [geometry_kernel_smoke.cpp](../tests/cpp/geometry_kernel_smoke.cpp), [test_native_geometry.py](../tests/python/test_native_geometry.py), [test_main_smoke.py](../tests/python/test_main_smoke.py), [test_catalog.py](../tests/python/models_tm1/test_catalog.py) | [Third TPMS topology](#third-tpms-topology) |

<a id="new-fluid-or-nu-closure"></a>

## New fluid or Nu closure

Select your scope before you edit code.
Here `sCO2` means supercritical CO2, and `Sco2NuConfig` is the existing typed dataclass for supercritical CO2 Nu modes and calibration metadata.

- **New Nu law for an existing fluid**: This route still changes resources, native Nu dispatch, stage transport, and GUI controls. It keeps existing fluid IDs, transport or EOS evaluators, phase checks, energy equations, and D-F fluid tables unchanged.
- **New working fluid**: Add the fluid across configuration, Python queries, native enums, transport or EOS evaluators, and phase checks. Also update energy relations, D-F scope, stage adapters, saved-model decoding, and GUI controls.

### 1. First file to open (rule owner)

Open [python/data_types/compute_config.py](../python/data_types/compute_config.py) first.
It owns `FluidType`, `FluidConfig`, `Sco2NuConfig`, and `ComputeConfig.validate`, which every downstream layer reads.
Then inspect [fluid_props.py](../python/physical_models/fluid_props.py), [nu_correlations.py](../python/physical_models/nu_correlations.py), [python/model_configs/](../python/model_configs/), [fluid_properties.hpp](../native/include/tpmshx/fluid_properties.hpp), and [fluid_properties.cpp](../native/numerics/fluid_properties.cpp).

### 2. Public interface

- **Python configuration and queries**: `ComputeConfig`, `FluidConfig`, and `Sco2NuConfig` in [python/data_types/compute_config.py](../python/data_types/compute_config.py); `fluid_props.get` and `fluid_props.flow_model` in [python/physical_models/fluid_props.py](../python/physical_models/fluid_props.py); Nu functions in [python/physical_models/nu_correlations.py](../python/physical_models/nu_correlations.py).
- **Three-stage Python APIs**: `prepare_case` ([python/preprocess/api.py](../python/preprocess/api.py)), `run_case` ([python/solvers/api.py](../python/solvers/api.py)), `evaluate` ([python/postprocess/api.py](../python/postprocess/api.py)), and `compute` ([python/compute.py](../python/compute.py)).
- **Native C and C++ interfaces**: `enum class Fluid`, `PropertyEvaluator`, `fluid_nusselt`, and `fluid_nusselt_ratio` in [native/include/tpmshx/fluid_properties.hpp](../native/include/tpmshx/fluid_properties.hpp).
- **Fluid encodings.** The prepared case and the 2D and 3D stages ([preparation_case_c_api.h](../native/include/tpmshx/preparation_case_c_api.h), [plane_views.hpp](../native/solver/plane_views.hpp), [volume_views.hpp](../native/solver/volume_views.hpp)) encode `uint32_t fluid` as `0..3` (`air`, `water`, `sco2`, `co2`).
  [Quick Design](../native/solver/quick_design_run.cpp) accepts the saved fluid names `air`, `water`, and `sco2`.

### 3. Downstream consumers

Use the table below to find each file that must change.
Items marked **(new fluid)** apply only when you add a new working fluid.

| Layer | Path | Symbols | Role |
| --- | --- | --- | --- |
| Config and resources | [python/data_types/compute_config.py](../python/data_types/compute_config.py) | `FluidType`, `FluidConfig`, `Sco2NuConfig`, `ComputeConfig.validate` | Public fluid names, Nu selection dataclass, and static validation |
| Config and resources | [python/model_configs/model_parameters.py](../python/model_configs/model_parameters.py) | `MODEL_VERSIONS`, `load_model_parameters`, `load_co2_coefficients`, `load_preparation_df_parameters` | Canonical owner of `MODEL_VERSIONS` and JSON schema checks |
| Config and resources | [python/model_configs/](../python/model_configs/) | `model_parameters_v1.json`, `sco2_effective_nu.json`, `co2_segment2_v1.json`, `preparation_df_v1.json` | Versioned coefficients, operating bounds, and model versions |
| Config and resources | [engineering/scripts/generate_native_model_coefficients.py](../engineering/scripts/generate_native_model_coefficients.py) | `header`, `df_header`, `table` | Compile-time C++ coefficient header generation |
| Python model queries | [python/physical_models/fluid_props.py](../python/physical_models/fluid_props.py) | `FLUIDS`, `FluidModel`, `get`, `flow_model`, `check_water_state` | Runtime per-fluid dispatch and phase guards |
| Python model queries | [python/physical_models/nu_correlations.py](../python/physical_models/nu_correlations.py) | `nu_from_Re`, `nu_vec`, `nu_water_topo`, `nu_sco2_topo`, `nu_sco2_selected`, `sco2_effective_nu_config`, `record_raw_nu_range`, `warn_sco2_nu_evidence` | Public Nu wrappers and range/evidence notices |
| Python model queries | [python/physical_models/design_fluids.py](../python/physical_models/design_fluids.py) | `nu_re_window`, `fluid_nu`, `record_native_design_ranges` | Quick Design and GUI preview fluid Nu and `Re` bounds **(new fluid)** |
| Python model queries | [python/physical_models/tpms_calc.py](../python/physical_models/tpms_calc.py), [tpms_props.py](../python/physical_models/tpms_props.py) | `nu_re_window`, `model_h_coefficients`, `record_temperature_ranges` | Shared `Re` bounds for standalone inlet warnings, Quick Design, and GUI previews, plus model-h polynomials and temperature ranges **(new fluid)** |
| Design screening | [python/applications/design/sensitivity.py](../python/applications/design/sensitivity.py) | `sweep_row` | Air-only screening with CFD pressure loss and an assumed 40 K difference for heat per unit volume |
| Python native adapters | [python/cpp_interface/_native_preparation_case.py](../python/cpp_interface/_native_preparation_case.py), [_native_preparation_3d.py](../python/cpp_interface/_native_preparation_3d.py), [_native_properties.py](../python/cpp_interface/_native_properties.py) | `_FLUIDS`, `_Inlet`, `_Nu`, `pack_input`, `empirical`, `nu_inputs`, `nusselt` | C ABI fluid codes, 2D/3D input structs, and direct property/Nu calls |
| Python native bindings | [native_preparation.py](../python/cpp_interface/native_preparation.py), [inlet_properties.py](../python/cpp_interface/inlet_properties.py), [preparation_host.py](../python/cpp_interface/preparation_host.py) | `pack_input`, `pack_volume_input`, `query_values`, `pack_nu`, `validate_saved_resources` | Pack ABI inputs, copy outputs and release native results for full preparation and standalone inlet queries |
| Python preparation | [2D host](../python/preprocess/two_d/preparation.py), [3D host](../python/preprocess/three_d/preparation.py), [shared callbacks](../python/preprocess/preparation.py) | `prepare_case`, `PreparationObservers`, `model_metadata` | Build `CaseData` from native results and record warnings |
| Quick Design preparation | [Preparation host](../python/preprocess/quick_design.py), [native binding](../python/cpp_interface/quick_preparation.py) | `prepare_quick_design`, `pressure_fractions`, `run_preparation` | The host selects fluid models and builds `CaseData`. The binding packs the inputs and copies prepared fields before release. |
| Python solver hosts and adapters | [python/solvers/full_2d.py](../python/solvers/full_2d.py), [full_3d.py](../python/solvers/full_3d.py), [python/cpp_interface/full_2d_stage.py](../python/cpp_interface/full_2d_stage.py), [full_3d_stage.py](../python/cpp_interface/full_3d_stage.py), [saved_plane.py](../python/cpp_interface/solver_library/saved_plane.py), [saved_volume.py](../python/cpp_interface/solver_library/saved_volume.py) | `full_2d_stage.run_stage`, `saved_plane.saved_case`, `validate_saved_case`, `full_3d_stage.run_stage`, `saved_volume.pack_input`, `saved_volume.finish_saved_case`, `run_case` | Stage-2 fluid ID packing, Nu options, and saved-case execution |
| C++ native | [native/include/tpmshx/fluid_properties.hpp](../native/include/tpmshx/fluid_properties.hpp), [property_kernels.hpp](../native/numerics/property_kernels.hpp), [native/numerics/fluid_properties.cpp](../native/numerics/fluid_properties.cpp) | `enum class Fluid`, `uses_co2_eos`, `model_h_coefficients`, `nusselt_floor`, `PropertyEvaluator`, `fluid_nusselt_ratio`, `tpmshx::empirical_point`, `tpmshx::nu_point` | Core C++ property, EOS, and Nu calculations |
| C++ native | [native/preprocess/preparation_properties.hpp](../native/preprocess/preparation_properties.hpp), [preparation_properties.cpp](../native/preprocess/preparation_properties.cpp), [preparation_property_points.cpp](../native/preprocess/preparation_property_points.cpp), [property_c_api.cpp](../native/preprocess/property_c_api.cpp) | `Empirical`, `NuRoute`, `empirical_range`, `empirical`, `nu_inputs`, `nusselt`, `tpmshx_preparation_empirical_v1`, `tpmshx_preparation_nu_inputs_v1`, `tpmshx_preparation_nu_v1` | Preparation property/Nu validation and C-boundary range guards |
| C++ native | [native/preprocess/preparation_case.cpp](../native/preprocess/preparation_case.cpp), [preparation_df.cpp](../native/preprocess/preparation_df.cpp), [preparation_df_corrections.cpp](../native/preprocess/preparation_df_corrections.cpp) | `query_inlet_properties`, `prepare_case_2d`, `prepare_case_3d`, `df_experiment_scope`, `df_select` | Native 2D/3D preparation and D-F experiment scope **(new fluid)** |
| C++ native | [native/solver/enthalpy_eos.cpp](../native/solver/enthalpy_eos.cpp), [closure_ranges.hpp](../native/solver/closure_ranges.hpp), [full_2d.cpp](../native/solver/full_2d.cpp), [full_3d.cpp](../native/solver/full_3d.cpp) | `EnthalpyEOS`, `fluid_name`, `property`, `nu` | Solver EOS states, range recording, and 2D/3D thermal/flow loops **(new fluid)** |
| C++ native | [native/solver/stage_run.cpp](../native/solver/stage_run.cpp), [stage_run_3d.cpp](../native/solver/stage_run_3d.cpp), [full_3d_stage.cpp](../native/solver/full_3d_stage.cpp), [execution_report.cpp](../native/solver/execution_report.cpp), [stage_capture_2d.cpp](../native/solver/stage_capture_2d.cpp), [stage_capture_3d.cpp](../native/solver/stage_capture_3d.cpp) | Saved-stage fluid ID checks, execution reports, and capture metadata | Saved-stage 2D/3D bounds checks **(new fluid)** |
| C++ native | [native/solver/quick_design_driver.cpp](../native/solver/quick_design_driver.cpp), [quick_design_run.cpp](../native/solver/quick_design_run.cpp), [quick_design_solve.cpp](../native/solver/quick_design_solve.cpp) | Saved fluid checks and Quick Design fluid dispatch | Quick Design solver support or explicit rejection **(new fluid)** |
| GUI and saved data | [python/applications/gui/ui/builders_fluids.py](../python/applications/gui/ui/builders_fluids.py), [window_config.py](../python/applications/gui/ui/window_config.py), [main_window.py](../python/applications/gui/ui/main_window.py) | `build_fluid_sections`, `refresh_fluid_model_visibility`, `combo_fluidA`, `combo_fluidB`, `combo_sco2_nu_mode`, `_parse_fluid_label`, `sco2_nu_from_window`, `_FLUID_DEFAULTS` | GUI fluid/Nu controls, default inlet values, and config parsing |
| GUI and saved data | [python/applications/gui/ui/mixins/fluid_input.py](../python/applications/gui/ui/mixins/fluid_input.py), [case_files.py](../python/applications/gui/ui/case_files.py), [command_palette.py](../python/applications/gui/ui/command_palette.py), [sensitivity.py](../python/applications/gui/ui/sensitivity.py) | `CaseFiles.PRESET_COMBOS`, `validate_preset`, `set_sco2_nu_parameters`, `load_sco2_nu_parameters` | Auto-fill preview, preset save/load, command palette, and air-only sensitivity check |
| GUI and saved data | [python/physical_models/catalog.py](../python/physical_models/catalog.py), [native/solver/stage_saved_models.hpp](../native/solver/stage_saved_models.hpp), [python/file_io/case_io.py](../python/file_io/case_io.py), [result_io.py](../python/file_io/result_io.py) | `resolve_model`, `validate_saved_models`, `save_case`, `load_case`, `save_result`, `load_result`, `load_result_field`, `load_result_design_field`, `load_result_header` | Saved-case model resolution (`catalog.py` imports `MODEL_VERSIONS` from `model_parameters.py`) and YAML/HDF5 persistence |

- **Native library rebuild**: After you change C++ code or compiled model resources, rebuild and publish affected native libraries with [engineering/scripts/build_native_dependencies.py](../engineering/scripts/build_native_dependencies.py). Then restart Python. See [C++ integration](cpp-migration.md#native-preparation-core).
- **Saved data rule**: Follow the [public data contract](contracts/three_module_v1/README.md). Existing saved cases and results must keep their original model versions and parameters without silent replacement.
- Standalone inlet warnings use the fluid registry's canonical name to select the Reynolds number range.
- The GUI uses air when an optional fluid selector is missing or empty. Each nonempty label must name a supported fluid. Geometry and fluid previews check both sides. The air-only sensitivity sweep checks Fluid A and clears the previous heatmap if its label is invalid.

### 4. Existing tests to extend

- **Native property and Nu checks**: [tests/python/native/test_fluid_properties.py](../tests/python/native/test_fluid_properties.py) and [tests/cpp/fluid_properties_smoke.cpp](../tests/cpp/fluid_properties_smoke.cpp).
- **Python model and Nu contracts**: [tests/python/models_tm1/test_fluid_props.py](../tests/python/models_tm1/test_fluid_props.py), [tests/python/models_tm1/test_nu_correlations.py](../tests/python/models_tm1/test_nu_correlations.py), [tests/python/native_adapters/test_fluid_type_validation.py](../tests/python/native_adapters/test_fluid_type_validation.py), and [tests/python/test_sco2_nu_modes.py](../tests/python/test_sco2_nu_modes.py).
- **Catalog, config, and stage preparation**: [tests/python/models_tm1/test_catalog.py](../tests/python/models_tm1/test_catalog.py), [tests/python/test_compute_config_roundtrip.py](../tests/python/test_compute_config_roundtrip.py), [tests/python/preprocess/test_2d_tm1.py](../tests/python/preprocess/test_2d_tm1.py), [tests/python/preprocess/test_3d_tm1.py](../tests/python/preprocess/test_3d_tm1.py), and [tests/python/io_tm1/test_case_io.py](../tests/python/io_tm1/test_case_io.py).
- **GUI fluid input wiring**: [tests/python/test_fluid_input.py](../tests/python/test_fluid_input.py).

### 5. Validation and data

- A new fluid or Nu closure needs physical evidence from CFD or experiments before production use.
- Keep raw datasets in local `data/raw_data/` without committing them.
  Record provenance and bounds in [model resources](model-resources.en.md) and the [data catalog](data-catalog.en.md).
- Define temperature, pressure, `Re`, and `Pr` limits for `evaluate_applicability` and `evaluate_qualification` in [python/postprocess/api.py](../python/postprocess/api.py) (backed by [native/postprocess/result_stage.cpp](../native/postprocess/result_stage.cpp)).
- Update [capabilities](capabilities.en.md) to state what the new fluid or law supports and what stays out of scope.
- **Physical acceptance is the user's decision.** Passing unit tests, native smoke tests, or CI does not approve a physical model for design use.

<a id="new-gui-panel-or-dialog"></a>

## New GUI panel or dialog

Choose between a workbench card and a separate dialog before you edit code.
Workbench cards share the main canvas lifecycle.
Separate dialogs own their own window and background worker state.

### 1. First file to open (rule owner)

- **Workbench card**: Open [python/applications/gui/ui/builders_canvas.py](../python/applications/gui/ui/builders_canvas.py) (`build_canvas_area`) first, because it builds and registers every card in `window._canvas_cards`.
  Then open [python/applications/gui/ui/ui_builders.py](../python/applications/gui/ui/ui_builders.py) (`build_ui`, `build_param_tabs`) for the navigation rail, header bar, and right inspector drawer.
- Use `QuickDesignPage` for Quick Design input, worker control and results. A user can return to the same job after a page change. [quick_design_panel.py](../python/applications/gui/ui/quick_design_panel.py)
  Other window dialogs live in [python/applications/gui/ui/shell_dialogs.py](../python/applications/gui/ui/shell_dialogs.py) (`ShellDialogs`).
- **Published results**: Open [python/applications/gui/controllers/result_cache.py](../python/applications/gui/controllers/result_cache.py) (`ResultCache`), which is the only owner of published 2D and 3D `ComputeResult` data.

### 2. Public interface and boundary rules

- **Qt boundary rule**: Keep `PySide6` imports inside `python/applications/gui/ui/`, `python/applications/gui/controllers/`, and the GUI entry point [python/applications/gui/main.py](../python/applications/gui/main.py). The root [main.py](../main.py) selects the mode. The GUI route imports Qt.
  The only other modules that can import Qt are `python/development/runs/_smoke_boot.py` and the offscreen GUI smoke tools in `python/development/runs/smokes/`.
  Lower layers (`data_types/`, `physical_models/`, `preprocess/`, `solvers/`, `postprocess/`, `file_io/`, `run_control/`, `cpp_interface/`) must stay free of Qt.
- Each physical quantity has a symbol, stored unit, applicable dimensions and range reference on its [configuration field](../python/data_types/compute_config.py).
  Keep the default on that field and the enforced limit with its model or validator.
- Give every new configuration leaf one disposition in [`CONFIG_FIELDS`](../python/applications/gui/ui/window_config.py).
  The choices are `edited`, `derived`, `api-only` and `archive`. Bind edited leaves to their desktop controls.
  The table supplies units, defaults and validation order to the case form.
  Run [the parameter mapping check](../tests/python/test_compute_config_roundtrip.py) after a change.
- **Single result owner**: [python/applications/gui/ui/field_results.py](../python/applications/gui/ui/field_results.py) (`FieldResults.publish`) publishes one isolated `ComputeResult` to `ResultCache` (`set_result`, `get_result`, `has_results`, `mark_drawn`).
  Do not copy result fields onto `Main_Menu` attributes.
  For example, 2D zone overlays in [python/applications/gui/ui/plot_2d_results.py](../python/applications/gui/ui/plot_2d_results.py) (`finalize_plots`, `plot_temperature_3panel`, `_draw_zone_overlays`) read `result.zones` directly from `ResultCache`.
- **Background workers and teardown**: Run heavy computation in background workers.
  Keep widget updates, Matplotlib, and OpenGL on the GUI thread.
  Each page reports `is_idle()` after it delivers its terminal state and its worker exits. Closing, restart and CPU changes use that state.
  Cancel active workers cleanly in `Main_Menu.closeEvent` ([python/applications/gui/ui/main_window.py](../python/applications/gui/ui/main_window.py)).

### 3. Downstream consumers

Use the table below to find each GUI and controller file that can change.

| Layer | Path | Symbols | Role |
| --- | --- | --- | --- |
| UI construction | [python/applications/gui/ui/ui_builders.py](../python/applications/gui/ui/ui_builders.py), [builders_canvas.py](../python/applications/gui/ui/builders_canvas.py) | `build_ui`, `build_param_tabs`, `build_page_zones`, `refresh_group_badges`, `build_canvas_area`, `_build_canvas_content`, `refresh_field_controls` | Top bar, left-rail groups, workbench cards, and embedded optimization panel |
| UI construction | [python/applications/gui/ui/field_factory.py](../python/applications/gui/ui/field_factory.py), [theme_manager.py](../python/applications/gui/ui/theme_manager.py), [responsive.py](../python/applications/gui/ui/responsive.py) | `FieldFactory`, `ThemeManager`, `ResponsiveRow` | Design tokens, themed inputs, and responsive card stacking |
| Pages and jobs | [single_run.py](../python/applications/gui/ui/single_run.py), [optimize_panel.py](../python/applications/gui/ui/optimize_panel.py), [quick_design_panel.py](../python/applications/gui/ui/quick_design_panel.py) | `SingleRun`, `OptimizationPage`, `QuickDesignPage` | Start, cancellation, result delivery and worker exit |
| Dialogs and workers | [python/applications/gui/ui/background_tasks.py](../python/applications/gui/ui/background_tasks.py), [python/applications/gui/ui/main_window.py](../python/applications/gui/ui/main_window.py) | `has_active_tasks`, `Main_Menu`, `Main_Menu.closeEvent` | Shared active-task lockouts, CPU control gating, and safe shutdown |
| Controllers | [python/applications/gui/controllers/result_cache.py](../python/applications/gui/controllers/result_cache.py), [session_manager.py](../python/applications/gui/controllers/session_manager.py) | `ResultCache`, `SessionManager`, `SCHEMA_VERSION`, `load_session`, `save_session`, `load_user_presets`, `save_user_presets` | Published result store and session/preset JSON schema compatibility |
| Controllers | [python/applications/gui/controllers/signal_router.py](../python/applications/gui/controllers/signal_router.py), [worker_link.py](../python/applications/gui/controllers/worker_link.py), [user_storage.py](../python/applications/gui/controllers/user_storage.py) | `SignalRouter`, `WorkerLink` | Bulk signal disconnect on close, worker process and job control, and platform data paths/appearance files |
| Navigation and results | [python/applications/gui/ui/workbench.py](../python/applications/gui/ui/workbench.py), [field_results.py](../python/applications/gui/ui/field_results.py), [plot_2d_results.py](../python/applications/gui/ui/plot_2d_results.py) | `Workbench.canvas_tab_availability`, `update_tab_visibility`, `FieldResults.publish`, `finalize_plots`, `plot_temperature_3panel`, `_draw_zone_overlays` | Card visibility routing, result publication, and cache-backed 2D plots |
| Navigation and results | [python/applications/gui/ui/shell_shortcuts.py](../python/applications/gui/ui/shell_shortcuts.py), [builders_sidebar.py](../python/applications/gui/ui/builders_sidebar.py), [command_palette.py](../python/applications/gui/ui/command_palette.py) | `refresh_result_sidebar` | Shortcuts, bottom readout strip, and command palette entries when needed |
| Files | [case_files.py](../python/applications/gui/ui/case_files.py), [result_export.py](../python/applications/gui/ui/result_export.py) | `CaseFiles`, `ResultExport` | Case files, presets, workspace sessions, result and figure export |

- **Application layer calls**: Call public application or postprocessing entries ([python/compute.py](../python/compute.py), [python/applications/design/](../python/applications/design/), [python/applications/optimization/](../python/applications/optimization/), [python/postprocess/result_display.py](../python/postprocess/result_display.py)), not `python/cpp_interface/` directly.
- **OpenSpec UI requirements**: Do a check against the nine active `ui-*` specifications under [openspec/specs/](../openspec/specs/):
  - [ui-result-workbench](../openspec/specs/ui-result-workbench/spec.en.md) and [ui-layout-hygiene](../openspec/specs/ui-layout-hygiene/spec.en.md) (workbench cards, no horizontal scroll, `ResultCache` ownership).
  - [ui-cta-and-shortcuts](../openspec/specs/ui-cta-and-shortcuts/spec.en.md), [ui-workflow-ia](../openspec/specs/ui-workflow-ia/spec.en.md), and [ui-optimize-wizard](../openspec/specs/ui-optimize-wizard/spec.en.md) (primary actions, navigation, wizard states).
  - [ui-chinese-chrome](../openspec/specs/ui-chinese-chrome/spec.en.md), [ui-design-tokens](../openspec/specs/ui-design-tokens/spec.en.md), [ui-group-badges](../openspec/specs/ui-group-badges/spec.en.md), and [ui-results-quickswitch](../openspec/specs/ui-results-quickswitch/spec.en.md) (labels, theme tokens, badges, result switching).

### 4. Existing tests to extend

- **Headless Qt fixture setup**: [tests/python/conftest.py](../tests/python/conftest.py) sets `QT_QPA_PLATFORM=offscreen` before importing `PySide6` and creates one shared offscreen `QApplication`.
- **Dialog and panel wiring**: [tests/python/test_quick_design_panel_wiring.py](../tests/python/test_quick_design_panel_wiring.py), [tests/python/test_quick_design_dialog.py](../tests/python/test_quick_design_dialog.py), [tests/python/test_optimize_panel_wiring.py](../tests/python/test_optimize_panel_wiring.py), and [tests/python/test_main_smoke.py](../tests/python/test_main_smoke.py).
- **Result cache, overlays, and workbench state**: [tests/python/test_result_cache.py](../tests/python/test_result_cache.py), [tests/python/test_result_snapshot_lifecycle.py](../tests/python/test_result_snapshot_lifecycle.py), [tests/python/test_workbench_field_selection.py](../tests/python/test_workbench_field_selection.py), and [tests/python/test_workbench_navigation.py](../tests/python/test_workbench_navigation.py).
- **Layout and import-layer rules**: [tests/python/test_ui_layout_hygiene.py](../tests/python/test_ui_layout_hygiene.py), [tests/python/architecture/test_three_module_imports.py](../tests/python/architecture/test_three_module_imports.py), and [tests/python/models_tm1/test_model_boundary.py](../tests/python/models_tm1/test_model_boundary.py).
  Also run `python -m tm1.development.runs.tools.audit_import_graph --fail-on-violations`.
- Follow [test scope](collaboration.md#test-scope): test state changes, contracts, and cleanup, not offscreen pixel coordinates or fixed margins.

### 5. Validation and data

- Run offscreen GUI tests, layout hygiene checks, and import-graph checks from the [verification guide](verification.en.md).
- Update both `spec.md` and `spec.en.md` in any affected `openspec/specs/ui-*/` folder when UI behavior changes.
- Headless CI does not replace real desktop visual or OpenGL 3D checks on macOS and Windows. See [Qt rendering](verification.en.md#qt-rendering).
- Get user approval for undecided user-facing workflows or layout contracts before you merge them.

<a id="third-tpms-topology"></a>

## Third TPMS topology (short route)

Adding a third TPMS topology changes at least 22 core C++ and Python dispatch files before coefficients, calibration data, GUI selectors, tests, or documents.
Wait for approved calibration data before you start implementation.
Make sure unsupported topologies fail explicitly at each entry point.

### 1. First file to open (rule owner)

Open [python/data_types/compute_config.py](../python/data_types/compute_config.py) first.
It defines `TPMSType`, the Qt-free supported topology list read by `GeometryConfig` and GUI validators (`_selected_topology`).
Then open [native/include/tpmshx/fluid_properties.hpp](../native/include/tpmshx/fluid_properties.hpp) (`enum class Topology`) and [native/geometry/geometry.cpp](../native/geometry/geometry.cpp) (`phi_grid`, `topology_row`, `calibration`) for the native geometry kernel.

### 2. Public interface

- **Python ABI mapping**: Update `TOPOLOGIES`, `TOPOLOGY_CODES`, and `geometry_topology` in [python/cpp_interface/_native_values.py](../python/cpp_interface/_native_values.py) to match the C++ enum order.
- **Native enums and codes**: Update `enum class Topology` ([native/include/tpmshx/fluid_properties.hpp](../native/include/tpmshx/fluid_properties.hpp)), the `topology` code map in [native/bindings/geometry_module.cpp](../native/bindings/geometry_module.cpp), and the saved topology names in [quick_design_run.cpp](../native/solver/quick_design_run.cpp).

### 3. Downstream consumers

Use the table below to find each core dispatch, model resource, GUI, and Quick Design file.

| Layer | Path | Symbols | Role |
| --- | --- | --- | --- |
| Config and resources | [python/data_types/compute_config.py](../python/data_types/compute_config.py), [python/model_configs/model_parameters.py](../python/model_configs/model_parameters.py) | `TPMSType`, `load_model_parameters`, `load_co2_coefficients`, `load_preparation_df_parameters` | Supported topology list and JSON resource schema checks |
| Config and resources | [python/model_configs/model_parameters_v1.json](../python/model_configs/model_parameters_v1.json), [preparation_df_v1.json](../python/model_configs/preparation_df_v1.json), [co2_segment2_v1.json](../python/model_configs/co2_segment2_v1.json), [python/physical_models/df_surrogate/_prebuilt/cfd_full_core_3cell_fixed_v2.csv](../python/physical_models/df_surrogate/_prebuilt/cfd_full_core_3cell_fixed_v2.csv) | Topology coefficient rows and fixed D-F grid nodes | Geometry, Nu, CO2, and fixed D-F data tables |
| Config and resources | [engineering/scripts/generate_native_model_coefficients.py](../engineering/scripts/generate_native_model_coefficients.py) | `table`, `header`, `df_header` | Fixes generated C++ topology row order |
| Python model queries | [python/physical_models/tpms_geometry.py](../python/physical_models/tpms_geometry.py), [nu_correlations.py](../python/physical_models/nu_correlations.py), [co2_correlations.py](../python/physical_models/co2_correlations.py), [df_surrogate/full_core_3cell_fixed_v2.py](../python/physical_models/df_surrogate/full_core_3cell_fixed_v2.py) | `compute_geometry`, `compute_geometry_fields`, `sco2_nu_parameters`, `_sco2_nu`, `_topology`, `FullCore3CellFixedDFV2` | Python geometry error text (`tpms_geometry.py` validates against `TOPOLOGIES`), plus Nu, CO2, and fixed D-F dispatch |
| Python solver hosts and adapters | [python/solvers/full_2d.py](../python/solvers/full_2d.py), [full_3d.py](../python/solvers/full_3d.py), [python/cpp_interface/_native_values.py](../python/cpp_interface/_native_values.py), [_native_df.py](../python/cpp_interface/_native_df.py), [preparation_host.py](../python/cpp_interface/preparation_host.py), [full_2d_stage.py](../python/cpp_interface/full_2d_stage.py), [full_3d_stage.py](../python/cpp_interface/full_3d_stage.py), [saved_plane.py](../python/cpp_interface/solver_library/saved_plane.py), [saved_volume.py](../python/cpp_interface/solver_library/saved_volume.py) | `TOPOLOGIES`, `TOPOLOGY_CODES`, `geometry_topology`, `experiment_scope`, `selection`, `validate_saved_resources`, `saved_plane.saved_case`, `saved_volume.pack_input`, `saved_volume.finish_saved_case`, `request` | ABI code mapping, D-F scope packing, and saved sCO2 coefficients |
| C++ native | [native/geometry/geometry.cpp](../native/geometry/geometry.cpp), [native/bindings/geometry_module.cpp](../native/bindings/geometry_module.cpp), [native/numerics/fluid_properties.cpp](../native/numerics/fluid_properties.cpp) | `topology_row`, `phi_grid`, `calibration`, `topology`, `tpmshx::nu_point` | Level-set field construction, geometry binding, and Nu row lookup |
| C++ native | [native/preprocess/preparation_df.cpp](../native/preprocess/preparation_df.cpp), [preparation_df_corrections.cpp](../native/preprocess/preparation_df_corrections.cpp), [preparation_case.cpp](../native/preprocess/preparation_case.cpp), [scalar_cache.cpp](../native/preprocess/scalar_cache.cpp), [property_c_api.cpp](../native/preprocess/property_c_api.cpp), [quick_design_prepare_v2.cpp](../native/preprocess/quick_design_prepare_v2.cpp) | `topology_check`, `df_experiment_scope`, `df_select`, `geometry_index` | Fixed D-F limits, experiment scope, preparation cache, and Quick preparation |
| C++ native | [full_2d.cpp](../native/solver/full_2d.cpp), [full_3d_stage.cpp](../native/solver/full_3d_stage.cpp), [stage_run.cpp](../native/solver/stage_run.cpp), [stage_run_3d.cpp](../native/solver/stage_run_3d.cpp), [quick_design_run.cpp](../native/solver/quick_design_run.cpp), [execution_report.cpp](../native/solver/execution_report.cpp), [closure_ranges.hpp](../native/solver/closure_ranges.hpp), [stage_capture_2d.cpp](../native/solver/stage_capture_2d.cpp), [stage_capture_3d.cpp](../native/solver/stage_capture_3d.cpp) | Topology bounds checks, saved sCO2 multiplier selection, Quick Design selector, and captured topology names | Solver execution, range recording, execution reports, and result capture |
| Saved data | [native/solver/stage_saved_models.hpp](../native/solver/stage_saved_models.hpp), [python/physical_models/catalog.py](../python/physical_models/catalog.py) | `validate_saved_models`, `resolve_model` | Saved-model decoding; existing Diamond and Gyroid archives keep their identity |
| GUI | [python/applications/gui/ui/builders_domain.py](../python/applications/gui/ui/builders_domain.py), [quick_design_panel.py](../python/applications/gui/ui/quick_design_panel.py), [window_config.py](../python/applications/gui/ui/window_config.py), [sensitivity.py](../python/applications/gui/ui/sensitivity.py) | `combo_tpms`, `combo_qd_cell_topo` (local `combo_cell_topo`), `le_qd_topo`, `_selected_topology`, `SensitivityDialog._collect_fixed_params` | GUI topology widgets (`window_config.py` and `sensitivity.py` already validate against `TPMSType`) |
| Applications | [python/applications/design/sensitivity.py](../python/applications/design/sensitivity.py), [python/applications/design/select.py](../python/applications/design/select.py), [python/applications/optimization/multi_condition.py](../python/applications/optimization/multi_condition.py) | `sweep_row`, `NODES` | Air sensitivity estimates for the selected topology, Quick Design enumeration grid, and multi-condition Nu source filter |

- **Native library rebuild**: After you change C++ code or compiled model resources, rebuild and publish all four native images with [engineering/scripts/build_native_dependencies.py](../engineering/scripts/build_native_dependencies.py). Then restart Python.
- The saved 2D and 3D cases store two sCO2 Nu multipliers in Diamond and Gyroid order. Extend this fixed-size array before you add a third multiplier.

### 4. Existing tests to extend

- **Native geometry and properties**: [tests/cpp/geometry_kernel_smoke.cpp](../tests/cpp/geometry_kernel_smoke.cpp), [tests/python/test_native_geometry.py](../tests/python/test_native_geometry.py), and [tests/python/native/test_fluid_properties.py](../tests/python/native/test_fluid_properties.py).
- **Config, catalog, and GUI selection**: [tests/python/test_main_smoke.py](../tests/python/test_main_smoke.py), [tests/python/test_compute_config_roundtrip.py](../tests/python/test_compute_config_roundtrip.py), and [tests/python/models_tm1/test_catalog.py](../tests/python/models_tm1/test_catalog.py).
  Add a negative test for an unknown topology name.
  Also test that unsupported fluids or D-F modes fail explicitly.

### 5. Validation and data

- A third TPMS topology needs physical calibration data: level-set wall fit, solid tortuosity (`chi`), per-fluid Nu fits, and fixed D-F CFD tables.
- Record data sources, bounds, and unsupported combinations in [model resources](model-resources.en.md), the [data catalog](data-catalog.en.md), and [capabilities](capabilities.en.md).
- **Physical acceptance is the user's decision.**
