# SJTU-TPMSHX-TM1 architecture

[中文](architecture.zh-CN.md) | [English](architecture.md)

## System overview and three public stages

Version 0.2 uses C++ as the only numerical backend.
Full 2D, full 3D, and Quick Design run on macOS arm64 and Windows x64.
Linux x86_64 supports independent result evaluation only.
Production domain shapes are limited to rectangular 2D and cuboid 3D domains.
Three explicit public stages connect full runs:

```text
applications -> preprocess.api -> CaseData -> solvers.api -> FieldResult
                                                          -> postprocess.api -> PerformanceResult
                         data_types / physical_models / model_configs / file_io / run_control
```

Quick Design, saved-case runs, offline evaluation, and run recovery enter at their matching stage.
Missing native libraries, ABI mismatches, or missing active symbols fail explicitly with no numerical fallback.

<a id="four-native-libraries"></a>

## Four native images

All four stages use nanobind CPython extensions. Preparation queries and 2D, 3D, and Quick case preparation use preparation extension interface 3 (`_tm1_preparation`).
Quick Design, full 2D, and full 3D use solver extension interface 2.
An explicit `RunControl.native_library` selects the solver. A process can use byte-identical copies of its selected build. A different build requires a new process.

| Native image | Source | Interface and role |
| --- | --- | --- |
| `_tm1_geometry` | [native/bindings/](../native/bindings/) and [native/geometry/](../native/geometry/) | Geometry interface 3: TPMS cell geometry, chi/Kss, material values from LUT porosity and area, grids, ports, splines, sigmoid fields, and zones. |
| `_tm1_preparation` | [native/bindings/](../native/bindings/) and [native/preprocess/](../native/preprocess/) | Preparation interface 3 (nanobind). Properties, Nu, fixed D-F, 2D/3D/Quick preparation, inlet queries, sigmoid table interpolation, and shared inlet, sigmoid, scalar geometry and EOS caches. |
| `_tm1_solver` | [native/bindings/](../native/bindings/) and [native/solver/](../native/solver/) | Solver interface 2 (`Run2D`, `Run3D`, and Quick Design): SIMPLE flow, model-h, temperature, and T-SOU conservative energy. |
| `_tm1_result` | [native/bindings/](../native/bindings/) and [native/postprocess/](../native/postprocess/) | Result interface 3 (`float64` arrays and `int32` zone labels): metrics, physical balances, applicability checks, zone statistics, and qualification. |

Shared coefficients, bounds, and defaults come from [model_parameters_v1.json](../python/model_configs/model_parameters_v1.json) and [preparation_df_v1.json](../python/model_configs/preparation_df_v1.json).
`engineering/scripts/generate_native_model_coefficients.py` generates native C++ headers from these files with the Python standard library only.
See [native/include/tpmshx/](../native/include/tpmshx/), [tests/cpp/](../tests/cpp/), [C++ integration](cpp-migration.md#cpp-core-scope), [native stage interfaces](native-stages.md), and [C++ migration history](history/cpp-migration-history.md).

## Source, import, and native library name map

| Name or path | Role and consumers |
| --- | --- |
| Source folder [python/](../python/) | Contains the Python source tree. `[tool.setuptools.package-dir]` in [pyproject.toml](../pyproject.toml) maps `tm1` to `python`. |
| Import name `tm1` | Public package name used by every repository import and CLI module command. |
| Application start [main.py](../main.py) | The only entry for source and frozen applications. It selects `gui` (default), the CLI stages, `summary`, `design`, `optimize`, `worker` or source-only `mcp`. Command-line modes write UTF-8 text to standard output and standard error. |
| Checkout loader [tm1.py](../tm1.py) | Loads `python/__init__.py` as `tm1` when commands run from the repository root. `main.py`, the module commands of the `tm1` tools and pytest use it in a source checkout. |
| Installed wheel layout `tm1/` | Packs Python modules and declared JSON, CSV, and icon resources from `pyproject.toml`, without native libraries. [check_types.py](../engineering/scripts/check_types.py) builds the same tree through [python_source.py](../engineering/packaging/python_source.py) for `mypy`. |
| Live library directory `native/lib/<host>/` | Git-ignored path where [build_native_dependencies.py](../engineering/scripts/build_native_dependencies.py) publishes the four images for source runs. `provenance.py` defines `PUBLISHED_LIBRARY_DIR`; `extensions.py` and `module_ports.py` read it. Frozen desktop builds load `native/`. Run `build_native_dependencies.py verify-published` with the `.venv-path` interpreter for the [published native image check](verification.en.md#published-native-images). It compares published exports against the geometry, preparation, solver, and result manifests and prints each build record (`build.json` and `*-build.json`). |

## Directory owners

This table gives the contents of each directory. Do not duplicate correlations or physical constants between these layers.
The [Python layer owners](#python-layer-owners) table gives the responsibilities of the Python directories.

| Path | Contents |
| --- | --- |
| [native/bindings/](../native/bindings/) | CPython extension interfaces. The loader accepts one build of each stage per process. A byte-identical copy selects the loaded module. Start a new process to use a different build. |
| [native/preprocess/](../native/preprocess/), [native/solver/](../native/solver/), [native/postprocess/](../native/postprocess/) | C++ preparation, solving, and evaluation. |
| [native/geometry/](../native/geometry/) | C++ geometry. |
| [native/numerics/](../native/numerics/) | Common numerical functions. |
| [native/include/tpmshx/](../native/include/tpmshx/) | C and C++ headers. |
| [tests/cpp/](../tests/cpp/) | Native caller tests. |
| [python/applications/](../python/applications/) | Application workflows. GUI components are in `gui/ui/` and controllers are in `gui/controllers/`. |
| [python/preprocess/](../python/preprocess/) | Python preparation stage. It produces new `CaseData`. |
| [python/solvers/](../python/solvers/) | Python solver stage. It produces new `FieldResult`. |
| [python/postprocess/](../python/postprocess/) | Python evaluation stage. It produces new `PerformanceResult` and `MetricValue`. |
| [python/data_types/](../python/data_types/) | Portable types, including the stage data types. |
| [python/physical_models/](../python/physical_models/), [python/model_configs/](../python/model_configs/) | Standalone model queries, sigmoid NPZ files and model resources. |
| [python/file_io/](../python/file_io/), [python/run_control/](../python/run_control/) | File I/O and run controls. |
| [python/cpp_interface/](../python/cpp_interface/) | Native calls. |
| [tests/python/](../tests/python/) | Python tests. |
| [tests/agent_mcp/](../tests/agent_mcp/) | Source MCP integration tests. Only the `agent-mcp` CI job collects them. Its clean agent environment uses the restored native runtime. |
| [python/development/](../python/development/) | Validation and tools. |
| [engineering/](../engineering/) | Build scripts, packaging, and dependency locks. |

## Binding import limits

Bindings in `python/cpp_interface/` obey these import limits.
`python -m tm1.development.runs.tools.audit_import_graph --fail-on-violations` checks them.
The same audit rejects import cycles between the modules of the `ui` owner and of the `solvers` owner.

- A binding can import `run_control`, `model_configs`, and `data_types` modules, but not the modules of the stage data types.
- The stage data types are `CaseData`, `ModelRef`, `FieldResult`, `MetricSpec`, `MetricValue`, and `PerformanceResult`.
  A binding does not build these types. It imports them only under `TYPE_CHECKING`.
- The exception is `python/cpp_interface/preparation_host.py`. It imports `ModelRef` for the check of a saved model reference.
- A binding does not import stage, application, physical-model, file I/O, `compute`, or development modules.

<a id="retained-python-responsibilities"></a>

## Python layer owners

Python owns public APIs, configuration, immutable DTOs, file I/O, warning formatting, and applications under [python/](../python/).
Python verifies and writes sigmoid NPZ files. The preparation library shares inlet, sigmoid, scalar geometry and CO₂/sCO₂ caches with standalone queries.
Numerical code stays free of Qt. Outside the GUI, only the offscreen GUI smoke tools `python/development/runs/_smoke_boot.py` and `python/development/runs/smokes/` import Qt.
GUI code is in `python/applications/gui/ui/` (`Main_Menu` is in `main_window.py`) and `python/applications/gui/controllers/`. The root [main.py](../main.py) is the only application start. It calls `freeze_support()` before it selects a mode. The selected mode can then import Qt, VTK, Matplotlib or Torch as necessary. The GUI route calls `python/applications/gui/main.py`.
The window creates `SingleRun`, `OptimizationPage` and `QuickDesignPage`. Each owner starts and cancels its job and tracks worker exit. `Workbench` selects views. `FieldResults` publishes results, `ResultExport` writes data and figures, and `CaseFiles` reads and writes cases, presets and workspace sessions. The Qt-free `applications/optimization/optimization_job.py` decodes study inputs and conditions.
`applications/protocol/` owns the frame codec, message envelopes and schemas. `applications/worker/` owns the query thread, job store and job children. The GUI sends jobs through `WorkerLink`. A child and the CLI call the same run handlers in `applications/execution/recovery.py`. `applications/records.py` reads saved application evidence. See the [worker protocol](protocol.md).

The source-only `mcp` route passes external UTF-8 JSON-RPC messages to the official MCP SDK.
The layer 5 adapter, `applications/mcp_server.py`, owns the two-tool release policy and trusted settings from the public air case.
The layer 0 `applications/protocol/tool_projection.py` projects the catalog for discovery and calls.
The layer 4 `applications/worker/client.py` sends framed reads to one worker and matches replies by ID.
The host supplies paths and local diagnostics. The worker owns the physical queries. [MCP access](protocol.md#read-only-mcp-client-access)

The source import audit classifies `tests/agent_mcp/` as tests. It parses them without installing the SDK.
Only the source adapter imports the MCP SDK in production. The adapter, protocol and worker keep GUI, rendering and BO dependencies outside their import boundaries.
The protocol and worker keep model-provider SDKs outside their import boundaries.

`preprocess/preflight.py` returns grid and geometry findings for a captured `ComputeConfig`. `applications/design/sensitivity.py` evaluates one row of the air-only screening estimate. The worker evaluates the rows. The GUI shows the preflight report and heatmap and handles cell selection.

| Layer | Owner path | Responsibility |
| --- | --- | --- |
| Public entries and apps | [compute.py](../python/compute.py), [applications/](../python/applications/) | Runs the three stages. Owns GUI, CLI, Quick Design sizing, sensitivity screening, multi-condition BO, `result_adapter`, and run recovery. |
| Stage APIs | [preprocess/](../python/preprocess/), [solvers/](../python/solvers/), [postprocess/](../python/postprocess/) | Defines `prepare_case`, `run_case`, and `evaluate`, plus preflight, offline fitting, `physical_ledger`, `result_math`, `result_display`, and export. |
| Native bindings | [cpp_interface/](../python/cpp_interface/) | Loads the four native images on demand, normalizes `float64`/`int32` buffers, and emits fixed `RuntimeWarning` diagnostics. |
| Models and resources | [physical_models/](../python/physical_models/), [model_configs/](../python/model_configs/) | Owns model queries, `zone_units.py`, and versioned JSON and CSV resources. |
| Data, I/O, and controls | [data_types/](../python/data_types/), [file_io/](../python/file_io/), [run_control/](../python/run_control/) | Owns `ComputeConfig`, `CaseData`, `FieldResult`, `PerformanceResult`, `metric_spec`, file I/O, cancellation, and provenance. |
| Validation and oracles | [development/](../python/development/), [tests/python/](../tests/python/) | Owns validation and run tools. Keeps pure-formula test oracles outside runtime wheels. |

See [kept Python responsibilities](numerical-contracts.md#retained-python-responsibilities) for cache sizes and boundary rules, and [Python source map](../python/README.en.md) for module entry points.

## Cross-directory C++ edges

The four shipped native images have no link cycle.
Each CMake scope builds an independent image.
Each extension exports only its `PyInit__tm1_<stage>` initializer on macOS and Linux.
Each Windows extension also exports the 19 nanobind 3.1.0 exception symbols in the [Windows manifest](../native/bindings/nanobind-windows.exports).
Only `native/preprocess/` and `native/solver/` link separate static CoolProp archives; `native/geometry/` and `native/postprocess/` link no CoolProp.
The following compile-time dependencies cross C++ directories.

| Edge | Source or header sites | Reason |
| --- | --- | --- |
| `native/bindings/` -> `native/postprocess/` | `result_module.cpp` and `result_evidence.hpp` call the static result core. | The nanobind module owns Python objects and releases the GIL for native calculations. |
| `native/bindings/` -> `native/solver/` | `solver_module.cpp` calls the Quick Design stage. The `solver_plane*.cpp` and `solver_volume*.cpp` adapters call the saved 2D and 3D stages and the physical ports query. | The binding releases the GIL during the solve and reacquires it for callbacks. |
| `native/bindings/` -> `native/geometry/` | `geometry_module.cpp` calls the static geometry, grid, zone and field kernels. It includes `../geometry/field_{continuous,sigmoid}.hpp`. | The nanobind module owns Python objects and releases the GIL for native calculations. |
| `native/bindings/` -> `native/preprocess/` | `preparation_{module,flow,properties,df,inlet_lut,cases,quick}.cpp` call the static `tpmshx_preparation` core. | The nanobind module owns Python handles, releases the GIL for native calculations, and shares static caches across all preparation entries in one image. |
| `native/preprocess/` <-> `native/numerics/` | `native/preprocess/preparation_properties.hpp` includes `../numerics/property_kernels.hpp`. `native/numerics/df_summary.cpp` includes `tpmshx/preparation_df.hpp`. | `native/preprocess/preparation_property_points.cpp` defines the six preparation adapter functions. `native/numerics/fluid_properties.cpp` defines the shared property kernels. The preparation and solver builds use the same D-F summary function. |
| `native/solver/` -> `native/postprocess/` | `native/solver/CMakeLists.txt` compiles `native/postprocess/result_{core,arithmetic,metrics,balance}.cpp` into hidden static target `tpmshx_capture_math`. `native/solver/stage_capture_2d.cpp` includes `../postprocess/result_zone_capture.hpp`. | Reuses exact result arithmetic during solver capture and keeps `_tm1_result` standalone with no solver dependency. |
| `native/solver/` -> `native/preprocess/` | `native/solver/CMakeLists.txt` compiles `native/preprocess/preparation_{df_corrections,flow}.cpp`. `native/solver/stage_saved_models.hpp` includes `../preprocess/preparation_nu.hpp`. | Reuses D-F correction, `closure_geometry_ratio`, and Nu-route rules without linking `_tm1_preparation`, so static CoolProp registries stay separate. |
| `native/preprocess/`, `native/solver/` -> `native/geometry/` | Both CMake files add `native/geometry/` as a subdirectory. That subdirectory stops after its static targets. `native/preprocess/preparation_case.cpp` includes `../geometry/field_{continuous,lut,sigmoid}.hpp`. | Compiles grid, port, and design-field kernels statically into each isolated stage build. |
| `native/geometry/` <-> `native/numerics/` | `native/include/tpmshx/geometry.hpp` includes `tpmshx/fluid_properties.hpp` for `Topology`. `native/geometry/{grid,zones}.cpp` include `../numerics/contiguous_sum.hpp`. `native/include/tpmshx/pressure_reference.hpp` includes `tpmshx/ports.hpp`; `pressure-reference.cmake` links `tpmshx_grid` directly and `models.cmake` links it transitively. | Shares the topology enum, deterministic summation helper, and physical port-fraction code across geometry and pressure-reference targets. |
| Stages -> `native/numerics/` | `native/preprocess/` and `native/solver/` include `../numerics/contiguous_sum.hpp` and compile `native/numerics/df_summary.cpp`. `native/preprocess/` and `native/postprocess/` include `../numerics/scalar_range_samples.hpp`. `native/solver/` and `native/postprocess/` compile `native/numerics/recorded_report.cpp`. | Shares deterministic sums, range sampling, and report encoding across stages. |

## Detailed contracts

Detailed numerical, runtime, UI, and physical contracts are in [numerical and runtime contracts](numerical-contracts.md):

- <a id="native-grids-and-design-fields"></a>**Grids, design fields, and geometry status codes**: [native grids and design fields](numerical-contracts.md#native-grids-and-design-fields) (FITPACK, splines, geometry and field status codes, CO2 factors, total mass flow).
- <a id="native-preparation-solver-and-evaluation-stages"></a>**Preparation, solver routes, and execution records**: [native stages and thermal routes](numerical-contracts.md#native-preparation-solver-and-evaluation-stages) (SIMPLE F2, Anderson settings, T-SOU, model-h, fullCC, Quick Design, `full_execution_v1`).
- <a id="result-qualification-by-route"></a>**Qualification and physical balances**: [result qualification by route](numerical-contracts.md#result-qualification-by-route) and [physical balance evidence](numerical-contracts.md#physical-balance-evidence).
- <a id="captured-parameter-limits"></a>**Applicability bounds and verdicts**: [captured parameter limits](numerical-contracts.md#captured-parameter-limits) (`[0.9 * L, 1.1 * U]` policy) and [common result verdict](numerical-contracts.md#common-result-verdict).
- <a id="native-3d-continuation"></a>**Interfaces, continuation, and optimization**: [persistent interfaces](numerical-contracts.md#persistent-interfaces-and-physical-state) and [2D/3D continuation, cancellation, and BO](numerical-contracts.md#native-3d-continuation).
- <a id="ui-structure"></a>**Desktop UI and result cache**: [UI structure](numerical-contracts.md#ui-structure) (user storage, preflight, workbench modules, `ResultCache`, exports).
- <a id="physical-invariants"></a>**Physical constraints and `sF` windows**: [physical invariants](numerical-contracts.md#physical-invariants) (12 core invariants, frozen `sF` constants, and calibration velocity windows).
- <a id="local-data"></a>**Raw data layout**: [local data](numerical-contracts.md#local-data) and the [data catalog](data-catalog.en.md).

Companion documents: [public data contract](contracts/three_module_v1/README.md), [capabilities](capabilities.en.md), [model resources](model-resources.en.md), and [verification guide](verification.en.md).

<a id="extension-points"></a>

## Extension points

Use the [contributor extension guide](extending.md) to find rule owners, public interfaces, downstream consumers, and tests.
It gives full routes for a fluid, Nu closure, or GUI panel or dialog, plus a short topology route.
Keep one production path for each dimension without extra wrappers for single implementations.
