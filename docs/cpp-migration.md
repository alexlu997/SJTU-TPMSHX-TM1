# C++ numerical backend and integration

[中文](cpp-migration.zh-CN.md) | [English](cpp-migration.md)

## Architecture and backend boundary

TM1 follows a three-stage computation flow:

```text
application -> preprocess.api -> CaseData -> solvers.api -> FieldResult
                                                           -> postprocess.api -> PerformanceResult
```

Version 0.2 uses C++ as the only numerical backend.
Python keeps public application APIs, configuration, DTOs, file I/O, caches, optimization, GUI, and CLI.
Full 2D, full 3D, and Quick Design run on macOS arm64 and Windows x64.
Linux x86_64 supports independent result evaluation only.
Public `RunControl` and CLI calls default to `backend="cpp"`.
The native library path is a host control and is not stored in `CaseData`.
Missing libraries, ABI mismatches, or missing required symbols fail explicitly with no numerical fallback.
See [C++ migration history](history/cpp-migration-history.md) for version 0.1–0.2 migration stages, retired `v1`–`v11` ABIs, and archived qualification records.

<a id="cpp-core-scope"></a>

## C++ core scope

Four CPython extensions run the production numerical calculations.

| Native image | Source directory | Interface and role |
| --- | --- | --- |
| Geometry | [geometry](../native/geometry/) | Geometry extension interface 3: cell geometry, chi/Kss, grids, ports, splines, sigmoid, LUTs, zones. |
| Preparation | [preprocess](../native/preprocess/) | Preparation extension interface 3 (`_tm1_preparation`, nanobind): properties, Nu closures, fixed D-F, 2D/3D and Quick preparation. |
| Solver | [solver](../native/solver/) | Solver extension interface 2 (`_tm1_solver`): Quick Design, saved 2D (`Run2D`), and saved 3D (`Run3D`, with `take_result()` ownership). |
| Result | [postprocess](../native/postprocess/) | Result extension interface 3 (`float64` + `int32` labels): metrics, physical balances, applicability, zone statistics, and qualification. |

All active C++ stage interfaces normalize numeric buffers to `float64` and zone labels to `int32`.
The [source map](../python/README.en.md) lists C++ edit locations by responsibility.
See [kept Python responsibilities](architecture.md#retained-python-responsibilities) for the exact Python boundary.
Pure-formula test oracles remain under `tests/python/` as independent regression references.
PR CI, merged-main CI, desktop delivery, cell-cap memory checks, real 3D BO, performance, and experimental validation stay separate gates.

<a id="native-geometry-core"></a>

## Native geometry core

The independent geometry core in [geometry](../native/geometry/) calculates standard, CO2, and asymmetric cell geometry, plus chi and solid conductivity.
It also calculates grids, ports, six-direction axis maps, continuous XY/XYZ splines, sigmoid fields, linear LUTs, discrete zones, and Gaussian filtering.
One CPython extension (`_tm1_geometry`) provides all of these operations.
It uses only the C++ standard library, the marching-cubes port, and a restricted C17 FITPACK subset.
It does not link CoolProp, SuperLU, AMGCL, Eigen, or the solver runtime.
See [architecture](architecture.md#native-grids-and-design-fields) for grid and field ownership, and [fields-sources.md](../native/geometry/fields-sources.md) for provenance and BSD notices.

`python/cpp_interface/_native_geometry.py` loads `_tm1_geometry` on demand through `extensions.py`.
Geometry, grid, and zone calls use the geometry status family, where status 2 reports a domain error.
Continuous, sigmoid, and LUT calls use the field status family, where status 2 reports an allocation failure.
Python allocates each output array. The module fills it and releases the GIL during the kernel call.
XY spline objects and LUT objects keep their captured inputs until release.

Use `_tm1_geometry.abi3.so` on macOS arm64 or `_tm1_geometry.pyd` on Windows x64.
Source checkouts load from `native/lib/<host>/`, and frozen desktop packages load from `native/`.
Set `TPMSHX_GEOMETRY_EXTENSION` to an absolute prebuilt path to select another geometry extension.
Each process loads one geometry build. Start a new process to use a different build.
Historical result reading and offline postprocessing do not load this extension.
After any C++ or compiled model-data edit, rebuild the affected images and restart the process.

To fetch the locked CMake tool and nanobind source and publish geometry alone on macOS:

```sh
tm1_python="$(sed -n '1p' .venv-path)"
tm1_lock=engineering/requirements/base.txt
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch-cmake
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch-nanobind --component geometry
"$tm1_python" engineering/scripts/build_native_dependencies.py publish --component geometry --python-lock "$tm1_lock"
```

On Windows PowerShell:

```powershell
$tm1Python = Get-Content .venv-path -TotalCount 1
$tm1Lock = 'engineering/requirements/base.txt'
& $tm1Python engineering/scripts/build_native_dependencies.py fetch-cmake
& $tm1Python engineering/scripts/build_native_dependencies.py fetch-nanobind --component geometry
& $tm1Python engineering/scripts/build_native_dependencies.py publish --component geometry --python-lock $tm1Lock
```

Select `bo-macos.txt` or `bo-windows.txt` when `.venv-path` points to a BO environment.
Use `build --component geometry` and `verify --component geometry` to run steps separately with the same `--cache`.
Standalone builds write to `.cache/native-deps/build/geometry-<host>` by default.
Geometry-only publication updates `geometry-build.json` and keeps previous differing images under `previous/`.
Default full publication builds and validates all four images before one transaction publishes them together.
Each library writes its own build record (`build.json`, `geometry-build.json`, `preparation-build.json`, `result-build.json`) with `source_commit` and `source_changes`.
Failed replacement rolls back staged files and reports recovery paths.
Old solver checkpoints still require their exact kept solver runtime, prepared inputs, and controls.

Full and application CI tiers build all four images and publish them as artifacts for downstream native and BO jobs.
The Python wheel includes Python modules and model resources, without native libraries.
Desktop packaging requires all four prebuilt images; see [desktop builds](desktop.en.md#可选冻结打包).

<a id="native-preparation-core"></a>

## Native preparation core

The independent preparation core in [preprocess](../native/preprocess/) calculates fluid properties, Nu closures, fixed D-F tables, experiment corrections, row projection, and complete 2D/3D/Quick preparation.
Its CMake targets (`tpmshx_preparation`, `_tm1_preparation`) reuse geometry and shared property implementations with the locked CoolProp static library and nanobind.
This project needs no solver runtime, `run_state`, SuperLU, or AMG.

`python/cpp_interface/extensions.py` loads `_tm1_preparation` (interface 3) independently on demand.
Preparation entries take structured Python inputs and optional callbacks, release the GIL during native work, and return owned nanobind handles (`PreparedFlow2D`, `PreparedCase2D`, `SigmoidPrefix`, `PreparedFlow3D`, `PreparedCase3D`, `QuickPrepared`) closed deterministically after copy or detachment.
Status 0 indicates success, 1 invalid input, 2 allocation failure, and 3 a runtime error.
Status 10, 11, or 12 indicates a water, CO2, or sCO2 state error, respectively.
The flow and Quick Design preparation entries return status 13 for scalar division by zero.
See [native stages](native-stages.md) for every active 2D, 3D, inlet-query, and Quick Design preparation entry:

- [Inlet-property query](native-stages.md#inlet-property-query): `_tm1_preparation.query_inlet_properties` returns `(status, message, failure, payload)` with 12 `float64` values in `payload` on success (unpacked to a 12-element `list` by `inlet_properties.py`), with no grid or solver.
- [Spatial total mass flow](native-stages.md#spatial-total-mass-flow): capacity, flow resolution, and complete 2D preparation for uniform, continuous XY, discrete zone, and sigmoid inputs.
- The preparation extension owns the inlet and sigmoid caches. [Preparation caches and observations](native-stages.md#preparation-caches-and-observations)
- [Existing offset geometry](native-stages.md#existing-offset-geometry): nonzero `delta_levelset` nominal thermal-side geometry and split rules.
- [Uniform 3D preparation](native-stages.md#uniform-3d-preparation): uniform, continuous XY/XYZ, and XY grid-rectangle 3D preparation via `_tm1_preparation.prepare_3d_*`.
- [Quick Design stage](native-stages.md#quick-design-stage): `_tm1_preparation.prepare_quick_design` and `_tm1_preparation.quick_pressure_fractions`.

Shared JSON and CSV authorities live in [model-resources.en.md](model-resources.en.md#当前资源与研究输出).
2D and 3D preparation share `_tm1_preparation.df_experiment_scope` for layout and HX campaign-domain checks.
Private `native/numerics/scalar_range_samples.hpp` keeps at most eight air-field scalar observations per side (original notices, extrema, and last sample) while full raw-array records keep all cells.

Separate preparation publication needs locked sources, locked CMake, and a built CoolProp archive in the same cache.
Run `fetch` and `build --component coolprop` first if CoolProp is absent.
Then run on macOS:

```sh
tm1_python="$(sed -n '1p' .venv-path)"
tm1_lock=engineering/requirements/base.txt
"$tm1_python" engineering/scripts/build_native_dependencies.py publish --component preparation --python-lock "$tm1_lock"
```

On Windows PowerShell:

```powershell
$tm1Python = Get-Content .venv-path -TotalCount 1
$tm1Lock = 'engineering/requirements/base.txt'
& $tm1Python engineering/scripts/build_native_dependencies.py publish --component preparation --python-lock $tm1Lock
```

On macOS, preparation links `coolprop-preparation-macos-arm64/libCoolProp.a` compiled with `-Os`, while the solver links `coolprop-macos-arm64/libCoolProp.a`.
Windows links one locked `Release/CoolProp.lib` archive for both roles.
Each archive keeps a `coolprop-build.json` record that publication copies into library metadata.
The runtime file is `_tm1_preparation.abi3.so` on macOS arm64 or `_tm1_preparation.pyd` on Windows x64.
Set `TPMSHX_PREPARATION_EXTENSION` to select another prebuilt path, or `TPMSHX_NATIVE_PREPARATION_EXTENSION` for desktop packaging.
Use `engineering/scripts/check_distributions.py --output-dir .cache/<dir>` to build and validate source and wheel distributions.

<a id="native-result-core"></a>

## Native result core

The C++17 result core calculates metrics, physical balances, zone statistics, applicability and qualification.
Its numerical target uses the system libraries. The nanobind extension uses CPython's 3.12 stable ABI.
The core accepts `float64` arrays and `int32` labels. The Python host calls `_tm1_result.query` with recorded
evidence and emits `RuntimeWarning` for divide-by-zero, overflow and invalid operations. File reads are independent
of the extension. [Numerical sources and notices](../native/postprocess/sources.md)

Select an absolute extension path with `TPMSHX_RESULT_EXTENSION`. Use `_tm1_result.abi3.so` on macOS or Linux x86_64
and `_tm1_result.pyd` on Windows. Each process loads one result build. Linux supports the result component.
In a minimal postprocessing environment recorded in `.venv-path`:

```sh
tm1_python="$(sed -n '1p' .venv-path)"
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch-cmake --component result
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch-nanobind --component result
"$tm1_python" engineering/scripts/build_native_dependencies.py publish --component result --python-lock engineering/requirements/postprocess.txt
```

CI builds and tests the result extension on Ubuntu 24.04 and 26.04 alongside full macOS/Windows builds.
Each `minimal-postprocess-run` job reads the saved 2D and 3D files from macOS with the result extension for its Ubuntu version.
The `minimal-postprocess` gate checks the matrix result.

## Solver cores and execution interfaces

The solver extension in [solver](../native/solver/) implements full 2D, full 3D, Quick Design, SIMPLE flow, model-h, temperature, and T-SOU conservative energy drivers.
The saved stage-run lifecycle is the only solver execution interface. Only the Python bindings call it.
The native bindings in `python/cpp_interface/` are `full_2d_stage.py`, `full_3d_stage.py`, and `quick_design.py`.
The solver hosts in `python/solvers/full_2d.py`, `python/solvers/full_3d.py`, and `python/solvers/quick_design.py` validate saved cases and build the public `FieldResult`.

- **Full 2D** uses `_tm1_solver.Run2D` to start or restore a saved case. The C++ stage in `saved_plane.hpp` owns SIMPLE with fixed-density Anderson, inlet pressure shooting, property/thermal coupling, Richardson refinement, and final certificates. Main heat duty uses W/m.
- **Full 3D** uses `_tm1_solver.Run3D` to start or restore a saved case. The C++ stage in `saved_volume.hpp` owns XYZ SIMPLE, optional coarse bootstrap, thermal-first outer coupling, and final certificates. Main heat duty uses W.
- **Quick Design (`native/include/tpmshx/quick_design_driver.hpp`, `quick_design_stage.hpp`)**: `_tm1_solver.run_quick` runs const or mean property passes on saved prepared fields with fixed analytical pressure fractions and `physical_validation=not_established`.
- **Execution reports (`execution_report.cpp`)**: `Run2D.take_result()` and `Run3D.take_result()` return resolved grids, fluids, states, property samples, `effective_settings`, and model-h balances. The 2D report adds `solver_notices`, and the 3D report adds `solver_warnings` and `cfd` labels. `QuickRun.report` gives Quick `effective_settings`, `passes`, and `notices`. The [C++ migration history](history/cpp-migration-history.md) records the retired direct-solve and C solver entries.

See [run continuation](native-stages.md#run-continuation) and [native 3D execution](native-stages.md#native-3d-execution) for exact ownership, checkpoint restoration, and control defaults.

Public Python execution passes the library path through `RunControl`:

```python
from tm1.run_control.module_ports import RunControl
from tm1.solvers.api import run_case

result = run_case(prepared_case, RunControl(
    backend="cpp", native_library="/absolute/path/to/_tm1_solver.abi3.so"))
```

Source CLI execution uses:

```bash
"$PYTHON" main.py solve case.h5 results.h5 --backend cpp \
  --native-library /absolute/path/to/_tm1_solver.abi3.so
```

### T-SOU conservative energy and actual-state audit

`solve_enthalpy` in `native/include/tpmshx/enthalpy_driver.hpp` runs `EnthalpyAlgorithm::temperature_sou` (T-SOU) for two-fluid true-h routes.
Each nonlinear step freezes actual `h`, `T`, and `cp` arrays, then runs alternating A, B, and solid sweeps with minmod enthalpy face reconstruction.
The driver damps each completed block increment by `0.6`.
Guarded HEOS PT updates refresh actual enthalpy before residual and boundary-duty checks, with no BICUBIC table, H-to-T inversion, or enthalpy clipping.
SOU recipe 2 applies six-sample Anderson proposals and accepts a proposal only when it strictly lowers the normalized coupled and equation residual maximum.
Only a complete ordinary PT/audit block can converge.
`energy_algorithm_version` in `native/solver/stage_algorithms.hpp` reports the actual executed recipe version.

`thermal_energy_audit` in `native/solver/enthalpy_sweeps.cpp` computes actual-state A/B/solid cell residuals and six outward signed boundary enthalpy duties.
Its coupled and equation ratios use `max(abs(Q_A), abs(Q_B), 1)` in W/m (2D) or W (3D).
The drivers apply the temperature update limit in K and both energy tolerances from the run settings. Each energy tolerance defaults to `0.001`.
The result stage applies a separate limit to the recorded ratios. See [result qualification by route](numerical-contracts.md#result-qualification-by-route).
Portable candidate results set `thermal_mode=conservative_energy` and record `boundary_fluxes.true_h.boundary_power`; heat is `-sum(boundary_power)` per side with no fallback reconstruction.

<a id="shared-finite-volume-temperature-consumers"></a>

## Shared finite-volume temperature consumers

Private `energy_fv_rows.hpp` supplies shared finite-volume transport, Fourier conduction, LTNE exchange, and physical-source row assembly.
Each caller owns its fluid model, face preparation, EOS updates, iteration budget, and convergence policy.
CMake applies a source-local no-contraction floating-point setting to every source file that instantiates these shared rows.

| Consumer | Driver and kept contract |
| --- | --- |
| Quick Design const/mean and standalone CC | `solve_temperature` in `temperature_driver.cpp` uses fixed pass coefficients, capacity transport, and `<= 1e-7` complete-boundary ratio. For Quick plane crossflow (`nz=1`), the [coupled solver](../native/solver/quick_coupled_temperature.hpp) updates both fluids and the solid with GMRES and ILUT. Other cases that use guarded lines take up to 4 point sweeps and a line-Newton trial with damping `0.6`. |
| Air/water full 2D temperature and full 3D CC (`Nz = 1`) | Strict `solve_model_h_2d`: integral `h(T)`, A-SOU/B-FOU with coupled Newton-GMRES/ILUT (`model_h_tface_sou_fou_strict_newton_gmres_ilut_v1`), prepared mass/K/`h_v`, physical depth scaling for 3D `Nz = 1`, and `<= 1e-7` complete-boundary ledger. |
| Air/water full 3D CC (`Nz > 1`) | Strict `solve_model_h_3d`: integral `h(T)`, SOU on both sides with coupled Newton-GMRES/ILUT (`model_h_tface_sou_sou_strict_newton_gmres_ilut_v1`), prescribed B reservoir support, asymmetric geometry, strict water/water, and `<= 1e-7` complete-boundary ledger. |
| Product model-h | Non-strict `solve_model_h_2d` (coupled Newton-GMRES/ILUT, `shared_fv_model_h_2d_sou_newton_gmres_ilut_v1`) and `solve_model_h_3d` (coupled Newton-GMRES/ILUT, `shared_fv_model_h_3d_sou_newton_gmres_ilut_v1`), keeping original qualification rules. |
| Full 3D true-h preparation | `true_h_preparation` validates CC inputs and projects staggered faces with zero temperature sweeps before the EOS solve. |
| Staggered/MAC research | Existing projection, cache, and capacity-face preparation without fullCC integral-h qualification. |
| True-h | T-SOU default in `enthalpy_driver.cpp` with independent EOS relations and physical gates. |

FullCC captures `model_enthalpy_temperature_v1` before later flow updates and returns it in `Run2D.take_result()` and `Run3D.take_result()`.
Each solved fluid stores `[c0, c1, c2, Tbase, Tref]` for quadratic `cp(T)`, solved-phase flags, residuals, source/reservoir powers, and outward `m*h(T_face)` and Fourier planes.
Nonzero fullCC manufactured volume sources stay unsupported, and prescribed B has reservoir power without a solved B residual certificate.
See [C++ migration history](history/cpp-migration-history.md) for historical N3, N5, and pre-N3 qualification records.

## Build and run native qualification checks

Locked native dependencies are defined in [dependencies-lock.toml](../engineering/native_build/dependencies-lock.toml).
They include CoolProp 8.0.0 (nine pinned CPM headers) and SuperLU 7.0.1 (three SciPy 1.18.1 double-LU corrections).
They also include AMGCL 1.5.0, Eigen 5.0.1, and CMake 4.4.4.
Third-party notices are recorded in [THIRD_PARTY_NOTICES.md](../engineering/native_build/licenses/THIRD_PARTY_NOTICES.md).
`engineering/scripts/generate_native_model_coefficients.py` generates `tpmshx/model_coefficients.hpp` and `tpmshx/preparation_df_data.hpp` under `.cache/native-deps/generated/` using only the Python standard library.

### Standalone EOS-free thermal archive check

With an existing POSIX C++17 compiler, `make`, and locked Eigen headers under `.cache/native-deps/src/Eigen-5.0.1` (`fetch-eigen`):

```sh
make -f engineering/native_build/Makefile CXX=c++
make -f engineering/native_build/Makefile check
```

From an x64 Visual Studio developer command prompt on Windows:

```bat
nmake /f engineering\native_build\Makefile.msvc check
```

This builds `.cache/native/libtpmshx_thermal.a` (or `tpmshx_thermal.lib`) with `EIGEN_MPL2_ONLY` and runs independent C++ temperature and conservative-energy tests without Python, CoolProp, or Qt.

### Full dependency build and native pytest suite

Each native component builds its independent C++ test callers alongside its extension.
The solver also builds Python test libraries, including the libraries that record model-h history.

Use the interpreter from `.venv-path` after passing environment checks:

```sh
tm1_python="$(head -n 1 .venv-path)"
"$tm1_python" -m tm1.development.runs.tools.check_locked_environment
"$tm1_python" -m pip check
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch
"$tm1_python" engineering/scripts/build_native_dependencies.py build
"$tm1_python" engineering/scripts/build_native_dependencies.py verify
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
XDG_CACHE_HOME="$PWD/.cache/xdg" \
TPMSHX_REQUIRE_NATIVE_DEPS_TESTS=1 \
"$tm1_python" -m pytest -q tests/python/native
```

`fetch` provisions locked archives; `build` and `verify` run offline and install no Python packages.
SuperLU calls run behind a pure-C error boundary with a thread-local allocation ledger so allocation failures and `ABORT` return bounded errors after cleanup.
macOS SuperLU links system Accelerate BLAS; Windows links locked portable CBLAS sources.
All 2D pressure systems and 3D systems with fewer than 480 cells use SuperLU/COLAMD.
From 480 through 2,000 cells, 3D uses classical algebraic multigrid with BiCGStab.
The solver checks the original relative pressure residual and the absolute pressure correction at every reference cell.
Both limits are 1e-10. A failed iterative solve or nonfinite AMG calculation selects SuperLU on the original system.
Above 2,000 cells, 3D uses the configured AMG tolerance. Both AMG ranges allow 200 iterations per attempt and retry a breakdown with an L2-normalized right-hand side.
The retired `TPMSHX_TRUE_H_KERNEL` override (`numba`, `cpp_sweeps_v1`) has been removed; native execution is the sole path.
`TPMSHX_REQUIRE_NATIVE_DEPS_TESTS=1` turns any missing native library or caller into a test failure.
A local macOS pass does not establish Windows compilation, execution, or desktop acceptance.
