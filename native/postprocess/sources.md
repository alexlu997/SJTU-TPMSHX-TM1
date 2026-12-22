# Independent result core: sources and interfaces

The standalone CMake project builds the C++17 numerical core and the `_tm1_result` CPython extension.
The extension uses the locked nanobind source and CPython development files.
It does not use solver state, geometry, preparation, CoolProp, Eigen, or SuperLU.
It needs no generated model headers. Linux x86_64 support applies to this component only.
The full application retains its macOS arm64 and Windows x64 platforms.

## Numerical owners

| Source | Responsibility |
| --- | --- |
| `native/postprocess/result_core.cpp` | Checked contiguous `float64` array views, `int32` label views and diagnostic helpers. |
| `native/postprocess/result_arithmetic.cpp` | Private `float64` arithmetic and reductions used by named result calculations. |
| `native/postprocess/result_metrics.cpp` | Pressure faces, duties, mass flow, outlet values, integrated mass and Quick Design metrics. |
| `native/postprocess/result_balance.cpp` | Independent signed mass and energy balances, residual norms and zone statistics. |
| `native/postprocess/result_checks.cpp` | Range observations, qualification predicates, envelope helpers and physical mass bounds. |
| `native/numerics/scalar_range_samples.hpp` | Select scalar observations and collect extrema and bound counts. Preparation uses the same code. |
| `native/postprocess/result_stage_metrics.cpp` and `result_stage.cpp` | Full metric selection, physical balances, definitions, statuses, applicability and qualification. |
| `native/bindings/result_evidence.hpp` | Reads borrowed evidence, restores host exceptions and returns stage reports. |
| `native/bindings/result_module.cpp` and `common/` | Bind numerical operations, check typed buffers and collect floating-point diagnostics. |

`scalar_range_samples.hpp` is a private source dependency.
Preparation and result compile it separately; preparation does not link the result library.
`result_zone_capture.hpp` supplies the same checked zone query to the solver and result libraries.
The solver links the zone arithmetic statically.

Python retains DTOs, `float64`/`int32` input normalization, fixed `RuntimeWarning` diagnostics and file I/O.
The result stage owns full 2D/3D and Quick Design evidence selection, metric arithmetic, status and reason text.
The four public computation entries remain unchanged.
Independent original numerical references stay under `tests/python/`.
Production result calculations do not call those references.

## Original numerical rules and notices

The result core runs all metric, balance, zone and check calculations in IEEE-754 `float64` (`double`), with `int32` zone labels.
It does not link or call NumPy or the Python runtime.

- NumPy 2.5.4 pairwise reduction rules use the existing
  [complete BSD notice](../../engineering/native_build/licenses/numpy-LICENSE.txt).
  The reduction reference is `numpy/_core/src/umath/loops_utils.h.src`.
  `result_arithmetic.cpp` retains pairwise binary64 summation and `float64` element operations.
- CPython 3.13.2 compensated float summation uses the existing
  [complete release license](../../engineering/native_build/licenses/python-v3.13.2-LICENSE.txt).
  The reference is `Python/bltinmodule.c`, `CompensatedSum` and the float path of `builtin_sum_impl`.
  The equivalent CPython 3.12.9 float path is also used by the supported Windows interpreter.
  The port accepts a finite sequence of binary64 values already converted at the Python boundary.
  It retains correction order, nonfinite handling and the final correction condition.
  It does not implement Python's general iterable or arbitrary object summation.

Keep these source records and complete notices with binary distributions.
The source distributions also retain the CMake project, export lists, headers and independent callers.

## Python interface and ownership

The nanobind extension exports `PyInit__tm1_result` and reports `INTERFACE_VERSION = 3`.
`src/tm1/cpp_interface/extensions.py` loads it on the first result calculation. The loader records the path,
SHA-256 and a matching build record when present. Byte-identical copies share the loaded module.
Use a new process to select a different build.

The Python host checks numeric inputs before conversions. Boolean scalars, Boolean arrays and Boolean elements
of a numeric list or tuple raise `TypeError`. The native kernel reads contiguous `float64` arrays and `int32`
zone labels. NumPy owns the output buffers. Kernels accept nonfinite values and retain their floating-point
environment. The extension holds the GIL for Python objects and callbacks and releases it for long native work.

The stage query reads recorded evidence, including deferred faults. A host failure returns its original exception
before post-call warnings and catalog errors. The host restores borrowed gate values that occur in the report.
Primitives issue their ordered divide-by-zero, overflow and invalid-value warnings before mapping a numerical
failure to its Python exception. File reads are independent of the extension.

## Build and verification

Use the absolute interpreter recorded in `.venv-path` with its exact environment lock:

```sh
tm1_python="$(sed -n '1p' .venv-path)"
tm1_lock=engineering/requirements/postprocess.txt
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch-cmake --component result
"$tm1_python" engineering/scripts/build_native_dependencies.py fetch-nanobind --component result
"$tm1_python" engineering/scripts/build_native_dependencies.py publish --component result --python-lock "$tm1_lock"
```

Select the base or platform BO lock when that is the configured environment.
The build is offline after the fixed CMake tool and nanobind source are present.
Separate publication runs the C++ kernel and stage smoke tests, then checks exports and dynamic dependencies.
It writes `result-build.json` and retains a changed previous image with its matching record.
It does not build the solver or change a solver checkpoint identity.

Default source runtime paths are `native/lib/<host>/` under the repository root.
macOS and Linux use `_tm1_result.abi3.so`. Windows uses `_tm1_result.pyd`.
Frozen applications use their `native/` directory.
`TPMSHX_RESULT_EXTENSION` can select an absolute prebuilt file.
Rebuild and restart the process after a C++ change.

Local builds, platform CI, original numerical comparisons, desktop operation and experimental validation are separate evidence.
See [implementation and retirement scope](https://github.com/alexlu997/SJTU-TPMSHX-TM1/blob/main/docs/cpp-migration.md#cpp-core-scope).
