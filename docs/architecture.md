# SJTU-TPMSHX-TM1 architecture

Version 0.2 uses C++ as the only numerical backend. Full 2D, full 3D, and Quick
Design run on macOS arm64 and Windows x64. Linux x86_64 supports independent
result evaluation.

## Layering and dependency rules

```text
tm1.api / applications (cli, design, optimization, gui, worker)
        -> preprocess.api  (prepare_case) -> CaseData
        -> solvers.api     (run_case)     -> FieldResult
        -> postprocess.api (evaluate)     -> PerformanceResult
Shared support: data_types / physical_models / model_configs / file_io / run_control / cpp_interface
```

- All `src/tm1/physical_models/` calls into `src/tm1/cpp_interface/` funnel through the single internal gateway `src/tm1/physical_models/_native_gateway.py`.
- Numerical layers (`api`, `preprocess`, `solvers`, `postprocess`, `physical_models`, `cpp_interface`, `applications/design`, `applications/optimization`) remain strictly free of Qt.
- Missing native libraries or ABI mismatches fail explicitly with no numerical fallback.
- Physical constants live in `src/tm1/model_configs/model_parameters_v1.json` and `preparation_df_v1.json`; `engineering/scripts/generate_native_model_coefficients.py` generates C++ headers from them so C++ and Python never duplicate constants.

## Four native images (`native/lib/<host>/`)

| Image | Core units | Role |
| --- | --- | --- |
| `_tm1_geometry` | `native/geometry/`, `native/bindings/` | Interface 3: TPMS cell geometry, `chi/Kss`, LUT material fields, grids, ports, splines, sigmoid fields, zones. |
| `_tm1_preparation` | `native/preprocess/` (`preparation_case_{common,zoned_2d,3d}.cpp`, `preparation_case.cpp`), `native/bindings/preparation_*.cpp` | Interface 4: fluid properties, Nu, D-F, unified 2D/3D (`prepare_2d`/`prepare_3d`) and Quick preparation, inlet queries, shared EOS/sigmoid caches. |
| `_tm1_solver` | `native/solver/` (`full_3d_{properties,flow,warm_start,thermal}.cpp`, `block_thermal_gmg.cpp`, `coupled_gmres.cpp`, `model_h_system.cpp`, `enthalpy_{driver,jacobian}.cpp`, `simple_3d.cpp`), `native/bindings/solver_*.cpp` | Interface 2: SIMPLE flow, unified coupled Newton-GMRES + Block-GMG thermal solver, true-enthalpy EOS, Quick Design. |
| `_tm1_result` | `native/postprocess/` (`result_stage_metrics.cpp`, `result_stage.cpp`, `result_{core,arithmetic,metrics,balance,checks}.cpp`), `native/bindings/result_*.cpp` | Interface 3: engineering metrics (`Q`, `dP`, `T_out`), physical balances, applicability checks, zone stats, qualification. |

## Repository layout

- `main.py` — application entry point (`gui`, `worker`, `prepare`/`solve`/`postprocess`/`run`/`resume`, `summary`, `design`, `optimize`).
- `src/tm1/` — standard `src/` Python package (`tm1`); includes `api.py` (stateless JSON API + JSON Schema export), `compute.py`, stage APIs (`preprocess/`, `solvers/`, `postprocess/`), `cpp_interface/` (with `.pyi` stubs), `applications/` (`design/`, `optimization/`, `gui/`, `worker/`, `cli/`, `recovery.py`), and `dev_tools/`.
- `native/` — C++ geometry, preprocess, solver, postprocess, numerics, headers, and nanobind bindings.
- `tests/` — Python regression suite (`tests/python/`, organized by subsystem + `support/`) and standalone C++ unit/smoke tests (`tests/cpp/`).
- `examples/` — sample JSON cases (`examples/cases/`) and runnable scripts (`examples/scripts/`).
- `engineering/` — locked dependency build scripts, CMake configs, and third-party notices.
