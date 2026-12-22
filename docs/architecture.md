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

- All `python/physical_models/` calls into `python/cpp_interface/` funnel through the single internal gateway `python/physical_models/_native_gateway.py`.
- Numerical layers (`api`, `preprocess`, `solvers`, `postprocess`, `physical_models`, `cpp_interface`, `applications/design`, `applications/optimization`) remain strictly free of Qt.
- Missing native libraries or ABI mismatches fail explicitly with no numerical fallback.
- Physical constants live in `python/model_configs/model_parameters_v1.json` and `preparation_df_v1.json`; `engineering/scripts/generate_native_model_coefficients.py` generates C++ headers from them so C++ and Python never duplicate constants.

## Four native images (`native/lib/<host>/`)

| Image | Core units | Role |
| --- | --- | --- |
| `_tm1_geometry` | `native/geometry/`, `native/bindings/` | Interface 3: TPMS cell geometry, `chi/Kss`, LUT material fields, grids, ports, splines, sigmoid fields, zones. |
| `_tm1_preparation` | `native/preprocess/` (`preparation_case_{common,zoned_2d,3d}.cpp`, `preparation_case.cpp`), `native/bindings/preparation_*.cpp` | Interface 4: fluid properties, Nu, D-F, unified 2D/3D (`prepare_2d`/`prepare_3d`) and Quick preparation, inlet queries, shared EOS/sigmoid caches. |
| `_tm1_solver` | `native/solver/` (`full_3d_{properties,flow,warm_start,thermal}.cpp`, `block_thermal_gmg.cpp`, `coupled_gmres.cpp`, `model_h_system.cpp`, `enthalpy_{driver,jacobian}.cpp`, `simple_3d.cpp`), `native/bindings/solver_*.cpp` | Interface 2: SIMPLE flow, unified coupled Newton-GMRES + Block-GMG thermal solver, true-enthalpy EOS, Quick Design. |
| `_tm1_result` | `native/postprocess/` (`result_stage_metrics.cpp`, `result_stage.cpp`, `result_{core,arithmetic,metrics,balance,checks}.cpp`), `native/bindings/result_*.cpp` | Interface 3: engineering metrics (`Q`, `dP`, `T_out`), physical balances, applicability checks, zone stats, qualification. |

## Repository layout

- `main.py` — application entry point (`gui`, `worker`, `prepare`/`solve`/`postprocess`/`run`/`resume`, `summary`, `design`, `optimize`).
- `tm1.py` — checkout import loader mapping `tm1` to `python/`.
- `python/api.py` — stable stateless JSON API facade (`tm1.api`) with JSON Schema export for automation, inverse modeling, and MCP/agent integration.
- `python/applications/` — `design/` (Quick Design, 3D verification, `multi_fidelity.py`), `optimization/` (BO sampling, failure model, acquisition, fine-check policy/evidence/recommendations), `gui/` (`shell_wiring.py`, split panels), `worker/`, `cli/`.
- `native/` — C++ geometry, preprocess, solver, postprocess, numerics, headers, and nanobind bindings.
- `tests/` — Python regression suite (`tests/python/`, 1,626+ fast tests) and standalone C++ unit/smoke tests (`tests/cpp/`).
- `engineering/` — locked dependency build scripts, CMake configs, and third-party notices.
