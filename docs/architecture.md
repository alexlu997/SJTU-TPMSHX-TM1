# SJTU-TPMSHX-TM1 architecture

Version 0.2 uses C++ as the only numerical backend. Full 2D, full 3D, and Quick Design run on macOS arm64 and Windows x64. Linux x86_64 supports independent result evaluation.

## Three public stages

```text
applications -> preprocess.api (prepare_case) -> CaseData
             -> solvers.api    (run_case)     -> FieldResult
             -> postprocess.api (evaluate)    -> PerformanceResult
Shared support: data_types / physical_models / model_configs / file_io / run_control / cpp_interface
```

Missing native libraries or ABI mismatches fail explicitly with no numerical fallback.

## Four native images (`native/lib/<host>/`)

| Image | Sources | Role |
| --- | --- | --- |
| `_tm1_geometry` | `native/geometry/`, `native/bindings/` | Interface 3: TPMS cell geometry, `chi/Kss`, LUT material fields, grids, ports, splines, sigmoid fields, zones. |
| `_tm1_preparation` | `native/preprocess/`, `native/bindings/` | Interface 3: fluid properties, Nu, D-F, 2D/3D/Quick preparation, inlet queries, shared EOS/sigmoid caches. |
| `_tm1_solver` | `native/solver/`, `native/bindings/` | Interface 2: SIMPLE flow, model-h, temperature, T-SOU conservative energy, Quick Design (`Run2D`, `Run3D`, Quick). |
| `_tm1_result` | `native/postprocess/`, `native/bindings/` | Interface 3: engineering metrics (`Q`, `dP`, `T_out`), physical balances, applicability checks, zone stats, qualification. |

Shared model parameters live in `python/model_configs/model_parameters_v1.json` and `preparation_df_v1.json`; `engineering/scripts/generate_native_model_coefficients.py` generates C++ headers from them.

## Repository layout

- `main.py` — single entry point (`gui`, `worker`, `prepare`/`solve`/`postprocess`/`run`/`resume`, `summary`, `design`, `optimize`).
- `tm1.py` — checkout import loader mapping `tm1` to `python/`.
- `python/` — stage APIs, DTOs, file I/O, run controls, native bindings (`cpp_interface/`), GUI (`applications/gui/`), Quick Design (`applications/design/`), Bayesian optimization (`applications/optimization/`), and background worker (`applications/worker/`, `applications/protocol/`).
- `native/` — C++ geometry, preprocess, solver, postprocess, numerics, headers, and nanobind bindings.
- `tests/` — core Python and C++ regression suites.
- `engineering/` — native build scripts, dependency locks, and third-party licenses.
