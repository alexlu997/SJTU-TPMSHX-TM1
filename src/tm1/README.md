# Python source map (`tm1`)

`pyproject.toml` configures the standard `src/` layout mapping the package `tm1` to `src/tm1/`.

- `api.py`, `compute.py` — stateless JSON API facade (`tm1.api`) and three-stage runner (`prepare_case` -> `run_case` -> `evaluate`).
- `preprocess/`, `solvers/`, `postprocess/` — public stage APIs, 2D/3D preparation (`prepare_2d.py`, `prepare_3d.py`), preflight, physical ledger, and result export.
- `cpp_interface/` — nanobind extension loaders (`extensions.py`), typed `.pyi` stubs, and stage adapters.
- `data_types/` — `ComputeConfig`, `CaseData`, `FieldResult`, `PerformanceResult`, `MetricSpec`, validation.
- `physical_models/`, `model_configs/` — standalone model queries, versioned JSON parameters, and surrogate CSV tables.
- `file_io/`, `run_control/` — HDF5/JSON I/O, cancellation tokens, provenance, and `RunControl`.
- `applications/` — desktop GUI (`gui/ui/{shell,builders,panels,plotting,vis3d,widgets,theme,mixins}`), CLI (`cli/`), Quick Design (`design/`), Bayesian optimization (`optimization/`), worker subprocess (`worker/`, `protocol/`), and run recovery (`recovery.py`).
- `dev_tools/` — environment lock checker and offscreen GUI smoke tool.
