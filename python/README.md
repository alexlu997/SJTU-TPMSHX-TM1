# Python source map (`tm1`)

`pyproject.toml` maps the public package name `tm1` to `python/`. `tm1.py` loads `python/__init__.py` from a source checkout.

- `compute.py` — top-level three-stage runner (`prepare_case` -> `run_case` -> `evaluate`).
- `preprocess/`, `solvers/`, `postprocess/` — public stage APIs, preflight, physical ledger, and result export.
- `cpp_interface/` — nanobind extension loaders (`extensions.py`) and stage adapters.
- `data_types/` — `ComputeConfig`, `CaseData`, `FieldResult`, `PerformanceResult`, `MetricSpec`, validation.
- `physical_models/`, `model_configs/` — standalone model queries, versioned JSON parameters, and surrogate CSV tables.
- `file_io/`, `run_control/` — HDF5/JSON I/O, cancellation tokens, provenance, and `RunControl`.
- `applications/` — desktop GUI (`gui/`), CLI (`cli/`), Quick Design (`design/`), Bayesian optimization (`optimization/`), worker subprocess (`worker/`, `protocol/`), and run recovery (`execution/`).
- `development/runs/` — environment lock checker and offscreen GUI smoke tool.
