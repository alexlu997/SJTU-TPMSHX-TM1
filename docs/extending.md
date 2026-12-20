# Contributor extension guide

Keep one production path per dimension and never duplicate constants across C++ and Python.

## Adding a fluid or Nu closure

1. Define parameters and bounds in `python/model_configs/model_parameters_v1.json` and regenerate C++ headers (`engineering/scripts/generate_native_model_coefficients.py`).
2. Implement property / Nu kernels in `native/numerics/fluid_properties.cpp` and `native/preprocess/preparation_nu.hpp`.
3. Expose config validation in `python/data_types/compute_config.py` and `validator.py`.
4. Add focused regression tests in `tests/python/models_tm1/` and `tests/python/preprocess/`.

## Adding a GUI panel or dialog

1. Place widgets under `python/applications/gui/ui/` and keep numerical logic out of Qt classes.
2. Dispatch compute/query work through `WorkerLink` (`python/applications/gui/controllers/worker_link.py`).
3. Verify offscreen startup with `python -m tm1.development.runs.smokes.smoke_ui_offscreen`.

## Adding a TPMS topology

1. Add geometric and D-F coefficients to `python/model_configs/` and regenerate C++ headers.
2. Register the topology enum in `native/include/tpmshx/fluid_properties.hpp`, `native/geometry/`, and `python/data_types/compute_config.py`.
3. Extend `tests/python/models_tm1/test_tpms_calc.py` and `tests/cpp/geometry_kernel_smoke.cpp`.
