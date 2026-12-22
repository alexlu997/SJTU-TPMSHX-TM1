# Contributor extension guide

Keep one production path per dimension and never duplicate physical constants
across C++ and Python.

## Adding a fluid or Nu closure

1. Define parameters and bounds in `src/tm1/model_configs/model_parameters_v1.json` and regenerate C++ headers (`engineering/scripts/generate_native_model_coefficients.py`).
2. Implement property / Nu kernels in `native/numerics/fluid_properties.cpp` and `native/preprocess/preparation_nu.hpp`.
3. Expose config validation in `src/tm1/data_types/compute_config.py`, `validator.py`, and `src/tm1/api.py` (`json_schemas()`).
4. Add focused regression tests in `tests/python/models/` and `tests/python/preprocess/`.

## Adding a TPMS topology

1. Add geometric and D-F coefficients to `src/tm1/model_configs/` and regenerate C++ headers.
2. Register the topology enum in `native/include/tpmshx/fluid_properties.hpp`, `native/geometry/`, and `src/tm1/data_types/compute_config.py`.
3. Extend `tests/python/models/test_tpms_calc.py` and `tests/cpp/geometry_kernel_smoke.cpp`.

## Adding a custom port template or inverse-modeling / MCP adapter

1. Pass `port_template={"kind": "partial_template", "side_A": {...}, "side_B": {...}}` directly to `tm1.applications.design.multi_fidelity.multi_fidelity_design` or `tm1.api.design_multi_fidelity`.
2. Wrap `tm1.api.simulate`, `tm1.api.design_multi_fidelity`, `tm1.api.validate_config`, and `tm1.api.json_schemas` when exposing TM1 to MCP servers, AI agents, or inverse-mapping scripts; do not couple external adapters to internal GUI or `cpp_interface` modules.

## Adding a C++ unit test

1. Add a self-contained test executable under `tests/cpp/` and register it in the matching `native/*/CMakeLists.txt` (`warning_targets` so `/W4 /WX` and `-Wall -Wextra -Wpedantic -Werror` apply).
2. Add the executable name to `engineering/scripts/build_native_dependencies.py` (`verify()`) so CI builds and runs it automatically on Windows and macOS.

## Adding a GUI panel or dialog

1. Place widgets under `src/tm1/applications/gui/ui/` (`widgets/`, `panels/`, `vis3d/`, `plotting/`) and keep numerical logic out of Qt classes.
2. Wire new pages through `src/tm1/applications/gui/ui/shell/wiring.py` and dispatch compute work via `WorkerLink` (`src/tm1/applications/gui/controllers/worker_link.py`).
3. Verify offscreen startup with `PYTHONPATH=src python -m tm1.dev_tools.smoke_ui_offscreen`.
