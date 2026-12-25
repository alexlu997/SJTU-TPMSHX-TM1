# SJTU-TPMSHX-TM1

TM1 calculates flow, heat transfer, and pressure drop in TPMS heat exchangers. It supports full 2D and 3D cases, Quick Design, and Bayesian optimization. C++ performs the numerical calculations; Python provides the GUI, CLI, and application APIs.

## Computation layout

| Stage | C++ source | Python entry |
| --- | --- | --- |
| Prepare | `native/preprocess/`, `native/geometry/` | `src/tm1/preprocess/api.py` (`prepare_case`) |
| Solve | `native/solver/` | `src/tm1/solvers/api.py` (`run_case`) |
| Evaluate | `native/postprocess/result_stage.cpp` | `src/tm1/postprocess/api.py` (`evaluate`) |

Start with `src/tm1/compute.py` to trace the three-stage call order, or `src/tm1/api.py` for the stateless JSON API (`tm1.api`). Shared fluid properties and numerical kernels live in `native/numerics/`.

## Repository map

```text
├── main.py                      # Unified CLI / GUI / worker entry point
├── src/tm1/                     # Python package (`tm1`)
│   ├── api.py, compute.py       # Stateless JSON API & three-stage runner
│   ├── preprocess/              # 2D/3D/Quick preparation & preflight
│   ├── solvers/                 # Solver stage wrappers & physical ledger
│   ├── postprocess/             # Metrics evaluation, claims & export
│   ├── cpp_interface/           # Native extension loaders & .pyi stubs
│   ├── physical_models/         # Fluid/TPMS/Nu/D-F models & surrogates
│   ├── model_configs/           # Single-source JSON parameters & units
│   ├── data_types/, file_io/, run_control/
│   ├── applications/            # cli/, design/, optimization/, gui/, worker/, protocol/
│   └── dev_tools/               # Environment lock checker & offscreen GUI smoke
├── native/                      # C++20 computational core & nanobind bindings
│   ├── geometry/, preprocess/, postprocess/, numerics/
│   ├── solver/                  # drivers/, flow/, thermal/, linalg/, quick_design/, stage/
│   ├── include/tpmshx/          # Public C++ headers
│   └── bindings/                # nanobind modules (_tm1_geometry/preparation/solver/result)
├── tests/                       # Python regression suite (tests/python/) & C++ unit tests (tests/cpp/)
├── examples/                    # Sample JSON cases (cases/) & runnable scripts (scripts/)
├── engineering/                 # Locked native build scripts, CMake modules & requirements
└── docs/                        # Architecture, API contracts, build & solver guides
```

## Running TM1

Full computation and GUI support macOS arm64 (Python 3.13) and Windows x64 (Python 3.12 or 3.13). Linux x86_64 supports independent result evaluation.

```bash
python main.py                  # GUI
python main.py run case.json    # Full 2D/3D CLI solve
python main.py design ...       # Quick Design sizing
python main.py optimize ...     # Multi-condition / parametric BO
```

## Desktop studio

The Tauri desktop studio and AI report harness moved to the standalone repository [`alexlu997/SJTU-TPMSHX-Studio`](https://github.com/alexlu997/SJTU-TPMSHX-Studio).

## Documentation

- [First run & build](docs/first-run.md) · [GUI guide](docs/gui-guide.md)
- [Architecture](docs/architecture.md) · [Native stages](docs/native-stages.md) · [Unified solver](docs/unified-solver.md)
- [API contracts](docs/api-contracts.md) · [Numerical contracts](docs/numerical-contracts.md)
- [Capabilities](docs/capabilities.md) · [Model resources](docs/model-resources.md) · [Data catalog](docs/data-catalog.md)
- [Extending TM1](docs/extending.md) · [Verification](docs/verification.md) · [Python source map](src/tm1/README.md) · [Solver guide](native/solver/README.md)
