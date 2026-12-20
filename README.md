# SJTU-TPMSHX-TM1

TM1 calculates flow, heat transfer, and pressure drop in TPMS heat exchangers. It supports full 2D and 3D cases, Quick Design, and Bayesian optimization. C++ performs the numerical calculations; Python provides the GUI, CLI, and application APIs.

## Computation layout

| Stage | C++ source | Python entry |
| --- | --- | --- |
| Prepare | `native/preprocess/`, `native/geometry/` | `python/preprocess/api.py` (`prepare_case`) |
| Solve | `native/solver/full_2d.cpp`, `full_3d.cpp`, `quick_design_driver.cpp` | `python/solvers/api.py` (`run_case`) |
| Evaluate | `native/postprocess/result_stage.cpp` | `python/postprocess/api.py` (`evaluate`) |

Start with `python/compute.py` to trace the three-stage call order. Shared fluid properties and numerical kernels live in `native/numerics/`.

## Running TM1

Full computation and GUI support macOS arm64 (Python 3.13) and Windows x64 (Python 3.12 or 3.13). Linux x86_64 supports independent result evaluation.

```bash
python main.py                  # GUI
python main.py run case.json    # Full 2D/3D CLI solve
python main.py design ...       # Quick Design sizing
python main.py optimize ...     # Multi-condition / parametric BO
```

## Documentation

- [First run & build](docs/first-run.md) · [GUI guide](docs/gui-guide.md)
- [Architecture](docs/architecture.md) · [Native stages](docs/native-stages.md) · [Unified solver](docs/unified-solver.md)
- [Numerical contracts](docs/numerical-contracts.md) · [Three-module data contracts](docs/contracts/three_module_v1/README.md)
- [Capabilities](docs/capabilities.md) · [Model resources](docs/model-resources.md) · [Data catalog](docs/data-catalog.md)
- [Extending TM1](docs/extending.md) · [Verification](docs/verification.md) · [Python source map](python/README.md) · [Solver guide](native/solver/README.md)
