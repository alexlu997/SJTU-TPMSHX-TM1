# Numerical and runtime contracts

## Stage ownership and units

- Internal physics always runs in SI units (`m`, `K`, `Pa`, `kg/s`, `W`, `m/s`), with `float64` field arrays and `int32` zone masks.
- `CaseData`, `FieldResult`, and `PerformanceResult` are immutable stage DTOs transported in memory or via HDF5/JSON (`python/file_io/`).
- Numerical layers (`preprocess`, `solvers`, `postprocess`, `physical_models`, `cpp_interface`, `applications/optimization`, `applications/design`) remain free of Qt.

## Native stages and routes

- **Flow**: steady compressible/incompressible Darcy-Forchheimer SIMPLE (`F2`) with parallel structured geometric multigrid / classical AMG / SuperLU pressure solves and staggered velocity faces.
- **Thermal**: LTNE solid-fluid coupled conservative energy (`T_a`, `T_b`, `T_s`) via unified coupled Newton-GMRES + 3D Block-GMG (`model-h`, `true-h` EOS, and constant-$c_p$ routes).
- **Quick Design**: coupled 1D/lumped solver over `(L_cell, t, Lx, Ly, Lz)` for rapid sizing and optional 3D verification.
- **Continuation**: 2D and 3D runs support cooperative cancellation (`CancelToken`), checkpoint pause (`checkpoint.h5`), and exact resume via `run.resume`.

## Qualification, applicability, and physical balances

- Every evaluated result reports mass imbalances (`mass_imbalance_rel_A`, `mass_imbalance_rel_B`), energy imbalance (`energy_imbalance_rel`), and convergence status.
- Parameter applicability uses captured calibration envelopes (`[0.9 * L, 1.1 * U]` policy for surrogate interpolation bounds) and explicitly flags extrapolated or unconverged cases without silent clamping.
- Physical invariants: positive absolute temperatures and pressures, finite positive densities/viscosities/conductivities, conserved boundary fluxes, and single-source coefficients shared between Python JSON configs and generated C++ headers.

## Local data

- Raw experimental workbooks and CFD calibration tables stay in gitignored `data/raw_data/`.
- Local runs, checkpoints, and matplotlib/XDG caches stay in gitignored `.cache/`.
