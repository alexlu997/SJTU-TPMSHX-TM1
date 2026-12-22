# Unified steady single-phase solver design

TM1 runs one unified C++ steady single-phase solver (`native/solver/`) across full 2D (`drivers/full_2d.cpp`), full 3D (`drivers/full_3d.cpp`), and Quick Design (`quick_design/quick_design_driver.cpp`).

## Architecture

1. **Preparation (`_tm1_preparation`)**: resolves grids, physical port faces, spatial TPMS geometry (`L_cell`, `t`, `epsilon`, `D_h`, `A_0`, `chi`, `K_ss`), D-F resistance fields, and inlet fluid properties into a prepared `CaseData`.
2. **Execution (`_tm1_solver`)**: runs coupled SIMPLE flow and LTNE thermal iterations (`model_h`, staggered temperature, or conservative `T-SOU`) with GIL release during native sweeps and periodic Python callbacks for progress/cancellation.
3. **Evaluation (`_tm1_result`)**: computes boundary-consistent `Q`, `dP`, `T_out`, mass/energy balances, applicability bounds, zone statistics, and qualification verdicts.

## Checkpoint and resume contract

- Checkpoints (`checkpoint.h5`) persist full primary fields (`Ta`, `Tb`, `Ts`, `P`, face velocities, drag seeds `K`/`cF`), outer/inner iteration counters, and case metadata at clean sweep boundaries.
- Resuming loads the verified checkpoint into `_tm1_solver` and continues toward the same convergence tolerances without altering physical definitions.

## Threading and determinism

- `RunControl.cpu_threads` controls native thread count; default `None` selects the runtime default.
- Deterministic summation helpers (`native/numerics/contiguous_sum.hpp`) keep reductions reproducible across runs.
