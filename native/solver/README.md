# Native solver guide (`native/solver/`)

C++ steady single-phase solver compiled into `_tm1_solver` (interface version 2), organized into six directories:

- **`drivers/`** — top-level 2D/3D orchestrators (`full_2d.cpp`, `full_3d.cpp`, `full_3d_{properties,flow,warm_start,thermal}.cpp`, `full_{2d,3d}_stage.cpp`).
- **`flow/`** — SIMPLE momentum/pressure solvers (`simple_{2d,3d}.cpp`, `simple_pressure.cpp`, `structured_pressure_gmg.hpp`, `mac_face_projection.cpp`, `pressure_candidate.cpp`, `refinement_2d.cpp`).
- **`thermal/`** — unified coupled LTNE thermal engine (`block_thermal_gmg.*`, `coupled_gmres.*`, `coupled_newton_loop.hpp`, `model_h_{2d,3d,system}.*`, `enthalpy_{driver,eos,jacobian,sweeps}.*`, `true_h_preparation.*`, `eos_pt_table.hpp`, `temperature_driver.cpp`, `conservative_energy.cpp`).
- **`linalg/`** — linear algebra & low-level acceleration (`classical_amg*`, `superlu_*`, `anderson*.hpp`, `simd_kernels.*`).
- **`quick_design/`** — fast 1D/quasi-3D Quick Design solver (`quick_design_{driver,solve,run}.cpp`, `quick_coupled_temperature.hpp`).
- **`stage/`** — run state, checkpoint/capture buffers, execution reports, and physical ledger (`full_run_state.cpp`, `stage_run*.cpp`, `stage_capture_{2d,3d}.cpp`, `execution_report.cpp`).
