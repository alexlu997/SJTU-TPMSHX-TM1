# Native solver guide (`native/solver/`)

C++ steady single-phase solver compiled into `_tm1_solver` (interface version 2).

- **Drivers**: `full_2d.cpp`, `full_3d.cpp`, `quick_design_driver.cpp`, `stage_run.cpp`.
- **Flow (SIMPLE F2)**: `simple_2d.cpp`, `simple_3d.cpp`, `simple_pressure.cpp`, `structured_pressure_gmg.hpp`, `classical_amg.cpp`, `pressure_candidate.cpp`.
- **Thermal (LTNE)**: `model_h_2d.cpp`, `model_h_3d.cpp`, `coupled_gmres.{hpp,cpp}`, `block_thermal_gmg.{hpp,cpp}`, `coupled_thermal_linear.{hpp,cpp}`, `model_h_system.{hpp,cpp}`, `enthalpy_driver.cpp`, `temperature_driver.cpp`, `mac_face_projection.cpp`, `conservative_energy.cpp`, `energy_fv_rows.hpp`.
- **State & capture**: `full_run_state.cpp`, `stage_capture_2d.cpp`, `stage_capture_3d.cpp`, `execution_report.cpp`.
