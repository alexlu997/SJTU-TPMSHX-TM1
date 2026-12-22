# Native stage interfaces

All four native extensions are built with CMake + nanobind 3.1.0 via `engineering/scripts/build_native_dependencies.py`.

## Active ABI versions

- `_tm1_geometry`: `INTERFACE_VERSION = 3` (`native/bindings/geometry_module.cpp`)
- `_tm1_preparation`: `INTERFACE_VERSION = 3` (`native/bindings/preparation_module.cpp`)
- `_tm1_solver`: `INTERFACE_VERSION = 2` (`native/bindings/solver_module.cpp`, `solver_plane*.cpp`, `solver_volume*.cpp`)
- `_tm1_result`: `INTERFACE_VERSION = 3` (`native/bindings/result_module.cpp`)

## Binding and loading rules

- `src/tm1/cpp_interface/extensions.py` loads at most one build of each stage per process (byte-identical copies share the loaded image; switching builds requires a new process).
- Bindings hold the GIL while unpacking/creating Python objects, copy/detach outputs into owned buffers, and release the GIL (`nb::gil_scoped_release`) around heavy native computation.
- `_tm1_preparation` and `_tm1_solver` link static CoolProp independently; `_tm1_geometry` and `_tm1_result` have no CoolProp dependency.
- All array inputs and outputs are contiguous `float64` (fields/coordinates) or `int32` (zone labels).
