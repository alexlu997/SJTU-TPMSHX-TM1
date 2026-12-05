# Native geometry and design-field library

This target owns the standard, CO2-table and asymmetric geometry calculations.
It also owns grids, physical ports, axis maps, continuous XY/XYZ fields, sigmoid, linear LUTs, zones and Gaussian filtering.
It has no link dependency on the full solver, CoolProp, Eigen, SuperLU or AMGCL.
The build uses generated model data, the C++ standard runtime and a restricted C17 FITPACK subset.
The numerical kernels do not call Python, NumPy or scikit-image at runtime.
The Python application uses the nanobind extension `_tm1_geometry`.
There is no runtime compiler, source download or numerical fallback.

## Build and interfaces

The standalone entry is [CMakeLists.txt](CMakeLists.txt).
The full [dependency pilot](../solver/CMakeLists.txt) adds the same target directory.
It does not define a second geometry implementation.

| Target | Interface or check |
| --- | --- |
| `tpmshx_grid` | Shared static grid/port owner, also used by the pressure solver. |
| `tpmshx_xy_fitpack` | Restricted C17 bivariate first-fit interpolation. |
| `tpmshx_fields` | Static continuous, sigmoid and LUT calculations. |
| `tpmshx_geometry` | Static C++ calculation core. |
| `_tm1_geometry` | CPython stable-ABI extension linked to that core. |
| `geometry_kernel_smoke` | C++ caller for direct geometry rules and synthetic inputs. |

The extension module is [geometry_module.cpp](../bindings/geometry_module.cpp). Its macOS export list is [geometry.exports](../bindings/geometry.exports).
Direct C++ interfaces include [geometry.hpp](../include/tpmshx/geometry.hpp), [grid.hpp](../include/tpmshx/grid.hpp) and [ports.hpp](../include/tpmshx/ports.hpp).
The [C++ caller](../../tests/cpp/geometry_kernel_smoke.cpp) compares inclusive counts with a direct voxel scan and the Gaussian filter with a direct sum.
It also checks the grid, field, standard, CO2 and asymmetric kernels, their errors and injected model or node data.
A caller result is separate from full numerical, platform and desktop acceptance.

Use the [configured project interpreter](../../README.md) from the repository root.
The [build script](../../engineering/scripts/build_native_dependencies.py) has these actions:

| Action | Scope |
| --- | --- |
| `fetch-cmake` | Fetch and check only the existing locked CMake tool. |
| `fetch-nanobind` | Fetch and check only the locked nanobind source. |
| `build --component geometry` | Generate model data, then configure and build this standalone target and the extension. |
| `verify --component geometry` | The command compares the CMake version with the version in the lock file. It runs the kernel caller. It compares the extension's exported names with the names in `native/bindings/geometry.exports`. It checks the system-only dependencies and the recorded toolchain. |
| `publish --component geometry` | Build, verify and publish only geometry with `geometry-build.json`. |

Set `--python-lock` to the active interpreter's exact lock when it differs from the default base lock.
Build and CLI verification retain the lock and pip compatibility checks.
The build script uses Python for these checks and model-data generation.
The generated input is `.cache/native-deps/generated/tpmshx/model_coefficients.hpp` by default.
Set `TPMSHX_MODEL_INCLUDE_DIR` when configuring CMake with another generated include directory.
The geometry target does not configure or build the solver dependencies.

Standalone outputs go under `.cache/native-deps/build/geometry-<host>`.
The pilot and preparation builds compile only the static geometry targets.
The extension is `_tm1_geometry.abi3.so` on macOS arm64.
It is `_tm1_geometry.pyd` on Windows x64.
The kernel caller is placed beside the extension.

Source publication uses `native/lib/<host>`.
A changed geometry extension keeps its previous image and metadata under `previous/`.
Geometry-only publication does not replace solver or run-state files.
The runtime loader override is `TPMSHX_GEOMETRY_EXTENSION`. Each process loads one geometry build.
The C++ geometry interfaces need only this geometry target.
Python `tpms_geometry.compute_geometry` and the GUI prewarm use the scalar cache in the preparation library.
Publish preparation for those calls, or set `TPMSHX_PREPARATION_EXTENSION` to its build output.
Desktop packaging uses a separate prebuilt input, `TPMSHX_NATIVE_GEOMETRY_EXTENSION`.
It places geometry beside the solver and preparation libraries and the result extension in the bundle's `native/` directory.
Rebuild each affected image after changing C/C++ source or compiled model data. Then restart the process.

## Grid and design-field rules

Each migrated numerical rule has one native owner. Python keeps configuration, DTOs, array adaptation, I/O, caches, GUI and BO orchestration.
The replaced Python interpolation, overlap, zone and filter bodies are retired.
Independent references remain under `tests/python/`; production does not import them.
No numerical callback into Python, new framework or runtime fallback is used.

Grid construction normalizes real scalar inputs to `float64` and keeps allocation ties and final-cell compensation.
GUI adaptive counts and three-dimensional count suggestions also use this native owner.
Staggered and nonstaggered overlap calculations evaluate edges and widths in `float64`.
The same port loop serves preparation and full-solver double entries.
The latter keep their physical input checks. Raw inputs keep nonfinite and nonpositive arithmetic.
Python keeps configuration `set`/`sorted`, control-axis `np.linspace` and Continuous coverage validation.

Nondegenerate XY uses the SciPy 1.18.1 first-fit, `s=0` FITPACK subset.
XYZ and singleton XY axes use sequential one-dimensional fitting and sampling.
The scalar band solve is not a bitwise LAPACK/BLAS replacement.
Sigmoid retains ordered blending. The LUT keeps separate fast64/general paths, singleton axes and end-cell extrapolation.
Zone selection retains its original order. Its sigma=2 Gaussian uses radius=8, reflect boundaries and axis 0 before axis 1.
The Gaussian length remains in grid-index units. Continuous splines do not use this filter.

The geometry and field families share this extension. They have different status contracts:

| Protocol | Status 1 | Status 2 | Status 3 |
| --- | --- | --- | --- |
| Geometry, LUT material values, grid and zones | Invalid input | Domain error | Runtime error, including allocation |
| Continuous fields and sigmoid | Invalid input | Allocation failure | Numerical/runtime error |

The geometry mapper raises `ZeroDivisionError` for status 2. The field mapper raises `MemoryError` for status 2.
Python allocates each output array. The module accepts only C-contiguous arrays of the expected type and checks each element count.
Outputs remain unchanged on failure. No C++ exception crosses the module boundary. Each call returns a status and a message.
An `XYFit` object owns its fitted coefficients until Python releases it.
The geometry `lut_batch` entry calculates material values from LUT porosity and area.
The preparation image interpolates the sigmoid geometry table and uses its own error mapping.
A sigmoid geometry LUT first holds a handle to a native table in the preparation image.
When Python releases the handle, the image releases the handle's reference to the table. The cache can still hold the table.
When Python code reads the table arrays, the LUT copies the axes and tables. After that copy, it holds only Python arrays and the preparation binding.
In-place table changes remain visible. Attribute rebinding does not retarget a constructed LUT.
Each query selects each table's arithmetic path from its current dtype, byte order and writability before buffer conversion.
Returned arrays do not borrow native temporary storage.

See [field sources and local changes](fields-sources.md) for algorithms, fusion rules and license duties.
The separate [preparation core](https://github.com/alexlu997/SJTU-TPMSHX-TM1/blob/main/docs/cpp-migration.md#native-preparation-core) calculates properties, DF and preparation values.
It uses preparation interface 3 and its own error mapping.
The independent [result core](https://github.com/alexlu997/SJTU-TPMSHX-TM1/blob/main/docs/cpp-migration.md#native-result-core) calculates metrics, balances, zone statistics and numerical checks.
It uses result interface 3 and does not link geometry.
See [scope and delivery records](https://github.com/alexlu997/SJTU-TPMSHX-TM1/blob/main/docs/cpp-migration.md#cpp-core-scope).
Desktop operation and experimental validation remain separate checks.

## Upstream sources

The port uses the scikit-image **0.26.0** release:

- [Cython Lewiner implementation](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/measure/_marching_cubes_lewiner_cy.pyx).
- [Lookup tables](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/measure/_marching_cubes_lewiner_luts.py).
- [Input conversion, spacing and surface-area operations](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/measure/_marching_cubes_lewiner.py).
- [Release license](https://github.com/scikit-image/scikit-image/blob/v0.26.0/LICENSE.txt).

The algorithm is credited to Thomas Lewiner, Helio Lopes, Antonio Wilson Vieira and Geovan Tavares.
Thomas Lewiner wrote the original C++ implementation in 2002.
Almar Klein ported it to Cython in 2012. scikit-image adapted that port in 2016.
This project follows the 0.26.0 Cython implementation, not the older bundled C++ example.
That example has different near-zero and interpolation rules.

The area reduction uses NumPy **2.5.4** sources:

- [Real pairwise-sum helper](https://github.com/numpy/numpy/blob/v2.5.4/numpy/_core/src/umath/loops_utils.h.src).
- [Addition reduction and its initial accumulator](https://github.com/numpy/numpy/blob/v2.5.4/numpy/_core/src/umath/loops_arithm_fp.dispatch.c.src).
- [Array power dispatch](https://github.com/numpy/numpy/blob/v2.5.4/numpy/_core/src/multiarray/number.c).
- [Release license](https://github.com/numpy/numpy/blob/v2.5.4/LICENSE.txt).

The applicable license for both excerpts is BSD-3-Clause.
Copyright 2009-2022 the scikit-image team.
Copyright (c) 2005-2025, NumPy Developers.
The complete notices are retained unchanged as
[scikit-image-LICENSE.txt](../../engineering/native_build/licenses/scikit-image-LICENSE.txt) and
[numpy-LICENSE.txt](../../engineering/native_build/licenses/numpy-LICENSE.txt).
Source distributions must retain their copyright, conditions and disclaimers.
Binary distributions must provide these notices in accompanying materials.
Do not use upstream names to endorse a derived product without permission.
These duties also apply to a geometry-only binary distribution.

The field and filter subsets use SciPy **1.18.1** sources.
The [field source record](fields-sources.md) lists fixed FITPACK, basis, LUT and ndimage references and local changes.
Retain [scipy-LICENSE.txt](../../engineering/native_build/licenses/scipy-LICENSE.txt) and [ndimage-LICENSE.txt](../../engineering/native_build/licenses/ndimage-LICENSE.txt) unchanged with the NumPy notice.
These BSD-3-Clause notices also apply when only the geometry/design-field extension is distributed.
A binary distribution of `_tm1_geometry` must also provide [nanobind.txt](../../engineering/native_build/licenses/nanobind.txt) and [robin-map.txt](../../engineering/native_build/licenses/robin-map.txt).

## Local changes and numerical rules

Standard, CO2-table, and asymmetric geometry normalize real inputs to `float64` at the Python boundary and compute in `double` in C++.
The scalar standard geometry kernel calculates `L_mm / 1000`, `L_m / N`, `t_mm / L_mm`, threshold, porosity, area density, and hydraulic diameter in `double`.
The standard and material batch operations calculate `K_ss` in `double`.
Batch L/t fields use `float64` arrays.
Effective solid conductivity evaluates `chi * (1 - epsilon) * k_s` in `double`.
Formal nonzero asymmetric preparation converts L/t and length to `float64` and computes in `double`.

The local implementation is in [native/geometry/](.).
The cell state and ambiguity tests were translated from Cython to C++17.
Lookup data were decoded into signed-byte C++ tables without changing their dimensions or order.
The port keeps all 47 non-classic tables. It has no classic, mask, normal or value output mode.
It has no PLY support and does not remove degenerate faces.
C++ vectors own the internal mesh storage instead of the Cython allocation arrays.
The native pointer boundary adds explicit dimension checks.

The port retains cube order, corner numbering, vertex reuse and center-vertex weights.
Corner tests use strict positivity and double epsilon `2^-52`.
Upstream diagnostic branches still print and continue processing.
This includes the reachable near-zero case-13 diagnostic.
The internal mesh helper supports comparison; it is not an added public C mesh API.

The asymmetric wrapper first checks extrema from the original field values.
It skips MC when `level <= minimum` or `level >= maximum`.
Raw-array calls retain the original level scalar precision in that comparison.
The extension receives separate isosurface levels and array-comparison bounds.
The Python wrapper normalizes those scalars before the call.
Masks, counts, surfaces, diameters and wall thickness remain native calculations.
Other inputs continue to the existing float32 conversion and MC logic.
The MC kernel performs its separate range check on the converted field.
This range comparison uses float32, as the original NumPy scalar comparison did.
The level remains double. Stored vertex coordinates remain float32.
The port restores NumPy axis order and the existing descent face order.
It retains duplicate vertices and zero-area triangles.
No periodic boundary is added.

Non-unit spacing promotes and scales vertex coordinates to double before area operations.
Exactly unit spacing retains the original float32 area path.
Each triangle uses the existing subtraction, cross product, square and square-root order.
The final sum keeps NumPy's eight lanes, 128-item blocks and recursive split aligned to eight elements.
The sum adds its subtotal to positive zero before division by two.
The port uses `std::sqrt`; NumPy can use a SIMD square-root operation.
Actual platform comparisons remain necessary.

CMake disables fast-math and implicit contraction for the C++ grid, field and geometry targets on Clang/GCC.
It also disables builtin pow, sin and cos substitutions for those targets.
The separate XY C target uses local `-ffp-contract=fast` and explicit `fma` directions in its Givens operations.
Gaussian uses explicit `std::fma` for the locked Apple-arm64 symmetric pair loop; other platforms keep separate multiply/add operations.
MSVC uses `/fp:strict`; explicit fused operations remain explicit.
These options preserve the intended arithmetic; they do not prove cross-platform identity.
