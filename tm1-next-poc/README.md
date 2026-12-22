# TM1 Next — M0.3 Windows validation kit

Use this prototype only for local verification. Do not redistribute it or use its results for design decisions. It requires Windows x64, WebView2 and a writable installation folder. Use WebGL 2 for the 3D views. No model client or optimization service is included.

## Run

1. Run `TM1-Next-M03-x64.exe` and select a new folder. Start `TM1.exe` there. Keep the adjacent `engine/` folder and save `runs/` before removing the installation.
2. Choose an Air or Shanghai preset. Changing presets resets inputs. Choose Gyroid or Diamond. Set the grid counts manually or request a recommendation and apply it separately. Nz = 1 is always 2D, even when the geometry has a depth.
3. Compare the physical ports with the solver grid. A dashed outline marks a hidden port. The openings do not snap to grid nodes. In 3D, inspect the TPMS lattice, switch among S, A and B, and select the sampling detail. The lattice is not the solver grid. The preview pauses during a solve.
4. Run the case. Check convergence, physical checks, applicability and design qualification separately. Both Shanghai examples can converge but fail applicability. Inspect the diagnostics. The app cannot resume paused jobs after restart.
5. In 2D or an XY slice, compare original cells with bilinear interpolation between cell centers. In 3D, select the exterior, the lattice or orthogonal slices. Rotate with the pointer, zoom with the wheel, or use a camera preset. Move a slice with its slider or Shift-drag the plane. The lattice phase and temperature field are independent. The legend uses the same three-field range in kelvin. Select the 2D view if WebGL 2 is unavailable.
6. Click to inspect the original three cell temperatures. Indices start at zero. Coordinates are shown in millimeters. A lattice pick also shows a separate temperature interpolated from the triangle vertices. This is not the original cell value.

## Data flow

Rust starts one local Worker on private pipes. The Worker supplies the physical grid and ports, runs the solver and publishes `tm1.field-block/0` and `tm1.surface-mesh/0` blocks. It reads saved design fields for result meshes. The native geometry library extracts the closed phase surfaces. The Worker samples the chosen temperature at vertices by trilinear interpolation with clamping at the outermost cell centers. Rust pins the session directory, checks each descriptor, validates binary data and releases each field or mesh handle separately. The WebView uses Float64 cell values for probes and Float32 buffers for rendering. It coalesces mesh requests and discards late replies; this does not interrupt a running native extraction.

`stage.py` checks the Worker checkout and geometry ABI 5 at `a73bbe1b`, and verifies the four published native files against their manifests. Preparation, result and solver remain at `33d72a0e`. Embedded Python includes NumPy, h5py and PyYAML. The kit does not include Python CoolProp, PyVista, VTK, SciPy or cached property tables. NumPy supplies a separate OpenBLAS DLL. `pack.py` is an archived reference, not a runtime dependency.

## Rebuild on the development host

Use Git Bash in the prototype folder. `env.sh` locates the primary interpreter, published libraries, sibling `engine-contracts` checkout and local tools. The source manifest excludes tool caches, binary icons, dependencies, build output and runs. Generate icons from `make_icons.py`. Use the local MSVC and VC145 runtime, Node, offline pnpm and Cargo stores, embedded Python archive and NSIS 3.13. Use fresh stage, installer and sandbox paths; do not overwrite archived kits.

```sh
set -eo pipefail
source env.sh
"$PY" -B make_icons.py
pnpm install --offline --frozen-lockfile --store-dir "$POC/tools/pnpm-store"
pnpm run build
node --test test_geometry.mjs
(
  unset PYTHONPATH TPMSHX_GEOMETRY_EXTENSION TPMSHX_PREPARATION_EXTENSION TPMSHX_RESULT_EXTENSION TPMSHX_NATIVE_SOLVER_EXTENSION
  cd src-tauri
  cargo fmt --check
  cargo test --locked --offline
  cargo test --locked --offline real_engine -- --ignored
  cargo build --locked --offline --release --features portable
)
"$PY" -B -m pytest -q test_engine.py -o pythonpath="$TM1_ROOT/src" -o cache_dir="$POC/tmp/pytest-cache"
"$PY" -B stage.py
test ! -e TM1-Next-M03-x64.exe
MSYS_NO_PATHCONV=1 tools/nsis/nsis-3.13/makensis.exe /V3 /INPUTCHARSET UTF8 kit.nsi
"$PY" -B verify_kit.py
```

`verify_kit.py` installs into a fresh sandbox whose name includes Chinese characters and spaces. It compares every installed byte with the stage, runs a hidden WebView under a restricted PATH, and runs `check_embedded.py` with the installed interpreter. `test_engine.py` compares the four presets plus a real Air Diamond 3D solve with separate direct API runs. It verifies cell data, metrics, eligibility, wire digests, 3D picks and vertex interpolation. See `reports/m03-verification.md` after a successful run. The 24 MB transport test uses synthetic data, not a million-cell solve. These tests do not establish independent physical accuracy, clean-machine compatibility or release readiness. Audit licensing, signing and dependencies before distribution.
