# TM1 Next — M0.2 Windows validation kit

Use this prototype only for local verification. Do not redistribute it or use its results for design decisions. It needs Windows x64, WebView2 and a writable installation folder. It has no model client, optimizer or TPMS lattice renderer.

## Run

1. Run `TM1-Next-M02-x64.exe` and select a new empty folder. Start `TM1.exe` inside that folder. Keep the adjacent `engine/` folder. Save `runs/` before removing the installation.
2. Select Shanghai 2D or 3D (air and water), or one of the two air regression cases. A preset change resets inputs. Edit the cell counts directly. The recommendation button queries the Worker; only the separate apply button changes the counts. In 2D, Nz stays at 1 even when the case specifies a depth.
3. Compare physical ports with the solver grid. A dashed outline marks a hidden port. The grid view draws the exterior edges of the visible faces. The opening coordinates do not move to the nearest node. The lattice tab describes the future view.
4. Run the case. Review convergence, physical checks, applicability and design qualification separately. Shanghai can converge but fail the applicability check. Inspect the original diagnostics before interpreting results. The app cannot resume paused jobs after restart.
5. In a 2D view or XY slice, switch between cell-constant values and bilinear interpolation between cell centers. The interpolation clamps to the nearest center outside the center range. Pick a point to compare original and displayed temperatures. All phases use one color range in kelvin. Rotate or zoom the 3D exterior with the pointer.

## Data flow

`src-tauri/src/engine.rs` starts the Worker on private pipes. It calls `case.preview_grid`, `model.tpms_geometry` and `model.suggest_grid`. Each run has a separate output directory. Rust reads the registered run's local metrics, requests a `tm1.field-block/0` export for the matching result ID and retains one active descriptor. `src-tauri/src/block.rs` pins directories, checks the open file and validates array layout and contents before release. The WebView accepts binary IPC and indexes the C-order little-endian Float64 arrays directly. `pack.py` is an archived Phase 0 reference, not a runtime dependency.

`stage.py` copies Worker sources from the sibling `engine-contracts` checkout. It checks each of the four published native images against its manifest and the pinned native source commit. The embedded Python runtime includes neither the Python CoolProp package nor a property-table cache. The Worker receives an empty writable table directory in the session. No development environment, prior results or WebView profile belongs in the kit.

## Rebuild on the development host

Use Git Bash in the prototype directory. `env.sh` selects the primary checkout's interpreter and published native libraries. It expects the local tool cache, MSVC toolchain and VC145 runtime. The source manifest does not contain caches, toolchains or application binaries. Use a fresh staging directory and a new installer output name if either already exists. Do not overwrite prior stages or test results.

```sh
source env.sh
pnpm install --frozen-lockfile --store-dir "$POC/tools/pnpm-store"
pnpm run build
(cd src-tauri && cargo fmt --check && cargo test --locked && cargo build --locked --release --features portable)
"$PY" -B -m pytest -q test_engine.py -o pythonpath="$TM1_ROOT/src" -o cache_dir="$POC/tmp/pytest-cache"
"$PY" -B stage.py
cp src-tauri/target/release/tm1-next.exe stage-m02/TM1.exe
MSYS_NO_PATHCONV=1 tools/nsis/nsis-3.13/makensis.exe /V2 /INPUTCHARSET UTF8 kit.nsi
"$PY" -B verify_kit.py
```

`verify_kit.py` installs into a fresh sandbox, checks staged bytes and runs `TM1.exe --self-check` in a hidden WebView with a restricted PATH. `test_engine.py` compares each saved field, grid, metric and design qualification with direct API calls on the same native images. It also compares the SHA-256 of the bytes received by JavaScript with the expected grid and three temperatures. The 24 MB transport check uses synthetic values, not a million-cell solve. These checks do not establish independent physical accuracy, clean-machine compatibility or release readiness. Audit third-party notices, dependencies and signing before distribution.
