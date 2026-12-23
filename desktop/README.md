# TM1 Next desktop for Windows x64

Use this kit for local verification only. Do not redistribute it or use its results for design decisions. It requires WebView2 and a writable installation directory. Use WebGL 2 for 3D views. The kit has no AI client or optimization service.

## Migration boundary

Phase 1 imports 42 UTF-8 files from the 44-file Phase 0 source list. It excludes the reference packer `pack.py` and the one-time Rust downloader `bootstrap.py`. It does not import dependencies, generated icons, builds, installers, sandboxes, reports or runs. The Qt application and the engine stay in the repository outside `desktop/`.

- `frontend/` contains the React and Three.js views. `src-tauri/` contains the Windows host. The host embeds `fixtures/shanghai.json` and reads the Air cases from the engine.
- `scripts/` sets up the local environment and creates icons. `packaging/` stages the engine and builds the NSIS installer.
- `tests/` contains the engine, installed-runtime and WebView checks. `geometry.test.mjs` replaces `test_geometry.mjs`.
- [Third-party notices](THIRD_PARTY_NOTICES.md) distinguish build tools from runtime components and system prerequisites.

## Build and test

Use Git Bash in `desktop/`. Install Node 22, pnpm 10.34.10, Python 3.13, stable Rust with rustfmt, MSVC and the Windows SDK. For offline use, set `TM1_DESKTOP_TOOLS_DIR` to an existing absolute Windows path before you source `scripts/env.sh`. Its default is `desktop/tools`. The script uses `rust/bin`, `node_modules/.bin`, `cargo` and `pnpm-store` there. Set `CARGO_HOME` separately to use another Cargo cache. Do not copy a toolchain into the source tree.

Development mode uses the parent checkout (`TM1_ROOT`). The shell script finds the primary checkout through Git. It reads line 1 of `.venv-path` there and selects `native/lib/windows-x64` there. Set `TM1_PYTHON` and `TM1_NATIVE_DIR` to override those paths. Use absolute Windows paths. Install the project test dependencies in that environment. Without the script, the development host looks for `.venv-path` and published libraries in `TM1_ROOT`.

```sh
set -eo pipefail
source scripts/env.sh
"$PY" scripts/make_icons.py
pnpm install --offline --frozen-lockfile
pnpm run build
node --test tests/geometry.test.mjs
(
  cd src-tauri
  cargo fmt --check
  cargo test --locked --offline
  cargo check --locked --offline --features portable
  cargo test --locked --offline real_engine -- --ignored
  cargo build --locked --offline --release --features portable
)
(cd .. && "$PY" -m ruff check . && "$PY" -m pytest -q desktop/tests/test_engine.py)
```

Omit `--offline` for an empty dependency cache. The Desktop CI job builds the frontend, runs the Node and Rust unit tests, checks the portable feature and runs Ruff. It does not need a Python engine environment, published libraries or packaging tools. The ignored `real_engine` test and the Python integration tests need all four published libraries. Run `cargo run --locked` in `src-tauri/` for the development host.

## Build and verify a local kit

Build the portable release first. It uses only the adjacent `engine/` directory for its Worker, interpreter and libraries. Supply the Windows x64 CPython 3.13.12 embedded archive as `python.zip` in the tools directory. The script verifies its SHA-256. The host environment supplies NumPy, h5py, PyYAML and their distribution metadata. The script finds the x64 CRT in Visual Studio and NSIS in `tools/nsis/`, on PATH or in Program Files. Set `TM1_VC_CRT_DIR` to the directory that contains the runtime DLLs and `TM1_MAKENSIS` to the compiler executable to override discovery.

```sh
export TM1_SOURCE_REVISION=$(git -C "$TM1_ROOT" rev-parse HEAD)
export TM1_DESKTOP_TAG=local-1
"$PY" packaging/stage.py
"$PY" tests/verify_kit.py
```

The packer requires `TM1_SOURCE_REVISION` to match the full commit ID of HEAD. It checks the tracked Worker sources against that commit. `engine-commit.txt` records this checkout, not the native builds. `native-hashes.json` records the verified native commits, interfaces and SHA-256 values. Each published manifest must match its component, platform, digest and pinned commit and have no source changes. Geometry uses `af2d01ac` (interface 5). Preparation (5), solver (3) and result (3) use `33d72a0e`. The embedded interpreter loads all four modules and checks the geometry surface entry point.

The output directory is `TM1_DESKTOP_OUT/TM1_DESKTOP_TAG` (default `desktop/tmp/kits/local`). Choose a new tag or output root for each build. Keep the same settings for verification. The packer refuses to overwrite a prior build. It creates `stage/` and `TM1-Next-<tag>-x64.exe`. The verifier installs into `sandbox/` under a name with spaces and Chinese characters. It compares every installed file with the stage before launch, restricts PATH to System32, runs a hidden WebView2 self-check and probes the embedded interpreter. Read `reports/verification.md`, `reports/inventory.json` and `reports/embedded.json` under the output directory.

The checks compare five real solves with independent calls to the same engine API. They compare fields, design arrays, metrics, qualification, transport digests, picks and interpolation. They do not establish independent physical accuracy, clean-machine compatibility or release readiness.

## Run a case

1. Install into a new writable folder. Start `TM1.exe` there. Keep `engine/` beside it. Back up `runs/` before you remove the installation.
2. Choose an Air or Shanghai preset. A preset change resets the inputs. Choose Gyroid or Diamond. Set grid counts manually or request a recommendation and apply it separately. Nz = 1 always selects 2D.
3. Focus a compact numeric input to see its full precision. The display does not round solver inputs. Below 1120 CSS pixels, open the history or inspector drawer from the header. Press Escape to close it. Compare the physical ports with the solver grid. A dashed outline marks a hidden port. The openings do not snap to grid nodes. In 3D, inspect the lattice and select phase S, A or B and the sampling detail. The lattice is not the solver grid. The port layout tiles two wall contours per period at z = 0, y = H and x = L (only z = 0 in 2D). Each exterior arrow shows only the flow direction at one physical opening. It points toward the inlet center or away from the outlet center. No arrow implies a path inside the exchanger. The setup lattice uses port tints, not a temperature scale. The port switch controls both annotations and tints.
4. Run the case. Check convergence, physical checks, applicability and design qualification separately. Both Shanghai examples can converge but fail applicability. Inspect the diagnostics.
5. In 2D or an XY slice, compare original cells with bilinear interpolation between cell centers. In 3D, select the exterior, lattice or clipped lattice. Rotate with the pointer, zoom with the wheel or use a camera preset. In the clipped view, select X, Y (default) or Z and move the slider. The view keeps x ≤ d, y ≥ d or z ≤ d, respectively, in local coordinates. It exposes the original mesh walls without adding a cap or rebuilding the mesh. Select the phase and temperature field independently. Open display settings to change the palette, shared range and port labels. Lattice views also expose mesh detail and geometry phase. Use the arrow keys, Home or End in the palette list. Escape returns focus to the settings button. Result port labels show direction and temperature. The legend pointer tracks the selected temperature without rescaling the field. Use the inspector to read or clear the selected point.
6. Click to inspect all three original cell temperatures. Indices start at zero. The view shows coordinates in millimeters. A lattice pick also shows a separate temperature from triangle vertex interpolation. A clipped pick skips discarded intersections on both sides of the mesh. The legend pointer uses the vertex interpolation for a lattice pick and the original cell value elsewhere. Lighting and the contact shadow affect only the display. Open the header status to inspect convergence, physical checks and design qualification separately. Hover over a pressure drop to read the exact value in pascals.

## Data flow and reliability

The desktop `describe` response includes `inletsK` as a top-level pair in A/B order. Rust binds the submitted temperatures to each completed job, including checkpoint resumes. Benchmark replay reads them from the original job configuration before grid preview. This metadata does not change the metrics, descriptors or binary field block.

Rust starts one local Worker on private pipes. The Worker supplies the physical grid and ports, runs the solver and publishes `tm1.field-block/0` and `tm1.surface-mesh/0` blocks. It reads saved design fields for result meshes. The native geometry library extracts closed phase surfaces. The Worker samples the temperature at vertices by trilinear interpolation and clamps at the outermost cell centers. Rust pins the session directory, checks each descriptor, validates binary data and releases each handle. The WebView uses Float64 cell values for probes and Float32 buffers for rendering. It combines mesh requests and discards late replies without interrupting native extraction.

The desktop checks idle Workers every 250 ms and detects EOF during RPCs. Reconnect keeps inputs and starts a new session. It does not resubmit a solve. A failed resume retains the previous checkpoint in the same session. The application cannot resume paused jobs after restart. Normal exit allows 9 s for the session lock and shutdown, then up to 2 s for forced cleanup. Each Worker has a separate kill-on-close Windows job. After an abnormal exit, the next connection reclaims abandoned exchange files. It skips locked sessions and keeps saved runs.

## Optional installed tests

Run these scripts separately after packaging. Give `tests/installed_checks.py --job <air72-job.json> <air156-job.json>` two paths to completed `run.full` job files. Keep `events.jsonl` and `terminal.json` beside each `job.json` and keep the original absolute output paths valid. Run `tests/reliability.py` only on a disposable installation. It uses Node 22, a temporary loopback debugger in the isolated WebView2 profile and process-specific Windows messages. Its scale tests use device emulation, not system settings.

Use a visible, unobstructed window for benchmarks. Do not combine `--benchmark` and `--self-check`. Benchmark mode requests a topmost window and writes `benchmark-<pid>.json`. It does not hash payloads or read back pixels. WebView focus does not prove keyboard foreground ownership. Record OS cache conditions separately.

- `TM1.exe --benchmark`: measure startup through grid preview and focus, including the Worker handshake. Use a new profile for a cold run and the same profile for warm runs.
- `TM1.exe --benchmark --job <job.json>`: copy the selected job and event log to a private store and measure result export and transport. Do not count this as a solve.
- `TM1.exe --benchmark --diamond`: solve Shanghai Diamond 3D and measure three levels of lattice detail.
- `TM1.exe --benchmark --scene`: solve Shanghai 3D and alternate fields, phases, cuts and views for 30 rounds. Do not sum per-process working sets. They include shared memory and do not measure GPU memory.

`fieldExportRpc` includes HDF5 access. `tests/profile_io.py` times those reads in a separate export. Do not add the nested times to the RPC. `throughSubmitMs` ends at the first populated render submission. `throughRafMs` includes the next frame callback. Callback cadence does not measure physical presentation. Check focus, renderer, monitor, drawing buffer and triangle counts. Test real Windows DPI changes separately.
