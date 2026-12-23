# Third-party components in the Windows test kit

This inventory describes the local x64 validation build. It is not a complete license bundle or a redistribution approval. Do not distribute the kit. Before a release, inspect the final binaries, retain all applicable notices and license texts, and meet source, attribution and vendor redistribution requirements.

Use [pnpm-lock.yaml](pnpm-lock.yaml) and [Cargo.lock](src-tauri/Cargo.lock) for exact dependency resolution. A lock entry alone does not mean that the application ships that dependency. Cargo also resolves build tools and other platforms. Use `cargo tree --locked --target x86_64-pc-windows-msvc -e normal` and the crate manifests to check the selected runtime graph. Compare [stage.py](packaging/stage.py), `native-hashes.json`, the four native build records and the verifier's `inventory.json` and `embedded.json` with each new build. Python package versions below describe the tested environment, not a resolver lock.

## Build and test tools

The installer does not copy Node.js 22 (OpenJS Foundation, MIT plus bundled notices), pnpm 10.34.10 (pnpm contributors, MIT), TypeScript 5.9.3 (Microsoft, Apache-2.0), Vite 7.3.8, Rollup 4.71.1 or esbuild 0.28.2 (respective contributors, MIT). The React, React DOM and Three.js type declarations come from DefinitelyTyped (MIT). The web bundle contains generated code and selected runtime imports, not `node_modules`.

Rust, Cargo and rustfmt use the Rust project's MIT or Apache-2.0 terms and component notices. `tauri-build` 2.8.1 and `tauri-macros` 2.8.1 use Apache-2.0 or MIT. The build uses Microsoft Visual Studio and Windows SDK tools under Microsoft's terms. It does not install a compiler, the NSIS authoring tools, the developer Python environment, pytest (MIT) or Ruff (MIT). The installer stub and the compiled Rust runtime are separate from those tools.

## Components in the executable and installer

| Component | Attribution and terms |
| --- | --- |
| React and React DOM 19.3.1, Scheduler 0.28.0 | Meta Platforms and React contributors, MIT. |
| Three.js 0.180.0 and OrbitControls | Three.js authors and contributors, MIT. |
| lucide-react 0.577.0 | Lucide contributors, ISC. Retain the Feather portions by Cole Bemis under MIT. |
| `@tauri-apps/api` 2.13.0, Tauri 2.13.1, `tauri-runtime-wry` 2.14.0, Wry 0.58.2, Muda 0.22.3 | Tauri Programme and contributors, Apache-2.0 or MIT. Tao 0.38.0 uses Apache-2.0. |
| Rust standard library, Serde 1.0.230, serde_json 1.0.157, windows-sys 0.61.2 | Rust project, Serde contributors and Microsoft respectively, MIT or Apache-2.0 with component notices. Tokio 1.55.0 uses MIT (Tokio contributors). |
| Other Rust dependencies | Examples include ICU4X 2.4.0 (Unicode, Unicode-3.0), Brotli 9.1.6 (Brotli and Rust port contributors, BSD-3-Clause and MIT) and URL 2.5.9 (rust-url contributors, MIT or Apache-2.0). Check the selected crate sources for additional notices. |
| WebView2 bindings and loader | `webview2-com` and `webview2-com-sys` 0.39.1 contributors, MIT. The MSVC target links Microsoft's WebView2LoaderStatic under the Microsoft WebView2 SDK terms. This is not the browser runtime. |
| NSIS 3.13 installer | NSIS contributors, zlib/libpng license for the core. The script selects solid LZMA. The NSIS `COPYING` file lists the LZMA module under Common Public License 1.0. Check the installer and compressor terms separately from the payload. |

## Embedded Worker runtime

- CPython 3.13.12 for Windows x64: Python Software Foundation License Version 2 and historical terms in `engine/python/LICENSE.txt`. Retain third-party notices for the embedded distribution, including OpenSSL 3.0.18 (OpenSSL Project, Apache-2.0), libffi (MIT), SQLite 3.50.4 (public domain) and Expat (MIT).
- NumPy 2.5.4: NumPy developers, BSD-3-Clause with additional component terms in `numpy-*.dist-info/licenses`. The wheel supplies OpenBLAS (OpenBLAS Project, BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI) and GCC runtime code (Free Software Foundation, GPL-3.0-or-later WITH GCC-exception-3.1). The `libscipy_openblas64` filename does not indicate a SciPy Python installation.
- h5py 3.16.0: Andrew Collette and h5py contributors, BSD-3-Clause. The wheel includes HDF5 2.0.0 and its high-level library (The HDF Group and University of Illinois, HDF5 permissive terms), zlib (Jean-loup Gailly and Mark Adler, zlib license) and filter code. Keep `h5py-*.dist-info/licenses`, including its LZF and HDF5 notices.
- PyYAML 6.0.3: Kirill Simonov and contributors, MIT. Keep its distribution metadata and the applicable LibYAML MIT notice for the compiled extension.

## Native extensions

See the [native dependency lock](../engineering/native_build/dependencies-lock.toml) and [native notices and source records](../engineering/native_build/licenses/THIRD_PARTY_NOTICES.md) for the exact revisions, exclusions, changes and full notices. The four `.pyd` files link nanobind 3.1.0 (Wenzel Jakob, BSD-3-Clause) with Tessil robin-map (Thibaut Goetghebuer-Planchon, MIT).

The solver and preparation builds use static CoolProp 8.0.0 (CoolProp developers, MIT). Retain its separate bundled terms, including Eigen 5.0.1 (Eigen authors, MPL-2.0 and permissive notices), IF97 and REFPROP interface headers (MIT), fmt and nlohmann/json (MIT and bundled notices), Valijson (BSD-2-Clause), msgpack-c and Boost headers (Boost-1.0), NIST multicomplex (MIT and NIST notice), miniz and incbin. Keep the corresponding Eigen source available. The kit does not include a proprietary REFPROP library.

The solver includes the selected SuperLU 7.0.1 double-precision LU sources (SuperLU authors, BSD-3-Clause), COLAMD notices, portable C BLAS and selected SciPy fixes. Retain the native source and license records for the PyAMG (MIT), SciPy, NumPy, scikit-image (BSD-3-Clause), ndimage and CPython excerpts. The absence of Python packages for CoolProp, SciPy, VTK and PyVista does not remove obligations for compiled or adapted code.

## System prerequisites and runtime DLLs

Windows x64 and the Microsoft Edge WebView2 Runtime must already be available. The kit does not install the browser runtime. The application and native extensions require a compatible Microsoft Visual C++ x64 runtime. The packer copies `msvcp140.dll`, `vcruntime140.dll` and `vcruntime140_1.dll` next to embedded Python. It does not run the system redistributable installer. Check Microsoft's Visual Studio redistribution terms and host runtime availability separately.
