# Source in Git Bash from the prototype directory.
export POC="$(pwd -W)"
export TEMP="$POC/tmp" TMP="$POC/tmp" TMPDIR="$POC/tmp"
export CARGO_HOME="$POC/tools/cargo" CARGO_BUILD_JOBS=6 CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_HTTP_MULTIPLEXING=false
export PATH="$PWD/tools/rust/bin:$PWD/tools/node_modules/.bin:$PATH"
export npm_config_cache="$POC/tools/npm-cache" PNPM_HOME="$POC/tools/pnpm"
export PRIMARY='E:/PostGraduate/SJTU-TPMSHX-TM1'
export PY="$(cygpath -u "$(head -n1 "$PRIMARY/.venv-path" | tr -d '\r')")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export TM1_ROOT="$(cd ../../../../engine-contracts && pwd -W)"
export PYTHONPATH="$TM1_ROOT;$TM1_ROOT/src"
export TPMSHX_GEOMETRY_EXTENSION="$PRIMARY/native/lib/windows-x64/_tm1_geometry.pyd"
export TPMSHX_PREPARATION_EXTENSION="$PRIMARY/native/lib/windows-x64/_tm1_preparation.pyd"
export TPMSHX_RESULT_EXTENSION="$PRIMARY/native/lib/windows-x64/_tm1_result.pyd"
export TPMSHX_NATIVE_SOLVER_EXTENSION="$PRIMARY/native/lib/windows-x64/_tm1_solver.pyd"
export RUFF_CACHE_DIR="$POC/tmp/ruff"
