# Source this file in Git Bash for local engine tests and packaging.
desktop=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -W)
primary=$(dirname "$(git -C "$desktop" rev-parse --path-format=absolute --git-common-dir)")
export TM1_ROOT="${TM1_ROOT:-$(dirname "$desktop")}"
export TM1_DESKTOP_TOOLS_DIR="${TM1_DESKTOP_TOOLS_DIR:-$desktop/tools}"
export TM1_NATIVE_DIR="${TM1_NATIVE_DIR:-$primary/native/lib/windows-x64}"
if [[ -z ${TM1_PYTHON:-} ]]; then
    IFS= read -r interpreter < "$primary/.venv-path" || [[ -n $interpreter ]] || return 1
    export TM1_PYTHON="${interpreter%$'\r'}"
fi
PY=$(cygpath -u "$TM1_PYTHON")
export PY PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONPATH="$TM1_ROOT;$TM1_ROOT/src"
export TPMSHX_GEOMETRY_EXTENSION="$TM1_NATIVE_DIR/_tm1_geometry.pyd"
export TPMSHX_PREPARATION_EXTENSION="$TM1_NATIVE_DIR/_tm1_preparation.pyd"
export TPMSHX_RESULT_EXTENSION="$TM1_NATIVE_DIR/_tm1_result.pyd"
export TPMSHX_NATIVE_SOLVER_EXTENSION="$TM1_NATIVE_DIR/_tm1_solver.pyd"
mkdir -p "$desktop/tmp"
export TEMP="$desktop/tmp" TMP="$desktop/tmp" TMPDIR="$desktop/tmp"
export RUFF_CACHE_DIR="$desktop/tmp/ruff" npm_config_cache="$desktop/tmp/npm-cache"
tools=$(cygpath -u "$TM1_DESKTOP_TOOLS_DIR")
export PATH="$tools/rust/bin:$tools/node_modules/.bin:$PATH"
if [[ -d $tools/cargo ]]; then
    export CARGO_HOME="${CARGO_HOME:-$TM1_DESKTOP_TOOLS_DIR/cargo}"
fi
if [[ -d $tools/pnpm-store ]]; then
    export npm_config_store_dir="$TM1_DESKTOP_TOOLS_DIR/pnpm-store"
fi
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}" CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0
