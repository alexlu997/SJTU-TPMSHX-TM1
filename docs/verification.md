# Local checks and CI

Run checks from the repository root with the interpreter on line 1 of `.venv-path`, setting worktree-local caches:

```bash
# Lint
python -m ruff check .

# Core Python test suite (fast subset)
QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=.cache/mpl XDG_CACHE_HOME=.cache/xdg \
  python -m pytest -m "not slow and not heavy" tests/python

# Offscreen GUI startup and navigation smoke
PYTHONPATH=src QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=.cache/mpl XDG_CACHE_HOME=.cache/xdg \
  python -m tm1.dev_tools.smoke_ui_offscreen

# Environment lock verification
PYTHONPATH=src python -m tm1.dev_tools.check_locked_environment engineering/requirements/base.txt
python -m pip check
```

In a linked worktree without local native builds, export `TPMSHX_GEOMETRY_EXTENSION`, `TPMSHX_PREPARATION_EXTENSION`, `TPMSHX_RESULT_EXTENSION`, and `TPMSHX_NATIVE_SOLVER_EXTENSION` pointing to the primary checkout's `native/lib/<host>/` directory.

## CI workflows

- `.github/workflows/ci.yml`: runs `ruff check .` on Ubuntu, then builds native libraries and runs the core fast pytest suite on macOS and Windows.
- `.github/workflows/native.yml`: manual `workflow_dispatch` native build and `verify-published` check across macOS, Windows, and Linux.
