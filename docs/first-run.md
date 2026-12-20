# Run TM1 from source

Full computation and the GUI support macOS arm64 (Python 3.13) and Windows x64 (Python 3.12 or 3.13, Visual Studio 2026 / toolset `v145`). Linux x86_64 supports independent result evaluation (`_tm1_result`).

## 1. Create the Python environment

Keep shared environments outside task worktrees and point `.venv-path` (gitignored, line 1) to the Python executable:

```bash
python -m pip install -r engineering/requirements/base.txt
python -m tm1.development.runs.tools.check_locked_environment engineering/requirements/base.txt
python -m pip check
```

For Bayesian optimization, install the platform BO lock (`engineering/requirements/bo-windows.txt` or `bo-macos.txt`).

## 2. Build and publish native libraries

```bash
python engineering/scripts/build_native_dependencies.py build --publish
python engineering/scripts/build_native_dependencies.py verify-published
```

Published extensions live in gitignored `native/lib/<host>/` (`_tm1_geometry`, `_tm1_preparation`, `_tm1_solver`, `_tm1_result`).

In a linked worktree without local builds, point to the primary checkout's libraries:
- `TPMSHX_GEOMETRY_EXTENSION`, `TPMSHX_PREPARATION_EXTENSION`, `TPMSHX_RESULT_EXTENSION`
- `--native-library` and `--native-table-directory` (or `RunControl.native_library`) for solver runs

## 3. CLI and Python stage API

```bash
python main.py                                    # Launch GUI
python main.py summary examples/three_module/air_2d.json --dry-run
python main.py run examples/three_module/air_2d.json -o .cache/air_2d
python main.py design examples/three_module/design_case.json -o .cache/design
python main.py optimize INPUT.json .cache/opt
```

Three-stage Python entry (`python/compute.py`):

```python
from tm1.data_types.compute_config import ComputeConfig
from tm1.preprocess.api import prepare_case
from tm1.solvers.api import run_case
from tm1.postprocess.api import evaluate

case = prepare_case(ComputeConfig())
field = run_case(case)
perf = evaluate(case, field)
```

See [examples/three_module/](../examples/three_module/) for runnable 2D, 3D, parameter-scan, and design-field scripts.
