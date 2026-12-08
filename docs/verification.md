# 本地检查、CI 与验收记录

[中文](verification.md) · [English](verification.en.md) · [返回首页](../README.md)

## 本地环境和检查命令

本地项目执行使用 `.venv-path` 第一行的绝对解释器。任务环境缺失或检查失败时，
先停止依赖该环境的工作，再按[环境恢复流程](collaboration.md#environment-recovery)
自主恢复。修改前说明影响并保留恢复方式，通过检查后再切换指针和继续工作。
恢复使用当前适用锁；依赖版本变更须同时更新依赖声明和精确锁。
共享 venv 只安装锁定依赖，不把当前项目 editable 安装进去，不修改使用中的环境。
命令从当前仓库根运行。

```bash
PYTHON="$(head -n 1 .venv-path)"
"$PYTHON" -m tm1.development.runs.tools.check_locked_environment
"$PYTHON" -m pip check
export MPLCONFIGDIR="$PWD/.cache/matplotlib" XDG_CACHE_HOME="$PWD/.cache/xdg"
export QT_QPA_PLATFORM=offscreen PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PYTHON" -m ruff check .
"$PYTHON" -m engineering.scripts.check_types --platform darwin
"$PYTHON" -m engineering.scripts.check_types --platform win32
"$PYTHON" -m tm1.development.runs.tools.audit_import_graph --fail-on-violations
"$PYTHON" -m pytest tests/python -q -ra -m "not slow and not heavy" --ignore=tests/python/integration_tm1 -n 2 --dist worksteal --timeout=600 --timeout-method=thread --durations=30 --junitxml=.cache/ci/fast.xml
"$PYTHON" -m pytest tests/python/integration_tm1 -q -ra --timeout=600 --timeout-method=thread --durations=30 --junitxml=.cache/ci/integration.xml
# 完整本地验收：没有 -m 过滤；按本机 CPU/内存可将 auto 换为固定 worker 数。
"$PYTHON" -m pytest tests/python -q -n auto --dist loadscope --timeout=600 --timeout-method=thread
```

在 PowerShell 中设置上述环境变量。提供匹配的原生库。
使用与所选解释器对应的依赖锁。Windows BO 环境的锁检查使用 `engineering/requirements/bo-windows.txt`。
锁检查和 `pip check` 均通过后，在这台 Windows 主机上用 8 个工作进程运行 heavy 测试。

```powershell
$tm1Python = (Get-Content -LiteralPath .venv-path -TotalCount 1).Trim()
& $tm1Python -m pytest -m heavy -n 8 --dist worksteal
```

本地快速测试使用 `-m "not heavy"`。本地全量测试包含 heavy 测试。

macOS 和 Windows 的 Python 3.13 快测按完整模块分到两个独立 runner，每片固定两个 worker。
`fast-0` 使用 `load --maxschedchunk=1`，减少长耗时尺寸设计测试后方排队的工作；`fast-1` 使用 `worksteal`。
每个 worker 的 BLAS/OMP 单线程。Windows 运行库就绪后，集成测试与快测并行。
macOS 在 `fast-0` 中单独运行集成进程，共用 runner。两平台的集成报告独立保存。
Windows/Python 3.12 跑完整集成和 [兼容性用例](../tests/python/_ci_windows_312.txt)，包括实际渲染和二维、三维续算。
<a id="qt-rendering"></a>

CI 在独立 Qt 进程中渲染真实 3D 体场，检查字段切换、PNG 解码、缩放图像、应用导出及关闭。
macOS 使用 Cocoa；Windows 使用固定版本的 Mesa OpenGL 软件渲染。
macOS arm64 托管机若检测到 `Apple Software Renderer`，该像素检查明确跳过。
[PyVistaQt 记录了此环境的渲染限制](https://github.com/pyvista/pyvistaqt/blob/v0.13.1/pyvistaqt/rwi.py)。
实体 Mac 的完整像素检查仍是图形依赖变更的本地验收项。
包含此测试的 artifact 保留 OpenGL 信息、进程日志，以及成功生成的 PNG 和渲染报告。
实体 Windows 显示器的桌面验收仍单独记录。

当前 macOS CI 使用 `macos-15` arm64 镜像。GitHub 已于 2026-11-02 [退役 macOS 14 镜像](https://github.com/actions/runner-images/issues/13518)。受保护的汇总检查保留名称 `tests (macos-14, 3.13)`；它仍要求当前 macOS 作业及原有全部检查通过。当前 Windows CI 使用 `windows-2025` x64 镜像与 Visual Studio 2026（工具集 `v145`，`Visual Studio 18 2026`）；受保护的汇总检查保留名称 `tests (windows-2022, 3.12)` 与 `tests (windows-2022, 3.13)`，仍要求当前 Windows 作业及原有全部检查通过。分支保护规则和必需检查集合保持不变。Windows 源码运行需要 x64 Microsoft Visual C++ 可再发行组件（`>= 14.52`）。

GitHub workflow 使用 checkout v7、setup-python v7、upload-artifact v7，
分片门使用 download-artifact v8。这些 Action 的运行时不改变求解器的 Python 环境；
`ci` 内的每个 `minimal-postprocess-run` 作业验证完整环境到最小后处理环境的真实文件交接。
`ci` 的基础和独立 BO 运行均覆盖 macOS / Python 3.13，以及 Windows / Python
3.12、3.13。`bo-tests` 作业在 Windows 的全部运行层级和 macOS 的 `application` 层级运行。
macOS `full` 层级由 `fast-0` 测试片先在独立环境中运行 BO；该步骤在恢复求解扩展之前执行，BO 环境变量只在该步骤内设置。
运行库归档就绪后，macOS `full` 层级启动六个使用该运行库的作业：两个 `native-dependencies` 作业、三个测试片作业和一个 `frozen-load` 作业。归档命中时，`native-qualification` 可以与这六个作业并行运行。BO 运行分别安装对应平台的 BO 锁，严格检查环境后
显式导入 Torch / BoTorch / GPyTorch，并运行多工况优化器测试（含两种真实 Log
采集函数）。基础作业仍使用不含 BO 的锁，覆盖可选依赖缺失时的行为。
BO 作业上传 JUnit 与完整收集 manifest，保留 7 天，不上传求解数据或虚拟环境。

<a id="published-native-images"></a>

### 已发布原生镜像检查

Python 从当前 checkout 的 `native/lib/<platform>/` 加载原生镜像。
用 `TPMSHX_GEOMETRY_EXTENSION`、`TPMSHX_PREPARATION_EXTENSION` 或 `TPMSHX_RESULT_EXTENSION` 选择其他几何、准备或结果扩展。
`RunControl(native_library=...)` 或 CLI `--native-library` 可以选择其他求解扩展。本检查不检查这类文件。
要把已发布镜像与导出清单比较，在仓库根运行以下任一命令：

```bash
"$PYTHON" engineering/scripts/build_native_dependencies.py verify-published
"$PYTHON" engineering/scripts/build_native_dependencies.py verify-published --directory <已发布目录>
```

该检查不构建、不加载、也不替换镜像。macOS 使用 `nm` 和 `otool`，Linux 使用 `nm` 和 `readelf`；
Windows 使用 `dumpbin`，须在 Visual Studio 2026 开发者 shell 中运行。
使用 `--directory` 时，检查把镜像与运行该脚本的 checkout 中的清单比较。
检查对每个镜像打印被检查的路径，以及构建记录中的 `source_commit` 和 `source_changes` 条数。
`WARNING: dirty build` 行表示该镜像构建时源 checkout 有已跟踪的修改。
源提交不同、脏构建、构建记录缺失或无法读取，都不会使检查失败。

镜像缺失或其导出与清单不同时，检查失败；它也执行构建验证中的导入和动态依赖检查。清单为 `native/bindings/geometry.exports`、`native/bindings/preparation.exports`、
`native/bindings/solver.exports` 和 `native/bindings/result.exports`。
在 Windows 上，该检查还核对 `native/bindings/nanobind-windows.exports` 中的 nanobind 运行时导出清单。
用 `--component geometry`、`preparation` 或 `result` 只检查一个镜像；Linux 上使用 `--component result`。

## CI 检查范围与分片

PR 和 main 推送按 [明确的路径清单](../engineering/scripts/ci_scope.py) 选择检查层级：

- `docs`：仅根目录 README、AGENTS 和 `docs/` 下的非契约 Markdown。检查本地链接、锚点和具体项目模块命令。
- `application`：仅用于 PR，覆盖指定界面显示、布局模块、图标及对应测试，可包含文档。保留两平台构建、应用、集成、BO 与真实文件后处理检查。
- `full`：求解器、模型、公共接口、依赖、工作流和所有未列出的路径。运行完整矩阵。

main 推送中仅纯文档变更使用 `docs`，手动触发始终使用 `full`。重命名同时检查旧、新路径，未知或空的变更集合使用完整矩阵。
完整矩阵包括两个 Linux 结果扩展构建和三个冻结桌面探针。较轻层级的结果仅覆盖各自运行的检查。
物理变更仍须完成其要求的扩展数值研究；常规 CI 不替代该证据。

`pyproject.toml` 的 `[tool.mypy].files` 列出 23 个类型检查文件，覆盖配置、控制器、CLI、统一工作流、envelope、阶段数据契约与 API，以及结果评估。已删除的转发模块不再列入。
mypy 检查 envelope、三个阶段 API 及前处理 API 导入的 `_metadata` 模块中的无注解函数体。
结果评估宿主、扩展加载器、原生查询及求解捕获模块也使用这项检查。
`.github/workflows/ci.yml` 的 `scope` 作业对每个非 `docs` 层级的变更执行一次 `ruff check .`，
以 `--platform darwin` 和 `--platform win32` 执行 `engineering.scripts.check_types`，
并执行 `audit_import_graph --fail-on-violations`。该审计也拒绝全部非空核心分层所有者内部的导入环，并输出环路径。
pytest 分片不执行 ruff 或 mypy。本地检查使用上面的命令。审查和推送前，运行[轻量推送前检查](collaboration.md#synchronize-and-review)。

第一条 pytest 排除了 slow/heavy 和 `integration_tm1`，第二条单独完整执行该集成目录，
避免重复执行其中的快测成员；两者不能代替第三条完整本地验收。
本地上述命令仍执行未分片的完整子集。CI 中的原生资格测试只在原生组执行，
共同模块清单为 `tests/python/native/_ci_suite.txt`。完整 CI 中，Python 3.13
再加入 `tests/python/native/_ci_stage_suite.txt` 的阶段用例，包括其中的长测。
原生 pytest 使用 `@<清单路径>` 读取这些清单。
应用快测仍记录原完整收集集合，再通过 `--ci-covered-modules=<清单路径>` 移交这些模块。
清单外的新模块自动保留在应用快测中，不会按目录整体排除。
复现应用分片时，在第一条 pytest 命令追加
`-p tests.python.ci_shard --ci-shard=0 --ci-manifest=.cache/ci/fast-0
--ci-covered-modules=tests/python/native/_ci_suite.txt`。
复现完整 CI 的 Python 3.13 分片时，再传入
`--ci-covered-modules=tests/python/native/_ci_stage_suite.txt`。
另一片改为 `--ci-shard=1` 并使用独立 manifest 目录。
分片 0 的模块列在 `tests/python/_ci_shard0.txt`，其余应用模块自动进入分片 1。
移交和分片在原 heavy 标记及 pytest 过滤之后执行。

汇总门先验证原生分片完整、互斥且成功，再与应用分片合并核对原完整快测集合。
跨组重复、漏测、缺失 worker 或失败记录均阻止通过。下载相同平台/Python 的全部 manifest 后运行：

```bash
"$PYTHON" engineering/scripts/check_ci_shards.py .cache/ci/fast-0 .cache/ci/fast-1 --covered-by .cache/ci/native-*/native-manifest
```

原生分片必须按编号顺序传入。若本地不使用 `--ci-covered-modules`，仍可单独核对两个完整快测分片。

Python 3.13 原生资格检查在 macOS 分为三片，在 Windows 分为六片。
macOS 分片 0 在独立 runner 上运行，分片 1 和分片 2 在同一台 runner（`native-dependencies (3.13, 1-2)`）上运行。
每片在一个 pytest 进程中运行，使用各自的选择器、一份 JUnit 文件，以及每个 worker 各一份 manifest（共两个 worker）。
Windows 六个分片各自在独立 runner 上运行。

在 macOS 合并作业中，分片 1 失败后，若前置设置的结果为 `success` 且作业未取消，分片 2 仍会运行。
若分片 1 或分片 2 给出 `failure`，该作业的结果也为 `failure`。

每片使用两个 worker 和 `loadscope`，将同一模块或类保留在同一 worker。
分组依据完整矩阵的实测用例耗时。保守能量测试按共享 fixture 参数分组，
同组的收敛、物性、能量账本和真实回放检查保持在同片。其他模块保留共享 fixture；
独立工程用例与二维检查点用例可按完整 node ID 分组。
分组清单位于 `tests/python/native/`：macOS 使用 `_ci_macos_shard0.txt` 至 `_ci_macos_shard1.txt`，
Windows 使用 `_ci_windows_shard0.txt` 至 `_ci_windows_shard4.txt`。
按编号顺序将每份清单通过 `--ci-shard-modules=<清单路径>` 重复传入。
未列出的用例自动进入最后一片，即 macOS 分片 2 或 Windows 分片 5。
按编号向同一集合校验器传入全部 manifest，核对其完整且互斥；每片必须有 `gw0`、`gw1` 两份记录。
`--serial` 仅用于本地串行测试的 `controller` 记录。
原生工程用例保留逐侧物理模型、收敛及能量门槛。二维适配对照用有限迭代比较字段、指标和回调。
原生组设置 `TPMSHX_REQUIRE_NATIVE_DEPS_TESTS=1`，缺少所需原生库或调用程序时失败。
测试桥接库复用同一次 CMake 构建的数值目标。线程并发、进程恢复和结果所有权测试仍由原生组执行。
Python 数值对照迁移为独立公式／离散账本、制造解、组件重放及固定历史参考；
不保留已退役迭代器作为第二套求解实现。

每个平台调用 [原生工作流](../.github/workflows/native.yml)，用 Python 3.13 构建一次原生库并运行独立 C++ 调用程序。
application 和 full tier 均构建完整 pilot。归档含几何、准备、求解与结果扩展及其匹配的构建记录和二维证据测试桥接库。
独立的 `publish --component result` 和 `publish --component geometry` 步骤分别构建各扩展并核验导出。
`frozen-load` 在 macOS 使用 Python 3.13，在 Windows 使用 Python 3.12 和 3.13 加载同一组扩展。各探针对比源码与迁移后冻结包的二维、三维结果报告、几何场、准备查询及两个 loky 子进程的 Quick Design 结果，核对各进程的加载路径、构建标识与镜像摘要，并在 macOS 验证签名。原生指纹变化时使用新构建，指纹匹配时可使用已核验的归档。
Linux 最小后处理在 macOS 的结果和 wheel 及 Linux 结果扩展就绪后启动，与 Windows 资格检查并行。
优化器和采集函数测试从平台归档恢复几何、准备和结果扩展。Windows BO worker 作业为子进程恢复全部四个镜像。
几何、准备、求解与结果扩展使用 CPython 3.12 稳定 ABI。Windows 两个 Python 版本测试同一构建。
原生、快测、集成和 BO 测试可复用同一仓库中任一次符合条件的 `main` 推送生成的运行库归档。
该推送的 CI 必须通过，且其提交必须是基线提交的祖先。CI 选择一次原生输入、构建步骤和两个平台的托管工具链都匹配的运行。
CI 按 ID 下载每个归档并核对摘要。归档缺失或过期时，CI 跳过该候选运行。
检查候选运行或下载其归档时，若 GitHub 返回 HTTP 5xx、响应提前结束或连接失败，CI 跳过该候选运行。
CI 记录该运行的 ID 和相应的 HTTP 状态码或传输错误，然后检查下一个候选运行。
命中时，测试使用 `trusted-native-<平台>`，同时构建并验证当前提交自己的原生库和 wheel。
输入改变或没有候选运行符合条件时，CI 构建两个平台。测试等待本平台构建并使用 `native-build-<平台>`。归档保留可执行权限，包含运行库、调用程序和许可声明。
CoolProp 精确缓存键绑定平台、架构、Python 3.13、托管工具链镜像版本、原生依赖锁中的 CoolProp 输入和 `engineering/scripts/build_coolprop.py`。
`build_coolprop.py cache-key --host <主机>` 输出 CMake 版本与生成器、CoolProp 锁定版本与主机选项、CPM 依赖锁定版本及其补丁文件的 SHA-256；SuperLU 和 AMGCL 变更不使缓存失效。
项目 C++ 和模型系数每轮重新构建；缓存命中仍须完成独立调用验证。
每片上传 `native-dependencies-<平台>-py<版本>-shard-<编号>`，macOS 编号为 0–2，Windows 为 0–5，
包含 JUnit 和 `native-manifest`。macOS 的 `native-dependencies (3.13, 1-2)` runner 在分片 2 启动前先从 `.cache/ci/` 上传分片 1 的产物，再从 `.cache/ci/shard-2/` 上传分片 2 的产物。

构建日志单独保存在 `native-build-logs-<平台>`。以上 artifact 均保留 7 天。
后续作业按名称或模式下载构建、wheel、分片、测试报告和交接 artifact。
download-artifact 对同名 artifact 选择 ID 最大者，该 ID 不一定来自最新一次运行尝试（attempt）。
因此这些上传使用 `overwrite: true`，重跑会尝试删除较早 attempt 的同名 artifact。删除失败时上传仍继续。
当本次运行中任一非日志 artifact 名称对应多个 artifact 时，`tests` 和 `minimal-postprocess-run` 失败。
恢复方法：启动新的运行。
日志 artifact 保留每次 attempt。
原生日志保留最慢 20 项和 skip 原因。

快测和集成日志保留最慢 30 项和 skip 原因。各测试组将 JUnit 与 collection manifest 分别保存为
`test-reports-<平台>-py<版本>-<fast-0|fast-1|integration>` artifact，保留 7 天。
manifest 附带各 pytest 进程的独立 RSS 峰值；
进程峰值不能相加当作同期总峰值，统计不覆盖普通子进程。
三个原名 `tests (<平台>, <版本>)` 必需检查核对所选层级的预期作业名称及结果。
`docs` 只允许明确跳过运行时作业；文档检查必须成功。其他层级要求构建、应用、集成、BO 和后处理成功。
`full` 必须通过完整原生覆盖；`application` 只允许省略原生模块清单中的精确路径，其他遗漏均失败。
各平台/Python 汇总还要求对应 BO 和集成报告、成功收集记录及完整测试计数。
Windows/Python 3.12 汇总以这两份报告检查兼容性。
BO 不允许跳过测试；集成允许已记录的单项跳过，但全跳过必须失败。
未预期的失败、取消、跳过、缺失报告或覆盖缺口均不能放行。
`minimal-postprocess` 继续作为独立必需检查；在 `docs` 层级只核对预期作业结果。
比较速度时区分快测、集成和整个 job，并使用相同平台的基准，不据本地耗时承诺 CI 提速。
完整验收的 skip 须保留具体原因，不能当作被跳过能力已经通过。最小后处理 CI 使用独立的
`engineering/requirements/postprocess.txt` 环境，并消费另一完整环境生成的真实 2D/3D
结果文件。独立 `result-build` 矩阵在 Ubuntu 24.04 和 26.04 上运行。
每个作业获取锁定的 CMake 与 nanobind 源码，发布结果扩展并运行独立数值参考。
两项构建通过后，每个 `minimal-postprocess-run` 作业使用对应 Ubuntu 版本的结果扩展。
macOS 集成作业通过 `real-file-handoff` 提供公开算例的二维和三维结果。
每个 Linux 作业用 1e-10 的相对和绝对容差核对 macOS 指标，逐位比较源码与 wheel 的评估结果，并启动新进程重复 wheel 评估。
wheel 在独立环境和干净目录中运行，日志记录实际导入的包路径。
受保护的 `minimal-postprocess` 要求矩阵在 application 和 full 层级通过，在 docs 层级跳过。

`real-file-handoff` 和各 `linux-reference-handoff-<os>` 保留 30 天。
各 Linux 作业摘要记录提交、运行 ID、尝试次数、产物 ID、运行器镜像和 Python 版本。
在候选提交上手动触发 `ci`，将基线运行 ID 填入 `reference_run`。基线必须是成功的 `ci` 运行，每个所需名称须恰有一份未过期产物。作业摘要记录基线运行的 head 提交、尝试次数和所选产物 ID。
每个 Linux 作业从候选源码和 wheel 分别评估基线文件，逐位对照相应 Ubuntu 版本的基线结果。
基线产物需保留到验收完成。若产物过期或运行器镜像变化，重新运行基线提交，再用同一镜像验证候选提交。
配置不等于实际 CI 通过。

## 协作与合并

Codex、Claude 和 Antigravity 共用 [AGENTS.md](../AGENTS.md) 中的项目规则。任务归属、独立工作树、
环境选择、同步与交接使用[协作流程](collaboration.md)。

公开契约的修改需要检查下游消费者：前处理的配置/单位/网格由求解侧复核；求解的
原生场/边界证据/状态由后处理侧复核；指标定义及文件关联由应用/文件消费者复核。
GUI 和调度留在 `applications/gui/ui/`、`applications/gui/controllers/`，模型资源保持共享。每个 PR 写明受影响的
接口、验证证据和参与复核者。当前仓库维护者为 `alexlu997`；师兄加入后再分配具名
模块责任人，当前不建立虚构的 CODEOWNERS 或把模型自查写成人工独立批准。

2026-09-13 已回读核验 main 保护：通过 PR 更新，要求分支与 main 同步，并通过
`tests (macos-14, 3.13)`、`tests (windows-2022, 3.12)`、`minimal-postprocess`
三项 GitHub Actions 检查；管理员同样受约束，禁止强推和删除。多人正式参与后
再启用至少一位非作者批准；目前平台所需批准人数为 0。实际状态以 GitHub 为准。

Windows 同时支持 Python 3.12 和 3.13：main 保护保留上述三项，并新增
`tests (windows-2022, 3.13)`，共四项必需检查；其他保护保持不变。
工作流更新不会自动修改 GitHub 保护设置，合并前须核实必需检查已同步。

现行能力与待完成事项见[能力范围](capabilities.md)，
测量工具和复现边界见[工具说明](tools.md)。

## 数据与历史证据

原始实验/CFD 数据位于本地 `data/raw_data/`，不提交。匹配版本见
[data-revision.txt](../data-revision.txt)。清洗、拟合和本地输出规则见
[离线模型说明](model-resources.md)。
目录按实验、CFD 结果和工况计划分类；Excel 的新旧名称、用途及读取约束见
[数据目录与文件名对照](data-catalog.md)。移动数据时须同步加载器和压力口径识别。

优化研究脚本、逐工况结果和探索报告保留在忽略的 `.cache/` 中，不提交或上传到
代码仓库；长期需要的研究证据应另外做私有归档，不能把 Git 忽略规则当作备份。
本地虚拟环境和 `.venv-path` 同样不提交，由版本化的依赖声明与锁文件重建。
生产优化模块、回归测试、CI 工作流、锁文件及使用/架构文档随代码提交。

旧 γ/RBF、SmoothDF、水发展段及旧 sCO2 阻力模型已退役，代码和结果见
[固定历史索引](history/legacy-models.md)。当前联合 K/cF、原水 Nu 和 D-F
实验修正继续使用；sCO₂ Nu 的旧锚定 γ 及专属报告工具已由
[现行有效系数](model-resources.md#sco2-有效-nu-系数)替代。历史实验误差不改写。
当前水 CFD 工作簿缺失时不以旧版文件替代。

原 README 的历史精度与物理说明原样保存在
[V2 README 存档](https://github.com/alexlu997/SJTU-TPMSHX-TM1/blob/b1af7edcea5796aa955aa8fae1785be3c1b57e1d/docs/history/v2-readme.md)，旧图片链接固定到历史提交。
已移出当前文件树的图片、优化输出、探索记录与 Atlas 快照见
[历史资料索引](history/README.md)。
这些数字不是 TM1 或当前默认 CFD 模式的新验收。B40 原锁定测试 4/4 失败、
3D 筛选未收敛及其他原生失败证据继续保留；不改阈值或物理范围迎合结果。

### 版本与验证范围

TM1 在 [alexlu997/SJTU-TPMSHX-TM1](https://github.com/alexlu997/SJTU-TPMSHX-TM1) 独立维护，原 SJTU-TPMSHX/V2 仓库用于来源追溯。

[v0.1.0](https://github.com/alexlu997/SJTU-TPMSHX-TM1/releases/tag/v0.1.0) 是首个 GitHub 源码发布版本，保留 Python 与 C++ 双后端。
0.1 发布包保留两套求解器源码。0.2 删除 Python 数值迭代器及其专用研究入口，
并删除外层物性 Anderson；固定物性松弛、热方程与流动加速保持原有规则。
既有守恒 EOS 能量路线默认使用 T-SOU（`temperature_sou`）。H-FOU 和 T-FOU 执行已退役；model-h 及其他温度路线保留原物理约定。历史结果仍可读取，历史检查点须使用匹配的归档运行库。运行前须构建与源码匹配的本机原生库。

矩形 2D/3D 三模块主线的 M-A 合并验收已记录；M-B 扩展能力继续单独追踪。
历史 B40 失败与物理适用范围仍须保留。当前结论见
[能力范围与未完成事项](capabilities.md)；
原计划、接管过程与各节点证据从[固定历史索引](history/README.md)查阅。

2026-10-05 的候选验收保留以下边界：Ceff43 为 19/43 通过、24/43 超时，
固定总体未通过；fixed230 执行和索引为 230/230，用时 93 分 18.5 秒，
保存态独立检查为 229/230 通过，首行因审计工具错误未评估且未重试。
这些局部检查不构成完整原生配置、迭代历史、F2 或实验准确度资格。
当时源码 GUI 已有两维显示和导出证据，取消、重算、菜单配置保存重载、重启恢复及
外循环次数显示仍待解锁 Mac 后进行可见复核。这段记录描述 2026-10-05 的状态，
不代表后续版本的桌面验收结论。
合入 PR #136 的 `298761d2` 基线已通过 macOS/Windows 原生 CI，见
[CI 记录](https://github.com/alexlu997/SJTU-TPMSHX-TM1/actions/runs/37713153292)。
早期数值比较失败仍属于其原版本记录。工程对照、严格局部回归、实验精度、
完整性能和可见桌面验收分别保留各自门槛。
文件夹可启动与限定回归通过不代表完整原生资格通过。
