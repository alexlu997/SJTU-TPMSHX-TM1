# TM1 工作进程协议

[English](protocol.md)

桌面应用为每个窗口启动一个工作进程。源码入口为
`python main.py worker --job-store DIR [--native-library PATH] [--native-table-directory DIR] [--example-records DIR]`。
窗口在会话管理器的 `jobs/` 目录下使用新的 UUID。工作进程将诊断信息追加到该目录的
`worker.log`。CLI 计算模式仍在各自的进程内执行。

## 通过 MCP 进行只读查询

源码命令 `<专用 Python> -X utf8 <工作树>/main.py mcp` 以每行一条 UTF-8 JSON-RPC 消息的方式提供 MCP 服务。
官方 SDK 处理服务发现和旧版 `initialize` 握手。适配器在工作树内启动一个工作进程，使用带长度前缀的帧通信。
在列出工具或执行调用前，适配器通过私有 `protocol.hello` 核对操作集合和四个原生扩展的发布记录。

| MCP 工具 | 调用方提供 | 返回范围 |
| --- | --- | --- |
| `tm1_model_tpms_geometry` | `topology`、`L_cell_mm`、`t_wall_mm`、`k_s_W_mK` | 孔隙率、比表面积、水力直径（m）和固体导热系数。 |
| `tm1_model_tpms_point` | 上述四个几何输入，以及 `fluid`、`u_mps`、`T_in_K`、`P_in_Pa`（绝对压力） | 单个入口的 Re、Nu、关联式 Re 适用区间和压力梯度（Pa/m）等。换热器总换热量需要完整算例计算，设计合格性需要单独的验证依据。 |

输入和结果模式来自工作进程目录。主机从随源码发布的公开空气算例读取模型设置。成功调用将校验后的结果同时写入
JSON 文本和 `structuredContent`，并在第二段文本中给出单位和适用范围。只读提示说明工具的用途。列出和调用工具时均检查同一组访问权限。

已知工具的参数无效时，返回 `isError: true` 和 `protocol.invalid_arguments`，工作进程收到零次查询。
物性或几何输入被拒绝时返回 `input.invalid`。例如水在 600 K、101325 Pa 时，需要修正 `T_in_K` 和 `P_in_Pa` 的组合。
未知工具返回 JSON-RPC `-32602`，未知方法返回 `-32601`。JSON 语法错误返回 `-32700`，消息信封无效返回 `-32600`，
两者的请求 ID 均为 null。原始诊断保存在本次会话的本地 `jobs/worker.log` 中。

工作进程握手、单次查询和退出分别允许 60 秒、120 秒和 10 秒。取消会停止等待该次结果，随后到达的回复按请求 ID 丢弃。
关闭 MCP 输入会结束本次启动的工作进程。连接中断后，重新运行源码命令即可建立新会话和作业目录。参见[源码配置](first-run.md#agent-mcp)。

## 连接

每帧先写 4 字节无符号大端长度，再写相应字节数的 UTF-8 JSON。有效长度为 1 字节至 16 MiB，
含两端。接收方可以分多次读取一帧。每个 JSON 数值都必须能转换为有限的 64 位浮点数。解码器保留通过检查的整数精确值。

GUI 通过 PySide6 的 `QProcess` 标准输出信号读取回复。PySide6 6.12 没有为 C++ 进程创建参数修改器提供 Python 绑定。
在 Windows 上，仅当 GUI 没有控制台时，Qt 才设置 `CREATE_NO_WINDOW`。从带控制台的终端启动 GUI 时，
工作进程与 GUI 共享控制台和进程组。工作进程从入口起忽略 SIGINT，包括在该控制台按下 Ctrl+C 时收到的信号。
按下 Ctrl+Break 或关闭控制台可能会终止两个进程。[Qt 6.12 进程创建实现](https://github.com/qt/qtbase/blob/v6.12.0/src/corelib/io/qprocess_win.cpp#L563-L570)

工作进程复制输入、输出管道的描述符，将两个副本设为不可继承，
并在 Windows 上对副本启用二进制模式。随后将标准输入接到空设备，将标准输出和错误输出接到日志。
在 Windows 上还会设置三个 Win32 标准句柄。CRT、Python 和原生库的日志都可写入日志文件，
帧收发使用专用管道。

客户端使用连接内唯一的字符串 ID，并首先请求协商版本。

```json
{"jsonrpc":"2.0","id":"hello-1","method":"protocol.hello","params":{"client":"gui","protocols":["tm1.protocol/1"]}}
```

回复带有相同的 ID，以及 `result` 或 `error`。握手返回协议、软件包版本、已注册处理函数的
公开操作和路由，以及 `native_libraries` 的四条记录。每条记录给出库名、ABI 版本和匹配发布记录的
`source_commit`。值为 null 表示所选库缺少匹配的发布记录。握手字段不含库路径或存储路径。
本版提供十五个公开操作和七条路由。下方路由表列出各路由支持的停止操作。

## 操作

[模式文件](../python/applications/protocol/schemas/v1)给出字段定义。每个操作文件均含
`$defs/params` 和 `$defs/result`。工作进程按 JSON Schema Draft 2020-12 使用本地引用验证输入，
契约测试同时验证回复。每个浮点数定义用 `x-unit` 标出固定单位，或用 `x-unit-from` 指定同一行内的单位字段。计数使用整数。
整数字段只接受不带小数点和指数的 JSON 整数，例如 `2`。工作进程以 `protocol.invalid_arguments` 拒绝 `2.0`、`2e0` 和 `true`。
标准 Draft 2020-12 将 `2.0`、`2e0` 等整值数字视为整数，不将布尔值视为整数。
归一化配置沿用 `ComputeConfig.to_dict()` 的字段名。

| 操作 | 输入 | 输出 |
| --- | --- | --- |
| `protocol.hello` | 客户端名称与支持的协议 | 协议、版本、目录和原生库信息 |
| `model.tpms_geometry` | 拓扑、胞元尺寸、壁厚、固体导热系数与几何模型 | 总孔隙率、两侧孔隙率、比表面积、水力直径和固体等效导热系数 |
| `model.suggest_grid` | 域尺寸和水力直径，二维附间距系数，三维附端口及加密选项 | 总网格数 Nx、Ny、Nz。二维的 Nz 为 1。 |
| `model.tpms_point` | 胞元几何、入口状态、流体及关联式选项 | 入口物性、阻力、传热参数、雷诺数及其关联式适用范围 |
| `case.resolve_inlet_flow` | 归一化配置 | 两侧入口速度（m/s）。设置 `include_mass_flows` 后，同时返回两侧入口总质量流量（kg/s）。 |
| `case.preflight` | 归一化配置 | 错误、警告和提示。每项含代码、消息和详情。仅有文本的项使用 null 代码。 |
| `design.sensitivity_sweep` | 拓扑、固定参数、两个不同的扫描轴、评价指标及 3 至 25 个步数 | 坐标和先按 y 后按 x 索引的网格。失败点为 null，另附失败总数、首条错误及适用范围说明。 |
| `record.list` | 可选整数 `limit`（1 至 20，默认 10）及不透明游标 `cursor` | 公开摘要和可为 null 的 `next_cursor`。 |
| `record.read` | 列表中的一个不透明引用 `ref` | 公开标识、保存的状态、指标、判定依据和场名称。 |
| `optimization.load_design` | `study_dir`、`design_index` 和 `current_config`；`optimization_parametric_v1` 还须显式提供 `condition_id` 和 `grid`（`coarse` 或 `fine`） | 校核几何、网格与双侧质量流量（`rtol = 1e-12, atol = 0`）后，在 `config` 中返回完整回填并清空旧字段的归档算例，参数研究一并返回核验与推荐标签。 |

两项 TPMS 查询的数值输入都必须大于零。入口使用绝对温度和绝对压力。壁厚须小于胞元尺寸，几何模型还会检查孔隙或插值表范围。各字段的范围与单位见[几何模式](../python/applications/protocol/schemas/v1/public/model.tpms_geometry.json)和[单点模式](../python/applications/protocol/schemas/v1/public/model.tpms_point.json)。
单点查询返回所选 Nu 关联式的 Re 适用区间。换热量需计算完整工况，设计合格性需要单独的验证证据。

单一查询线程负责原生查询和缓存预热，按请求到达顺序执行。扫描期间到达的短查询等待扫描结束。
GUI 在事件循环中接收回复，表单在显示结果前核对版本。手动输入的网格数保留。
预检令牌保留至最后一次确认。修改表单、取消或关闭窗口后，旧确认框不能启动该次计算。
载入所选方案时，优化页确认主表单版本未变才应用结果。载入错误在优化页内显示；关闭窗口后丢弃回复。

### 公开记录发布

可信启动器可以向工作进程传入 `--example-records DIR`。工作进程启动时只读取
`DIR/manifest.json`。目录或清单不存在时，列表为空。清单无效、选择项重复或声明的文件缺失时，
工作进程停止启动。请使用专用公开工作树。在其根目录配置好原生扩展后，运行
`python -m engineering.scripts.publish_public_air`。该命令用随源码发布的二维空气输入计算一次，
核对保存的标识与指标，然后在 `.cache/agent-public` 新建只读发布目录。

UTF-8 清单包含 `format`（固定为 `tm1_public_records_v1`）和 `entries`。每项给出 `kind`、主文件
`file` 和来源 `origin`（`air_2d` 或 `synthetic`）。仅发布受版本控制的公开输入或经过审查的合成样例。
路径都相对于发布目录。每级目录名和文件名须与磁盘上的名称完全一致，包括大小写，Windows 下使用长名称。
每项只允许读取自己声明的文件。读取器拒绝未知键、上级目录跳转和链接。

| 类型 | 每项的文件与选择条件 |
| --- | --- |
| `field_result` | `file` 为结果 HDF5，另给出 `case_manifest`、`case_payload`，可选 `metrics_file`。 |
| `run` | 已结束的 `run.json`、`case_manifest`、`case_payload` 和可选的 `result_file`。声明 `metrics_file` 时必须同时声明 `result_file`。 |
| `quick_design` | `quick_design.json` 和从零开始的候选行号 `row`。 |
| `bo_condition` | 已结束的 `optimization.json`、从零开始的 `history_index`、`batch_file` 和唯一的 `condition_id`。可选的 `result_file` 为所选工况提供依据。 |

`record.list` 仅返回可公开的摘要。把 `next_cursor` 传给下一次调用即可继续读取。引用与游标仅在当前工作进程会话内有效。
未知或已失效的引用及游标均返回 `protocol.invalid_arguments`，原因为 `unknown_reference`。
每条完整记录回复最多 64 KiB。工作进程在最后一个能完整放入回复的条目处结束该页。
单项超限时返回 `protocol.frame_too_large`。

`record.read` 分别报告执行、收敛、设计合格性、优化和研究验收结果。每个指标带有数值、单位、状态和原因。
配对成功时，二维换热量单位为 W/m，三维为 W。指标文件缺失或不匹配时返回 `not_recorded`。
快速设计中保存为 `NaN`、`Infinity` 或 `-Infinity` 的数值返回 null，原因为 `nonfinite`。
设计判据为 null 表示原记录未给出结论。失败运行可能缺少场结果判定。场结果缺少合格性依据时，判定为未核实。
区间状态 `within_margin` 表示使用了外推。当前实验验证状态为 `not_established`。
记录返回标量依据，以及保存结果中全求解器输出的场名称。三维运行中，启用的流体侧包含表压和速度大小。
数组保存在本地文件中。

## 错误和关闭

每个错误含 JSON-RPC 整数代码、消息和一个含 `code`、`message`、`details` 的数据对象。
原生诊断保留产生方的代码与详情。

| 情形 | JSON-RPC 代码 | 连接行为 |
| --- | ---: | --- |
| 空帧、超长帧或帧未收全 | -32600 | 返回 null ID 并关闭 |
| UTF-8、JSON 语法或数值有限性错误 | -32700 | 返回 null ID 并关闭 |
| 请求信封无效，含客户端通知 | -32600 | 返回 `protocol.bad_frame` 和 null ID，并关闭连接 |
| 未知方法 | -32601 | 返回 `protocol.invalid_arguments` 和请求 ID，保持连接 |
| 参数不符合模式 | -32602 | 返回含模式路径的 `protocol.invalid_arguments`，保持连接 |
| 协议版本不匹配 | -32000 | 返回 `protocol.version_unsupported` 并关闭 |
| 领域错误 | -32000 | 返回产生方诊断，保持连接 |
| 处理函数出现未分类异常或回复超长 | -32603 | 返回 `internal.error`，保持连接 |

GUI 待发送的请求超过 16 MiB 时，GUI 在发送前报告 `protocol.invalid_arguments`。
GUI 发送几何或入口表单前，使用同一参数模式校验输入。壁厚大于或等于胞元尺寸时，两项查询均返回
`input.invalid`，并指出字段 `t_wall_mm`。物理输入错误会给出几何或入口修正提示，原生输入诊断保存在原因链中。
特定流体诊断保留原代码，如 `fluid.water_state`。单点查询的 `sco2_nu` 设置无效或预检出现
`InvalidGeometryError` 时也返回 `input.invalid`。意外异常归为内部错误，错误文本可能包含主机路径。

活动任务结束后，GUI 发送私有请求 `sys.shutdown`，参数和结果均为空对象。10 秒后进程仍在运行，
GUI 将终止它。连接丢失时，尚未完成的查询返回错误。如果 GUI 仍在跟踪作业，已就绪的工作进程退出后，GUI 会在同一存储目录启动替代进程。工作进程在握手完成前退出时，GUI 会为正在跟踪的作业报告 `worker.disconnected`。没有作业时，后续查询启动工作进程。

## 作业

工作进程在主循环处理作业控制。查询线程执行原生计算时，主循环仍可处理取消请求。每个作业使用新的子进程和输出目录。CLI 在自己的进程内调用同一组路由处理函数。

| 操作 | 输入 | 返回 |
| --- | --- | --- |
| `job.submit` | 路由、幂等键、CPU 上限，以及 `args` 或 `args_file` 中的一项 | 当前作业快照 |
| `job.status` | 作业 ID | 当前作业快照 |
| `job.events` | 作业 ID、起点 `after_seq`（不含）、终点 `until_seq`（含）及每页上限 1 至 1000 | 按序事件和 `has_more` |
| `job.pause`、`job.cancel` | 作业 ID | 已记录请求的快照 |

GUI 为每次提交生成独立的 UUID 键。请求超过 8 MiB 时，参数先写入存储目录的 `inputs/<键>.json`，请求中发送该相对路径。工作进程按路由模式验证参数，然后一次性写入 `<作业 ID>/job.json`。格式为 `tm1_job_v1`，包含协议、ID、键、路由、参数、CPU 上限和创建时间。子进程从该文件读取参数。相同键、路由、参数和 CPU 上限会返回原作业，存在差异时返回 `job.idempotency_conflict`。重连后 GUI 重新提交未获确认的请求。

快照包含状态、创建及起止时间、子进程 PID、退出码、支持的控制动作、已发请求、最近序号、输出、摘要、错误、回收结论和最近采样。输出按角色列出文件路径。工作进程先向 `events.jsonl` 追加状态（`state`）、控制（`control`）、阶段（`stage`）和警告（`warning`）事件，再发送这些事件。重启时会截去末尾的不完整行。进度、迭代和研究更新采样仅保存在内存，`after_seq` 指向此前最近的生命周期事件。生命周期序号从 1 连续递增。提交快照反映截至 `last_seq` 的全部事件，之后通过 `job.event` 推送。重连后 GUI 读取状态，以当时的序号为固定上界分页补读，并按序处理缓冲事件。

工作进程通过专用管道启动 `main.py worker --job-child JOB_DIR`。子进程持有 `child.lock`，启动控制读取线程，再发送 `child.ready`。工作进程先记录运行状态，再发送 `child.start`，其中包含控制标志、解析后的原生库与物性表目录。表目录为 null 时沿用原生驱动的默认设置。子进程从 `job.json` 取得 CPU 上限，null 表示自动分配。Windows 使用 `CREATE_NEW_PROCESS_GROUP` 和未设置 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` 的未命名 Job Object。工作进程先创建 Job Object，只向子进程传递标准句柄和 Job Object 句柄，该句柄同时写入 `TM1_JOB_OBJECT`。venv 的 `python.exe` 可能是启动器，由它启动实际解释器。仅由实际解释器在第一步将自身加入该 Job Object 并关闭继承的句柄，其后代进程随之继承该成员身份，且不会与工作进程发生赋值竞争；加入失败时子进程在 `child.ready` 之前结束。创建进程成功返回后，工作进程清除自身 Job Object 句柄的可继承标志，再记录 `spawned` 事件；创建 Job Object、启动子进程或清除句柄继承标志失败时，工作进程停止已创建的子进程，作业以 `worker.child_start_failed` 失败。子进程不会以挂起状态等待工作进程。POSIX 使用新会话。后代进程可能保持输出管道打开，因此工作进程根据进程本身判断子进程退出。子进程退出后，原工作进程终止组内剩余进程（Windows 上仅在原工作进程存活时调用 `TerminateJobObject`），使管道的所有副本关闭；随后读完管道，在子进程最后一个事件之后记录终态。退出同时取消启动期限；工作进程在退出之后读到的 `child.ready` 不启动任何作业。子进程读到控制管道 EOF 后识别工作进程丢失。尚未收到 `child.start` 命令时，子进程退出。已启动的作业按下表暂停、取消或继续至完成。每个子进程写入自己的 `child.log`；GUI 最多读取最后 500,000 字节，跳过开头不完整的 UTF-8 延续字节，以替换字符显示无效文本。

子进程提交输出后发布 `terminal.json`。原工作进程等待子进程退出，替代工作进程先记录失联状态，再等待可取得子进程锁。两者读取同一终态记录，并检查所列输出是否存在。已启动计算却缺少该记录时返回 `worker.child_crashed`，未启动时返回 `worker.child_not_started`，输出缺失时返回 `worker.output_missing`。30 秒内未就绪的子进程产生一次 `worker.child_start_timeout` 失败终态。原工作进程先记录 `start_revoked`，忽略迟到的就绪通知，再停止自己创建的子进程。确认进程退出后，它原子发布 `reclaim.json`，记录 `confirmed` 和退出码。替代工作进程发现已撤销启动且尚无回收文件时，发布 `not_confirmed`、原 PID 和原因，并写日志供手工处理。`reclaim` 为 null 表示尚无回收结论。替代工作进程不会向历史 PID 发送信号。

### 路由与停止请求

| 路由 | 取消 | 暂停 | 父进程退出时 | 继续 |
| --- | --- | --- | --- | --- |
| 设置检查点间隔的 `run.full` | 支持 | 支持 | 暂停 | 新建 `run.resume` |
| 无检查点间隔的 `run.full` | 支持 | 不支持 | 取消 | 无 |
| `run.resume` | 支持 | 支持 | 暂停 | 新建 `run.resume` |
| `quick_design.search` | 支持 | 不支持 | 取消并保留已完成的行 | 无 |
| `optimization.study`、`optimization.resume`、`optimization.repeat` | 支持 | 支持 | 暂停 | 新建 `optimization.resume` |
| `optimization.fine_check` | 支持 | 不支持 | 取消并保留此前已提交结果 | 无 |
| `optimization.export_ntop` | 不支持 | 不支持 | 执行完毕 | 无 |

仅可提交握手列出的路由。已提交或运行中的作业对支持的请求记录一次，子进程在安全边界处理，取消优先于暂停。已失联或终止的作业收到支持的取消请求时返回当前快照，收到暂停请求时返回 `job.state_conflict`。不支持的动作在任何状态都返回 `job.action_unsupported`。GUI 管道结束时工作进程关闭各子进程的控制管道，并等待它们完成父进程失联后的停止操作。

`run.full` 接收 `config`、`output_dir` 及可选的 `case_id`、`checkpoint_interval_s`、`gui_provenance`。`run.resume` 接收 `checkpoint_file`、`output_dir` 及可选的 `checkpoint_interval_s`、`resumed_from`，默认采用已保存的间隔。工作进程新建的运行目录和 CLI 新建的检查点目录在取得锁时只能包含 `.tm1-writer.lock`。读取方忽略此文件。所有写入方持有同一把独占锁直至发布完毕。普通 CLI 可复用空闲输出目录，但必须在锁内再次检查已保存运行的标志文件。发生冲突的作业返回 `job.output_exists`。计算完成后发布算例、场结果和指标，摘要给出收敛状态、缺失的核心指标和设计判定。未收敛或核心指标缺失时 CLI 退出码为 2，收敛且核心指标齐备时为 0，暂停为 3，取消为 130，其他计算错误保留原异常。

`quick_design.search` 接收 `cases_file`、`mode`、`arrangement`、`cell`、`nodes`、`refine`、`rho_s_kg_m3`、`k_s_W_mK`、`prop_model`、`height_m`、可选的 `max_span_m`、`max_length_m`、`record_file`、`verify_3d` 和 `jobs`，并且必须给出两种输出中的一种：工作进程作业给出 `output_dir`，CLI `design` 给出 `workbook_file`（可选同时提供 `record_file` 输出 `quick_design.json`）。工作进程提交缺少 `output_dir` 时返回 `protocol.invalid_arguments`，工作进程不登记作业。`jobs` 为非零的 joblib 请求：`-1` 表示全部 CPU，`-2` 表示保留一个 CPU；null 表示请求全部 CPU 预算。预算 B 为作业 CPU 上限对应的原生线程上限。候选数不少于 2 时，搜索使用 W = min(请求, B, 候选数) 个 loky 进程，每个进程内各候选的 `RunControl` 得到预算 B // W。W = 1、`jobs = 1`、固定胞元模式以及只有一个或没有候选时，在路由所在进程内串行计算，预算为 B。快速设计的原生调用不接收线程数，因此该预算不设定原生线程数。处理函数新建 `output_dir`；目录已存在时返回 `job.output_exists`，不写入任何文件。工作进程形式只在该目录写入 `quick_design.json`，输出角色为 `record`；CLI 形式写工作簿（输出角色 `workbook`，提供 `record_file` 时附 `record`）。启用 `verify_3d` 时，`quick_design.json` 新增 `verification_3d`（格式 `quick_design_verify_3d_v1`），工作簿新增 `"3D 复核对照"` 表。摘要为空。

单独进行 3D 复核时，向同一工作进程路由提交 `screening_record`、`verify_3d` 和新的 `output_dir`。路由读取已完成记录的候选和工况，将场文件保存到 `fields/`，并在复核完成后发布新的 `quick_design.json`。原记录保留初筛结果。

`quick_design.json` 的格式为 `quick_design_record_v1`，路由模式的 `$defs/record` 描述其结构。文件包含算例文件路径、解析后的算例、搜索选项、终止原因（`completed`、`cancelled` 或 `failed`）、`partial`、`elapsed_s`、本次研究的源码快照、`physical_validation = not_established` 和 `screening = true`。每行对应一个已评估候选，按搜索顺序排列，也包括不可行和失败的候选。行内保留定尺结果的全部字段（名称带单位后缀）、失败代码及其有序记录，以及各算例的终验行及其验收记录和警告记录。浮点字段为 JSON 数字或文本 `NaN`、`Infinity`、`-Infinity`。读取算例之前失败或取消时不写记录，作业错误保留原异常类型和文本。读取算例之后失败或取消时写入部分记录，包含已完成的行（可以为零行）；研究取得源码快照之前，出处的状态为 `not_recorded`。`read_record` 以 `quick_design` 类型读取该文件，并为每行加入结论字段。GUI 由各行重建候选，并据此导出工作簿。

GUI 将 `checkpoint.h5`、`run.json`、`case.h5` 按此顺序复制到新建的 `resume-inputs/<UUID>/`。确认框使用 HDF5 副本内的构建标识和阶段。保存次数等可能在下一次保存时变化的字段标为 `not_recorded`。子进程从同一份副本继续计算，运行出处记录用户选择的原始路径。GUI 从发布的路径读取场头和指标，并按需加载场数据。

### 优化研究

`optimization.study` 接收两种互斥格式。连续场研究（`format = optimization_v1` 或省略）接收 `config`、`conditions`、`field_spec`、`method`、`n_init`、`n_iter`、`q_batch`、`seed`、`mass_requirements` 以及新的 `output_dir`；工况表为 null 时使用当前算例，质量要求为 null 时采用换热和压降目标。三维参数研究必须指定 `format = optimization_parametric_v1`，接收 `config`（须禁用分区 `zones.enabled = false`）、`conditions`（1 至 4 条或 null）、`parametric_space`、`parametric_requirements`、`method`（`qlognehvi`、`qlognei` 或 `sobol`）、`n_init`、`n_iter`、`q_batch`、`seed`、可选 `fine_check` 以及新的 `output_dir`。推荐默认参数研究固定外包尺寸 `L_dom_m`、`H_dom_m`、`Lz_m`，优化 `L_cell_mm`、`t_wall_mm`、`w_frac`、`in_ctr_frac`、`out_ctr_frac` 五个胞元与端口变量，变外包模式保留为高级选项。在临时假设 [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.md#assump-parametric-low-re-nu) 下，参数请求允许 `max_low_re_heat_share` 取值 `[0, 1]`（默认 `1.0`，取消双侧 5% 上限并继续记录双侧占比，低 Re 结果保留在探索轨），同时锁定 `allow_nu_re_extrapolation = false`、`failure_exclusion_radius = 0.02` 与 `max_consecutive_failures = 5`。参数 BO 方法（`qlognehvi`、`qlognei`）锁定 `failure_model = gp_failure_handling_v1`（守卫下限 `p_min = 0.70`、水侧过冷软裕度 `T_buf = 5.0 K`、主动激活门槛 `15.0 K`），`sobol` 记为 `failure_model = none`。含水研究的自动细网终验（BO 与 `sobol` 均适用）独立启用在线水侧偏置分层，初始下限为过冷 `15.0 K` 与物性上限 `6.0 K`，每次提交具备 `rounded_coarse` 与 `fine` 成对水侧裕度的细网终验后单调上调两项门槛。冻结输入 `optimization-input.json` 记录 `failure_model` 与 `layer1_prescreen_policy`（`layer1_v1`：有序阶段 `bounds_cell_grid_mass_vol`、`speed`、`l1c_inlet_re`、`l1a_air_df`、`l1b_rounded`）；报告 `optimization.json` 另记录 `failure_model_summary`、每轮 BO 失败诊断（`failure_margin_channels`、`failure_residual_active`、`failure_guard_mode`、`failure_p_min`、`pool_p_usable_summary`、`base_acq_values`、`acq_values`）、逐行 `water_subcooling_margin` 及含水研究自动暂缓记录 `auto_fine_check_deferrals`（含 `tier_threshold_K`、`water_prop_upper_K`、`water_tmax_bias_K`、`raw_coarse_max_tmax_K`、`rounded_coarse_max_tmax_K` 与 `bias_source_indices`，`fine_check_summary` 含 `auto_checks_attempted`、`auto_fine_checks_attempted`、`auto_deferrals_count` 与 `auto_deferred_indices`）。未激活与 `no_fittable_channel` 轮记 `selected_p_usable = null`、`pool_p_usable_summary = null` 与 `acq_values = base_acq_values`；Sobol 提案保留 `sobol_cursor` 并省略全部 BO 失败键。`optimization.resume` 与 `optimization.repeat` 均拒绝 PR 4d 之前的旧归档（含缺 `layer1_prescreen_policy` 的旧 Sobol 及已退役的 `gp_usability_v1`/`gp_margin_usability_v2`）；完整旧形态已完成归档仅能经显式只读校验接口 `allow_pre_4d_archive=True` 加载。混用连续场字段（`field_spec`、`mass_requirements`）与参数字段（`parametric_space`、`parametric_requirements`）将被校验拒绝。通过工作进程或 CLI 继续任一格式研究时，将 `optimization.json` 作为 `checkpoint_file` 交给 `optimization.resume`；重复研究时，将 `optimization-input.json` 作为 `input_file` 交给 `optimization.repeat`，两条路由按归档 `format` 分发且均需新的 `output_dir`。粗网参数研究在工况边界和方案边界暂停，并通过 `cancel_check` 回调协作检查取消；`optimization.study`、`optimization.resume` 与 `optimization.repeat` 在进入内置自动细网终验阶段（`stage = fine_check`）后，也在安全的方案和批次边界响应暂停（含父进程断开转暂停，检查点路径统一指向研究 `optimization.json`）与取消；中断的粗网批次在继续时从头重跑未完成工况，暂停的细网阶段在剩余自动预算内继续。对已完成的 `optimization_parametric_v1` 研究执行自动或按需单点细网终验时，提交 `optimization.fine_check`，传入 `study_dir`、可选 `mode`（`single` 或 `auto`）、`design_index`（`single` 模式必填）、可选 `output_dir`（在不向源目录写锁的前提下只读复制源研究至同级暂存目录，成功后再原子发布至 `output_dir`）、可选 `expected_revision`（`single` 与 `auto` 均校验）、可选 `fine_grid`、`fine_fixed_port_x_cells`、`fine_metric_tol`（`<= 0.01`，默认 `0.01`，用于 `Q_A`、`-Q_B`、`T_out_A`、`T_out_B`）、`fine_dp_metric_tol`（`<= 0.02`，默认 `0.02`，用于 `dP_A`、`dP_B`）、`k_fine`（`1..3`）、`max_extra_after_flips`（`0..2`，全研究自动上限 `<= 5`）与 `workers`；已有研究不允许变更已存容差（返回 `job.state_conflict`，需更换容差请新建研究）。独立 `optimization.fine_check` 支持取消、不支持暂停，完成时遵循公共协议返回空 `summary = {}`；`mode = single` 返回 `outputs.report`（`optimization.json`）与 `outputs.fine_check`（`fine_check.json`），`mode = auto` 仅返回 `outputs.report`（`optimization.json`）。终验前按可制造步长取整（活跃外包尺寸 `L_dom_m`/`H_dom_m`/`Lz_m` 1 mm、`L_cell_mm` 0.1 mm、`t_wall_mm` 0.05 mm，所有局部非 `full_open` 端口先对两条物理边独立执行 1 mm 精确十进制 half-up 取整，仅越出盒界或破坏成对等宽时改选盒内最近合法整数边组合，使端口宽为整数 mm、中心落在 0.5 mm 步长上，全开口不做端口取整）；取整解析失败或取整粗网失败/翻转时跳过细网求解。原地更新与所有写入方共用同一独占研究锁，写出前先拒绝将自动预算缩小到已记录自动次数以下（返回 `job.state_conflict`），提交前全量审计磁盘证据（含 `CaseData` 配置与 `results.h5` 文件头）、复查取消与版本（`optimization.stale_recommendation`），写出失败时清理未提交目录。四条优化路由均可提供正整数 `workers` 设置工况进程池大小，进程池遵守作业 CPU 上限。`records.py`（`read_record` 及已登记的 `bo_condition` 公开记录）与 `pareto_io.py`（`export_pareto_data`）同时支持 `optimization_v1` 与 `optimization_parametric_v1`；导出参数研究必须提供 `study_dir`，同时读取当前磁盘 `optimization.json` 并审计磁盘证据、拒绝过期或内容不一致的报告对象，直接从已审计证据推导各工况指标（连续场 `optimization_v1` 调用不变）。当前版本中，GUI 提交、GUI 继续与 `optimization.export_ntop` 仅支持连续场 `optimization_v1` 研究，参数研究 GUI 留待 PR 5；GUI 继续连续场研究前从不可变输入文件读取方法、工况数和维度。作业子进程执行优化器和 Torch 代码。超过 16 MiB 的工况表同样通过参数文件提交。

只有创建目标目录的研究才能报告其中已保存的文件。目标目录已存在时返回 `job.output_exists`。已保存的 `optimization-input.json` 和 `optimization.json` 分别列于输出角色 `input` 和 `report`。首次保存前取消时没有报告。暂停必须有已保存的暂停记录。研究记录的 `status` 为 `failed` 时返回 `optimization.failed`。优化 CLI 在完成、研究记录为失败、暂停和取消时分别返回 0、2、3 和 130。其他错误保留原异常。

每次阶段改变时，子进程写入一份不可变报告。同一阶段内最多每秒写一份。这一秒内保留最新的更新，到时即使优化器没有再发送更新，也会发布该报告并发送新版本号。路由返回前取消待执行的计时器。每个 `update` 给出 `report_rev` 以及相对于作业目录的 `report_file`，即 `live/report-<rev>.json`。子进程保留最近三份报告，无法移除的旧文件可以暂存。计数和原因均来自写出该版本的回调。先取失败方案的原因，再依次取全部工况、基准（如有）和报告的原因。每个原因保留首次出现的位置，取去重后的最后 20 条，每条最多 240 个字符。相同版本的后续更新沿用这些计数和原因。耗时、预计剩余时间和可见工况取自当前回调。最多显示四行，依次优先选取活跃、停止或失败、等待、已完成的工况。更新中的工况标识最多 120 个字符，尚未开始时阶段可以为 null。

GUI 针对连续场（`optimization_v1`）研究处理最新待处理的更新。遇到新版本时，读取该版本的报告文件，一起显示对应的文字和图。该文件已移除时丢弃整次更新。已显示版本的后续采样复用当前报告并刷新文字。`optimization_live` 视图保留目标轴和质量要求。各方案的 `batch.status` 为 `not_read_live`，读取实时视图无需打开批次或工况文件。作业终止时，GUI 只打开输出中列出的 `report`，从研究目录及与工况匹配的场结果读取严格判定、研究例外、入口和最终边界。终态没有报告时不打开文件。研究已发送更新但最后一次保存失败时，状态为 `running` 的报告显示最近保存的进度，结果操作保持禁用。

`optimization.export_ntop` 仅支持连续场（`optimization_v1`）研究，接收 `study_dir`、`design_index`、`out_parent` 和含两项或三项采样数量的 `counts`。每次导出都在所选父目录内新建 `ntop-design<方案索引>-<UTC 时间>-<6 位十六进制数>`。`directory` 给出新目录，`csv_L`、`csv_t`、`csv_geometry`、`csv_controls` 和 `provenance` 依次对应 `Lfield.csv`、`tfield.csv`、`geometry.csv`、`controls.csv` 和 `provenance.json`。
前两个 CSV 文件是 nTop 标量点图，无表头，每行是以 mm 计的 `X,Y,Z,S`。
二维研究的 Z 为 0 mm，三维研究使用实际采样的 Z 坐标。几何表和控制点表有列名。另一项研究取消时，导出仍可完成。
