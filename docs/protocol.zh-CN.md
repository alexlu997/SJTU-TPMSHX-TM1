# TM1 工作进程协议

[English](protocol.md)

桌面应用为每个窗口启动一个工作进程。源码入口为
`python main.py worker --job-store DIR [--native-library PATH] [--native-table-directory DIR]`。
窗口在会话管理器的 `jobs/` 目录下使用新的 UUID。工作进程将诊断信息追加到该目录的
`worker.log`。CLI 计算模式仍在各自的进程内执行。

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
本版提供七个公开操作，路由列表为空。

## 操作

[模式文件](../python/applications/protocol/schemas/v1)给出字段定义。每个操作文件均含
`$defs/params` 和 `$defs/result`。工作进程按 JSON Schema Draft 2020-12 使用本地引用验证输入，
契约测试同时验证回复。每个浮点数定义用 `x-unit` 标出单位。计数使用整数。
归一化配置沿用 `ComputeConfig.to_dict()` 的字段名。

| 操作 | 输入 | 输出 |
| --- | --- | --- |
| `protocol.hello` | 客户端名称与支持的协议 | 协议、版本、目录和原生库信息 |
| `model.tpms_geometry` | 拓扑、胞元尺寸、壁厚、固体导热系数与几何模型 | 总孔隙率、两侧孔隙率、比表面积、水力直径和固体等效导热系数 |
| `model.suggest_grid` | 域尺寸和水力直径，二维附间距系数，三维附端口及加密选项 | 总网格数 Nx、Ny、Nz。二维的 Nz 为 1。 |
| `model.tpms_point` | 胞元几何、入口状态、流体及关联式选项 | 入口物性、阻力、传热参数、雷诺数及其关联式适用范围 |
| `case.resolve_inlet_flow` | 归一化配置 | 两侧入口速度，单位为 m/s |
| `case.preflight` | 归一化配置 | 错误、警告和提示。每项含代码、消息和详情。仅有文本的项使用 null 代码。 |
| `design.sensitivity_sweep` | 拓扑、固定参数、两个不同的扫描轴、评价指标及 3 至 25 个步数 | 坐标和先按 y 后按 x 索引的网格。失败点为 null，另附失败总数、首条错误及适用范围说明。 |

单一查询线程负责原生查询和缓存预热，按请求到达顺序执行。扫描期间到达的短查询等待扫描结束。
GUI 在事件循环中接收回复，表单在显示结果前核对版本。手动输入的网格数保留。
预检令牌保留至最后一次确认。修改表单、取消或关闭窗口后，旧确认框不能启动该次计算。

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
单点查询将 `Sco2NuConfig.validate` 的输入拒绝映射为 `input.invalid`。预检将
`InvalidGeometryError` 映射为同一代码。未分类的原生异常归为内部错误。既有异常文本可能包含主机路径。

活动任务结束后，GUI 发送私有请求 `sys.shutdown`，参数和结果均为空对象。10 秒后进程仍在运行，
GUI 将终止它。连接丢失时，尚未完成的查询返回错误。原进程退出后，后续查询可在同一存储目录启动替代进程。

公开的 `job.event` 和私有子进程通知模式为作业预留消息格式。生命周期事件使用 `seq`，
采样事件使用 `after_seq`。各私有通道仅接收相应方向的通知，通知无效时关闭该通道。本版尚无作业子进程。
步骤 7.4 的设计规定，Windows 上每个作业子进程由 Python `Popen` 使用 `CREATE_NEW_PROCESS_GROUP` 创建。
