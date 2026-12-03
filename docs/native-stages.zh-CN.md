# 原生阶段接口

[中文](native-stages.zh-CN.md) | [English](native-stages.md)

## 现行 C ABI

前处理查询使用 nanobind 扩展接口 1（`_tm1_preparation`）。
Preparation ABI 5 与 Quick Design 准备 v3 定义同一 `_tm1_preparation` 镜像内保留至 B5b 的 36 个算例准备 C 入口。Quick Design、完整二维工况与完整三维工况均使用求解扩展接口 1（`_tm1_solver`），结果扩展使用接口 3（`_tm1_result`）。
准备阶段的 C 描述符均为扁平结构体，仅含顶层 `(abi_version, struct_size)` 字段头，不含嵌套 `values` 链。
所有阶段数值缓冲区均使用 `float64`，分区标签使用 `int32`。
各扩展不再导出这些阶段操作的旧版本入口。

| 阶段 | 现行 C 入口 |
| --- | --- |
| 二维准备（ABI 5） | `tpmshx_preparation_abi_version_v1`、`tpmshx_preparation_2d_{uniform,continuous,zoned,sigmoid}_{capacities,resolve_flow,prepare_case}_v1`、`tpmshx_preparation_2d_stripe_prepare_case_v1` |
| 三维准备（ABI 5） | `tpmshx_preparation_3d_{continuous,spatial}_{capacities,resolve_flow,prepare_case}_v1` |
| Quick Design 准备 | `tpmshx_prepare_quick_design_v3`、`tpmshx_quick_pressure_fractions_v3`、`tpmshx_quick_prepared_release_v2` |

每个准备族同时导出对应的 `*_flow_release_v1` 与 `*_case_release_v1` 释放函数。
缺少必需现行入口的共享库属于部署错误；Python 不会选择归档运行库或回退路线。
求解扩展仅导出 `PyInit__tm1_solver`（Windows 上另含锁定的 nanobind 运行时导出），不再导出任何求解 C ABI 入口。
已退役的 `v1`–`v11` ABI 记录见[C++ 迁移与 ABI 演进历史](history/cpp-migration-history.zh-CN.md)。

## 阶段主线、所有权与单位

准备库计算物理网格、端口、场与模型证据；求解库运行准备态；结果扩展独立评估已记录证据。

准备态 C 描述符按值复制后，副本仍然借用完整描述符的存储。
在准备调用返回前保持输入描述符不变。在调用返回前保持回调上下文有效。回调可以更新其自身上下文。在释放结果前保持所有者存活。完整二维或三维准备调用对应的 `*_case_release_v1` 或 `*_flow_release_v1` 函数。Quick Design 准备调用 `tpmshx_quick_prepared_release_v2`。
`Run2D` 与 `Run3D` 在调用 `close()` 或垃圾回收前持续持有其输入数组与回调引用。

- **单位**：设计输入（`cell_length_mm`、`wall_thickness_mm`）使用 mm；保存的物理设计场使用 m。构建输运与闭合比例时保留既有 mm-to-m-to-mm 转换顺序。换热量在二维为 W/m、三维为 W；质量流量为 kg/s；温度为 K；压力为 Pa(abs)。
- **数组布局**：请求网格数与实际网格数分开保存。二维物理场为 `(nx, ny)` C 序，三维物理场为 `(nx, ny, nz)` C 序，各侧流场为 `(cross, stream)` 序。
- **单一所有者释放**：每个拥有动态存储的 C 输出仅有一个外层 `owner` 指针，嵌套视图的 `owner` 为空。最后一次使用后须通过创建该对象的扩展释放。纯值 C 查询（`tpmshx_quick_pressure_fractions_v3`）按值返回，无需释放。
- **互斥缓冲区**：输出、失败、诊断与错误缓冲区不得与输入、回调或任何存活结果的视图重叠。重叠调用返回无效状态，且不修改结果与诊断缓冲区。
- **库边界**：准备库与求解库各自链接锁定的 CoolProp 静态库；结果扩展不链接准备库、求解库、CoolProp 或 Qt。
- Python 宿主将记录的证据与回调传给 `_tm1_result.query`。扩展读取 `float64` 数组和 `int32` 标签。宿主对除零、溢出和无效运算发出 `RuntimeWarning`。

完成后的 `Run2D` 与 `Run3D` 运行对象在释放原生状态前返回独立的场、执行记录、适用性证据与含 `solver_notices` 的 JSON 执行报告（包含解析网格、流体、执行状态、物性采样、`effective_settings`、model-h 平衡、`solver_warnings` 与 `cfd` 标签）。

Python 按原顺序去重合并算例通知与运行期 `nu-evidence` 警告，写入 `scope_notes`。
独立结果阶段决定指标可用性与资格结论。

使用求解库的 `_tm1_solver.ports_complete` 检查物理面质量流量。
交错面数组按物理轴顺序传入，入口和出口开度按横向物理轴顺序排列。
二维运行采集使用已加载的求解库。独立采集按 `TPMSHX_NATIVE_SOLVER_EXTENSION` 选择求解库，变量缺省时使用发布路径。
已保存结果的未知边界状态继续保持未知。

结果扩展按判定顺序提供 `saved_gate_names`。报告包含相应条件时，Python 宿主恢复借用的原始条件值。`phase2a` 返回守恒条件、源项残差绝对值、归一化尺度和相对残差。`final_condition` 返回有序的 Quick 拒绝原因、雷诺数和压力警告、超过压力限值的侧及非有限指标。

## 入口物性查询

`native/bindings/preparation_inlet_lut.cpp` 的 `_tm1_preparation.query_inlet_properties` 暴露标量入口物性组合。
调用方提供拓扑、mm 单位的 `L` 与 `t`、入口速度、温度、压力、m 单位的水力直径、单侧孔隙率及可选 sCO2 Nu 配置。
该查询不计算几何、网格、端口或求解场。
它按生产顺序计算四流体物性、Nu 与固定 CFD 阻力；`exact_co2_drag` 独立于传入几何选择固定 CO2 阻力因子。

| 序号 | 物理量 | 单位 |
| --- | --- | --- |
| 0 | `rho` | kg/m³ |
| 1 | `mu` | Pa·s |
| 2 | `k_f` | W/(m·K) |
| 3 | `cp` | J/(kg·K) |
| 4 | `Pr` | 无量纲 |
| 5 | `Re` | 无量纲 |
| 6 | `Nu` | 无量纲 |
| 7 | `K_df` | m² |
| 8 | `cF_df` | 1/m |
| 9 | `dP_per_L` | Pa/m |
| 10 | `H_sf` | W/(m²·K) |
| 11 | `K_ff` | W/(m·K) |

`_tm1_preparation.query_inlet_properties` 返回四元组 `(status, message, failure, payload)`，无需释放调用。
成功时（`status == 0`），`payload` 为包含 12 个 `float64` 标量的 Python `list`；失败时（`status != 0`），`payload` 为 `None`，`failure` 携带结构化诊断字段。
Python 适配器 `python/cpp_interface/inlet_properties.py` 负责解包该四元组，在非零状态时抛出异常，成功时以 12 元素 Python `list` 返回这 12 个 `float64` 标量。
可选的 Python 回调在原生计算释放 GIL 后按需同步接收范围、通知和浮点事件。
独立的 `tpms_calc.compute` 选择注册流体，逐次计算 `K_ss` 并处理警告。
它调用准备扩展的 `_tm1_preparation.query_cached_inlet`，共享入口缓存由该扩展持有。
扩展直接返回分离的 Python 值与源记录。
可选关键字参数 `df_mode` 默认为 `cfd_smooth`。选择 `experimental` 时，返回的渗透率、惯性系数和压降梯度应用所选实验修正。
共享缓存保存基准值。CO₂ 在两种模式下均使用固定修正。

## 空间几何总质量流量

Preparation ABI 5 为全部四个二维几何族（`uniform`、`continuous`、`zoned`、`sigmoid`）提供 `capacities`、`resolve_flow` 与 `prepare_case` 入口，并为条带提供返回逐条带 A 侧水力半径的 `tpmshx_preparation_2d_stripe_prepare_case_v1`：

- **均匀几何（`tpmshx_preparation_2d_uniform_input_v1`）**：支持两种拓扑与全部 16 组空气／水／sCO2／CO2 有序流体配对，以及 CFD 或符合条件的实验 D-F。
- **连续 XY 场（`tpmshx_preparation_2d_continuous_input_v1`）**：样条控制（`n_ctrl_x`、`n_ctrl_y`、1–3 阶、`symmetric_y`、边界及 mm 单位的 `L`/`t` 决策向量）在物理单元中心采样，返回孔隙率、比表面积、水力直径、流体导热率及完整局部 `(cross, stream)` K/cF 场。CFD 模式支持全部 16 组流体；实验模式支持 CO2/CO2 固定因子及上海 Gyroid 空气 A／水 B 连续迁移。
- **离散分区（`tpmshx_preparation_2d_zoned_input_v1`）**：支持 CFD 阻力下的空气／空气条带（`axis = 0` 或 `1`，按区间排序）与矩形（`axis = 2`，保留输入顺序）。先按横向物理宽度投影原始 `L`/`t` 再预测行 D-F；对设计孔隙率、固体导热率、流体导热率与体积换热场施加高斯滤波（`sigma = 2`、`radius = 8`、反射边界），原始热学几何不做平滑。
- **Sigmoid 场（`tpmshx_preparation_2d_sigmoid_input_v1`）**：支持 CFD 阻力下的空气／空气 36 项交错 `L`/`t` 控制及进出口过渡参数，不做高斯滤波。`_tm1_preparation.sigmoid_table` 返回 `SigmoidTable` 句柄（使用完毕调用 `.close()`）以获取共享或私有 sigmoid LUT。调用方显式提供拓扑、体素分辨率和两条坐标轴数组。只有拓扑、分辨率和两轴坐标都相同的已发布表才匹配。若有匹配的表，则返回该表；该表可来自文件或几何内核。若没有匹配的表，`get_or_build` 从原始几何构建表并发布。设置 `load_default_lut` 时，前处理路径使用 41 个单元节点、31 个壁厚节点和体素分辨率 256。

总质量流量目标单位为 kg/s，且要求正的物理深度（m）；二维求解场仍保持单位深度基准。
`capacities` 积分入口设计孔隙率、开口分布、物理宽度、入口密度与物理深度，不评估过时速度或 Nu。
`resolve_flow` 用目标流量除以容量并校验解析后的速度；无目标时仅复制输入，不执行物理准备。
`prepare_case` 仅构造一次物理网格与几何，在换热计算前解析速度，并将前段流量证据（`flow.evidence`）与最终准备证据（`prepared`）分开保存。
`_tm1_preparation.df_experiment_scope` 为二维与三维准备共用，检查实验 D-F 布局资格与 HX 实验域匹配。
调用方必须为 `topology` 传入 0（Diamond）或 1（Gyroid）。
接口仅对这两个代码规定返回值的含义。

## 准备缓存与观测

二维与三维准备入口共用 `tpmshx_preparation_callbacks_v3`。
初始化时设置 `abi_version = TPMSHX_PREPARATION_CALLBACK_ABI_VERSION` 与 `struct_size = sizeof(tpmshx_preparation_callbacks_v3)`。
调用线程同步接收事件、范围观测和通知。回调返回非零值会终止操作。
三维与独立入口查询使用 `validate_grid_stage = 0`。二维网格检查需要宿主校验函数。

准备库拥有 32,768 项标量几何缓存与 4,096 项入口缓存。
标量几何的缓存键包含拓扑、以 mm 计的胞元尺寸和壁厚，以及体素分辨率。准备库在进程内保留每种拓扑的 N=128 体素索引，其他分辨率共用两个索引缓存项。
入口缓存键包含拓扑、尺寸、实际入口速度、温度、绝对压力、流体、完整的可选 Nu 设置及 CO₂ 几何标志。
每项包含五个几何标量、十二个物性及源记录。准备阶段按当前材料计算固体导热率，并将源记录绑定到当前侧与布局。
五种完整二维结果均通过 `property_geometry` 提供两侧的入口物性几何。

准备库按拓扑、体素分辨率与两条坐标轴保存 sigmoid 表。调用方可传入自有表或在内存生成表。
将 `defer_default_lut` 设为 1，可在默认表缺失时请求宿主读写文件。
首次需要表时，准备入口返回坐标轴、分辨率和持有阶段状态的 `prefix`。
调用 `_tm1_preparation.sigmoid_table` 导入或生成表，再将前段状态、表数组及只读表拓扑与分辨率传给同一入口，使用新的结果对象继续计算。
通过创建它们的准备扩展释放前后两次 C 结果并关闭 `SigmoidTable` 句柄。Python 校验 NPZ，原子替换缺失或无效的文件后继续计算。
导入字段的数据类型与本机 float64 不同时，准备库保留其原始类型和字节。孔隙率与面积密度分别使用各自的插值标志。

## 既有偏移几何

非零水平集偏移（`delta_levelset != 0`）支持规定入口速度下的均匀空气／水配对，以及空气／空气均匀、条带、矩形与 sigmoid 模式。
连续场、CO2/sCO2 流体、实验 D-F 模型、容量查询和规定总质量流量均拒绝非零 `delta_levelset`。

当 `delta_levelset != 0` 时，N128 非对称几何核心计算 `split_a`，并填充 `thermal.have_side_geometry = 1` 与两组四元 `side_geometry` 元组：侧比表面积、侧水力直径及对应名义参考值。
名义热侧几何与设计孔隙率、固体导热率及单元热学场分开保存；阶段不会按分区分别计算新偏移模型。

## 均匀三维准备

`preparation_case_3d_c_api.h` 提供两个扁平三维准备族，覆盖全部受支持的三维几何：

- **空间与均匀三维（`tpmshx_preparation_3d_spatial_input_v1`、`tpmshx_preparation_3d_spatial_{capacities,resolve_flow,prepare_case}_v1`）**：`geometry_mode = 0` 准备均匀三维算例（两种拓扑、全部 16 组流体配对、CFD 或符合条件的实验 D-F）；`geometry_mode = 2` 准备带可选全局非零 `delta_levelset` 的 XY 网格矩形（空气／水 CFD 范围）。矩形使用域比例坐标，后项覆盖前项，未覆盖单元采用名义 `L`/`t`，在网格索引单位下对 `L`/`t` 施加高斯滤波后沿 z 延伸。
- **连续三维（`tpmshx_preparation_3d_continuous_input_v1`、`tpmshx_preparation_3d_continuous_{capacities,resolve_flow,prepare_case}_v1`）**：`have_ctrl_z = 0` 准备 XY 挤出控制；`have_ctrl_z = 1` 准备真 XYZ 控制（先全部 `L` 后全部 `t`，z 轴最快），在最终物理单元中心采样并支持可选 y 对称。

`tpmshx_preparation_case_input_3d_v1` 要求三个正物理长度、三个网格数（`Nz >= 2`）、两侧均含有效端口以及显式单元上限。Python 宿主从 `TPMSHX_MAX_CELLS_3D` 取得该上限（默认 2,000,000 单元）。接近该上限的内存检查与真实三维 BO 仍为独立验收门槛。
宿主在调用 C++ 前解析配置与环境上限。
接口支持全部六个流向（`±x`、`±y`、`±z`）、全开口、局部端口、可选第二横向窗口、均匀网格与 `port_wall_refine` 网格。
物理场形状为 `(nx, ny, nz)` C 序，开口掩码为 `(cross1, cross2)` 序，每侧记录轴排列与反向标志而不翻转物理单元宽度。

准备输出的各侧孔隙率已完成拆分，调用方不得再次减半。
非零 `delta_levelset` 时，局部总孔隙率乘以各侧全局分流比，名义热侧／参考元组单独保存。
返回的 K/cF 场保持未缩放的 CFD 基准值，CO2 或实验应用因子单独记入侧证据。
容量查询按各侧实际入口孔隙率、开口面积与密度积分；完整定流量准备仅构造一次几何，解析速度后再执行速度与模型检查。
空气场标量范围观测每侧最多保留 8 个样本（原始通知、极值与末次采样），完整原始数组记录保留全部单元。
`python/cpp_interface/native_preparation.py` 与 `python/cpp_interface/_native_preparation_3d.py` 打包三维输入，将原生数组复制到不可变缓冲区，并经 `preparation_host.py` 释放原生所有者。`python/preprocess/three_d/preparation.py` 使用这些独立数据构造不可变 `CaseData`。

## 运行续算

二维和三维的驱动入口持续推进到完成或请求的检查点，仅在当前工作已汇合的安全阶段调用可选判词。
返回 0 表示完成，−1 表示到达检查点，−2 表示取消，正数表示失败。
宿主可以在再次进入驱动前分离并写入快照。取消三维求解时可保留已执行的粗网格引导轨迹。

完整二维执行与检查点恢复都通过求解扩展的 `Run2D`。运行对象拥有原生状态，持有准备态数组与回调引用。两条路径均调用 `drive`。完成时返回 0，到达请求的检查点时返回 −1，取消时返回 −2。`advance` 推进一步，`phase` 返回当前阶段。

`snapshot()` 返回可独立使用的字典，包含带类型的数组和 UTF-8 文本。恢复须使用相同的构建、准备输入和数值控制，正的 CPU 线程数可调整。运行完成后，`take_result()` 转移一次结果，在释放前复制场、执行报告、物理账本与适用性证据。返回数组在 `close()` 后仍有效。提前提取保留结果，转移后发生的错误会消耗结果。

`check_plane_mesh` 校验网格宽度、边界与热学几何。`plane_port_windows_fit` 校验横向端口范围。`admit_plane_experiment` 校验实验 D-F 适用性。`plane_zones` 返回区域温度与位置。守恒能量默认使用 `temperature_sou`，温度更新容差为 `1e-8 K`。C++ 阶段依据所选 model-h 路径校验能量控制。

`python/solvers/full_2d.py` 校验保存工况、重放警告并组装 `FieldResult`。Python 绑定通过诊断目录翻译原生状态和嵌套原因。取消对应状态 6，求解器包线失败对应状态 4。

## 原生三维执行

求解扩展通过 `Run3D`、`admit_volume_flow` 与 `check_volume_mesh` 执行保存态三维算例（`native/solver/saved_volume.hpp` 与 `native/solver/stage_run_3d.cpp`）。
`Run3D` 在首步迭代前校验物理域长、轴映射、端口掩码、模型资源与单元设计场，不调用原始准备流程。

- **执行与检查点生命周期**：`Run3D` 拥有原生状态并持有准备态数组与回调引用。常规运行与检查点恢复均调用 `drive`，完成时返回 `0`，到达请求的检查点时返回 `-1`，取消时返回 `-2`。`advance` 推进一步，`phase` 读取当前阶段。安全检查点阶段为热学优先顺序中的 1、2、6、7、8、9、10。`snapshot()` 返回可独立使用的字典，包含带类型的数组和 UTF-8 文本；恢复要求同一构建、准备输入与数值控制，正值 `cpu_threads` 可调整。
- **默认控制**：初次与热启动 SIMPLE 预算默认为 2,000 与 600，热学预算默认为 20,000。显式提供 SIMPLE 预算会同时覆盖两项流动预算（例如完整验证使用的 50,000）。Model-h 与 EOS 控制冲突在流动前被拒绝。`admit_volume_flow` 拒绝已退役的 `use_anderson=True`。`check_volume_mesh` 校验网格宽度、边界、热学几何与轴映射。
- **结果所有权**：`take_result(emit_audit=False)` 转移一次结果，并在原生释放前复制数组、执行报告、汇总标量、闭合记录、物理账本与适用性证据。返回数组在 `close()` 后仍有效；提前提取保留结果，转移后发生的错误会消耗结果。最终 SIMPLE 场提供压力与显示，最后一次完成的热学状态提供质量、热学压力与能量（单位 W 与 kg/s）。当 `emit_audit=True` 时，`take_result` 还会分离审计流动数组与出口系数。

`VolumeError` 携带原生状态码：1（输入无效）、2（水状态错误）、3（算术错误）与 4（原生失败）。
取消的结果返回 `stop = 2` 与部分 `bootstrap` 轨迹，不包含完成的评估证据。
Python 完整三维执行在 `python/solvers/full_3d.py` 中校验保存工况并组装 `FieldResult`，并通过 `python/cpp_interface/full_3d_stage.py` 独占绑定该生命周期。

## Quick Design 阶段

`quick_design_stage_c_api.h` 提供扁平 `float64` 布局的 Quick Design 准备 v3 的 C 接口。
Quick Design 属于规定流量 LTNE 尺寸近似模式（`physical_validation=not_established`），并非 SIMPLE 求解。

### 准备 v3 与压降查询

`tpmshx_prepare_quick_design_v3` 与 `tpmshx_quick_pressure_fractions_v3` 接受 `tpmshx_quick_input_v2`（`abi_version = 2` 与精确 `struct_size`），包含 13 个 `float64` 标量槽位（`TPMSHX_QUICK_VALUE_COUNT`）：胞元尺寸（mm）、壁厚（mm）、宽度（m）、长度（m）、高度（m）、固体导热率（W/(m·K)）、容差、两路质量流量（kg/s）、两路温度（K）与两路压力（Pa(abs)）。
设置 `have_height = 0` 时以宽度替代高度。
文本字段（`topology`、`arrangement`、`property_mode`、`fluids[2]`）均带显式字节长度。
默认网格数（叉流 `(60, 40, 1)`、逆流 `(60, 1, 2)`）、导热率（`16 W/(m·K)`）、容差（`1e-5`）与几何分辨率（`128`）统一来自 `model_parameters_v1.json` 及生成的 C++ 常量。
未设置的逆流 `q_relative_tolerance` 与 `chunk_iterations` 保持缺省标记（C 中为 `0`，`CaseData` 中为 `None`）。

- 完整准备按原顺序执行热启动检查、标签检查、正数检查、形状、几何／材料、网格、入口物性、截面积、解析 D-F 压降分数与 SI 设计场生成。使用 `tpmshx_quick_prepared_release_v2` 释放 `tpmshx_quick_prepared_v2`。
- `tpmshx_quick_pressure_fractions_v3` 跳过热学网格与设计场数组，仅在该查询内将所有非 `cross` 布置按逆流截面处理，并按值返回 `tpmshx_quick_pressure_v2`（无需释放）。
- 两类输出均按计算顺序记录 `floating_events[4]`（A 物性、A 普朗特数、B 物性、B 普朗特数）及经验物性拟合 `ranges`。
- 两个操作共用准备扩展内的标量几何和 EOS 缓存。可选输出 `geometry_reason` 给出标量几何失败原因。
- `_tm1_preparation.cached_co2` 接收必需的 5 元素可写 `out` 缓冲区，原地写入 D/V/L/C/H 并返回 `(status, message, failure, None)`。`_tm1_preparation.cached_sco2` 返回 `(status, message, failure, value)`，成功时 `value` 为单个指定 `float64` 物性值。两种 EOS 缓存容量各为 4,096 项。
- `_tm1_preparation.cached_geometry` 接收必需的 5 元素可写 `out` 缓冲区，原地写入五个几何标量并返回 `(status, message, failure, None)`（成功时为 `(0, '', None, None)`；适配器 `_native_properties.cached_geometry` 返回 5 元素 NumPy 数组或在失败时抛出异常）。传入 `native/include/tpmshx/property_c_api.h` 中定义的缓存编号，调用 `_tm1_preparation.read_cache_info` 查询统计，调用 `_tm1_preparation.clear_cache` 清空该缓存。

### 准备态执行与评估

`_tm1_solver.run_quick` 在保存的场上执行定物性（一次）或平均物性（两次）热学迭代，并保持解析压降分数不变。
返回的 `QuickRun` 拥有计算场、压力证据、逐次迭代数据、温度算法名、范围记录与执行报告。绑定复制计算结果并保留保存工况的 `K_ss` 和 `eps` 数组。
取消操作抛出 `CancelledError`，回调异常保留其原始对象。水状态错误保留物性轮次、侧别、网格索引、温度（K）、绝压（Pa）及原始原因。诊断目录使用操作标识 `tpmshx_run_quick_design_v3`。
三个求解入口均在 `FieldResult.metadata.effective_settings` 中返回原生算法的数值设置，在 `diagnostic_records` 中记录来源观测。
全场求解的 `thermal.main` 和二维的 `thermal.fine` 分别记录相应热求解实际使用的控制值。三维 `relaxation` 给出参与迭代的温度场松弛因子。固体采用不同值时，`solid_relaxation` 单独记录该值。
检查点写入成功后，`run.json` 可保存部分 `effective_settings_v1`，其中包括 `status="partial"`、标量 `checkpoint_controls`、`main_thermal=null` 和 `reason="completed_thermal_report_unavailable"`。写入失败时保留上一个已发布检查点的设置。
`QuickRun.report` 返回 `effective_settings`、`passes` 中的逐遍收敛结论与阶段 `notices`。`effective_settings.execution.completed_passes` 与 `effective_settings.execution.stop` 记录已完成轮数和最终停止状态。

准备宿主 `python/preprocess/quick_design.py` 组装算例并提供定尺所用的压降分数查询。绑定 `python/cpp_interface/quick_preparation.py` 在释放原生结果前复制准备数组。Quick Design 求解宿主 `python/solvers/quick_design.py` 读取已保存的准备算例并组装 `FieldResult`。绑定 `python/cpp_interface/quick_design.py` 在释放原生求解结果前复制输出。Quick Design 指标通过 `_tm1_result.query` 计算。
