# SJTU-TPMSHX-TM1 数值与运行契约

[中文](numerical-contracts.zh-CN.md) | [English](numerical-contracts.md)

本页收录从[架构说明](architecture.zh-CN.md)移出的详细数值、运行、界面与物理契约。
简明系统地图、包名映射与跨目录 C++ 依赖边见[架构说明](architecture.zh-CN.md)。

<a id="retained-python-responsibilities"></a>

## Python 保留职责

Python 在 [python](../python/) 下负责公共 API、配置、不可变 DTO、文件 I/O、缓存、警告格式化及应用工作流。
数值代码保持不依赖 Qt；GUI 代码仅位于 `python/applications/gui/ui/` 和 `python/applications/gui/controllers/`。
导入分层检查将源码路径映射到各自依赖所有者并强制上述边界。

- **公共计算入口**：`compute`（[python/compute.py](../python/compute.py)）编排 `prepare_case`、`run_case` 与 `evaluate`，管理进度、取消、阶段耗时与警告。`applications/result_adapter.compute_result` 与 `to_compute_result` 为 GUI、CLI 和验证工具映射 `FieldResult` 与 `PerformanceResult`。
- **输入规范化与缓存**：`python/cpp_interface/` 按需加载四个原生镜像。几何与结果数值输入在转换前拒绝布尔值，包括列表或元组中的布尔值。绑定将实数输入规范化为 `float64`、标签规范化为 `int32`，并发出固定的 `RuntimeWarning` 诊断。准备库拥有 32,768 项标量几何缓存，CO₂ 和 sCO₂ 物性缓存各有 4,096 项。准备库也管理 4,096 项入口缓存及 sigmoid 表。每次调用按当前材料导热率和 chi 计算。
- **配置、I/O 与模型资源**：`python/data_types/` 拥有 `ComputeConfig`、`CaseData`、`FieldResult`、`PerformanceResult` 与 `metric_spec`。`python/file_io/` 拥有 YAML、HDF5、JSON、VTK 与检查点读写。`python/physical_models/` 与 `python/model_configs/` 拥有模型查询、`zone_units.py` 与带版本资源。
- **守恒条件**由结果镜像按既定顺序为 `compute_phase2a` 与资格评估判定。原始压降查询保留在 `python/postprocess/result_math.py`。
- **物理端口检查**在结果采集时使用本次运行选定的求解库。
- **应用与研究工具**：`python/applications/` 拥有 GUI、CLI、Quick Design 尺寸搜索、多工况 BO 及运行恢复。`python/preprocess/offline/` 与 `python/development/` 拥有显式离线拟合、验证与诊断工具。
- **独立测试参考实现**：纯公式参考实现（如 `tests/python/water_nu_reference.py`、`geometry_reference.py`、`preparation_flow_reference.py`）保留在 [tests/python](../tests/python/) 下，不包含在运行 wheel 中。

缺少原生库、ABI 不匹配或缺少现行符号时显式报错，不提供数值回退。

<a id="native-grids-and-design-fields"></a>

## 原生网格与设计场

几何扩展（`_tm1_geometry`）负责网格生成、物理端口、水平集单元几何与空间设计场。
构建路径与发布见[几何构建与交付](cpp-migration.zh-CN.md#native-geometry-core)，固定源码与 BSD 声明见 [fields-sources.md](../native/geometry/fields-sources.md)。

| 所有者 | 数值契约 |
| --- | --- |
| `grid.cpp`、`ports.cpp` | 均匀、对齐、壁面与端口宽度；GUI 自适应格数与三维建议；六方向轴映射；物理端口重叠与分布。 |
| `field_continuous.cpp`、`continuous/xy_fitpack.c` | 非退化 XY 样条，采用受限 SciPy 1.18.1 FITPACK 首次拟合（`s = 0`）路线。 |
| `continuous/tensor_spline.cpp` | XYZ 样条与单点 XY 轴，按 x、y、z 顺序执行一维拟合与采样。 |
| `field_sigmoid.cpp`、`field_lut.cpp` | 有序 sigmoid 混合、末段截断与线性 LUT 插值（不属于样条路线）。 |
| `zones.cpp` | 有序离散分区赋值，以及网格索引单位下的 `sigma = 2`、`radius = 8` 反射高斯滤波。 |

每个几何绑定操作返回一个状态码。几何族与设计场族的状态码各自独立：

| 协议 | 状态 1 | 状态 2 | 状态 3 |
| --- | --- | --- | --- |
| 几何、网格与分区 | 输入无效 | 定义域错误（`ZeroDivisionError`） | 运行时错误 |
| 连续样条、sigmoid 与 LUT | 输入无效 | 分配失败（`MemoryError`） | 数值或运行时错误 |

- **水平集计数索引**：`geometry.cpp` 与 `asym_geometry.cpp` 构建精确的有序 `|phi|` 体素与暴露面计数索引（缓存两组拓扑／分辨率；`N = 128` 时占 32 MiB 索引加 16 MiB `phi` 网格）。标准对称场对 `L`/`t` 数组批量应用与标量相同的公式。固体导热率每次调用按显式 `chi`、`TPMSHX_CHI_S`、原生拟合的顺序解析。
- **连续场（`zones.axis = "continuous"`）**：接受 `x_decision`（先 `L` 控制点后 `t` 控制点，单位 mm）、`n_ctrl_x`、`n_ctrl_y`、可选 `n_ctrl_z`（仅三维；三维仅给 XY 时沿 z 挤出）、`symmetric_y`、`spline_order`（1–3）及位于 `L = 4..8 mm`、`t = 0.3..0.6 mm` 内的 `L_bounds` 与 `t_bounds`。样条在最终物理单元中心采样，不做高斯滤波。连续场要求对称通道（`delta = 0`）。双侧流体在 SIMPLE 坐标系下消费完整局部 K/cF 数组。
- **离散分区（`x`、`y`、`grid`）**：条带区间须为有限数并无间隙无重叠覆盖 `[0, 1]`（容差 `1e-9`）。二维条带与矩形先按横向宽度投影原始 `L`/`t` 再预测行 D-F，并对设计场做高斯滤波而保留原始热学几何。三维 XY 网格矩形分别平滑 `L` 与 `t` 后沿 z 延伸。
- **CO2 模型**：任一侧为 CO2 时由 `co2_segment2_v1.json` 为两侧提供公共对称几何。仅 CO2 侧施加固定因子 `K = K0 / 2.5`、`cF = 2.5 * cF0` 及 Nu 因子 `1.28`（含 Nu 下限），且不依赖 `df_mode`。独立入口计算对流体注册表解析为 `co2` 的所有名称使用相同的 CO2 几何和阻力因子。
- **规定总质量流量**：`preprocess.api.prepare_fixed_mass_flow_case` 与 `prepare_inlet_mass_capacities` 在物理开口上积分局部单侧孔隙率与归一化入口速度分布，乘以入口密度后用规定 `mass_flow_kg_s` 除以容量求入口速度。二维总流量输入需提供显式物理深度（m），求解场保持单位深度基准。

## 原生准备、求解与评估阶段

### 前处理与入口查询

`native/preprocess/preparation_case.cpp` 负责二维／三维工况准备（`_tm1_preparation.prepare_2d_*`、`_tm1_preparation.prepare_3d_*`）与标量入口查询（`_tm1_preparation.query_inlet_properties`）。
`python/cpp_interface/preparation_host.py` 在二维与三维间共享统一的 nanobind 观测回调、范围记录解码与 D-F 应用解码。
`_tm1_preparation.df_experiment_scope` 在二维／三维准备与静态 Python 预检间共享实验 D-F 布局与 HX 实验域检查。
详见[原生准备核心](cpp-migration.zh-CN.md#native-preparation-core)和[入口物性查询](native-stages.zh-CN.md#入口物性查询)。

### 完整二维、完整三维与 Quick Design 执行

Python 仅绑定保存态阶段生命周期：`full_2d_stage.py`（求解扩展接口 2，`Run2D`）、`full_3d_stage.py`（求解扩展接口 2，`Run3D`）和 `quick_design.py`（求解扩展接口 2）。
两个完整绑定均校验并借用对齐的 `float64` 工况数组（共用同一个 C++ 网格校验函数），将未设置容差保持缺省由 C++ 从 `model_parameters_v1.json` 解析，并在原生释放前经 `take_result()` 复制场、记录、执行视图与标量报告。

- **SIMPLE 流动（`Simple2DSolver`、`Simple3DSolver`）**：全部流体使用原生 F2 监控（连续动量、新密度局部／全局质量与零出口回流检查），显式 `convergence_mode = "legacy"` 被拒绝。动量面采用连续性方程的有符号质量通量；横向黏性面采用半格串联热阻式黏性通量。可选 `SolverConfig.simple_velocity_relaxation` 范围为 `(0, 1]`，默认二维 `0.7`、三维 `0.5`。
- **二维定密度 Anderson**：完整二维定密度侧使用 `simple_2d_fixed_density_anderson_v1`。提议计入原步数预算，仅当动量残差不增、两项质量门槛均通过且出口零回流时接受。
- **三维返回证书与粗网格引导**：三维在最后一次密度更新后重新闭合出口通量并复测全部四项 F2 门槛（末步不通过时记为 `post_closure`）。正式三维默认关闭粗网格引导；显式启用时由 `Run3D.take_result()` 将逐层尺寸、上限与计费步数发布到 `diagnostics.coarse_bootstrap_trace`。
- **三维内部运行时所有者**：`full_3d.cpp` 划分 `FlowRun`、`ThermalRun`、`TransportProperties`、`RangeRecorder` 与 `SidePhysics`。入口压力下的原始输运物性仅在单元温度未变时复用（每采样侧每单元 48 字节）。
- **热学路线**：

| 路线 | 实现与适用范围 |
| --- | --- |
| 真焓（T-SOU） | 任一侧含 CO2 或 sCO2 的均匀／连续几何默认采用 `temperature_sou`。使用受保护 HEOS PT 更新、`0.6` 整块 Picard 阻尼与 SOU 配方 2 六样本 Anderson 提议。默认值：二维 `12000`（含水）／`5000`（其他）步，三维 `1500` 步，`5` 次扫描，`omega = 0.2`，`1e-8 K` 温度更新门，`0.001` 耦合与方程门。空气／水侧用积分 `h(T)`，CO2/sCO2 侧用 HEOS `h(T,P)`。完整三维每次 EOS 求解前执行零次温度扫描。 |
| 模型焓（model-h） | 空气／水积分 `h(T)` 输运，双侧采用有符号质量面与 minmod SOU。二维（含无分区对称水／水与 Richardson 细网格，`shared_fv_model_h_2d_sou_newton_gmres_ilut_v1`）与三维（`Nz > 1`，普通模式 `shared_fv_model_h_3d_sou_newton_gmres_ilut_v1`，水／水与非对称几何走严格模式 `model_h_tface_sou_sou_strict_newton_gmres_ilut_v1`）均采用耦合全场 Newton 步（`iteration_unit = "coupled_field_step"`，默认 `100` 步）、行均衡自然序 FOU-ILUT 右预条件重启 GMRES（`m = 30`，单步累计上限二维 `1200`、三维 `500`，原系统真残差 `<= 1e-8`）及基于直接 `m*h(T_face)` 能量误差的回溯线搜索。Model-H 路线不读取旧扫法设置（忽略 `ltne_max_iter`、`ltne_alpha_T`、`accelerate`、`red_black`、`chunk`、`alpha_*`），仅在显式提供 `model_h_max_iterations` 时覆盖默认预算；三维外轮 0 含水重试采用单步受限部分步交接（下限 `alpha_min = 2^-12`）。 |
| 严格 fullCC 温度 | 空气／水完整二维与完整三维 `Nz = 1`（`model_h_tface_sou_fou_strict_newton_gmres_ilut_v1`）复用严格二维耦合 Newton-GMRES model-h；完整三维 `Nz > 1`（`model_h_tface_sou_sou_strict_newton_gmres_ilut_v1`）复用严格三维耦合 Newton-GMRES model-h（完整边界账本比例 `<= 1e-7`）。见[共享有限体积使用方](cpp-migration.zh-CN.md#shared-finite-volume-temperature-consumers)。 |
| Quick Design | 规定流量 LTNE 尺寸近似（`quick_design_prepare.cpp`、`quick_design_run.cpp`），保留固定解析入口压降分数、定物性单次或均物性两次扫描及每次扫描后的液态水检查。平面交叉流采用[联立 GMRES/ILUT 全场步](contracts/three_module_v1/quick_design.zh-CN.md#平面交叉流温度求解)。长度搜索（`solve_Lx`）仅接受冷启动收敛的可行候选。 |

- **结果评估（`native/postprocess/result_stage.cpp`）**：`python/postprocess/api.py` 将完整二维／三维与 Quick Design 的评估、适用性、物理平衡和资格查询全部路由至 `_tm1_result.query`。后处理仅读取已记录证据，永不重跑求解器。

<a id="completed-execution-records"></a>

### 完整执行记录

已完成的完整求解写入 `metadata.execution_record`（`full_execution_v1`）、`input_resolution`（`prepared_input_v1`）、`property_sampling`（`full_sampling_v1`）、`model_h_iterations`（`model_h_iterations_v1`）与 `enthalpy_update_normalization`。
记录将各侧流动／换热资源与其能量关系（`eos_h_TP`、`integral_cp_T`、`capacity_temperature` 或 `prescribed_temperature`）分开，并区分末次热学状态标签与后更新最终流场状态标签。
`enthalpy_update_normalization` 按 `max(cp_in * abs(dT_in), 1 J/kg)` 独立归一化各流体焓更新，与焓零点无关。
历史结果文件保留其原始元数据，不被改写。

<a id="result-qualification-by-route"></a>

## 各路线的结果资格

执行完成、求解收敛、指标可用与优化准入是四个独立事实。
`run_case` 记录原生收敛结论；`evaluate` 判断已记录证据是否足以计算各指标。

| 路线 | 原生收敛与最终证据 | 额外使用方要求 |
| --- | --- | --- |
| 二维 model-h | SIMPLE、外耦合、主／细网格热学收敛与能量证书、Richardson 资格及压力包线。 | 多工况批次须同时具备物理边界账本及主／细门槛。`Q` 单位 W/m；总流量研究须提供显式深度。 |
| 三维 model-h | 最终 SIMPLE 检查、热学／外循环收敛、有限场及压力包线；无源热学过程还须通过严格能量门。 | 多工况批次独立复核 `compute_phase2a` 全局／单元、源项及边界证书。 |
| 二维／三维 true-h | T-SOU 求解器使用本次运行的能量容差和温度更新限值（K），并检查物性。末步流场更新失败时，应分别查看 `convergence_detail` 和热学证据。 | `true_h_balance` 中的耦合能量比和方程能量比均须小于或等于各自记录的容差与 `0.001` 中的较小值。空气／水 model-h 优化器另有检查要求。 |
| 原生完整计算 CC | 接受热学质量面上的严格 model-h，含积分 `h(T_face)` 对流与傅里叶功率，完整边界比例 `<= 1e-7`。 | `model_enthalpy_temperature_v1` 支持二维 W/m 或三维 W 捕获换热量；与生产 model-h 优化资格分开。 |
| 其他温度与研究路线 | 各自特定的停止规则、系数采样与记录状态。 | 定系数热容输运与交错／MAC 研究不继承 fullCC 积分焓资格。 |
| Quick Design | 显式规定流量尺寸近似模式。 | 其指标与可行性检查不证明完整 SIMPLE 求解有效。 |

二维和三维完整求解要求流体 A、流体 B 和固体每个单元在相邻两轮外迭代间的温度变化均小于
`solver.outer_tol_K`，默认值为 0.01 K。外迭代次数上限默认为二维 15 次、三维 12 次。
二维 model-h 在换热量和温度变化稳定后触发非线性 A/B/固体单元平衡；各相最大单元残差相对平均单元换热量（下限 `1 W/m`）不得超过 `1%`。
无源三维 model-h 在稳定后触发严格证书（全局／单元最大残差与 LTNE 源不平衡相对 `max(abs(Q_sA), abs(Q_sB), 1 W)` 均不超过 `1%`）。
二维水侧首次 model-h 扫描至多 250 步即交还流动更新，若离开液态区则减半试步区间重试；三维水侧首次 model-h 运行耦合 Newton-GMRES，若离开液态区则恢复初场、在总 Newton 预算内逐半缩减步长上限（至 `2^-12`）做单步阻尼试探交接。
末次热学扫描未收敛时，外层场变化稳定不能判定外循环收敛。
独立物理适用范围见[能力范围](capabilities.md)、[模型适用性](model-resources.md)和[数据来源](data-catalog.md)。

## 物理平衡证据

完整结果在 `boundary_fluxes.energy`（`physical_heat_ledger_v1`）、`boundary_fluxes.temperature` 与 `boundary_fluxes.fine`（二维细网格）下保存物理热量审计。
记录保存外法向有符号对流与导热、源项积分、相残差（`RHS - diag * state`）、求解相标志及给定 B 侧热库功率（二维 W/m，三维 W）。
`postprocess.api.evaluate_physical_balance` 在不调用求解器或 EOS 的前提下计算质量入流／出流／散度、相残差范数、有符号外部功率及残差和与外部功率之差。
缺失或取消的证据保持不可用，读取器永不伪造零平衡。

<a id="captured-parameter-limits"></a>

## 捕获的参数范围

准备态工况在 `applicability_inputs` 中保存原始模型范围和入口样本；已完成的完整求解保存 `applicability_evidence_v1`。
保存态二维／三维运行在释放前复制原生适用性分组与必需记录，并将算例通知与运行期 `nu-evidence` 警告合并为 `scope_notes`。
三维空气场标量观测每侧最多保留 8 个样本（原始通知、极值与末次采样），完整原始数组记录保留全部单元。

`postprocess.api.evaluate_applicability(result)` 在不调用求解器或 EOS 的前提下检查入口与末次局部关联式输入（含下限截断前的 `Re`）：

- 对正原始范围 `[L, U]`，允许的参数区间为 `[0.9 * L, 1.1 * U]`。
- 任一样本超出该区间即判定范围检查失败（不按单元比例豁免）。
- 几何范围保持固定；水侧 HX 标定下限 `0.10 m/s` 允许至 `0.09 m/s`。
- 缺少必需证据返回 `unverified`；无证据旧文件返回 `unavailable`。

## 公共结果结论

`postprocess.api.evaluate` 将 `result_qualification_v1` 写入 `PerformanceResult.qualification`；`evaluate_qualification(result, metrics)` 可从保存证据独立复现。
执行、收敛（含主网格 `Ta`/`Tb`/`Ts` 及已记录细网格温度的有限性检查）、物理平衡、参数范围、指标可用性与设计准入各自独立记录状态。

T-SOU 诊断运行可按放宽的能量容差收敛。任一能量比超过 `0.001` 但满足其记录的容差时，该项物理能量检查记为 `unverified`。
若其余检查均通过，`physical`、`design` 和 `optimization` 均为 `unverified`。
能量比超过其记录的容差时，该项物理能量检查失败。判定时，失败优先于 `unverified`。

`design` 结论要求全部已记录门槛通过；未解决的 sCO2 联合 P/T/Pr 与壁面加热／冷却覆盖缺口使 `model_scope` 与 `design` 保持 `unverified`。
独立的 `optimization` 结论允许在所有执行、收敛、物理、参数范围与指标门槛均通过时，仅延后已知的 sCO2 模型范围缺口。
只要存在任何已记录的标定迁移标志（`size_transfer`、`port_transfer`、`geometry_extrapolation` 或 `transfer_policy`），`native/postprocess/result_stage.cpp` 均独立于数值门槛强制判定严格 `design.eligible = False`、`design.status = "rejected"` 与 `optimization.passed = False`，记入原因 `calibration_transfer` 及对应 `transfer_flags`。只要存在任何已记录的 D-F 速度外推标志（`extrapolated`），同样独立强制判定严格 `design.eligible = False`、`design.status = "rejected"` 与 `optimization.passed = False`，记入原因 `speed_extrapolation` 及 `speed_extrapolation_flags`（不将未迁移台架算例误标为 `calibration_transfer`）；`experimental_validation` 保持 `not_established`。

<a id="persistent-interfaces-and-physical-state"></a>

## 持久化接口与物理状态

- **`CaseData`、`FieldResult`、`PerformanceResult`**：跨阶段契约的数组保持分离且只读；仅更新元数据时可共享连续只读字节缓冲并创建独立数组头。`data_types.metric_spec` 在 JSON、GUI 与多工况聚合间强制指标族、单位与定义版本一致。
- **显示契约（`postprocess.result_display`）**：无 Qt 依赖的数据模块，拥有场单位、坐标轴、二维显示别名、分区统计、外推水印格式化以及 `RESULT_FIELD_SPECS`（规范标量键、物理量、相、符号、存储／显示单位及默认色阶：温度 `coolwarm`、速度与压力 `viridis`、几何设计 `turbo`）。温度与压力别名保留原始单元值；三维显示别名共享不可变缓冲。绝对压力场在 GUI 显示边界由 Pa 换算为 kPa，同时保持 ΔP、原始数组与导出键不变。
- **公共热学与压降定义**：完整热学指标采用 `native_boundary_v1`（`Q` 为主网格 `abs(Q_A)`，`Q_A`/`Q_B` 为有符号放热量，出口温度按质量通量加权，二维 Richardson 换热量另记为 `Q_richardson_A/B`）。完整压降采用 `pressure_face_v1`（最终 SIMPLE 压力外推至物理进出口面并按几何开口面积加权）。
- **空气入口压力打靶（`native/numerics/pressure_reference.cpp`）**：以有界 `P^2` 更新迭代出口单元基准，直至物理入口开口面积平均压力与 `P_in` 相对误差不超过 `1e-4`。显式 `p_in_shooting = False` / `TPMSHX_P_IN_SHOOT = 0` 仅为诊断开关，不能证明收敛。不可压路线直接将物理入口面开口面积平均锚定到 `P_in`。
- **二维入口分布（`PartialBCConfig.uniform_inlet_2d`）**：采用无历史四格过渡的几何重叠分布。桌面端固定为 `True`；脚本 API 设为 `False` 时保留历史过渡分布。

<a id="native-3d-continuation"></a>

## 原生二维与三维续算

`Full2DRun.advance_step` 与 `Full3DRun.advance_step` 经由 `full_run_state.cpp` 的共享带类型归档（原生状态格式 2）暴露 SIMPLE、热学与控制器内层安全边界。
快照覆盖初始与后更新 SIMPLE 调用、model-h 选择（含二维 Anderson 历史、三维 ILUT 锚点态与水启动重试）、温度块、EOS Picard 迭代及二维细化网格。
恢复按原输入重建派生矩阵与视图而不重复已计费迭代，要求完全相同的原生构建、平台、准备输入与数值控制。

- **CPU 线程上限（`RunControl.cpu_threads`）** 是可选的运行期设置。原生默认最多使用 8 个逻辑 CPU。求解器将上限记录于 `runtime_resources`，恢复时允许更改。该上限用于 T-SOU 物性计算与双流体扫描、三维交错波前线扫描和二维成对 SIMPLE 工作线程。完整三维求解启用两侧且上限至少为 2 时，驱动线程推进 A 侧，一个工作线程可同时推进 B 侧。启用检查点时，驱动按 A 侧各步在先、B 侧各步在后的顺序检查边界，并在 B 侧完整一步结束后接管。保存早于交接点的 B 侧状态可能需要重算已完成的步。交接点及其后的检查点直接使用当前状态。启用原生 SIMPLE 内步进度回调或线程上限为 1 时，流动串行执行。
- **检查点与恢复**：`SolverCheckpoint`（`full_2d_continuation_v1` / `full_3d_continuation_v1`）通过 `python/file_io/solver_checkpoint_io.py` 原子写入。`applications.execution.recovery` 管理运行目录、固定快照硬链接共享（`file_io.file_snapshot`）、`PausedRun`（CLI Ctrl+C 退出码 3；GUI 60 秒间隔）及后处理失败时的 `failed-result.h5` 保留。

<a id="cooperative-cancellation"></a>

### 合作式取消

完整原生入口在打包输入或加载原生库前先检查取消状态（`run_control.cancellation.CancelledError`）。
二维在每步 SIMPLE 与 LTNE 块（含 Richardson）轮询；三维在每步 SIMPLE、动量／压力子步与 LTNE 块轮询；T-SOU 在每次 Picard 迭代轮询。
进行中的线性求解或计算块完成后返回；不强制终止线程，取消的运行不发布结果。

### 多工况批次与贝叶斯优化

`applications.optimization.multi_condition` 通过 `compute_prepared_run`（60 秒检查点）评估有序工况批次，并由 `resume_condition_batch` 恢复至新目录。
优化器使用 `evaluate_compact_condition_batch`：返回紧凑摘要，并在原目录内继续已保存的批次；复用已完成成员，保留失败成员且不重新运行。
在释放各工况场结果之前，`multi_condition.py` 将完整的 `eligibility`、`scope`、`claims`、`df_application`、`df_metadata` 与分侧 `drag_sources` 写入 `batch.json` 及紧凑 `summaries`；已完成准备但在求解阶段失败的行同样保留准备阶段的 `df_application`、解析入口速度、分侧 `drag_sources`、失败资格与范围记录。
默认 `workers = None` 最多启动 4 个原生工作进程，每进程至少分配 2 个 CPU 槽位，平分总 CPU 上限并保持输入顺序与单管理进程暂停／取消控制。
正常并行求解期间，若工作进程意外退出，父进程会把批次记为失败，并抛出 `BrokenProcessPool`。
最近一次完整写入的检查点仍可读取。若进程池拒绝某个工况的提交请求，父进程会把该工况记为 `failed`。
在新批次中，父进程始终未选中的工况保持 `not_run`。
在原目录内续算时，若父进程始终未选中已保存为 `paused` 的工况，该工况保持 `paused`。
批次只使用 1 个工作进程时（例如只有 1 个 CPU 槽位时），调用进程按输入顺序逐个运行工况，不创建管理进程。
`run_multi_condition_optimization` 支持 `qLogNEHVI`、`qLogNParEGO` 与 `Sobol` 基于完整合格批次最大化 `(heat_gain_percent, -pressure_ratio)`，或使用 `qLogNEI` 与 `Sobol` 结合 `mass_requirements`（含可选逐工况 `T_out`/`P_out` 限制与 `allow_nu_re_extrapolation`）执行约束最小芯体质量优化。
批次支持空气/空气、水/水及空气和水的两种排列。目标使用带符号的 `-Q_B`，因此 A 侧入口必须比 B 侧热。准备阶段检查阻力模型和端口布局。
物理或求解拒绝将工况、候选记为 `failed`，后续候选仍可运行。仅失败行写入 `failure_kind`，取值为 `preparation`（准备）、`choked_flow`（窒息）、`water_state`（水相）、`not_converged`（未收敛）、`applicability`（适用域）或 `other`（其他）。归档读写或文件校验错误会中止研究并向上抛出。

研究参数 `allow_low_re_corners=true` 启用两侧均为空气或水的完整三维研究或快速设计三维复核中的末态低 Re 检查（共用 `python/postprocess/research_admission.py`），默认关闭。对每一侧，将低于原标定下限（空气 400，水 90）的单元的 `abs(h_v * (T_s - T_f) * V)` 求和，再除以该侧全部单元的对应总和。两侧的比例都须小于等于 `max_low_re_heat_share`：连续场研究（`optimization_v1`）与快速设计三维复核默认 0.05；参数路径（`optimization_parametric_v1`）默认 1.0，仍须显式开启 `allow_low_re_corners=true`，并同时核对落入下侧 10% 裕度段（水 `[81, 90)`、空气 `[360, 400)`）的末态低 Re 单元；同侧高 Re 外推（含空气 `(16000, 17600]`、水 `(51000, 56100]`）均不得通过探索轨准入。连续场使用准备阶段的逐格水力直径、胞元长度与比表面积。程序将重建 Re 的格数及极值与原生末态 `nu_raw` 样本核对，并逐格核对保存的 `h_v`。场证据缺失、入口超出允许范围或 Re 超出裕度上限（空气 17,600，水 56,100）均拒绝此例外。
批次保留严格资格、越界记录，并在评估例外时将低 Re 判定写入 `acceptance.low_re_corners`。严格设计资格由 `qualification.design.eligible` 给出。独立的质量研究专家开关可允许二维或三维算例的入口及高 Re 外推；仅凭该开关通过的候选不能通过低 Re 死角准入。
在研究与优化模式（`python/postprocess/research_admission.py`）中，`allow_df_speed_admission=true` 允许将处于准备应用速度窗（`application_u_mps`）内但超出严格准入窗 `[0.9 * L, 1.1 * U]` 的入口速度纳入研究排序，同时保留严格速度拒因并附注 `"no measured data at this speed"`；超出 `application_u_mps` 的速度仍在前处理阶段硬拒绝。`allow_calibration_transfer=true` 允许接纳已批准的空气/水尺寸与未知端口迁移以及水侧和 Gyroid 空气侧的胞元几何迁移标志。
在快速设计三维复核（`python/applications/design/verify_3d.py`）中，正式推荐要求全部工况在细网上通过原约束与严格 `design_eligible`。
公共三维复核策略抽离至 `python/postprocess/verification_policy.py`，仅依赖后处理证据（不依赖 `DesignCase`、GUI 或 BO）。
快速设计复核在 `mode='quick'` 下比较五项指标：`Q`、`T_out_A` 与 `T_out_B` 相对细网变化不超过 `fine_metric_tol`（硬上限 `1%`），`dP_A` 与 `dP_B` 不超过 `fine_dp_metric_tol`（硬上限 `2%`，默认 `0.02`），保持原有 Quick 翻转原因与工况匹配契约，并忽略附带的 `metric_specs` 元数据。
参数 BO 细网终验在 `mode='bo'` 下同步比较六项指标：`Q_A`、`-Q_B`、`T_out_A`、`T_out_B` 满足 `fine_metric_tol <= 1%`（逐工况 `max(rel_diff(Q_A), rel_diff(-Q_B)) <= fine_metric_tol`），`dP_A` 与 `dP_B` 满足 `fine_dp_metric_tol <= 2%`（默认 `0.02`）；调用方仅可收紧两项容差，不得放宽至上限以上。
参数 BO 细网终验强制要求两档网格均具备当前三维原生 `metric_specs`（`W`、`Pa`、`K`）、工况集合完全一致、严格三轴网格加密以及显式 `worst_margin_norm` 余量符号翻转检查。
出口温度（`T_out_A`、`T_out_B`）的相对差以绝对温度（K）为分母。
细网上出现任何约束翻转、资格翻转、阻力来源变化、非有限指标或指标超限均拒绝候选；参数 BO 路径还拒绝余量符号翻转、多余细网工况或缺失/陈旧的三维指标定义。
正式推荐不得带有任何迁移、外推或研究例外标志。
只有在没有正式推荐时才可给出探索推荐，且须通过细网约束与研究准入。
快速设计批准的例外包括 5% 以内的低 Re 死角、`application_u_mps` 内的速度准入、空气或水的尺寸和未知端口迁移，以及对称通道下水侧或 Gyroid 空气侧的胞元几何迁移。在临时假设 [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.md#assump-parametric-low-re-nu) 下，三维参数研究（`optimization_parametric_v1`）取消双侧 5% 低 Re 热量占比上限（`max_low_re_heat_share` 默认 `1.0`），仍计算并记录双侧占比，并将含低 Re 单元的方案保留在探索轨。
Gyroid 空气侧整机标定和规则 C 只覆盖 `delta_levelset = 0`。因此，即使胞元几何在试件表内，实验模式也拒绝非零偏置。光滑壁 CFD 模式（`cfd_smooth`）仍可用。
任何未批准的迁移、外推或拒因均不给推荐。记录与工作簿分开报告空气侧与水侧精度，并说明水侧换热量尚未建立 10% 实物验收。

`python/applications/optimization/parametric_space.py` 定义 `parametric_v1` 三维参数空间。
该空间在对称通道（`delta_levelset = 0`）下从芯体尺寸、CFD 域内均匀胞元参数与受控局部端口比例中选取 2 至 8 个活跃变量。
推荐默认参数研究固定外包尺寸（`L_dom_m`、`H_dom_m`、`Lz_m`），优化胞元与端口 5 个变量（`L_cell_mm`、`t_wall_mm`、`w_frac`、`in_ctr_frac`、`out_ctr_frac`）；变外包尺寸模式保留为高级选项。
在 `experimental` 模式下，`resolve_parametric_drag_basis` 直接调用 `_native_df.quick_side_selection` 校验整个胞元参数盒，不在 Python 中复制比值或表值，并拒绝跨越不同真实阻力规则的参数盒。
在 `cfd_smooth` 模式下，普通 `co2` 侧解析其真实 `CO2-user-fixed` 来源（`co2-fixed-factors-20261009-v1`），其余光滑侧解析 `CFD-smooth-wall`（`water-sco2-cfd-fixed-v2`）。
在临时假设 [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.md#assump-parametric-low-re-nu) 下，参数路径取消 5% 低 Re 热量占比上限（`max_low_re_heat_share` 允许 `[0, 1]`，默认 `1.0`）。显式开启 `allow_low_re_corners = true` 时，仍对低于原标定下限的单元（含下侧 10% 裕度段）执行完整场证据、Re 重建与 `h_v` 校验并记录双侧占比，将低 Re 方案保留在探索轨（不得成为正式推荐），同时继续拒绝高 Re 越界、入口窗越界与 `allow_nu_re_extrapolation=true`。只读归档校验仍兼容以 `max_low_re_heat_share = 0.05` 冻结的 PR 4b 参数归档。
`check_analytic_feasibility` 按固定顺序执行第一层预筛（`layer1_v1`，记录于 `layer1_prescreen_policy` 与有序 `analytic_prescreen.rejection_counts`）：
1. `bounds_cell_grid_mass_vol`：依次校验盒界、每轴最小胞元数、两个横向端口轴的面内边界与最小物理宽度、粗网实际离散端口掩膜在两个横向轴上的跨度（均须 `>= 2` 格）以及可选 `M_max_kg` / `V_max_m3`。预筛直接由已规范化模板与活跃变量生成无量纲端口比例键，区分完整离散掩膜数值与非零格支撑集，并通过 `check_port_mask_degeneration` 识别不同端口比例退化为同一离散掩膜的情况。显式指定 `flags.fixed_port_x_cells` 时，预筛与三维准备使用相同格宽，完整掩膜签名同时包含 x 方向格宽；参数空间记录仅在使用该网格时写入 `fixed_port_x_cells`。
2. `speed`：经 `prepare_inlet_mass_capacities` 校验分侧入口速度。对 `HX-effective` 实验侧，关闭 `allow_df_speed_admission` 时速度预筛锁定 `runtime_u_mps`，显式开启时切换至 `application_u_mps`（绝不放宽准备硬窗）。
3. `l1c_inlet_re`：当 `effective_preparation_extrap_allow = false`（与 `three_d/preparation.py` 一致：`config.extrap.allow` 或小写 `TPMSHX_ALLOW_EXTRAP` 属于 `('1', 'true', 'yes')`）时，拒绝入口 `Re` 越出对应流体 Nu 窗口（`air`、`water`、`sco2`、`co2`）或普通 `co2` 入口 `Pr` 越出 `co2_correlations` 范围的候选；即便 `allow_low_re_corners = true` 仍照常执行。
4. `l1a_air_df`：对全部空气侧（含全开口与局部端口），以 `T_min = min(T_in_A, T_in_B)` 及原生 `_native_df.quick_side_selection` 的 `scale_F`（`cfd_smooth` 为 `1.0`）调用原生一维可压缩 Darcy-Forchheimer 判据 `_native_df.pressure(..., compressible=True, strict=False)`，一旦返回 `no_positive_outlet` 即硬拒绝；非空气侧跳过本步。
5. `l1b_rounded`：调用纯几何取整模块 `python/applications/optimization/parametric_rounding.py` 对连续候选 `x` 取整并在 `x_round` 上复跑第 1 至 4 步（`screen_rounded = true`，涵盖 Sobol 及未启用细网终验的研究），拒绝零网格步长区间与取整后解析不可行的候选，同时保持 BO 连续搜索空间不变。
`python/applications/optimization/parametric_objectives.py` 计算 `pareto_q_dp` 模型最大化列 `[U, -R]`。
其中 `R` 为跨工况、双侧芯体压降限值最大占用比。
当全部工况均提供 `Q_min_W` 时，`U` 默认取最弱工况达标比 `min_c(Q_c / Q_min_c)`，固定参考点为 `[0.95, -1.05]`。
当全部工况均省略 `Q_min_W` 时，`U` 取均值冷侧吸热量 `-Q_B`（W），固定参考点为 `[Q_ref_W, -1.05]`（默认 `Q_ref_W = 0.0`）。
混用 `Q_min_W` 的输入将被拒绝。
观测评估直接读取当前原生 `Q_A`（W）、`Q_B`（W）、`dP_A`（Pa）、`dP_B`（Pa）与单位为 `1` 的 `energy_imbalance_rel`，绝不回退至无符号 `Q`。
单目标模式 `min_mass`（`-core_mass_kg`）与 `min_volume`（`-envelope_volume_m3`）共用同一参数空间，并在启动前拦截零自由度组合。
芯体固相质量基于总孔隙率 `epsilon` 与原生 `box_solid_mass` 计算，默认固体密度为 `7900 kg/m3`（304 不锈钢参考值，可按研究修改）。
质量几何选模与原生准备保持一致：仅存在普通 `co2` 侧时启用 `co2_correlations`，`sco2`、`air` 与 `water` 均使用 `tpms_geometry`。
`python/applications/optimization/multi_condition.py` 在求解失败行上保留准备阶段已确定的 `df_application`、分侧阻力来源、迁移/外推标志与入口适用范围，并在释放已完成场前提取完整场证据。
当显式开启仅关键字参数 `collect_water_subcooling_margin = true`（默认 `false` 保持 `optimization_v1` 不变；参数化粗网与细网路径均开启）时，在已完成且收敛的水侧场上经原生 `paired_state('water_pt')` 两级夹逼（`1 K` 粗扫至 `647.2 K`、`0.01 K` 精扫，区间宽 `<= 0.01 K`）提取 `min_j(T_sat(P_j) - T_j)`，未解 B 侧回退至 `fluid_B.P_in_Pa`；未收敛场跳过提取（`{'A': None, 'B': None}`），超临界或凝固等非沸腾状态错误仅作带内诊断（`status = diagnostic_unavailable`）。
`python/applications/optimization/parametric_optimizer.py` 独立于 `multi_condition_optimizer.py` 运行 `optimization_parametric_v1` 参数研究。
研究在三维求解前预筛并冻结 `n_init` 个互异且解析可行的初始方案，不设独立均匀基准批次。
每次 BO 迭代由 2,048 个全局加扰 Sobol 点构建预过滤离散候选池。
存在可行粗网前沿锚点时，额外加入 512 个无边界裁剪的截断高斯局部扰动点。
过滤步骤依次剔除重复点（`L_inf <= 1e-6`）、锁定失败排除半径 `0.02` 内的点与解析不可行点。
若合格候选不足，候选池确定性扩采至多 2 轮，上限 16,384 个全局点。
未激活或 `no_fittable_channel` 的 BO 迭代由 BoTorch `optimize_acqf_discrete` 直接从过滤后的候选池选点，已激活失败感知迭代由两段守卫选择器（`G-1`，`p_min = 0.70`）直接从过滤池选点，均不提供池外裁剪回退。
`qLogNEHVI` 通过 `IdentityMCMultiOutputObjective(outcomes=[0, 1])` 最大化 `[U, -R]`。
在 `worst_ratio` 模式下，它推导换热与压降约束并附加可选额外约束列。
`qLogNEI` 在显式性能约束下最小化芯体质量或外包体积。
非解析运行期失败（`choked_flow`、`water_state`、`not_converged`、`applicability`、`preparation`、`other`）绝不进入目标或性能约束 GP，不做虚拟残差插补，也不编造目标坐标。
参数 BO 在归一化单位输入上默认锁定解耦双通道失败模型（`gp_failure_handling_v1`；`sobol` 锁定 `failure_model = none`）。
触发条件（`trigger_active = true`）为出现至少 1 次非解析失败，或任意已收敛水工况记录 `margin_min_lo_K < water_subcooling_activate_K = 15.0`（零失败主动激活）；当无任何可拟合通道时记录 `failure_guard_mode = no_fittable_channel` 并保持原采集函数无加权选点。
通道 1 按确定顺序 `(kind, condition_id, side)`（`water_subcooling` 在 `low_re_heat_share` 之前）构建活跃连续裕度通道，各通道在独立 Torch CPU RNG 上下文（`step_seed + 2_000_003 + channel_index`）拟合默认 BoTorch `SingleTaskGP(U_obs, g, outcome_transform=Standardize(m=1))`，并用含观测噪声后验（`observation_noise = true`）计算 `torch.special.log_ndtr(-mu_g / max(std_pred, 1e-12))`：
- `water_subcooling`：需至少 2 个已收敛有限观测且极差 `> 1e-3 K`，并满足 `n_failed >= 1` 或最小裕度 `< 15.0 K`；目标 `g = T_buf - margin_min_lo_K`（`T_buf = 5.0 K`），绝不豁免通道 2 失败行。
- `low_re_heat_share`：仅在 `n_failed >= 1`、`allow_low_re_corners = true`、`max_low_re_heat_share < 1.0`（默认 `1.0` 时休眠）、有限观测 `>= 2` 且极差 `> 1e-6` 时启用；目标 `g = share - max_low_re_heat_share`。
通道 2 对前缀全部失败行按全部工况核验：凡未被活跃 `low_re_heat_share` 通道的未舍入超限及允许低 Re 伴随拒因完全覆盖的失败行（绝不豁免同侧高 Re 的 `outside the permitted range` 或 `unapproved_nu_re_extrapolation`）均进入正交残差二值 GP（残差失败标 `0`，其余已评估行标 `1`）。
存在至少 1 条残差失败时，通道 2 在独立 Torch CPU RNG 上下文（`step_seed + 1_000_003`）拟合锁定 S4b 规格 `SingleTaskGP`（`ConstantMean`、`ScaleKernel(MaternKernel(nu=2.5, ard, GammaPrior(3, 6), GreaterThan(0.15, transform=None, initial_value=0.35)), GammaPrior(2, 0.15))`、`GaussianLikelihood(LogNormalPrior(-4, 1), Interval(1e-4, 0.05, transform=None, initial_value=min(mode, 0.02)))`、`Standardize(m=1)`），并在潜变量后验（`observation_noise = false`）计算 `torch.special.log_ndtr((mu_res - 0.5) / max(std_res, 1e-12))`。
联合可用对数评分在对数域求和全部活跃裕度通道与可选残差通道，不改动 `X_baseline`、参考点或 MC 采样器；失败模型 GP 拟合与池评估在确定性单线程 Torch CPU 上下文中执行（保存并恢复调用方线程数），使续算对待执行提案的守卫重验不受 Torch 线程数差异影响；评分仅为风险代理而非已校准概率。
候选选择每轮新建单批专用的原采集函数对象并执行锁定 `G-1` 覆盖守卫（`p_min = 0.70`，严格 float64 门槛 `log_p >= math.log(0.70)`）：安全子集满足 `k >= q_batch` 时（`floor_active`）在安全子集内顺序最大化 `base_acq(X | pending) + log_p`；`k < q_batch` 时（`feasibility_first_fallback`）保持并恢复 `X_pending`，先取尽安全前缀再按 `(log_p 降序, base_acq 降序, 原池索引升序)` 补足。
非有限采集值或失败模型评分在 `argmax` 前显式抛出 `ValueError`，裕度或残差 GP 的 `ModelFittingError` 立即以 `stop_reason = fatal_error` 中止研究。
仅物理失败行记录 `failure_kind`。
连续 `K_fail_stop = 5` 次非解析失败即中止研究，写入 `stop_reason = consecutive_non_analytic_failures`，绝不静默切换至 Sobol。
致命 I/O、归档损坏、模型拟合或复核失败错误置研究 `status = failed`、`stop_reason = fatal_error`；提案与模型拟合异常保留已有已完成与失败行、仅将当前 `running` 行标为 `error`，均不计入失败次数、排除半径、可用性 GP 训练、前沿或连续失败判定。
BO 迭代要求至少 2 个互异可用初始点；不足 2 个时中止 BO，记 `ref_point = null` 且 `hypervolume_status = unavailable`。
全部可用点均不可行时，`coarse_pareto_indices` 为空，并按最小正违约记录 `nearest_infeasible_index`。
方案资格遵循公共验证策略：正式工况与获批探索工况共存时归为探索轨。
报告同时给出总体超体积以及在同一冻结参考点下独立计算的正式轨与探索轨超体积。
`optimization_parametric_v1` 通过 `python/applications/optimization/parametric_fine_check.py` 支持自动与按需单点细网终验。
未提供 `fine_check` 时，研究只运行粗网搜索，记录 `verification_coverage = none` 与 `recommendation_track = not_final_checked`。
显式关闭细网终验（`fine_check.enabled = false`）时，研究同样只运行粗网搜索，全部已完成方案保持 `pending_fine_check`、`verification_coverage = none`，存在可行粗网候选时记 `recommendation_track = pending_fine_check`（无候选时记 `none`）。
尚未提交细网终验的暂停、取消或运行中记录均记 `verification_coverage = none` 与 `recommendation_track = not_final_checked`。

自动细网终验遵循全研究范围的正式优先预算：
1. 允许范围为 `1 <= k_fine <= 3`、`0 <= max_extra_after_flips <= 2`、`max_fine_checks = k_fine + max_extra_after_flips <= 5`。
2. 先在正式粗网前沿 `P(F)` 上按 `(core_mass_kg, envelope_volume_m3, index)` 对相同 `(U, R)` 去重。
3. 确定性选取至多 `k_fine` 个代表点：最低压降 `R`、最高换热 `U` 与归一化最近理想折中点（等距时按质量、体积、索引破平）。
4. 仅当自动核验出现翻转或物理失败时剔除该点并对剩余正式池重求前沿顺延补核，累计自动次数上限为 `min(k_fine + min(auto_flips, max_extra_after_flips), max_fine_checks)`。
5. 重复或中断后继续的自动任务统一核销磁盘上已有的 `automatic` 终验与 `auto_fine_check_deferrals` 记录（`auto_attempted = len(auto fine_checks) + len(auto_fine_check_deferrals)`），绝不重置或突破全研究上限；`on_demand` 次数单列。
6. 仅当正式池 `F` 无待核点且 0 点通过细网时，自动预算才转向探索前沿 `P(E)`。
7. 含水研究在自动选点时启用在线粗细网水侧温差偏置分层与暂缓协议（BO 与 Sobol 均适用，非水研究保持 PR 4c 不变）：
   - 初始下限为过冷裕度 `b_subcool >= 15.0 K`（`fine_check_water_subcooling_tier_K = 15.0`）与物性上限偏置 `b_prop >= 6.0 K`（`FINE_CHECK_WATER_PROP_BIAS_FLOOR_K = 6.0`，对应水物性上限 `363.15 K` 下的初始门槛 `357.15 K`）。
   - 每当一条已提交细网终验同时具备 `rounded_coarse` 与 `fine` 成对水侧裕度时，两项门槛按实测粗细网偏移单调上调：`b_subcool = max(15.0, max(rounded_coarse.margin_min_lo_K - fine.margin_min_lo_K))` 与 `b_prop = max(6.0, max(fine.tmax_K - rounded_coarse.tmax_K))`。
   - 先对全体未淘汰活跃点求当前优先前沿（暂缓点仍留在前沿支配池中）。当准备阶段禁止水物性外推（`effective_preparation_extrap_allow = false`）时，同步启用物性上限余量约束 `363.15 - raw_coarse.tmax_K >= b_prop`。按 `raw_coarse` 将前沿成员分为第一层（满足 `min raw_coarse.margin_min_lo_K >= b_subcool` 且启用时满足 `363.15 - max raw_coarse.tmax_K >= b_prop`）与第二层（任一项不足或数据缺失；缺失排在最后）。
   - 第一层代表点排序纳入同层已通过点、排除暂缓点，按 PR 4c 代表顺序取首个未查点。
   - 取整粗网求解后（启用 `collect_water_subcooling_margin = true`）按严格优先级判定：物理失败记 `fine_failed_physical`（+1 翻转加额）；资格或指标翻转记 `flipped`（+1 翻转加额）；其余正常取整粗网若跌破有效过冷门槛 `b_subcool`、启用时跌破物性余量门槛 `b_prop` 或水侧数据缺失，仅当同层尚有其他未查非暂缓点且 `auto_attempted + 1 < allowed_total` 时才暂缓细网求解（最后一格预算始终执行细网求解）。
   - 暂缓记录在 `.tm1-study.lock` 锁内原子提交至 `auto_fine_check_deferrals`（`fine_checks/deferral_design_{index:04d}_{run_tag}/deferral.json`，记录 `tier_threshold_K`、`water_prop_upper_K`、`water_tmax_bias_K`、`raw_coarse_max_tmax_K`、`rounded_coarse_max_tmax_K` 与 `bias_source_indices`），递增 `recommendation_revision`，消耗 1 格自动预算、加额 0，保持 `point_verification_status = pending_fine_check`，在暂停/续算中永久退出自动候选池但保留按需 `verify_parametric_design` 资格。
   - 仅当第一层 0 点通过且无剩余未查非暂缓点时，自动预算才进入第二层，按最差预测余量降序（启用物性上限时取 `min(margin - b_subcool, (363.15 - tmax_K) - b_prop)`，否则取 `margin - b_subcool`，缺失排最后，再按 PR 4c 破平）选点。

| 字段 | 状态与规则 |
| --- | --- |
| `point_verification_status` | `pending_fine_check`、`passed_formal`、`passed_exploration`、`flipped`、`fine_failed_physical` 或 `fine_missing_or_corrupt`（缺失或损坏时中止当前核验并报错）。 |
| `verification_coverage` | `none`（未执行细网复核）、`partial`（已执行复核且当前优先池仍有待核点）或 `complete`（其余情况）。 |
| `recommendation_track` | `formal`（正式池已有至少 1 点通过）、`exploration`（正式池无待核且无通过且探索池有通过点）、`not_final_checked` 或 `pending_fine_check`（优先池仍有待核点）或 `none`（无合格候选）。 |

研究分别持久化四类索引：`coarse_pareto_indices`、`formal_coarse_pareto_indices`、`verified_pareto_indices`（仅限已核子集，非全部设计的细网前沿）与 `recommended_indices`。

细网终验仅对已完成研究（`status = completed`）执行；独立细网作业通过可取消工作进程路由（`optimization.fine_check`）运行，不支持暂停。
所有写入 `optimization.json` 的路径共用同一把独占研究锁（`.tm1-study.lock`）。
每次终验在隔离暂存目录求解并使用唯一尝试目录名；调整自动预算前先在锁内拒绝任何小于已记录自动次数的配置，避免破坏旧预算与可读报告。
提交前在锁内全量复核粗网批次、已有终验与本次暂存磁盘证据（含 `CaseData` 完整配置、按 `rtol = 1e-12, atol = 0` 重算的双侧入口质量流量及 `results.h5` 文件头身份校验），核对 `expected_revision`（`single` 与 `auto` 均执行）、磁盘配置一致性与取消标志，再原子替换 `optimization.json`。
若写出 `optimization.json` 失败，立即清理未提交尝试目录以保证重试不受阻塞。
指定 `output_dir` 时，先在不向源目录写锁的前提下把源研究只读复制到同级暂存目录并校验快照一致性，仅在最终成功时原子移动到 `output_dir`。
`optimization.study`、`optimization.resume` 与 `optimization.repeat` 末尾的内置自动终验阶段（`stage = fine_check`）在安全的方案与批次边界同时响应取消与暂停；在内置细网批次中暂停时，检查点路径统一指向研究目录的 `optimization.json`，保留已提交终验并由 `optimization.resume` 在剩余自动预算内继续。
内置自动终验遇到并发版本冲突（乐观锁）时仅停止本轮自动终验，不将已完成研究标为失败；研究收尾仅在锁内更新自身生命周期字段，绝不回写旧版本号或覆盖并发提交的新推荐。

在细网终验求解任何入选方案前，程序按可制造步长取整（BO 搜索箱本身保持连续）：
1. 活跃外包尺寸（`L_dom_m`、`H_dom_m`、`Lz_m`）按 `1 mm`（`0.001 m`）、`L_cell_mm` 按 `0.1 mm`、`t_wall_mm` 按 `0.05 mm` 执行精确十进制四舍五入（half-up）。
2. 在固定外包与变外包模式下，所有局部端口（非 `full_open`）的两条物理端口边均按取整后的横向跨度取整至 `1 mm`，使端口宽度为整数毫米、端口中心落在 `0.5 mm` 步长上；全开口 `full_open` 研究不做端口取整。
3. 先对每条物理端口边独立执行 `1 mm` 精确十进制四舍五入（half-up）；仅当独立结果越出 BO 盒界（或破坏成对端口等宽约束）时，再在精确十进制盒界内选取距离最近的合法整数边组合；若盒内无合法整数边组合则判为解析拒入。
4. 在取整几何与取整端口模板上运行 `check_analytic_feasibility`；若解析复核失败，则标为 `flipped`（附 `rounding_analytic_reject` 原因）且跳过全部求解。
5. 先在粗网求解取整设计；若取整粗网出现物理失败或发生约束、资格轨或阻力基翻转，则直接记录结果并跳过细网求解。
6. 否则在细网求解同一取整几何，按分指标门限比较取整粗网与取整细网（`Q_A`、`-Q_B`、`T_out_A`、`T_out_B` 满足 `fine_metric_tol <= 1%`，`dP_A`、`dP_B` 满足 `fine_dp_metric_tol <= 2%`），以取整设计作为推荐，并记录原始点、取整点及 `delta_U`、`delta_R`。

细网终验沿用研究冻结策略（临时假设 [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.md#assump-parametric-low-re-nu) 下参数上限默认 `1.0`、允许 `[0, 1]`，读取 PR 4b 归档时保持冻结 `0.05`），继续强制 `allow_nu_re_extrapolation = false`、高 Re 拒入、入口窗校验与物理守恒核对，并将含低 Re 单元的方案严格限制在探索轨。
细网终验证据与导出表格均记录粗网与细网的分侧低 Re 热量占比。
使用大量低 Re 换热的优化结果依赖该临时假设（固定外包算例中水侧低 Re 热量占比最高达 61%）。
`optimization.load_design` 按显式 `condition_id` 与 `grid`（`coarse` 或 `fine`）先审计磁盘证据再载入方案（`fine` 始终载入取整细网设计，`coarse` 在存在已完成的取整粗网批次时载入取整粗网设计，否则载入原始 BO 粗网设计），完整回填几何、端口、网格、流体与求解设置，清空旧表单字段（`zones`、`fixed_port_x_cells`、`mass_flow_kg_s`），并按 `rtol = 1e-12, atol = 0` 核验双侧入口质量流量。
`pareto_io.export_pareto_data` 对 `optimization_parametric_v1` 强制要求提供 `study_dir`，同时读取当前磁盘 `optimization.json`、全量审计磁盘证据、拒绝过期或内容不一致的报告对象，并直接从已审计证据推导各工况指标（连续场 `optimization_v1` 调用保持不变）。
`pareto_io.export_pareto_data` 与 `records.read_record` 保留核验、取整、分侧低 Re 占比与推荐标签；`records.read_record` 可正常重开致命错误诊断（`status = failed`、`stop_reason = fatal_error`）并将 `status = error` 行排除在推荐之外；导出包含原始、取整粗网与细网质量/体积/目标（XLSX `recommended` 工作表直接展示获荐取整细网参数与目标并保留 `raw_*` 对照列），绝不为失败方案编造坐标。
粗网参数批次省略求解中段检查点（`checkpoint.h5`）。
暂停在工况边界与方案边界检查，取消通过 `cancel_check` 回调协作检查。
中断的粗网批次在续算时从头重跑未完成工况。
`optimization_v1` 批次与细网核验保持中段检查点；单次计算按自身检查点间隔配置运行；Quick 路径直接调用 `run_case`。
`resume_parametric_optimization` 写入源研究之外的新目录，并在复制或评估前拒绝策略篡改、锁定失败策略、`failure_model` 或 `layer1_prescreen_policy` 改动、缺失或不一致的提案失败诊断、坐标与重建过滤池或失败守卫评分不匹配的待执行活动 BO 提案、无效待执行提案、不匹配的批次证据、PR 4d 之前的旧归档与致命错误归档。
`repeat_parametric_optimization` 仅读取独立 `optimization-input.json`（须携带锁定 `failure_model` 与 `layer1_prescreen_policy`，不读取同目录 `optimization.json`）并写入新目录，拒绝策略篡改或 PR 4d 之前旧输入。
`validate_completed_parametric_archive` 不依赖 Torch 对已完成归档执行只读标量与 JSON 校验，核验终态停机证据、`layer1_prescreen_policy`、`auto_fine_check_deferrals`、`analytic_prescreen` 分阶段计数、逐行 `water_subcooling_margin` 与 `batch.json` 一致性，以及由 `history` 独立复算的计数、前沿与超体积（存在 `fine_checks` 或 `auto_fine_check_deferrals` 时同步调用完整审计）。逐份核验粗网与细网 `results.h5` 文件头并拒绝缺失 `.h5` 的完整磁盘审计由 `audit_fine_check_evidence(..., strict=True)` 承担。仅显式传入 `allow_pre_4d_archive=True` 时接受形态一致的 PR 4d 之前已完成只读归档（沿用旧原始预筛；一律拒绝混合形态与已退役的 `gp_usability_v1`/`gp_margin_usability_v2`，且 `resume`/`repeat` 永不开启）。

`resume_multi_condition_optimization` 将原归档复制到新目录并校验 `optimization-input.json`、Sobol 序列与已保存提议后继续。
nTop 标量点图每行四个数值（`X,Y,Z,S`），无表头。坐标和标量值的单位均为 mm。
二维点图的 Z 为 0 mm，三维点图使用实际采样的 Z 坐标。数值最多保留 17 位有效数字（`%.17g`），
数据行按 x 最快、随后 y、最后 z 排列。联合几何表和原始控制点表使用带列名的 XY 或 XYZ 坐标。

<a id="ui-structure"></a>

## UI 结构

- **用户存储与启动**：`python/applications/gui/controllers/user_storage.py` 使用临时文件原子替换在平台用户目录保存偏好、会话与历史。`python/applications/gui/main.py` 在导入 Matplotlib 前配置可写缓存。已有会话恢复完整输入快照；上海默认配置仅用于新建工作区。
- **预检与退役设置**：点击计算前先捕获一份 `ComputeConfig` 供网格预检、速度建议、三维规模确认与后台工作线程共用。[preflight_config](../python/preprocess/preflight.py) 使用已捕获的端口，与前处理共用[网格构造函数](../python/physical_models/grid.py)，并将几何检查结果加入网格报告。单次运行对话框显示错误，并请用户确认警告。已退役的 `wall_refine_3d`（额外六壁面加层）在开启时拒绝新前处理；`ComputeConfig.from_dict(..., prepared_grid=True)` 用于重放、续算与几何导出（见[退役记录](history/README.md#six-wall-grid-retirement)）。已保存的多边形预设被拒绝。
- **预设与局部导入**：复制为 Python、可复现链接、菜单载入与拖放共用同一预设解码器。未包装的 `line_edits` 与旧扁平配置仅将提供字段合入当前捕获输入后再做跨字段校验。
- **工作台模块**：`builders_canvas.py` 组装工作台；`workbench.py` 负责标签页路由；`panel_vis_3d.py`（配合 `volume_toolbar.py` 与 `volume_overlays.py`）负责 PyVista 三维渲染（单元中心加边界点、默认外表面、三正交截面、体渲染不透明度、悬浮色标卡与端口标签，以及供 `result_export.py` 复制与保存共用的单一合成捕获）；`background_tasks.py` 在工作台拥有的单个 QThread 中准备三维模块，同时将控件／Matplotlib／OpenGL 保留在 GUI 线程；`field_factory.py` 负责数值标签；`fmt.py` 格式化资格原因；`typography.py` 选择系统无衬线 Qt 字体与出版级 Matplotlib/VTK 字体。
- **结果缓存与导出**：`ResultCache` 为当前维度持有一份已发布的 `ComputeResult`；失败或取消的尝试保留先前已接受结果。三维 NPZ 导出包含温度（K）、速度分量与幅值（m/s）、显示压力 `P_fA`/`P_fB`（Pa）、`L_mm`/`t_mm`（mm）、`dx`/`dy`/`dz`（m）及历史别名 `vmag`/`P_kPa`。
- **可恢复验证 CLI**：`development.validation.cases.validate_sco2_exp_q` 冻结所选成员，每成员完成后原子发布 `partial.csv` 与 `state.json`，支持基于一致已验证输入的 `--resume-run`，取消时返回退出码 130。

<a id="physical-invariants"></a>

## 物理不变量

仅在明确修订物理模型并完成直接验证时才可修改以下约束：

1. **可压空气**：空气走理想气体密度路径，不得替换为定密度或等温近似。
2. **孔隙率只拆分一次**：对称调用传入总孔隙率，由求解器形成双半孔隙率通道。非零 `delta_levelset` 时由 `native/preprocess/preparation_case.cpp` 计算总和等于总孔隙率的 `eps_A` 与 `eps_B`，内核不得再次减半。流体有效导热率为 `K_ff_i = eps_i * k_i`（对称时为 `eps_total/2 * k_i`，偏移因子 `2 * split_i` 只乘一次）。
3. **质量通量入口**：二维与三维可压空气均采用质量通量入口；求解速度均为孔隙内速度而非表观速度。
4. **Darcy-Forchheimer 归属**：`physical_models.df_surrogate.predict.predict_K_cF()` 保持纯几何基准（水+sCO2 CFD 在 `4..8 mm` × `0.3..0.6 mm` 的双线性插值，不依赖 Re 或流体）。生产模式仅暴露 **CFD 光滑壁**（通用默认）与 **实验标定**（SIMPLE 前每侧施加一次已评审固定因子）。显式选择已退役的 `gamma_df` 与 `rbf` 模式直接报错（见[历史模型索引](history/legacy-models.md)）。
5. **Nusselt 归属**：完整计算在 [fluid_nusselt_ratio](../native/numerics/fluid_properties.cpp#L171) 与 [nu_point](../native/numerics/fluid_properties.cpp#L301) 计算 Nu，由 [nu_correlations.py](../python/physical_models/nu_correlations.py) 封装。`python/model_configs/sco2_effective_nu.json`（`sco2_effective_nu_config()`）是 sCO2 有效 Nu 的唯一资源（`alpha_D`/`alpha_G` 作为总 `Ceff` 在 Nu 下限前应用一次，见[模型资源](model-resources.md#sco2-有效-nu-系数)）。[二维](../native/solver/full_2d.cpp#L539)与[三维](../native/solver/full_3d.cpp#L877)求解器均按单元中心孔隙速度幅值 `sqrt(uc^2 + vc^2 [+ wc^2])` 计算局部 Re 与 Nu。
6. **可压包线**：`python/physical_models/envelope.py` 拒绝非有限状态、压力 `<= 1000 Pa` 与 `Mach >= 1`。正压亚声速场还须满足入口压力门方可收敛。
7. **压力基准**：理想气体侧由 `P_ref_abs` 锚定出口单元，局部绝对压力为 `P_ref_abs + P`。入口压力修正与诊断统一采用物理端口面的几何开口面积平均。
8. **单位**：准备契约统一使用 K、Pa 与 m；接受 mm 的闭合调用在边界显式换算，不改变持久化 SI 场。
9. **端口边界**：二维支持 `±x`/`±y`，三维增加 `±z`。非开口外表面为静止无滑移壁面并施加半格黏性壁面通量（三维含 `z±`）。主网格与交错开口分数直接由实际网格上的原始矩形重叠计算。
10. **真焓归属**：任一侧含 CO2 或 sCO2 的配对均走保守 T-SOU，使用有符号交错面质量通量与边界焓热负荷。sCO2 在入口和局部状态均受 **280–700 K、7.9–16 MPa 绝对压力**约束。默认关闭的研究开关 `TPMSHX_SCO2_COMPRESSIBLE` 仅在三维 A 侧启用局部压力物性更新，不构成双侧可压模型验收。
11. **当前 TM1 限制**：CO2 与 sCO2 拒绝离散分区与非零 `delta_levelset`，支持对称连续场。`Nz > 1` 时端部单元在入口开口面施加 `T_in` 与半格导热，在出口施加零梯度。
12. **实验修正适用范围**：空气芯体试件标定覆盖 `L = 6..8 mm`、`t = 0.3..0.5 mm`；表外且非 `7/0.6 mm` 的 Diamond 空气几何在实验模式下继续拒绝。Gyroid 换热器空气侧使用钳位后的试件表乘以换热器与试件的比值，见 [ASSUMP-AIR-SF-GEOM-TRANSFER](model-resources.md#assump-air-sf-geom-transfer)。非 `7/0.6 mm` 的 Gyroid 空气侧均标记 `geometry_extrapolation`。整机 HX 有效修正（`delta = 0`、固定 `K = K0`）直接读取 `preparation_df_v1.json` 冻结 `sF`：sCO2 为 `6.313005350332494`（D）／`7.608907691857889`（G）；水为 `4.892779870412083`（D，RMSRE 6.84%）／`4.143566571631879`（G，三维局部物性直通水拟合，`u >= 0.10 m/s`）；空气为 `1.8024228153853061`（D）／`2.849716742132993`（G，实验批次 `shanghai-air-straight-3d-20260401-v3`，运行期标定窗 `8.009702850800005..22.44565081891314 m/s`）。sCO2 整机修正保持锁定 `7/0.6 mm` 与 `0.182 x 0.042 x 0.042 m`。空气与水 `7/0.6 mm` 整机因子可迁移至任意芯体尺寸及自定义/未知端口布置，并分别记录 `size_transfer` 与 `port_transfer` 两个独立标志，注明 `"core drag only, no manifold loss, no physical validation at this size or port layout"`。水侧非 `7/0.6 mm` 的 Gyroid 或 Diamond 几何沿用同拓扑水整机因子，记录 `geometry_extrapolation = True` 并注明 `"geometry transfer of drag calibration (water, single geometry source)"`。批准应用速度窗（`hx_application_velocity_bounds()`，D/G，m/s）：水 `0.0139648..0.254055`／`0.0162341..0.225876`；空气 `3.88324..22.7599`／`3.91282..24.5492`；sCO2 `0.434925..2.53961`／`0.381408..2.47046`。运行期标定窗和应用窗的两端均采用 1e-12 m/s 的绝对容差。入口速度超出运行期标定窗的距离大于该容差时，发出外推通知。详见[模型资源](model-resources.md)。

<a id="local-data"></a>

## 本地数据

原始实验与 CFD 数据置于 Git 之外的 `data/raw_data/`：

```text
data/raw_data/
├── experiments/{air,water_air,sco2}/
├── cfd/
│   ├── water/
│   └── sco2/{Diamond,Gyroid}/
├── archive/{co2,water_air,sco2}/
└── plans/water/
```

不得在不更新对应加载器注册表与调用测试的情况下重命名数据目录或工作簿。
文件名映射与水压降约定见[数据目录](data-catalog.md)。
