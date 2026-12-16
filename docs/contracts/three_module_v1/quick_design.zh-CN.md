<a id="quick-design-mode-in-the-current-v1-draft"></a>

# 当前 v1 草案中的快速设计模式

[中文](quick_design.zh-CN.md) | [English](quick_design.md)

模式为 `metadata.mode=quick_design`，复合模型为 `plug_ltne_analytic_dp_v1`。0.2 仅使用 C++ 执行 `quick_design_v1` 能力。新结果记录 `FieldResult.backend_id=cpp`；历史结果保留原有 `python` 或 `cpp` 标识，并继续可读。这是既有的给定速度 LTNE 尺寸设计近似，采用入口状态的解析 D-F 压损，不运行 SIMPLE。原有 sCO2 代表 Pr 限制仍包含在输出来源警告中。

<a id="prepared-input"></a>

## 准备态输入

`preprocess.api.prepare_quick_design` 接受既有 DesignCase，以及几何和尺寸设计选项。
它调用 `_tm1_preparation.prepare_quick_design`，将具有独立所有权的场复制到 CaseData。
C++ 负责数值顺序以及共享标量几何和 EOS 缓存。Python 执行对象协议、报告警告并按序记录快照。
`config_snapshot` 记录原始 DesignCase，执行不使用它；保存 schema、单位和 ModelRef 版本不变。

Quick 默认值通过 Python 加载器和生成的 C++ 常量统一来自 `python/model_configs/model_parameters_v1.json`。
独立 `_tm1_preparation.quick_pressure_fractions` 查询供尺寸设计使用，不创建热网格或设计场数组。
它保留较窄的校验顺序；仅在此查询中，所有非 `cross` 流向均使用逆流截面。
此行为不扩大完整准备接受的标签或执行支持的流体范围。准备态数据包含：

- 物理 `grid` 保存 x/y/z 三个轴、宽度和累计边缘，单位为 m。交叉流用 60 × 40 × 1 个单元，逆流用 60 × 1 × 2 个单元。两条路线均保留实际高度，输出总热负荷（W）。
- `design_fields`：均匀总孔隙率 `eps`、单侧 `eps_A=eps/2` 和有效固体导热率 `K_ss`（W/(m K)），均位于准备态网格。此模式拒绝非均匀场或不会被消费的场。
- `parameters.operating_point`：冷热流体标识、入口温度（K）、绝对压力（Pa）和给定质量流量（kg/s）。
- 几何：`L_cell_m`、`t_wall_m`、`Lx`、`s`、`height`、`D_h` 单位为 m；`A_0` 为 1/m，`k_s` 为 W/(m K)。原有几何分辨率为 128。
- `controls` 保存流向、迭代预算和热负荷容差。平面交叉流默认每个物性轮 8000 个全场步，热功率相对容差为 1e-4。保存的 alpha（0.7）和 chunk（100）描述准备态输入。联立求解过程自行选择步长，每步检查一次。逆流使用 alpha 0.3 和 20000 扫，运行时解析保存值 `qtol=None` 和 `chunk=None`。请求的热 `tol` 单独记录。
- `initial_fields`：可以缺省，或提供三个有限的单元温度数组（K）。副本跨越契约边界，接收求解使用其数值。
- `df_options`：仅保存已解析的 `method`（`cfd_full_core_3cell_fixed_v2`）。它优先于接收进程环境，但不进行进程全局重放。旧覆盖标志和残差修正标志已退役。
- `df_mode` 与 `drag_basis`（顶层 `parameters` 字段，仅在请求 `df_mode="experimental"` 时写入）：快速设计经由原生选择器直接读取 `preparation_df_v1.json`，不复制常量。它仅缩放惯性系数 `cF`，保持 `K0` 与 `Nu` 不变。定尺（`quick_pressure_fractions`）与最终前向（`prepare_quick_design`）按三维选择规则共用同一系数，包括空气与水的尺寸及端口迁移、水侧和 Gyroid 空气侧的胞元几何迁移以及 `application_u_mps` 速度窗。Gyroid 空气侧精修全程采用 [ASSUMP-AIR-SF-GEOM-TRANSFER](../../model-resources.md#assump-air-sf-geom-transfer) 的整机阻力口径。入口速度超出 `application_u_mps` 时，快速设计以 `quick.df_velocity_window` 拒绝该候选，绝不改回 `cfd_smooth`。每个候选持久化的 `drag_basis` 记录其自身分侧 `scale_F` 与 `geometry_transfer`。若候选会混用阻力口径，整项研究保持 `cfd_smooth` 并写明原因。若研究包含 sCO2、CO2，或 `6..8 mm / 0.3..0.5 mm` 与 `7/0.6 mm` 之外的 Diamond 空气几何，整项研究同样保持光滑。连续精修（`refine=True`）继承研究已解析的阻力口径与范围。快速设计初筛与三维复核在两个方向上必须使用同一阻力口径；CLI、协议与已存记录入口均拒绝 `cfd_smooth` 与 `experimental` 的混配。
- `inlet_pressure_fractions`：准备好的 A/B 解析 dP/P_in，无量纲、有限且非负。生产者使用 `df_options` 执行既有入口状态 D-F 计算；执行不得启动标定或重载训练数据。入口条件或几何改变后，必须重新准备这些固定值。缺少它们的旧中间 Case 必须拒绝。
- `prop_model`：const 为一次入口物性计算；mean 在入口／出口平均温度下增加一次计算。运行时物性评估属于模型执行。执行时不重建几何或网格。

两种物性模式的水 Nu 关联都使用 **320 K / 0.2 MPa** 的 Pr。mean 阶段按各流体平均温度和原入口压力更新 rho、mu、k 和 cp；Re 与体积换热随之变化，但水 Nu 的代表 Pr 不变。每阶段使用空间均匀物性。mean 是两阶段近似，不是局部变化或迭代收敛的物性场。结果 `metadata.properties.Pr` 描述实际阶段物性状态，不是水 Nu 使用的代表 Pr。

sCO2 Nu 独立保留 480 K / 9 MPa 约定。这些约定不能证明实验精度，也不能扩大流体或关联式有效范围。

快速设计 ModelRef `v2-5f1cafb` 标识复合闭合关系，每种流体有独立的 ModelRef。阶段拒绝未知的模型版本和不匹配的流体标识。已保存的 Case 再次运行时采用当前求解方法。已保存的 FieldResult 保留当时记录的算法、设置和结果。

### 平面交叉流温度求解

当 Quick 交叉流的 `nz=1` 时，每一步同时更新两侧流体和固体的温度。求解器根据当前 minmod 面斜率组装线性修正方程，用重启 GMRES 和 ILUT 求解，再以原方程复算相对真残差 `‖r − JΔT‖₂ / ‖r‖₂`。每次非零右端求解及其后续修正累计最多 120 个 Krylov 步，真残差须 ≤1e-8。零右端给出零增量。全场步从完整步长开始逐次减半，直到有限体积能量缺陷下降或更新量为零。线性修正或步长搜索失败时，求解器报告数值错误 `numeric.floating_point`。

各物性轮独立计算全场步预算。至少两步后同时满足以下三个条件，才可报告该轮收敛。

- 相邻两步的冷侧热功率变化除以 `max(|Q_B|, |上一步 Q_B|, 1)` 小于给定相对容差。
- 三个温度场的最大逐格变化小于 0.01 K。该值以 `residual` 记录，单位为 K。
- 有限体积能量审计具有完整边界。三相各自逐格能量缺陷绝对值之和、全域边界能量收支缺陷绝对值中，最大者除以 `max(|Q_A|, |Q_B|, 1)` 须 ≤1e-7。

总结果采用末轮的收敛状态。末轮耗尽预算时返回温度场及 `quick.thermal_budget` 告警。CLI `solve` 保存结果后退出 2，收敛时退出 0。桌面 Quick 表格显示各工况的数值收敛状态。`quick_design.search` 正常完成的 worker 作业返回 `completed` 和空摘要，各候选记录保存状态及拒绝原因。最终冷启动须通过水相、收敛及设计资格检查。结果记录算法 `quick_fv_cc2d_tminmod_newton_gmres_ilut_v1`、迭代单位 `coupled_field_step`，以及 `metadata.effective_settings.execution.passes` 中每轮的 Krylov 步数和 ILUT 分解次数。

<a id="native-result-and-independent-evaluation"></a>

## 原生结果与独立评估

执行将保存的 CaseData 传给 `_tm1_solver.run_quick`，不重复准备。
阶段返回具有所有权的场和单位／状态声明，宿主在释放前复制这些数据。
FieldResult 保留原网格、`K_ss` 和 `eps` 的 dtype、质量流量及入口温度标量。
准备和指标使用原生阶段；准备使用固定具名宿主操作，指标评估使用 `float64` 操作数与固定 `RuntimeWarning` 诊断。

温度、给定速度、流体／固体导热率、体积耦合和孔隙率场具有显式单位、x/y/z 单元位置和最终阶段状态元数据。`boundary_fluxes.A/B` 保留给定质量流量（kg/s）、入口温度（K）、本阶段 cp（J/(kg K)）、密度（kg/m3）和速度（m/s）。出口仍对相应完整面采用原有算术平均。

`pressure_evidence` 包含解析 D-F 求解的入口／出口绝对压力状态、模型身份和既有阻塞压力补救标志。这些是解析边界状态，不是虚构的压力 PDE 场。所有已解析模型输入保留在结果元数据中。

独立后处理根据“给定质量流量 × 最终阶段 cp × 原生出口／入口温差”计算冷热侧热负荷。Q 表示热侧放热，单位为 W。dP 通过解析边界压力相减得到，单位为 Pa。Re 根据记录的物性、速度和几何计算。设计应用将 dP 除以各侧原始绝对入口压力，以保留压降比例输出。离线计算不需要调用模型、EOS 或求解器。

能量比较为 |Q_hot−Q_cold| / max(|Q_hot|, |Q_cold|, 1e-30)。ForwardResult 将该诊断的值、状态和原因与必需的前向指标分别保存。最终逐工况记录、GUI 诊断页和 Excel 保留两侧热负荷及该诊断，包括最终验收失败的工况。诊断缺失时保持不可用，不能填零。此展示不增加能量平衡验收阈值，也不改变尺寸设计可行性；数值收敛和物理验证仍然独立。此模式明确不支持质量和完整边界质量不平衡指标。

执行／收敛、各阶段原生信息和尚未建立的物理验证保持区分。已完成但未收敛的求解，其有限指标仍可用，同时保留原运行状态。ForwardResult 增加 run_status 和 warnings；尺寸设计最终逐工况记录和报告保留它们。来源消息还进入活动的原有警告作用域。消息作为数据返回，不在每次独立搜索的中间评估中重复发出。非有限热返回值仍在出口、热负荷或压力报告前抛出异常。

<a id="native-decisions-and-candidate-records"></a>

## 原生决策与候选记录

原生阶段负责保存态 Quick 工况的决策。它检查保存的闭合关系与流体 ModelRef、流向与布置是否一致，以及已完成阶段数。
它判定每个阶段是否收敛。如果最后阶段在收敛前停止，它给出 `quick.thermal_budget` 提示，并记录停止状态、阶段和迭代数。
宿主保留保存值的类型和大小检查。只有 uint32 能无损表示的流向值才会打包。
无损表示 1 或 2 的零维数值是有效标量。
ModelRef 的名称、版本和流体值只有为文本时才会打包。
其他类型的值由宿主给出该字段原生检查的同一错误。
宿主还拒绝没有 ModelRef 的保存工况，因为模型数为零时原生阶段使用已安装模型。

同一保存工况有两个错误时，先报宿主的结构和类型检查。
随后原生模型检查按 ModelRef 顺序检查：闭合关系、热侧流体、冷侧流体。
此顺序是 0.2 版经协调者批准的变化。
单一的结构错误、标量 ModelRef 错误和流向与布置不符错误保留原有异常类型和消息。
损坏的保存态 `dirB`（包括一维或更高维的数值数组）会失败且绝不会成为有效流向；其具体异常类型和文本不属于契约。

尺寸设计为每个被拒绝的候选原因给出共享诊断目录中的记录 `{code, message, details}`。
`Design.code` 是第一条记录的代码；可行设计为 `None`。
`Design.details` 是全部记录的有序元组。原有 `Design.reason` 文本不变。
每个最终工况行增加 `acceptance_records`（顺序同 `acceptance_reasons`）。
它还增加 `warning_records`：最终前向运行的全部类型化警告记录，按来源顺序排列。
同一警告文本可以有多条记录，例如每侧和每个阶段各一条。
适用于单个工况的记录带有 `details.condition_id`。
记录只含普通字典和元组，可跨 loky 进程边界传递，并可编码为严格 JSON。
工作进程路由 `quick_design.search` 将这些记录原样保存到候选记录 `quick_design.json`
（格式 `quick_design_record_v1`，见[协议说明](../../protocol.zh-CN.md#路由与停止请求)）。
读取后得到相同的代码、记录、浮点值和警告顺序。

并行搜索共享本次运行的 CPU 预算 B（`RunControl.native_cpu_threads`），使用
W = min(请求进程数, B, 候选数) 个 loky 进程。每个进程内各候选的 `RunControl` 得到预算 B // W，
全部进程的预算合计不超过 B。串行搜索为每个候选给出预算 B。快速设计的原生调用不接收线程数，
因此该预算只限制进程数，不设定候选内的原生线程数。

<a id="two-phase-fixed-cell-sizing-search"></a>

### 两阶段定胞尺寸搜索

`sizing.size_fixed_cell` 分两阶段搜索允许宽度区间 `[a, s_hi]`。

- **阶段 1（解析压力下界认证）**：阶段 1 仅在仅依赖输入的门控范围内启用：全部原始流体标签位于原生 Quick 名单（`air`、`water`、`sco2`）；`prop_model == "mean"` 时任一工况侧均不含 `sco2`；空气侧入口温度位于 `cp` 拟合区间（`model_parameters_v1.json` 的 250–1000 K）；叉流使用已验证默认固体导热系数 `k_s`（`python/model_configs/model_parameters_v1.json` 中 `quick_design.k_s` 的 `16 W/(m·K)`）；且各工况各侧在最小允许迎风面积 `A_min` 处的入口雷诺数上界 `Re_max = ṁ·D_h / (ε_A·A_min·μ_in)` 不低于该流体的 Nu 拟合下界（`model_parameters_v1.json` 的空气 400、水 90、sCO₂ 2600）。超出该范围时直接跳过阶段 1 进入阶段 2。在门控范围内，阶段 1 在 `[a, s_hi]` 上执行黄金分割并补检上端点 `s_hi`，极小化解析压力下界体积 `V_dp(s) = V(s, Lx_dp(s))`（`Lx_dp(s)` 是在不少于 `lo_lx` 的前提下同时满足全部工况两侧入口压降限值的最短长度）；若存在可行解析候选 `(s_dp, Lx_dp)`，则从冷却主导工况 `cool_gov` 开始按输入顺序逐一校验冷启动终验门禁，遇到首个未通过终验的工况或 `QuickDesignWaterFieldError` 即立刻放弃候选并回退（不构造网格点拒绝记录）；全部通过时按原始工况顺序组装 `percase` 并直接返回该 `Design`，不再执行热力搜索试算。
- **阶段 2（完整热力宽度搜索）**：若阶段 1 被输入门控跳过、无可行解析候选、解析压力探测出现计算异常、任一工况终验未通过或遇到 `QuickDesignWaterFieldError`，则进入阶段 2 执行完整热力宽度搜索与全工况区间校核，并在选定的 `(s_star, Lx_star)` 重新执行 `_finalize`。
- **几何契约**：阶段 1 直接校验 `(s_dp, Lx_dp)`，不叠加局部热根搜索余量 `TOL`（`1e-4 m`）。当 `(s_dp, Lx_dp)` 本身已满足热目标时，阶段 1 可返回比热力优先搜索略短且体积更小的可行解（例如 68.6 kW 矩形叉流空气算例）。
- **警告与进度回调**：阶段 1 认证命中时不运行中间热力搜索试算，因此外层活动的 `warning_scope` 不再收到搜索试算记录，`RunControl.progress` 仅收到终验阶段的回调，搜索期解析压降上限提示亦不回放至调用方作用域或独立告警流。阶段 1 解析探测与入口黏度门控仅在线程局部的 `warning_scope` 与 `np.errstate(all='ignore')` 下运行，不修改 Python 告警过滤状态，也不截获其他线程的告警，因此额外探测不会新增独立警告、不会改写进程级告警注册表，也不会改变 `always`、`default`、`once` 或 `module` 策略下的下溢浮点警告次数。返回 `Design` 上各最终工况的 `warnings` 与 `warning_records` 仍在各自独立的终验 `warning_scope` 中采集，所有权和隔离性不变。
- **取消边界与错误优先级**：`CancelledError` 始终立即中止定尺，包括在解析探测内部抛出时。在固定模式与串行路径上，若在认证候选的唯一热求解期间或可行 `Design` 已构造但尚未发布前观察到取消，则丢弃当前进行中的候选，同时保留其之前已完成的候选行；阶段 2 不复用未认证的阶段 1 试算结果，并行 `loky` 的波次取消行为保持不变。纯解析压力探测（`_pressure_length`）在出现计算错误（`ValueError`、`ArithmeticError`、`RuntimeError`，不含 `CancelledError`）时回退至阶段 2，且不调用任何 `RunControl` 回调。阶段 1 按 `cool_gov` 优先并遇首个失败即早停的顺序执行终验，对门控范围内主导或前序工况未通过终验的算例保持原拒绝优先级（如 `quick.cooling_unreachable`）；但在门控范围内，由于阶段 1 先于热力宽度搜索采样校验 `(s_dp, Lx_dp)`，依赖几何点的原生数值求解失败（例如 Krylov 残差超限）在两个方向上都可能与原热力优先搜索产生差异：一是阶段 1 可以返回通过终验的可行设计而原热力搜索报错（已实测：默认 450 mm 构建上限、Diamond 6/0.4 mm 方形叉流、`const`、`k_s=16 W/(m·K)`、空气入口 350/290 K、两侧 0.8 MPa、热/冷流量 1.00/0.40 g/s、目标 1 W、两侧压降限值 0.05 时，原热力搜索在第 37 次热求解 `(0.45, 0.45) m` 处抛 Krylov `FloatingPointError` 且发布 0 行，而阶段 1 在第 1 次求解 `(0.02532299412645043, 0.012) m` 处通过终验并返回 13.17918 W 的可行设计）；二是若仅认证点 `(s_dp, Lx_dp)` 抛原生数值错误而原热力搜索可以完成，则阶段 1 可能报错而原热力搜索返回设计（来自异常传播路径，未实测）。领域异常 `QuickDesignWaterFieldError` 沿用既有水搜索回退语义（阶段 1 立即放弃候选转入阶段 2）；其余调用方 `RunControl` 回调（`cancel_check`、`progress`、`iteration`、`outer_iteration`、`residual`）抛出的异常保留原异常对象及其显式 `__cause__`，直接向上传播而不触发阶段 2 回退。

搜索阶段的压降记录保存拒绝该宽度的搜索样本证据。
证据包括样本长度 `Lx_m` 和超过限值的各侧。对样本测得的每一侧，证据还包括控制工况、压降比例和限值。实测零值也是证据。
宽度搜索的记录还包括样本宽度 `sample_span_m`。
最短长度处的热侧预筛只测量 A 侧，其记录还包括 `pressure_limit_ratio`。
宽度搜索找不到宽度时，`span_limit_pressure` 说明宽度上限被压降样本拒绝（`rejected`），或宽度上限没有压降检查（`not_checked`）。
`not_checked` 时，记录保留较窄宽度的最后一个压降样本（如有）。

| 原因文本 | 代码 | 主要详情 |
| --- | --- | --- |
| `dP>lim@s_max` | `quick.pressure_at_max_span` | 宽度上限、布置、搜索阶段，以及拒绝样本的压降证据 |
| `cooling-unreachable` | `quick.cooling_unreachable` | 工况、目标类型、已测试的 Lx 与宽度范围 |
| `water-state-search-exhausted ...` | `quick.water_search_exhausted` | 被搜索的工况、冷启动评估次数、Lx 范围和最后的 `quick.water_field` 原因 |
| `dP>lim@final` | `quick.pressure_final` | 超限侧。全工况区间记录其样本的压降证据；最终前向校核记录两侧压降比例和限值 |
| `water-state-invalid@final: ...` | `quick.water_invalid_final` | 阶段、侧、单元索引、`T_K`、`P_abs_Pa` 和 `quick.water_field` 原因 |
| `not-converged@final` | `quick.not_converged_final` | 原生停止状态、阶段和迭代数 |
| `nonfinite@final` | `quick.nonfinite_final` | 非有限指标的名称 |
| `T_out>target@final` | `quick.outlet_above_target` | `T_out_hot_K` 和 `T_target_K` |
| `Q<target@final` | `quick.duty_below_target` | `Q_W` 和 `Q_target_W` |
| `df-velocity-window: ...` | `quick.df_velocity_window` | 侧别、流体、`inlet_u_mps` 与来自 `preparation_df_v1.json` 的 `application_u_mps` 速度窗 |

结果扩展查询 `_tm1_result.final_condition` 给出最终拒绝代码，并标出超过压降限值的各侧和各个非有限指标。
准备态 CaseData 元数据 `diagnostic_records` 保存类型化准备记录。
先列准备警告作用域中的范围记录；随后每一侧没有正的 D-F 出口压力解时，各有一条 `df.pressure_limit` 提示。
每条提示记录侧、实际晶胞尺寸和壁厚（mm）、严格模式和 `P_out_squared_Pa2`。
显示的提示文本及其去重不变，因此一条显示提示可以有两条记录。
`ForwardResult.diagnostic_records` 先列准备记录，再列求解器记录。
工作簿增加 `失败代码`（候选的代码）和 `终验代码`（各最终工况的代码）两列。

## 米级包络扩展与 Top-K 三维复核

`sizing.size_fixed_cell`、`select.enumerate_select`、`optimize.warm_start_joint` 和 `workflow.run_design` 支持显式参数 `max_span_m` 与 `max_length_m`（单位 m）。
两者默认均为 `0.450 m`（`S_MAX` 与 `LX_MAX`），默认不启复核时既有算例结果保持逐位一致。
串行路径与 `loky` 并行路径均显式透传该上限。
CLI `main.py design` 新增 `--max-span-mm`、`--max-length-mm`、`--record` 与 `--verify-3d` 选项组。
`--record` 的文件名必须为 `quick_design.json`，以便 `records.read_record` 直接重开。

`python/applications/design/verify_3d.py` 对快速设计可行候选 Top-K（默认 `K = 3`，按体积升序、重量与构型名确定性打破并列）执行完整三维复核；启动复核前拒绝重复的工况编号：

- **质量流量与单一阻力口径契约**：每个候选将 `Lx`、`s`、`height`（或 `s`）映射为三维 `(L_dom_m, H_dom_m, Lz_m)`，热侧固定在 A 侧、冷侧固定在 B 侧，并通过 `prepare_fixed_mass_flow_case` 保持各工况规定总质量流量不变。同一次复核研究使用单一 `df_mode`（`cfd_smooth` 或 `experimental`）且要求各候选实际分侧阻力来源（`df_metadata` 与 `df_application` 的 `campaign` / `scope`，其中普通 `co2` 等实际分侧修正优先于通用光滑标签）一致；`experimental` 模式仅在启用自定义端口的各侧流体为 `air` 或 `water` 时允许 `partial_template`（`sCO2` 与 `CO2` 保持拒绝），并记录 `port_transfer` 标志（阻断严格 `design_eligible`）。研究一致性汇总全部工况行（含失败行与求解失败时的准备阶段来源）；若同一研究内不同候选落入不同分侧阻力来源，复核保留全部候选与实际来源并拒绝给出推荐。
- **端口模板与网格分档**：支持 `full_open`、`shanghai_staggered` 与分数局部端口模板 `partial_template`。已验证粗/细档保留上海错列口 `92x14x10` / `156x26x18`（`port_wall_refine=true`）与一米全开口 `32x16x16` / `64x32x32`（`port_wall_refine=false`）；其余几何调用 `suggest_grid_3d` 并核验 `port_wall_refine` 首层比例与拉伸比。显式网格预算（`coarse_max_cells`、`fine_max_cells`）严格按数值执行；细网选网与 `fine_max_cells` 仅在入围候选需要细网复核时执行，禁用细网（`fine_check=false`）时完整结束粗网阶段。细网必须在三个方向（`Nx`、`Ny`、`Nz`）全部真正加密；若入围候选无法满足细网预算，保留其粗网结果与具体原因，继续核对下一候选或标为 `not_final_checked`。`measure_three_grid_levels` 要求至少三个不同且总单元数不同的有效网格，且最细参考网在各方向上均不粗于较粗网格。
- **双轨推荐与细网终验**：粗网三维结果按资格与体积重排后，经公共后处理策略 `python/postprocess/verification_policy.py` 对入围候选执行细网终验。五项指标（出口温度以绝对温度 K 为分母）中，换热量 `Q` 与双侧出口温度 `T_out_A/T_out_B` 相对细网变化须不超过 `fine_metric_tol`（硬上限 `1%`），双侧压降 `dP_A/dP_B` 须不超过 `fine_dp_metric_tol`（硬上限 `2%`，默认 `0.02`）；调用方仅可收紧两项容差。若细网上出现约束翻转、任一方向资格翻转、阻力来源变化或五项指标超限，该候选即移出最终推荐；复核顺延检查下一个入围候选，预算耗尽时标为 `not_final_checked`。跳过细网复核时仅标为 `pending_fine_check`（待核）。
  - **正式推荐**：全部工况在细网上通过原约束与严格 `design_eligible`，且无延后项、无迁移/外推标志及研究例外。
  - **探索推荐**：仅在无正式推荐时触发。每项设计拒因、延后项、迁移标志与外推标志均须逐项匹配 `python/postprocess/research_admission.py` 中已启用且通过的例外。用户批准的例外共三类：三维 `allow_low_re_corners` 对每侧无符号低 Re 热量占比执行 5% 硬上限；`allow_calibration_transfer` 涵盖空气与水的 `size_transfer` 和 `port_transfer` 以及水侧与 Gyroid 空气侧的 `geometry_extrapolation`，均须核对经批准的 HX 来源；`allow_df_speed_admission` 涵盖 `application_u_mps` 内的速度，须核对经批准的 HX 来源与真实 `df-experimental` 检查行，并保留严格速度拒因与 `"no measured data at this speed"` 说明。任何未匹配拒因、延后门、未批准迁移标志、未批准 `within_margin` 外推或高 Re 超界均返回 `none`。
- **记录、声明与分侧精度说明**：复核通过 `record.py` 在 `quick_design.json` 写入 `verification_3d`（格式 `quick_design_verify_3d_v1`）。单项指标缺失时，失败行保留已有 `result_id`、其余可用指标及全部可判定约束的违反项。复核复用 `claims.py` 字段（保持 `experimental_validation = not_established`），并在 Excel 工作簿新增 `"3D 复核对照"` 表，按物理热侧 A / 冷侧 B 标注低 Re 份额、分侧阻力来源及粗细网失败/拒因。记录与表格分开注明空气侧与水侧精度状态：直通空气精度仅针对该台架且绝不代表双侧；直通水高流量段压降明示“10 组中 9 组可算，9/9 在 ±10% 内”；水侧换热量因现有实验冷热不闭合尚未建立 10% 实物验收。
