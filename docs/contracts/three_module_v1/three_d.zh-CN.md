<a id="3d-producer-contract--implementation-v1"></a>

# 三维生产者契约——实现 v1

[中文](three_d.zh-CN.md) | [English](three_d.md)

前处理输出实际 SI 网格，即包含细化的物理 `(x,y,z)` 单元宽度和边缘。`parameters.prepared` 包含轴映射、开口比例、几何和入口物性。后端对照给定网格校验并消费这些数据，不调用前处理。配置快照只记录来源。模型角色解析与二维相同的四个带版本资源；未知版本在执行前失败。

设计场形状为 `(Nx,Ny,Nz)`。`L_field_m/t_field_m` 单位为 m，`K_m2` 为 m²，`cF_per_m` 为 1/m，`K_ss` 为 W/(m K)，总孔隙率和各侧孔隙率无量纲。均匀几何必须与标量输入一致。离散网格分区使用 `design_mode="xy_extruded"`，不能引入 z 方向变化。分区边界按准备态网格的物理 x/y 单元中心选择，包括细化网格，不能按单元索引比例选择。保留原有默认值、后续分区覆盖顺序和 sigma=2 平滑。

对于 `zones.axis="continuous"`，原始样条控制量保留在 `parameters.continuous_field`。XY 控制量生成 `design_mode="continuous_xy_extruded"`。加入 `n_ctrl_z` 后，生成真实 L(x,y,z)/t(x,y,z)，并采用 `design_mode="continuous_xyz"`。样条在最终物理单元中心采样，包括细化网格，不使用离散分区的高斯滤波。执行器拒绝 XY 拉伸几何中的 z 变化；XYZ 模式必须记录 `n_ctrl_z`。连续场适用和标定限制仍见[架构](../../architecture.zh-CN.md)。

FieldResult 包含最后一次原始热状态温度和输入换热系数，并记录场单位、物理轴和状态。true-h 热状态压力与最终 SIMPLE 表压、物性／报告压力分别捕获。最终表压保留在求解器坐标中，同时记录宽度、真实开口比例和轴映射，用于精确外推到面。

展示温度 `Ta/Tb/Ts_display` 与 `P_fA/P_fB_display` 从既有显示返回值复制，不使用物性压力场替换。各侧单元速度 `uc/vc/wc` 和 `vmag_A/B` 使用物理轴，单位为 m/s；`chi_B` 无量纲。各场都有显式元数据，并保存在同一结果存档中。这些显示场不决定指标。

热状态质量面采用物理轴，沿正 x/y/z 为正，单位为 kg/s，已包含完整面面积和各侧孔隙率。model-h 从既有热面算子捕获各侧六个向外边界能量数组，单位为 W。true-h 证据保存原生焓、入口焓（J/kg）和最后热状态的实际质量面。

当前 `thermal_mode="conservative_energy"` 结果还在 `true_h.boundary_power` 中保存六个物理边界面上的向外功率。`energy_algorithm`、`energy_algorithm_version`、`boundary_power_units` 和 `physical_boundary_complete` 标识并限定这些证据。离线读取支持 `temperature_fou` 版本 1，以及 `temperature_sou` 版本 1、2。当前执行使用 T-SOU；读取旧结果不会启用其已退役算法。读取器检查算法／版本配对、W 单位、完整性、有限面值和匹配的物理网格形状。有符号热负荷为向外功率之和的负值，不能用相邻单元焓重建当前 SOU 出口功率。

对于 `thermal_mode="temperature"`，声明 `metadata.temperature_transport="model_enthalpy_temperature_v1"` 后，使用已捕获的 `boundary_fluxes.temperature` 证据。有符号热负荷为 `advective_out` 之和的负值，Fourier 功率在 `diffusive_out` 中单独保留。读取器检查定义、物理维度、W 单位、完整且匹配的面，以及该侧是否实际求解。历史单 A 侧 sCO2 温度结果，以及未声明的旧三维温度结果，仍不支持完整焓热负荷归约。

正式 `Q=abs(Q_A)` 使用最后热状态，即 `native_boundary_v1`。守恒能量和带声明的温度结果使用上述记录功率。历史 `thermal_mode="true_h"` 结果使用保存的原生焓、入口焓和热状态质量面。model-h 对原生向外能量数组积分，并在 `diagnostics.model_h_balance.sides` 中保留边界完整性检查。Tout 使用原始热状态温度，以及配置出口处向外为正的热状态质量通量。Q 和 Tout 都不能根据最终流动的物性压力状态重建。正式 dP 独立使用最终 SIMPLE 压力、物理面外推和几何开口面积权重，即 `pressure_face_v1`。

后端历史最终报告摘要和 `reporting_reference` 仍供既有使用方使用，与正式离线指标区分。保留的报告元数据提供出口方向，无需第二次重建质量或焓。

此处所有有量纲热负荷为 W，质量流量为 kg/s，不除以深度。数值收敛与指标可用性彼此独立。固体质量要求显式密度，不能由导热率提供。

<a id="fixed-port-segments-for-3d-studies"></a>

## 三维参数研究的端口固定分段网格

参数研究可显式设置 `flags.fixed_port_x_cells` 选用此网格，同时须设 `flags.port_wall_refine=false`。已有网格省略新字段。五个整数从 x = 0 起依次对应左端间隙、左侧端口、中间间隙、右侧端口、右端间隙。每段至少 2 格，总和必须为 `Nx`。改变口宽时保持分段格数和端口顺序不变。例如上海口宽研究的 `52 × 24 × 9` 网格配 `[2, 12, 24, 12, 2]`，`104 × 32 × 18` 网格配 `[4, 24, 48, 24, 4]`。

只有一侧采用局部端口，流向为 ±y 或 ±z，两个窗口在第二横向均须全开。另一侧的进出口均为全开面。每个 x 段的长度必须大于域长的 0.1%。前处理拒绝不合规的布局，在每段内等分，最后一格补齐到口边或壁面。端口索引保持不变，识别设计时须比较实际物理边界和开度。

y 和 z 的格宽按域长从 42 mm 壁层模板缩放。每端四层，首层 0.056 mm，增长倍率 3.24。要求 `Ny >= 10` 和 `Nz >= 9`。z 少于 18 格时，在 18 格模板上按格边编号等距插值。9 格时直接将相邻两格相加。各轴总格数均包含壁层。

输入快照和 `parameters.fixed_port_x_cells` 保留五段格数。桌面研究预设采用 `combos.combo_grid = 2`，并在预设顶层写入相同的 `fixed_port_x_cells`。只有载入这类预设时才增加该选项。求解器直接采用已保存的格宽和开度。出口处理不变，也不启用原端口与壁面加密的能量选项。

必须在细网重新判定准入。低 Re 热份额对网格敏感。米级错列口研究在口宽分数约 0.1923 时，水侧低 Re 热份额从粗网的 4.958% 增至细网的 5.812%。粗网通过 5% 限制，细网超限。六项指标一致仍不足以判定设计合格。

<a id="saved-flow-controls-and-warnings"></a>

## 已保存的流动控制与告警

三维阶段从验证后的模型和拓扑中选取 sCO₂ Nu 系数。光滑壁面 CFD 模式取 1，实验模式对 Diamond 取保存的 `alpha_D`，对 Gyroid 取 `alpha_G`。
物理网格单元数达到或超过并行阈值时，SIMPLE 预测步采用红黑排序。F2 的每项容差在缺失或为零时采用对应的三维默认值。
Python 读取工况保存的环境开关，并从当前进程读取 `TPMSHX_PARALLEL_THRESHOLD`。

最终 SIMPLE 求解失败的告警先于非有限场告警。最终流场收敛时仍可报告被后续求解替代的初始失败。
从检查点恢复后，结果保留各次失败的求解标签及原始告警顺序。

<a id="fixed-thermal-geometry-and-calibration"></a>

## 固定热几何与标定

`parameters.thermal_geometry` 记录均匀几何；分区工况还记录物理 x/y/z 单元上的 A_0（1/m）、D_h（m）和 epsilon 场。它包含原有 128 点几何计算得到的非对称分配，以及各侧／参考 A_0/D_h 值。前处理保留入口范围观测，不存储冗余的初始 h_v 数组。当前速度／温度相关的 Nu 和物性仍在执行阶段评估。读取已保存 Case 时仍校验旧的可选 `air_bulk_hv.A/B`，但执行不消费这些字段。求解器不再次调用 tpms_compute。必需准备态执行字段缺失时明确失败；旧中间 Case 文件必须重新准备，不得在求解器内部静默重建。

实验 `df_application.A/B` 记录已解析的正标量修正因子，以及试验批次／适用范围元数据；CFD 模式下为 null。运行时将固定因子应用于给定 K/cF 场，并报告实际基础系数和应用后系数，不重新选择或评估标定。修改有效 K 场仍会改变数值输入。

现有网格分区和连续设计都为两侧流体保留完整局部 K/cF 数组；系数均值只用于压力初始化。所有 SIMPLE 网格使用真实准备态宽度，包括均匀网格。物理场重排到各侧求解器轴。负向流动还反转流向宽度、孔隙率和局部 K/cF 数组，使局部入口索引零对应物理入口面。

受支持的实验连续场迁移将各侧固定因子应用于其局部 CFD 数组，并记录 `continuous-field-extrapolation`。它仍属于探索性趋势预测，不能代表已建立的梯度精度。已保存的历史结果不被改写。
