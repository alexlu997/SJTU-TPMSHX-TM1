# 模型资源、离线拟合与标定来源

[中文](model-resources.md) | [English](model-resources.en.md)

## 离线数据与正式准备流程

`tm1.preprocess.offline` 提供实验、水 CFD、sCO2 芯体和 sCO2 分段清洗入口。
各入口接受 `source=`，由调用方选择资源；显式输入缺失时不搜索替代来源。

实验清洗保留 col47 摩擦压降、L8 Re>=1600 和上海来源／几何排除检查。
CFD 清洗保留原始 Dh、名义 Re、压力／密度检查、入口段排除和水流量可疑标记。

```python
from tm1.preprocess.offline import load_experiments, load_water

frame = load_experiments(source=training_workbook)
water = load_water('Diamond', source=water_workbook)
```

`fit_nu_sco2` 复用既有对数空间拟合。验证脚本保留批次划分、交叉验证、指标和 CSV 报告。
返回的研究系数须先经过物理验收才能采用；此 API 不将其安装为生产关联式。
导入离线模块不触发重新拟合。

2026-09-12 用户批准退役 SurrogateV3/gamma 研究模型、`publish_surrogate`
及 `build_prebuilt_surrogate`。原 col43/alpha 压力约定、发布契约和测试保留在
[历史索引](history/legacy-models.md)的固定 Git 版本中。
当前 col47 清洗器不替代该历史标定产物。

普通完整前处理使用固定 CFD 资源，并通过禁止工作簿读取的测试。
快速设计在前处理评估解析入口压降比例，接收求解器消费记录的比例。
当前只支持固定 CFD 方法，序列化前处理／求解及后处理边界不变。

匹配的私有数据提交由 `data-revision.txt` 记录；[数据目录](data-catalog.md)
记录当前和历史路径。`Water-CFD/水数值模拟数据.xlsx` 仍缺失。
显式 legacy 水 Nu 检查不代替该文件，也不重建其历史拟合；
实测误差与保留原 Nu 的决定见数据目录。

## 当前资源与研究输出

完整求解的默认能量算法与温度更新容差取自 `model_parameters_v1.json` 的 `native_controls`。修改后重建求解库。保存工况使用各自记录的设置。

完整工况的 sCO₂ 入口范围与分区、偏置限制取自 `model_parameters_v1.json`。所有空气入口均按 `model_parameters_v1.json` 中的 `air.max_pressure_Pa`（`10 MPa`）拒绝理想气体空气入口压力 `P_in >= 10 MPa`。调整固定阻力模型的几何覆盖范围时，同步更新 `preparation_df_v1.json` 的节点和对应 CFD 系数表。Quick 的默认枚举也读取这些节点。修改后重新生成原生头文件并构建受影响的库。

固定系数、范围和参考态的权威来源是
[model_parameters_v1.json](../python/model_configs/model_parameters_v1.json)。
仅依赖 Python 标准库的
[model_parameters.py](../python/model_configs/model_parameters.py) 在调用方省略路径参数时，在每个进程中对每份默认 JSON 资源只读取并校验一次。
每次调用都会返回独立副本。向 `load_co2_coefficients` 传入路径或资源对象时，函数每次都会重新读取并校验指定的数据源。
即使路径或资源对象指向内置文件，也遵循这一规则。
Python 模型模块从同一数据构造常量，保留现有名称及 tuple/dict 类型。
C++ 头文件生成器直接读取资源，不再导入数值模型。
几何、准备和求解代码使用已声明的模型资源。独立结果核心使用调用方传入的数据，不加载模型资源。
Python 保留配置、类型适配、数据对象、I/O、缓存、应用编排及明确的研究接口。
资源归集与语言迁移保持原模型身份、单位、拟合系数和实验结论；实现与退休记录见[C++ 范围](cpp-migration.zh-CN.md#cpp-core-scope)。

准备库拥有标量几何缓存。Python 几何接口保留原有类型，每次调用使用显式、环境或拟合 chi。
修改 C++ 函数或资源中编入库的参数后，须重新构建各受影响原生库并重启进程。
构建、路径及四库运行边界见[原生准备核心](cpp-migration.zh-CN.md#native-preparation-core)和[独立结果核心](cpp-migration.zh-CN.md#native-result-core)。
XY、XYZ、LUT 与 Gaussian 的固定来源和局部数值处理见[设计场来源说明](../native/geometry/fields-sources.md)。
贯通、扫描、Richardson 和目标 C 研究位于
`python/development/runs/tools/asym_geometry_research.py`，shared 不保留旧转发入口。

[co2_segment2_v1.json](../python/model_configs/co2_segment2_v1.json)
继续提供 CO2 分段 Nu 和几何数据；
[sco2_effective_nu.json](../python/model_configs/sco2_effective_nu.json)
继续提供现行 sCO2 有效 Nu 参数。
固定 D-F 表仍由
`python/physical_models/df_surrogate/_prebuilt/cfd_full_core_3cell_fixed_v2.csv` 提供。
这三个资源各自保持权威，新增资源不重复其中的数据。
[preparation_df_v1.json](../python/model_configs/preparation_df_v1.json) 统一持有固定方法标识、bracket 容差、
air specimen／HX 修正系数、几何与速度容差、来源标定／应用／运行三个速度窗口，以及标定 provenance。
`load_preparation_df_parameters()` 返回新的 mapping，Python 保留标定元数据和公开 tuple／dict 接口。
生成器直接读取该 JSON、固定 CSV 和既有模型资源，不导入数值模型，也不重新拟合。
CSV 五列 `tp/L_mm/t_mm/K_m2/cF_fixed_1_m` 是固定 DF 数值输入，不解释附加 eligibility 列。
正式推理由 C++ 使用编入库的节点和系数；Python 不在运行时解析 CSV 或保留插值 fallback。
`experimental_correction.py` 保留应用接口、元数据和警告；数值因子、窗口判定、插值、乘法和归约由原生 DF owner 负责。
CSV 继续服务构建和独立测试；测试读取的 MMS 阶数／边界 CSV 也继续保留。

原始经验 getter、带检查的 EOS 状态和 Nu 闭合保留各自合同，不统一增加状态检查。
离线清洗与拟合仍在 Python，不能作为正式数值 fallback。
Python wheel 包含代码、JSON 和 CSV 资源，不包含本机原生库。
物性表版本、模型资源身份和原生库构建身份分开记录；旧检查点仍要求匹配的求解运行库。

离线复核工具保留在 `development/validation/`，生成的拟合 CSV 默认写入本地
`.cache/reports/df_refit/` 和 `.cache/reports/sco2_cfd/`。调查脚本、阶段计划和
研究结果放在忽略的 `.cache/`；现行使用说明、模型来源、物理约束和有效测试随代码维护。
过去上传的阶段报告、任务图和拟合结果表见[历史索引](history/README.md#2026-09-18-历史材料整理)。
清理当前树不抹除 Git 历史，也不将研究候选自动设为生产模型。

完整求解器的范围策略以原始标定或关联式边界为准。正值区间 `[L,U]` 最多允许 `[0.9L,1.1U]`，历史应用许可不扩大该区间。保存的入口和最后一次局部观测支撑[架构文档](architecture.zh-CN.md#捕获的参数范围)中的独立范围结论，不替代几何、相态、模型范围或实验检查。

固定几何/D-F 表支持胞元 4–8 mm、壁厚 0.3–0.6 mm；Nu 关联式和实验修正各有
独立的证据范围，不能用几何表范围替代。水侧同样从固定 CFD 阻力基底开始，
只有显式实验模式才应用对应实验修正；跳过空气 Nu 粗糙度标定因子不表示 CFD 已含
实验修正。一维等温 D-F 近似遇到非正出口压力平方时，只能说明该近似无正的
出口压力解，不能据此认定真实流动阻塞。该接口在 `strict=True` 时返回 NaN，
否则保留入口压力作为占位压降，并分别记录告警；占位值不是有效压降预测。

## sCO2 有效 Nu 系数

现行实验模式参数的唯一发布资源是
[sco2_effective_nu.json](../python/model_configs/sco2_effective_nu.json)，版本
`sco2-effective-nu-20260920-v1`。模型工厂
`physical_models.nu_correlations.sco2_effective_nu_config()` 读取该资源并返回经过校验的
`Sco2NuConfig`；调用方不另存一套现行默认系数。

| 字段 | 现行值 | 含义 |
| --- | ---: | --- |
| `alpha_G` | 2.4824 | Gyroid 相对当前 CFD 基础关联式的总有效系数 Ceff |
| `alpha_D` | 4.1064 | Diamond 相对当前 CFD 基础关联式的总有效系数 Ceff |

字段名 `alpha_D/alpha_G` 保留，但其语义都是**总 Ceff**。计算为
`Nu_selected = Ceff × Nu_base`，然后沿用现有 Nu 下限等约束；只乘一次。
没有生产 `beta` 字段，不再同时估计两个独立物理修正。它改变局部 Nu 和换热系数，
完整求解后才得到 Q，不是把输出 Q 乘以 Ceff。前后温度、物性和速度会变化，
所以两次完整求解的局部 h 场不必处处保持相同比值。

GUI 的“使用现行有效系数”按钮显式载入这一版本；“导入”仍可使用有版本、来源
和适用范围的自定义/历史参数。API 可在完整输入字典中显式选择：

```python
from dataclasses import asdict
from tm1.data_types.compute_config import ComputeConfig
from tm1.physical_models.nu_correlations import sco2_effective_nu_config

config_dict["sco2_nu"] = asdict(sco2_effective_nu_config())
config = ComputeConfig.from_dict(config_dict)
```

通用 `cfd_smooth` 默认值不变。保存的配置和已准备 Case 保留其实际模型参数；
加载旧文件不自动应用现行值，也不把历史 `alpha` 再乘一次现行 Ceff。
参数 JSON 只记录 Nu 模型选择与来源，不是完整算例，不会改变网格或求解容差。

### 标定来源与目标

2026-09-20 以本地
`data/raw_data/experiments/sco2/sco2_DG7-t0p6_hx_experiment_summary.xlsx`
中的 Gyroid 整机实验，重新标定**当前基础关联式**的幅度。仅使用 30 个开发工况，
目标是等工况权重的热侧相对 Q 误差平方均值：

```text
J(Ceff,G) = mean_i[(Q_model,i(Ceff,G) / Q_hot,exp,i − 1)²], i = 1..30
```

各候选都完整更新流动、物性与三相温度，正式选择依据为 104×24×12 网格的
真实求解目标。目标是相对 MSE，不是 MAPE，也不使用表观 h/平均局部 h 的比值。
搜索期间以历史幅度归一化得到相对倍率 2.32；发布时已合并为表中的总 Ceff。
旧幅度仅是这一搜索的坐标与对照，不再解释成另一层独立的物理修正。
Diamond 按用户指定共用相同相对调整，未参与 Gyroid 的参数选择，仍属于迁移假设。

30 个开发成员为 G2/4/5/6/7/8/9/11/12/13/14/15/17/18/19/20/21/23/24/25/26/28/29/31/32/34/35/36/38/40。
冻结参数后复核 G3/10/16/22/33/39/41/42 共 8 例；之前已经用于试探的 G27/G44
单列为 2 例旧试点；Diamond 仅检查 D8/D27/D50 三例迁移。
全部 Gyroid 历史结果此前已经查看，旧幅度的历史筛选也不足以保证与这批数据独立；
因此这属于回顾性分组复核，不是盲测或整个关联式的独立验证。

### 已有验证与剩余误差

下表记录 2026-09-20 的 H-FOU 对照，使用相同源码、104×24×12 网格和严格数值设置。
后续 SOU 结果采用不同数值方法，作为独立证据保留。
冷热两侧各保留自己的实验 Q 分母；MAPE 为平均绝对相对误差，不把两侧混成一个数。
“旧参数对照”是本次重新计算的配对基线，不替换原 83 工况历史结果。

| 分组 | 数量 | 热 Q MAPE，旧→现行（%） | 冷 Q MAPE，旧→现行（%） |
| --- | ---: | ---: | ---: |
| Gyroid 开发 | 30 | 16.304 → 3.414 | 23.224 → 8.458 |
| Gyroid 本轮留出复核 | 8 | 17.541 → 2.500 | 24.913 → 11.224 |
| Gyroid 已用试点 | 2 | 14.837 → 1.153 | 25.521 → 11.538 |
| Diamond 同倍率迁移 | 3 | 29.419 → 18.547 | 31.739 → 21.231 |

8 例复核中，6 个约 100 g/s 流量成员的现行热/冷 MAPE 为 1.035%/10.260%；
两个高冷侧入口温度成员 G41/G42 为 6.896%/14.116%，最差热侧误差为 G41 的
−9.333%。输入分组的差异不是温度的因果隔离证据，也未用于回调冻结系数。
不同的实验冷热 Q 无法被同一个守恒芯体输出同时精确匹配；热侧精度改善不意味着
冷侧偏差已消除。Diamond 三例仍有明显误差，不能据此宣称全部 43 例或其他拓扑获准。

固定现行系数，将 G8/G13 加密到 208×48×24，Q 分别增加 0.721%/0.522%；
对应实际搜索邻点的 Q 跨度为 0.668%/0.692%。只有两个开发工况做了这一对照，
不构成全组网格独立性证明，参数小数位也不是物理精度或统计置信区间。

上述验证使用外迭代温差 0.001 K，SIMPLE 动量 1e−5、局部/整体质量 1e−7；
焓更新 1e−6、耦合与三相方程能量各 1e−5，焓求解上限 1000×25、松弛 0.6，
逐轮收敛且无焓裁剪。数值合格与实验准确度分别判断；仅导入参数 JSON 并不会
自动启用这些严格设置，不能将其他默认网格/容差的输出当成上述实测数值。
原始输入、每次原生场和调查报告继续只存于本地忽略目录，不随使用说明发布。

### 物理范围与历史入口

适用依据为均匀、对称 D/G 7 mm 胞元、0.6 mm 壁厚、182×42×42 mm 芯体，
冷热均为 sCO2，现行变物性与压力处理，既有冷侧部分端口及 104×24×12 模型。
Gyroid 开发样本热/冷入口温度分别为 128.640–230.827 °C / 96.815–135.347 °C，
入口绝压分别为 8.278–9.116 MPa / 9.437–10.725 MPa；这些是已有样本边界，
不是所有范围内组合都已验证。D-F、焓、物性及原 CFD 关联式的适用限制仍需各自满足。

Ceff 是这一设备及均质模型的有效幅度，可能同时吸收关联式外推、内部温差分配、
离散及实验测量范围差异。本次拟合不能唯一分解这些来源，不能证明真实局部 Nu、
壁温或全温度场正确，也不能作为其他几何、混合工质或任意低 Pr 范围的通用修正。
更换网格、离散方法、装置或工况范围后需重新核查。

原 D/G=1.77/1.07，以及旧锚定 γ≈1.809/1.130，仅保留为历史模型和保存输入的
解释依据；旧 γ helper、环境开关及专属重拟合/逐温度工具已退役。固定历史入口见
[sCO2 Nu 旧锚定路线](history/legacy-models.md#sco2-nu-旧锚定路线2026-09-20)。
原 CFD 基础式、CFD 拟合/读取/清洗工具和实验 Q 诊断继续保留，D-F 系数不变。

## 上海 Gyroid 空气阻力标定

在 `7/0.6 mm` 处，实验模式的空气因子为 `sF = 2.849716742132993`（资源版本 `shanghai-air-straight-3d-20260401-v3`），水侧因子为 `sF = 4.143566571631879`。两者均取自 92 × 14 × 10 网格上的局部物性 `H` 三维流热耦合直通标定：空气侧为 4 月 1 日 15 组直通空气工况（`G2–G16`，外管压差 `>= 2000 Pa`），水侧为 4 月 7 日 11 组直通水工况（`G6–G16`，`u >= 0.10 m/s`）。两个因子分别乘以各自的 CFD 惯性系数。空气侧 `cF0 = 199.05002405781562 m⁻¹`，修正后 `cF = 567.2361860795322 m⁻¹`。渗透率为 `K0 = 5.370404288696783e-8 m²`，两侧 Nu 倍率均为 1。完整三维求解中，空气与水均按控制体局部物性更新体积换热系数 `H`（温度取自上一外迭代或初值；空气密度按当前流场局部绝压 `P / (R_air * T)` 计算且 `Pr = 0.72` 固定；水按局部温度更新 `rho`、`mu`、`k`、`Pr`）。

| 上海实验 | 沿 +x 直通 | 经 −y 方向错列开口 |
| --- | --- | --- |
| 4 月 1 日 | 空气，用于空气因子拟合 | 水，外管和集流腔损失计入实测压降 |
| 4 月 7 日 | 水，用于水因子拟合（11 组 `u >= 0.10 m/s`） | 空气，用换口后的数据检验空气因子 |

求解器报告芯体进出口之间的静压降。台架取压口位于外管，直通实验拟合也可能吸收部分未知的外部损失。对于错列通道，预测的芯体压降通常低于外管实测压降。仅凭差值无法分摊外管和集流腔损失。建议在芯体进出口端面各设取压口，并保留外管取压口，以测量各端面与对应外管取压口之间的压降。

数据源为本地上海 4 月 1 日与 4 月 7 日 Gyroid 水–空气工作簿的 `Sheet1`。三维流热耦合使用端口加密的 92 × 14 × 10 网格与局部物性 `H`。输入采用实测质量流量（空气 F×K/I、水 H×L/J）、入口温度（AC、Y）和入口绝压（AE、AA 各加 101325 Pa），空气侧参照为外管取压差 AE − AF。拟合时固定渗透率和 Nu，分别以各侧直通压降相对误差的均方为目标。

4 月 1 日达到 2000 Pa 门槛的直通空气工况为 G2–G16（共 15 组，G1 低于门槛）；4 月 7 日满足 `u >= 0.10 m/s` 的直通水工况为 G6–G16（共 11 组）。`fit_experimental_effective` 中的一维 Gyroid 空气与水拟合仅保留作历史对照。

| 项目 | 范围 |
| --- | --- |
| 均匀、对称 Gyroid | 胞元 7 mm，壁厚 0.6 mm，芯体 182 × 42 × 42 mm，偏置 δ = 0 |
| 直通空气拟合，入口孔隙速度 | 8.009702850800005–22.44565081891314 m/s |
| 直通空气拟合，入口雷诺数 | 1005–10027 |
| 直通空气拟合，入口温度及绝压 | 370.66–439.44 K、106.92–304.75 kPa |
| 空气批准计算速度窗 | 3.912822900405603–24.549241742563378 m/s（上限取自 4 月 7 日 G14 实测流量） |

求解器在运行期标定窗和批准计算窗的两端均采用 1e-12 m/s 的绝对容差。在批准计算窗内，求解器沿用同一因子。入口速度低于标定下限或高于标定上限，且与该端点的距离超过容差时，求解器记录外推提示。结果记录给出空气因子、版本、拟合组、速度窗和取压口径。范围标签 `HX-effective` 表示系数来自整机实验。其他台架、其他流体组合和米级芯体需要独立实验验证。对于 `7/0.6 mm`（`delta = 0`）的空气与水工况，实验模式可将同拓扑整机因子迁移至其他芯体尺寸及自定义/未知端口布置，并分别记录 `size_transfer` 与 `port_transfer` 两个独立标志，附注 `"core drag only, no manifold loss, no physical validation at this size or port layout"`。对于非 `7/0.6 mm` 的水侧 Gyroid 或 Diamond 几何，实验模式沿用同拓扑水整机因子（Gyroid `4.143566571631879`、Diamond `4.892779870412083`），记录 `geometry_extrapolation = True` 并附注 `"geometry transfer of drag calibration (water, single geometry source)"`。任何迁移或速度外推标志均在 `native/postprocess/result_stage.cpp` 强制设置严格 `design_eligible = False`，并保持 `experimental_validation = not_established`。水侧源拟合速度起点为 0.10 m/s。此下限的提示也采用相同容差。光滑 CFD 采用原 CFD 系数。

### ASSUMP-AIR-SF-GEOM-TRANSFER

**未经验证的假设。** 对于通道对称的 Gyroid 胞元，空气侧换热器（HX）与试件的阻力因子之比不随胞元长度和壁厚变化。
目前只有一种换热器胞元几何有标定数据，同一换热器的不同速度工况无法验证几何迁移。

整机标定和规则 C 只覆盖对称通道（`delta_levelset = 0`）。无量纲偏置 `delta_levelset` 会改变两侧通道的孔隙体积分配。
因此，Gyroid 换热器空气侧在实验模式下拒绝非零偏置，即使胞元长度和壁厚都在试件表内也一样。
非对称通道仍可使用光滑壁 CFD 模式（`cfd_smooth`），该模式不施加整机标定修正。

实验标定模式下，等胞元 Gyroid 换热器空气侧以毫米为单位输入胞元长度 `L` 和壁厚 `t`。
`table` 沿用空气试件表的逐轴线性插值。

```text
R = sF_HX_air(7, 0.6) / table(7, 0.5) = 2.849716742132993 / 2.046507232515832 ≈ 1.392478217
sF_air(L, t) = table(clamp(L, 6, 8), clamp(t, 0.3, 0.5)) * R
```

各轴超出范围时先钳位到最近表边，再插值，边界处连续。`7/0.6` 精确采用换热器标定值。表内也乘以此比值。
例如 `6/0.4` 和 `8/0.4` 分别约为 `3.711601` 和 `1.963946`。
快速设计定尺、前向计算与完整前处理只将该因子乘到 `cF` 上。原有 CFD 网格和换热器速度窗限制仍然有效。
界面入口预览和 `model.tpms_point` 采用同一换热器因子和速度窗。
其他胞元几何带有 `geometry_extrapolation` 标志，严格设计资格不通过，最多只能获得探索推荐。
`fit_air()` 复现试件时仍直接使用原表。Diamond 沿用自身标定。

**何时修改。** 获得另一胞元长度 `L` 的第二台换热器标定或芯体端面取压数据时，重新评估比值。
更新 [preparation_df_v1.json](../python/model_configs/preparation_df_v1.json) 的 `hx.gyroid_air_geometry_transfer` 说明与相应标定字段。
输入来自 `hx.sf.air.Gyroid`、`hx.geometry_mm` 和 `air_specimen`（`L_nodes_mm`、`t_nodes_mm`、`sf.Gyroid`）。
若比值随几何变化，修改 [preparation_df_corrections.cpp](../native/preprocess/preparation_df_corrections.cpp) 的 `gyroid_air_hx_sf`。
重新构建准备和求解器镜像。重跑 `test_pr3_drag_transfer_and_quick_cf.py`、`test_experimental_df_v3.py` 和 `test_verify_3d.py`。
用 `test_native_prepare_adapter_3d.py` 检查通道对称性限制。
用 `test_quick_design_dialog.py` 和 `test_ui_retirement_regressions.py` 检查界面。
重做上海 4 月 1 日和 7 日两种阻力模式的回归。比对全部 1879 行水侧 Nu 和全部 15 项 D1 结果。

### ASSUMP-PARAMETRIC-LOW-RE-NU

**临时未经验证的假设（2026-12-14）。** 在三维参数优化路径（`optimization_parametric_v1`）及其细网复核中，暂假设空气与水 Nu 关联式在原标定雷诺数下限（水 `Re < 90`，空气 `Re < 400`）以下仍保持准确。

**原因。** PR 4b 错列水–空气参数 BO 实跑中，几乎全部非解析失败均来自水侧低 Re 死角单元触发 5% 热量占比上限（P-3 11/18、P-1 5/14 与 5/15），导致搜索连续失败早停。

**范围与保留护栏。** 参数路径取消双侧 5% 低 Re 热量占比上限（`PARAMETRIC_MAX_LOW_RE_HEAT_SHARE = 1.0`，允许 `[0, 1]`，默认 `1.0`）。显式开启 `allow_low_re_corners = true` 时，程序对所有低于原标定下限（水 `< 90`、空气 `< 400`）的末态单元——包括下侧 10% 裕度段（水 `[81, 90)`、空气 `[360, 400)`）——经由 [research_admission.py](../python/postprocess/research_admission.py) 执行完整场证据、Re 重建与 `h_v` 校验，并计算、记录和展示每侧低 Re 热量占比。高 Re 外推（含上侧 10% 裕度段：空气 `(16000, 17600]`、水 `(51000, 56100]`）不能进入探索轨。入口适用窗与前处理速度硬窗（`application_u_mps`）继续生效。必须保持 `allow_nu_re_extrapolation = false`。仅落入下侧 10% 裕度段时，原生严格 `design_eligible` 可保持 `true`，但 `claims.extrapolated = true` 仍阻止正式资格；低于该裕度段时 `design_eligible = false`。两类情形下，包含低 Re 单元的方案均仅可进入探索轨（不得成为正式推荐）。快速设计三维复核、连续场 D1（`optimization_v1`）、严格设计资格与公共默认 `DEFAULT_MAX_LOW_RE_HEAT_SHARE = 0.05` 均不改变。

**何时修改。** 当水（`Re < 90`）与空气（`Re < 400`）的低 Re 段 Nu CFD 或实验标定数据到位时，更新 [model_parameters_v1.json](../python/model_configs/model_parameters_v1.json) 及对应物性/关联式模块中的 Re 下限或关联式；随后在 [verification_policy.py](../python/postprocess/verification_policy.py) 调整或恢复 `PARAMETRIC_MAX_LOW_RE_HEAT_SHARE`（若重新设限则在 `validate_parametric_research_policy` 恢复上限校验），并同步更新 [optimization.study.json](../python/applications/protocol/schemas/v1/routes/optimization.study.json) 的 `parametric_args.properties.max_low_re_heat_share`。修改后运行 `test_verification_policy.py`、`test_parametric_space_and_objectives.py`、`test_parametric_optimizer.py`、`test_protocol.py`、`test_verify_3d.py` 和 `test_multi_condition_batch.py`，并复跑 D1 15 项逐比特比对、上海 4 月 1 日 16 组回归与 1879 行水侧 Nu 核对。
