# WearGait-PD

原始实测 IMU acc（包括鞋垫及实测参照）默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（传感器系逐轴滤波后取模）；均保留重力。已是世界系或位置求导的信号保留原坐标，角速度在局部系滤波后取模。
配置、依赖和发布字段见[实测 IMU 加速度信号选择](../insole_acc_signals.md)。

来源：Anderson et al. 2026，Scientific Data，[Synapse syn52540892](https://doi.org/10.7303/syn52540892)，注册后下载，CC BY 4.0。站点为 Johns Hopkins Outpatient Center（`NLS`）、Bayview（`HC`）和 Seattle（`WPD`/`WHC`）。`DATA_DIR` 包含作者发布的横断面与纵向目录；纵向访视 `s1` 中与横断面逐字节重复的任务文件去重，访视 `s2` 保留独立编号。作者 MATLAB 质控代码随数据发布，导入与对齐脚本未发布。

窗口 NCC delta 的缺口、低通和 shading 约定见[窗口 NCC delta](../reporting_metrics.md#窗口-ncc-delta)。

## 1. 传感器、字段与读取

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Movella/Xsens MTw Awinda IMU（13 个，经两个基站无线采集） | 前额（`Forehead`）、剑突（`Xiphoid`）、L4/L5（`LowerBack`）、左右腕（`L/R_Wrist`）、大腿外侧中点（`L/R_MidLatThigh`）、小腿外侧中点（`L/R_LatShank`）、外踝上方（`L/R_Ankle`）、足背中部（`L/R_DorsalFoot`：第 1、5 跖骨底连线中点，第 3 跖骨远端与距骨前缘连线中点） | 每个站点 `Acc_X/Y/Z`（m/s²，含重力，传感器系）、`Gyr_X/Y/Z`（rad/s）、`Mag_X/Y/Z`（a.u.）、`VelInc_X/Y/Z`（m/s）、`OriInc_q0–q3`；传感器内部 1 kHz 采样、184 Hz 低通，片上 strap-down 积分（SDI）后以 100 Hz 发送 | MT Manager 用 XKF3-hm 卡尔曼滤波得到的 `FreeAcc_E/N/U`（m/s²，地球系、去重力）和 `Roll/Pitch/Yaw`（deg） |
| Moticon OpenGo 鞋垫（6 个尺码，Android App 03.11.00） | 两只鞋内；IMU 在鞋垫中央（Figure S4，足弓下、足中部） | `LPressure1–16`（N/cm²）、`Linsole:Acc_X/Y/Z`（m/s²，含重力）、`Linsole:Gyr_X/Y/Z`（rad/s）、`LTotalForce`（N）、`LCoP_X/Y`（归一化，$[-0.5, 0.5]$）；右脚同名以 `R` 开头 | 无（加速度、角速度已由作者从 g、deg/s 换算成 m/s²、rad/s，个别 take 例外，见下） |
| ProtoKinetics Zeno 压力步道（PKMAS 6.00c3） | 地面，长 4.88 m、宽 0.61 m（16 × 2 ft），格子 1.27 cm，16 级激活 | `Walkway_X/Y`、`WalkwayPressureLevel`、`WalkwayFoot`：每帧所有激活格的坐标、等级和脚别，以 `\|` 分隔的字符串 | `L/R Foot Contact`（0/1）、`L/R Foot Pressure`（a.u.）：由人工复核过的脚别标注得到，部分落在步道外的足印标为 `Other`，不计入；`Walkway-derived metrics/` 下有 SelfPace/HurriedPace 的逐任务步态参数汇总（无时间序列） |
| GoPro HERO10 ×2（矢状面、额状面，50 fps） | — | 视频未发布 | `GeneralEvent`、`ClinicalEvent`：逐帧人工标注（重采样到 100 Hz）；FreeWalk 另有 `Location` |
| 受试者信息 | — | `Version 1/PD - Demographic+Clinical - datasetV1.csv`、`CONTROLS - …csv`：年龄、性别、身高（in）、体重（kg）、用药、MDS-UPDRS、H&Y 等 | — |

发布文件把设备放在共同 100 Hz `Time` 网格，原始设备时间戳未发布。审计使用 CSV；MAT 内的 timetable 为 MATLAB 对象，通用读取无法直接还原。

- Xsens 基站由步道 TTL 启动。鞋垫通过 App 手动启停，作者按停止信号和站点标定延迟放置，可能另作逐脚平移或裁剪。名义同网格不等于内容无残余偏移。
- 鞋垫前后补齐和内部缺失为 NaN，须保留缺口。表头随缺失设备删列，不能假定固定列数。部分 take 的鞋垫单位仍为 g 和 deg/s，读取时逐脚识别并换算。
- 总力为 N，鞋垫力有尺度与漂移问题。步道 `Foot Pressure` 是激活格压力等级的汇总，不是牛顿；为零也可能是脚在步道外，不能直接当摆动期。
- Xsens 可能出现超量程错误值及内部空洞，按配置与邻域排除。所有站点的姿态变化与 `OriInc` 的一致性用于检查拼接；同胫骨站点的角速度用于内部时间检查。
- 视频未发布，人工事件标注不能作为精确时间参照。完全缺鞋垫或参考站点的记录按逐流覆盖说明，不补造校正。

## 2. 参照、判定与定性发现

以 Xsens 为参考时钟，步道作为独立验证及间接对照。步道虽然是作者名义主时钟，但只在接触范围内有信息；FreeWalk 覆盖较稀疏，Balance 又常缺少变化，不能取代全程足部参照。

- **足部 IMU**：逐脚比较鞋垫与同脚 `DorsalFoot` 的加速度、角速度模长。先低通向量再取模，减少冲击与削顶整流进通带的影响；通道按参照标准差归一后联合拟合，同一个 IMU 共用一套时间映射，另报 `ncc_channels`。
- **步道校验**：仅使用踩在步道上的接触段。步道作为同一设备，联合双脚拟合一个偏移和速率，以校正后的鞋垫力为中介检查步道与 Xsens；周期搜索范围和无周期时的回退范围由配置限定。该拟合只作诊断，不发布步道校正。逐次通过的滞后帮助判断局部变化。
- **牛顿校核**：双脚总力除以体重，对 `LowerBack_FreeAcc_U + g`。腰部只是质心代理，鞋垫力尺度、软组织运动与低运动量限制解释，只比较波形。
- **共模归因**：左右鞋垫同时出现相近偏移或台阶时，结合步道在鞋垫与 Xsens 时钟上的拟合尝试归因。步道不足、周期模糊或参考异常时报告无法归因，不能仅凭共模断定一侧设备故障。

左右鞋垫有各自偏移，长记录还可能有漂移与断点。质量标记作为提示保留，校正仍发布和应用。`WPD015/FreeWalk` 与 `WPD017s2/SelfPace` 带人工复核标记 **known wrong correction**，作为已知错误矫正的负控制；设备归因尚未确定。

端点标记单独报告拟合可能被截断。不能仅为消除标记而扩宽范围、选择另一周期或移动数据。周期动作可能有多个近似峰，本审计未用起步/停步强行裁决周期歧义。跨 Xsens 基站归属未公开，不做按基站分组的内部同步结论。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_wgpd.yaml`（顶层 `audit: wgpd`）即运行本审计；数据集实现在 `src/audits/wgpd/`（`run.py` 为审计流程）；共享算法见 `src/audit_core/`。

- **估计窗口**：传感器和参照各自排除记录两端的 `edge_s` 滤波边缘，使用独立有效性掩码，不按 `max_shift_s` 预裁；决策评分、质量判定及辅助检查同样不预留搜索半径。参照查询可以越过传感器分段的数值边界，但不得使用记录外端点复制或无效观测。
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`；候选切点还须在两侧各相邻的一个 `breakpoints.min_common_s` 窗口内有至少 `breakpoints.local_support_fraction` 的公共样本覆盖，采样缺口内不提名切点。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。收益曲线先做中心锚定中值滤波（`breakpoints.median_window_s`，默认 0.25 s，按帧率换算为奇数帧窗）；选中切点取滤波后第一段严格相等最大平台的中点，接受检验使用该切点上的未滤波收益。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则该断点无条件删除；共同样本 NCC 更高不能抵消不可辨识的拟合。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；物理运动证据按选定通道原始连续观测及 `correction.motion_thresholds` 计算；`min_active_s` 不足时标记 weak motion；有限单段仍应用，但相邻断点不保留。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：选定通道无法归一化、样本不足或 NCC 无定义时不拟合速率，原因见 `fit_status`。一般保留整帧 NCC 搜索位移，不补造速率。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：先删除相邻段不可计算、weak motion 或 active rate 平台触边的断点，再按台阶与 NCC 损失合并漂移造成的冗余断点，最后以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS、共同样本、质量标记和 merge/misfit 的口径统一见[成对报告指标](../reporting_metrics.md)；参考插值与配置约束见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`wgpd_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats；仓库中的独立 `src/reconstruct.py` 从原始数据应用这些映射（不复制到输出目录）。

速率网格细化、`rate_search` 字段、回退与 `rate refinement undefined` 约定见[速率网格细化](../reference_interpolation.md#速率网格细化)。

辅助步道拟合保留独立的原始 pressure 和鞋垫观测掩码；鞋垫掩码随主映射转移。内部补值只服务于滤波和绘图，不参与归一化、拟合或评分的有效观测计数。逐 pass/window 在每个 lag 的实际有效配对上复核 `pass_min_s`，修正后 reference 查询独立排除滤波边缘。胫段同步也逐 lag 检查两侧边缘、原始有效性及至少 3 秒实际配对；任一侧步道 offset 无法确定时，共模 offset 保持无法归因。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。
