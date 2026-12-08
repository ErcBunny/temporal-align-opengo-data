# 成对报告指标

参考审计共享 `audit_core.reporting` 的报告定义。公式统一不表示不同信号、基线或数据集的 gain 可以直接排名。

每个成对比较只构造一次最终共同支撑。before 和 after 的 NCC，以及适用的残差 RMS，均使用这些相同样本。联合 NCC 要求全部参与通道有效；逐通道 NCC 各自记录配对支撑。NCC 按通道去均值后汇总乘积与能量，RMS 是逐帧差向量范数的均方根。原信号、标准化及插值定义不随报告窗口重新估计。

index 的 RMS reduction 独立切换绝对下降量 `before − after` 与相对下降比例 `1 − after / before`，默认显示百分比。绝对下降量沿用残差 RMS 的单位，负值表示残差增大；零 baseline 的相对下降比例未定义，绝对下降量仍可计算。切换同步更新 RMS 下降列的显示、排序与直方图，不改变 NCC gain、offset anchor 或底层成对报告指标。

## 窗口与有效性

报告不预留搜索半径。`reporting.edge_guard_s` 仅控制各源录制首尾的滤波保护，参考审计统一为 0.2 s。这是经验值，不是自动滤波误差保证。报告排除原始缺失点，不额外扩大内部缺口；原有光学丢失、超量程等质量屏蔽保留。掩码在源记录的原生时钟上构造，再映射到评价网格。

用于处理的填补值不成为观测；缺口和记录外查询不计分。walkway 等保留任务区间。脚对固定传感器样本、改变参考查询位置；Newton 等固定各自验证网格，分别检查所有源在两个放置下的有效性。不同记录范围、offset、rate 或缺口可改变最终覆盖率，因此不承诺跨 take 使用完全相同的时间区间。

## 记录与展示

每个比较声明实际 before 来源、评价时钟、原点、采样率、窗口和保护值，以及候选、before、after、共同帧数。`gap_guard_s` 元数据固定为 0，表示不附加缺口邻域保护；它不是配置项。`support_runs` 是评价网格上的半开索引区间，可恢复具体样本；`support_duration_s` 为共同帧数/采样率，`coverage` 为共同帧数/候选帧数。插值后的帧数不等于独立观测数。

alignment 的 `reporting_summary` 按 take 等权汇总，仅在两侧 NCC 都可计算的共同集合上求中位数，并分别记录 paired、undefined、withheld、excluded、missing 数量。明确人工判错的负控制退出质量汇总及直方图，保留逐条结果；普通质量提示不触发这项排除。before/after 直方图使用同一可计算集合；表格仍可显示单侧有定义的数值。

index 默认显示 ΔNCC，即 after-before，可切换相对增益 `(after-before)/abs(before)`。切换同时更新排序和直方图，与 offset 报告点切换独立。tooltip 和 take 页面说明实际支撑。

空支撑的指标为 null；单帧和零去均值能量的 NCC 为 null，不能当作零相关。单帧的残差 RMS 仍可计算，但不表示有足够证据评价整段对齐。零 baseline NCC 的相对增益为 null，ΔNCC 仍可定义。

## 窗口 NCC delta

NCC delta 使用共享缺样处理：`ncc_delta.max_gap_s` 默认 0.1 s，只插值内部小缺口；
保留原始传感器与参照的有效性掩码，大缺口和缺失端点不填。诊断低通在有效连续段内运行，
无法计算的窗口断线，灰色 shading 标出这些窗口中心的并集，其他有效曲线仍显示。
Force 诊断从原始总力开始；此规则不改变拟合、正式 NCC/RMS、validation 分数或重建。

## 决策与验证

搜索、质量标记、重复文件归属和辅助时间映射使用各自的 decision 评分路径。决策窗口仅排除 `breakpoints.edge_s` 的滤波边缘、原始无效观测和实际不可用的参考查询，不预留 `breakpoints.max_shift_s`；后者仅限定 lag 搜索候选。断点合并和失配复核在两个候选仅排除滤波边缘和实际无效样本的 decision 掩码的交集上评分，详见下文“候选模型选择的共同支持”。各自支持上的评分与共同支持比较均存于 `decision_metrics`。质量标记并非直接对报告 NCC 阈值判断；报告配置不得反向影响估计或决策。

报告窗口改变前后的信号比较须固定输入范围、处理段、缺口填补、姿态初始化、标准化和插值定义。被置 NaN 或切片前的数值在运行内保留；必要时用同一输入和算法重跑，不在裁短的报告片段上重新滤波或运行姿态估计。

HUMAPS ball 是正式契约外的单侧诊断；HGOM crop/jump/cluster、UnderPressure `ncc_officially_aligned_by_part`（`sync_window` / `extrapolated`）及窗口 NCC delta 保留各自诊断定义，不混入正式配对 gain。

## 序列化接口

每个 take 的 `reporting` 是唯一规范位置，映射“比较路径 → 指标”；路径中的字面
`reporting` 段不进入指标键，`channels`、`fits`、`feet`、`validations`、`checks`、`sensors`
等命名空间保留，用来区分同名脚、验证和独立设备拟合。消费者应按指标的 `name`、`role`
及路径选择比较，不能假设各数据集有相同的比较清单。pair 内不重复序列化这些元数据。
`model.metrics` 描述共享评分契约；`model.signal_metrics` 保存信号说明。

`origin_s` 是评价网格索引 0 在 `clock` 所指时钟上的时刻；索引 `i` 对应
`origin_s + i/fps`。`sensor`/`insole` 表示从该传感器记录起点计时，
`reference` 表示从参考记录起点计时；`Xsens`、`QTM`、`native BVH`、`master Physilog`
表示数据集声明的参考时钟。`author-synchronized ForceShoe` 是 Castellaz 复现作者同步后的
固定 100 Hz ForceShoe 时钟。HGOM 的公共网格可在会话内较晚开始，Step2Motion 的 BVH
网格保留同步元数据给出的原点。KEDL 和 UnderPressure 的 `baseline_time_origin_s`
与 `baseline_step_s` 是该评价网格到基线参考时钟的附加线性映射：
`baseline_time_origin_s + i * baseline_step_s`，不是 `origin_s` 的替代值。

正式比较的 `kind=paired`；`role=fit` 表示用于估计的信号对，`role=validation`
表示检查，其中 WGPD walkway 的辅助映射仍有自己的拟合过程。`before_kind` 描述实际基线：
`released`、`author`、`officially_aligned`、`nominal_sync`、`coarse_lag`、
`coarse_start_from_subject_median`，以及 walkway 的具体放置说明。
Castellaz 的 `author_sync` 表示已应用作者首尾延迟及线性漂移，再比较 insole 和 ForceShoe 各自的
残差校正；该基线使用左脚力，validation 不声明独立于初始同步。`clock` 和 `before_kind`
是描述字段，不是穷尽枚举；数据集新增放置须同步更新其审计说明。`window_kind` 为
`recording`、`task intervals` 或 `walkway passes`；recording 可以是多流共同网格，
不承诺等于任一原始文件的全部帧。`status` 为 `ok`、`no common samples`、
`insufficient samples`、`constant signal` 或 `nonfinite score`。
`signal units` 是低层 API 未指定物理单位时的合法默认；数据集发布使用具体物理单位。

`paired_metrics()` 不构造原生保护，默认声明 `edge_guard_s=0`；上层 helper 默认使用配置值，
调用者提供的预构建支撑必须已包含对应的原生录制保护。不能从最终支撑反推经验 guard：
任务窗、质量屏蔽和插值也会排除边缘帧。逐通道各自记录支撑，但 HGOM/WGPD 的输入
已施加联合观测约束时，各通道的支撑可以相同，不通过报告层放松原有约束。

`decision_metrics.ncc` 对单个比较为 `[before, after]`，Newton 等成组检查为
`{reference: [before, after]}`。UnderPressure 的候选分段分数另存于 `ncc_candidates`。
HUMAPS `ball_ncc` 是仅排除滤波边缘的评分窗上的单侧诊断，不属于
`reporting`，不参与 `reporting_summary`。summary 只统计 `kind=paired`。

`support_runs` 保留可直接重建掩码的半开区间列表，不以计数或摘要替代；JSON 中区间紧凑输出。
改变样本支撑或字段含义、删除字段或更换支撑编码时，须同步更新重建脚本、消费者与测试；
文案和不改变字段语义的序列化空白调整不需要改动。录制首尾经验保护不保证消除全部滤波误差；内部缺口邻域的
滤波瞬态仍可能进入评分，当前不额外扩大内部缺口。

## 候选模型选择的共同支持

分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则该断点在可辨识性门槛中无条件删除；共同样本 NCC 更高不能抵消不可辨识的拟合。该否决不改变有限单段的应用，只决定断点边界是否保留。
merge/misfit 比较两个候选仅排除滤波边缘和实际无效样本的 decision 掩码的交集，并排除 sensor 和两侧参照的非有限值。两个 NCC 在同一组 sensor 帧上逐通道去均值后计算；候选本身的估计样本、优化过程和阈值不变，不借用 reporting 的边缘保护。共同样本至少为 `max(2, ceil(breakpoints.min_common_s * fps))` 帧；不足或任一 NCC 未定义时，保留当前模型，跳过本次合并或整段替换。

每对信号的 `decision_metrics` 中，`selection_comparisons` 记录原各自支持上的 NCC、共同支持上的两个 NCC、候选样本数、共同样本数、最小样本数、状态和实际决定。
重新接受的候选另记 `stage: reaccept`，包含候选时间、对侧已确认断点时间、residual removed 和两侧移位；其后的 misfit 记录标记 `forced`，表示规则拒绝但由对侧证据保留。`support_runs` 是该 sensor 评价网格的半开帧区间，配合 `n_frames` 和 `fps` 可还原共同样本身份；网格索引加 `native_frame_origin` 得到原始 sensor 帧索引，用于 UnderPressure 的前后扩展网格。质量阈值继续使用选中模型自己的 decision 评分；公开的前后 NCC/RMS 仍使用独立的 paired reporting 支持。

质量字段不使用 `quality.shift_edge_s` 或 `offset near search edge`：绝对 offset 不能表示继承中心附近的实际搜索边界。`offset at grid end` 标记实际精搜 offset 平台达到边界的情况。WGPD 的 walkway 搜索范围独立配置，粗搜逐 lag 检查真实有效配对，不按最大 lag 预裁 passes；设备归因检查拟合状态及实际 offset 平台边界。
