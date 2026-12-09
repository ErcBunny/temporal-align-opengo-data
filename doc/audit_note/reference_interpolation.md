# 参考信号的直接三次样条求值

参考式审计的 offset/rate 粗搜、精搜与 NCC peak margin 使用 `audit_core.reference`。
每个由有限参考值和调用方提供的拟合 `ref_use` 掩码确定的有效区间，单独构建
not-a-knot 三次样条，并预计算原始帧区间上的系数。
查询时间为 q、所在区间左端时间为 tₖ 时，令 h = q − tₖ，直接计算：

```text
S(q) = ((aₖ h + bₖ) h + cₖ) h + dₖ
```

拟合与 peak margin 在 NumPy、本地 CUDA 和共享 CUDA 上，对相同输入和拟合参考掩码使用相同系数，
以 float64 直接求值。CUDA 使用 Horner 法，关闭乘加融合以控制设备间舍入差异；
重复的 CPU 评分查询使用 SciPy 的编译式分段多项式求值器，避免逐候选的 NumPy 系数收集开销。
CPU 的工作副本独立于原始参考，不传给 GPU；连续区间端点外不外推，孤立观测只支持自身时间。
CUDA 用保留的原始帧时间比较查询位置，修正 q × fps 舍入造成的区间归属错误，
并将固定支撑 NCC 的最终归约与归一化合并。
搜索直接在原生网格上求值；执行配置不接受 `correction.reference_upsample`。
alignment 中的 `settings.correction.reference_upsample` 只作估计元数据保留，独立重建使用保存的时间映射。

## 原始参考与评分有效性

原始非有限数据和 `ref_use` 指定的无效观测不成为样条节点。不同有效区间互不连接；
两个点形成线性段，三个点使用 SciPy 的 not-a-knot 短记录约定，单点只支持自身时间。
缺口和录制范围外的查询返回 NaN，不复制端点、不外推。
原始帧及紧邻它的浮点时间按实际原始帧时间定位，避免 q × fps 舍入造成区间归属错误。

构造掩码只包含原始有限观测及该参考源声明的质量限制。录制边缘与查询准入另存为掩码，
不改变任何已构造的样条系数。参考保留原生帧率、时钟原点及仿射时钟变换；
HUMAPS、KEDL、HGOM、UnderPressure、STEP2MOTION 均直接查询原生参考。
Castellaz 在作者同步固定的 100 Hz MVN 网格上直接查询，鞋垫与 ForceShoe 两套 pair 共用同一参考。
断点整帧提案可以读取显式传感器网格视图；精搜、候选比较、peak margin 和报告不在该视图上再次建样条。
精搜冻结整个搜索盒子共同有效的传感器样本；扩大盒子重新选样并重算全盒。

## 观测、归一化与决策

每个选定通道保留独立的原始观测与质量掩码。补值、端点保持、插入的时间行和搜索 padding
只服务处理，不增加观测。世界系鞋垫加速度需要原始 acc 与 gyro，鞋垫系加速度只需要 acc，角速度只需要 gyro；力缺失不排除有效 IMU。
搜索前在各自原生观测上冻结 mean、std、count 和连续观测区间，按同一变换计算所有候选。
用户选中的任一通道全缺失或精确零方差时，记录 `cannot_normalize` 并保留进入阶段的映射。
多通道归一化的单位尺度来自声明的参考通道；单一加速度与向量同单位比较保留原始物理尺度。

决策窗口只由传感器本身决定。参考是否可用，按每个候选的实际查询时间确定；
分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则删除该断点，不进入后续比较。
merge/misfit 使用剩余断点两个候选的共同样本，无法比较时保留当前候选。
合并或整段回退时，进入精搜的 shift 由该区间内 sensor 与 reference 的整数 lag NCC 重搜得到，不用相邻分段的拟合线外推。
互补成对成员（两只脚）都完成选择后，若某成员已确认的断点在另一成员 ±`breakpoints.reaccept_window_s` 内没有已确认断点，
则在该窗口内重新接受另一成员 residual removed 最大的被拒候选；已确认断点即证据，因此不重跑 merge、可辨识性与 misfit 闸门，
misfit 结果仍记录但不能删除该断点。
报告采用 before/after 共同原始观测与独立录制边缘，主配对和逐通道查询来自同一原生参考系数，
见[成对报告指标](reporting_metrics.md)。

物理运动证据在选中通道的原始连续观测上计算，acc 使用 m/s²、角速度使用 rad/s，
阈值由 `correction.motion_thresholds` 声明。有限但运动弱、平台宽或边界峰的单段拟合继续应用并报告不确定性；相邻断点另按可辨识性门槛处理。
样本不足或 NCC 无定义时保留进入该阶段的映射：精搜失败保留整帧粗位移；粗搜也无法计算时保留原放置。
UnderPressure 保留作者仿射映射的斜率，各段不借用邻段参数；HGOM 保留 Physilog 与 OMC 的矫正链。

向量步长 Hampel 默认使用旋转不变的几何中位数；`omc.vector_hampel: coordinate` 为具名模式。
传感器端经验匹配核按参考原生帧步长计算。带宽、阶数、pass 数按下文的共同参数与参考生成方式确定；
有来源依据的饱和和几何质量规则保留，alignment 的 `model.preprocessing.parameter_policy` 记录生效值、例外理由与源策略。

## 速率网格细化

速率网格按 `correction.rate_refinement` 自适应细化：选中峰的平台内不足配置的连续格点数时，
保留所有近优速率候选及两侧各一行余量，局部将步长减半。原精搜盒冻结的共同样本保持不变，
已有格点复用，只计算新增中点；offset 步长保持配置值。达到格点目标或下一次减半将低于
最小步长时停止。`rate_search` 保存实际步长、细化次数、平台格点数、停止原因与原支撑盒边界；
达到步长限制仍采样不足时标记 `rate grid unresolved`，不保存峰椭圆。平台跨度是局部 NCC 诊断，不是统计置信区间；
细化不能排除初始网格未采到的其他峰。

最小步长限制的是下一次减半，可能阻止第一次细化；显式关闭应使用 `enabled: false`。
`resolved` 只表示平台采样密度足够，速率全局边界仍单独检查。新增中点 NCC 未定义时保留
最近一级有限网格；亚网格评分未定义时使用已评过分的最佳联合 rate／offset 格点；初始共同样本网格
只有部分格点未定义时保留其中最佳有限格点。
这些回退不更换冻结样本，保留有效段，在 `rate_search.failures` 记录阶段、尝试步长、
未定义格点数及原因，并标记 `rate refinement undefined`、不保存峰椭圆。
粗搜 NCC 或初始共同样本网格全部无效时仍没有可保留的细搜拟合。

## 配置约束

执行配置不接受 `correction.reference_upsample`；严格配置加载器会拒绝包含该键的配置并终止。
alignment 的 `settings.correction.reference_upsample` 只作估计元数据保留，独立重建不读取它来重新拟合。

## 输出与验证

alignment 的 `model.reference_interpolation` 记录上述求值约定。
它不改变逐段 offset/rate 字段、原始帧网格或独立重建的线性重采样规则。
WearGait-PD 的 walkway lag 诊断也直接查询该参考，使用相同的样条求值方式。

`test_reference.py` 以独立 SciPy 查询与 NCC 为对照，检查原始帧、亚帧、缺口、
孤立点、短记录、端点、浮点邻点、独立查询掩码和 CPU／本地 CUDA／共享 CUDA。
correction、peak margin、候选比较和重建测试分别检查各自契约。

## 左右脚与独立重建

Learned L/R 审计共享时间网格修复、模型输入与 checkpoint/normalization/heads 校验、
推理短窗口政策，以及训练输入是否随模型包保存的说明。这些审计均默认启用 400 ms short sweep。
Learned L/R 审计的 alignment 使用 `grid_version: 2`。GaitVibe/Wipperman 始终按时间列补回整行缺失；
ImbalanSense 在 `grid_version: 2` 时这样重建，未带版本的 ImbalanSense alignment 仍按导出行的行号平移。
训练保存实际使用的语料表和数组，校准读取模型包中的保存输入。模型包可以不含训练数组；此时已有权重、归一化及分类头保留用于推理，新建语料不能替代其校准输入。

重建逐段使用原始有限观测：孤立点仅保留准确时间，不跨缺失或断点插值；重叠位置由后段拥有，包括后段的缺失值。
L/R alignment 明确保存每列 `column_kinds`：采样值、随流移动的离散事件码、随流变换的事件时间值（秒）或全局标注。
[OpenGo 官方手册](https://moticon.com/documentation/opengo-software-documentation) 的 Calculated Events 将 gait report 的 steps 定义为自动检测事件，事件值无量纲。带类型的 alignment 将 `left steps[]`、`right steps[]` 标为所属脚的事件码，按准确行号平移且不插值；真正的事件时间值还会施加秒单位的时间矫正。未带类型的 alignment 按行号重建。

L/R 缺样与候选比较：允许的内部短缺口插补后，左右脚分别保留不可用掩码；一脚缺样不替换另一脚的真实值。在默认 `selection_mode: simple` 下，先过滤掉 `±common_support_radius_ms` 邻域内无共同可用窗口的无效 0/head/tail 锚点，再在剩余所有候选平移的共同支撑窗口上（在 `min_window` 至 `window_samples` 间取最大可行窗长，而非折半缩窗）统一评分并取最优；在 `selection_mode: legacy` 下，粗搜每个 shift 独立选择自己的有效窗口、窗口长度与活动资格，只有初始、扩展和救援的具体候选接受判断才在必要的共同窗口上重算双方。

宽 sweep 为独立诊断，不约束粗搜。无效窗口/shift 单元留空，整条图的窗口数可以随 shift 变化。冻结分类头的特征只取实际读取的小范围内共同有效的同一批窗口；不足则概率留空。CSV 报告真实特征窗口数，selection 字段另报选择支持；完整 starts、窗口长度、逐 shift 分数和比较记录随 release 的 `<dataset>_selection.json` 发布，alignment 引用同包文件。模型权重、norm 与分类头均保持冻结。

## 共同参数与有理由的处理差异

参考审计按原生参考采样率选分析带宽：不高于 30 Hz 时 5 Hz，其余为 7 Hz，
均为四阶 Butterworth 零相位 `filtfilt`。一次处理指一次 `filtfilt`（内部含正反向）。
向量先逐轴滤波，再取模。HGOM 鞋垫对 Physilog、WGPD 鞋垫对 Xsens 都是测量信号对，
两侧各低通一次，无导数匹配核；HGOM 的 Physilog 对 OMC 阶段仍按位置求导参考匹配。

所有位置求导参考，包括 UnderPressure 和 Castellaz，acc 每次求导前低通，共两次；角速度低通一次。
传感器端重复对应次数的低通和经验 `[1,4,1]/6` 匹配核。核间距使用原生参考帧步长，
不会因传感器重采样改变；它是平滑近似，不是中心差分的精确传递函数。
光学/BVH 路径使用旋转不变 Hampel，4σ，半窗口 0.04 秒且不少于两帧；
测量 IMU 和 UnderPressure 的惯性解算参考不套用光学异常步替换。
Castellaz 的 MVN 模型位置使用更宽的 Hampel 半窗口以去除模型跟踪跳变；该例外与数值随 alignment 的 `model.preprocessing.parameter_policy` 发布。

估计与报告各自在原生时钟上保护记录首尾 0.2 秒。光学/BVH 足部姿态缺失保护为 0.3 秒。
各 foot/site 的 rate 网格统一为 ±10000 ppm，粗步长 100、细步长 5 ppm；
已有稀疏平台细化继续启用，下限 0.5 ppm。offset 网格统一为 ±50 ms，粗步长 4、细步长 0.5 ms。
断点 lag 半径统一为 0.5 秒；WGPD 为 2 秒，以覆盖个别记录超出常规范围的发布偏移。
Castellaz 的作者同步已去除主要系统漂移，其 rate 网格、拟合带宽和验证带宽按残余误差收窄；例外理由随 alignment 发布。
WPD 的人工负控制不作为扩大范围的依据。

保留的来源差异包括 HGOM HEE/AJC/TOE 与 KEDL LM/1MT/5MT 的不同三角形条件阈值、
KEDL 传感器四元数缺失的 0.05 秒保护，以及 WGPD TTL/步幅约束的步道验证范围。
它们各自处理不同几何或验证任务，理由随 alignment 的 `model.preprocessing.parameter_policy` 和索引说明发布。
配置仍可显式调整；发布文件记录生效值，默认配置测试检查共同规则及例外。

断点位置另外记录固定相邻仿射线下的 NCC 平台。所有候选断点使用两条线均能查询到原生参考的同一组
原始样本，不重新拟合参数。NCC 与最佳值相差不超过 `correction.rate_plateau_tolerance` 的位置按连续区间列出。
这是位置敏感性诊断，不是统计置信区间，也不产生质量标记或影响模型选择；断点位置由 residual removed
搜索与后续固定映射决定。诊断的帧号加 `frame_origin` 得到原生传感器帧号，除以 `fps` 得到该传感器时钟上的秒数。

人工明确的 known-wrong 负控制不能进入后续正样本语料，即使其 NCC 很高；其他质量标记仍按既有配置处理。

### 验证诊断与数据源质量处理

拟合用 5/7 Hz 与验证诊断用 5/10 Hz 分属两个共同政策。后者在原生参考 ≤30 Hz 时为 5 Hz，
其余为 10 Hz，均四阶零相位，用于 Newton、跑台、walkway 及窗口 NCC 的波形校核，保留较多接触力谐波；
它不选择鞋垫的矫正映射。HGOM 有 Newton 校核，但未提供窗口 ncc_delta，元数据明确记为不可用。

Hampel 的 0.04 s 是配置半窗，实际半窗为 max(2, round(0.04×fps)) 帧；
25/30 Hz 分别是 0.08/0.0667 s，120 Hz 为 5 帧。生效帧数和时长均随发布记录。
HUMAPS 的 QTM loader 另按零坐标、绝对米制跳变和坐标中位轨迹识别原始关节失踪，
这一源质量掩码与求导时的旋转等变 Hampel 分开记录。UnderPressure 采用惯性动捕位置，
没有光学标记交换，省略标记去毛刺，但使用同一位置求导及角速度实现；加速度固定为二阶求导。
PRISM 发布的站点加速度已在世界系，保留其坐标，不再做第二次姿态旋转。

配置节名和保存的时钟字段保留各自数据源含义；有效数值、排除范围与诊断随 alignment 和页面保存。L/R 配置的 refinement 默认值由共同政策测试约束。
共享 evaluator、候选比较和结果投影保持一致；数据集编排保留各自起始映射与依赖关系。

### 共同拟合入口

参考审计的鞋垫／参考对及适用的站点对统一经过共享拟合入口：WHIP 与 Step2Motion 使用 `pipeline.fit_sensor_pair`（内部调用 `pipeline.fit_pair`），其余参考审计直接调用 `pipeline.fit_pair`。该入口依次执行断点提议、逐候选拟合、漂移合并、可辨识性筛选及最终候选比较。粗搜索的每个候选继续使用自己的有效样本；共同支持只用于具体最终映射的比较。普通足部指标统一通过 `pipeline.pair_result` 生成。

数据集适配层保留时钟与源格式的处理：HGOM 的鞋垫→Physilog 与 master→QTM 两阶段关系、KEDL 的作者起点与 suit 时钟聚合、UnderPressure 的作者仿射映射及扩展帧轴、Castellaz 的作者一基裁剪与线性漂移、WGPD 的独立步道验证。HGOM master→QTM 依赖杆撞击锚点，继续使用专用估计器。UnderPressure 的位置求导与角速度调用共享 `sigproc` 算法，局部函数只传入参考类型对应的参数；惯性重建位置不应用光学标记跳点处理。配置中 `omc`、`xsens`、`smoothing` 表示不同物理源，实际滤波与拟合使用共享实现。
