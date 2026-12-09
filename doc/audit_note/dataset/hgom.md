# Grouvel 2023（hgom）

原始实测 IMU acc（包括鞋垫及实测参照）默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（传感器系逐轴滤波后取模）；均保留重力。已是世界系或位置求导的信号保留原坐标，角速度在局部系滤波后取模。
配置、依赖和发布字段见[实测 IMU 加速度信号选择](../insole_acc_signals.md)。

来源：Grouvel et al. 2023，Scientific Data，DOI 10.1038/s41597-023-02077-3。数据集为 Yareta 的 “Human gait and other movements – markers / inertial sensors / pressure insoles / force plates”（DOI 10.26037/yareta:xkxgaw6ewjdhfntdhtj7upepxy），公开下载，CC BY 4.0。`DATA_DIR` 为包含 `PXX_S01/RAW_DATA/` 的解压根目录。数据说明为随数据发布的 Supplementary File；作者 Matlab 预处理代码在 `gitlab.unige.ch/KLab`，同步脚本未发布。

## 1. 传感器、字段与读取

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Qualisys（12 台 Oqus 7+，100 Hz） | 69 个 marker：CGM 1.0 下肢 + Plug-in Gait 上肢 + `L/RFMH`，以及 8 个 Physilog 各一个 4-marker cluster（`TR1–4`、`SA1–4`、`L/RT1–4`、`L/RS1–4`、`L/RF1–4`） | 未发布（`.qtm` 工程不在数据集中） | `RAW_DATA/*.c3d`：marker 轨迹（mm，已补缺，`PROCESSING` 组记有补缺方法 `intercor`）、8 个虚拟点（`L/RHJC`、`L/RKJC`、`L/RAJC`、`SACR`、`midASIS`）；多数录制已裁剪（见下） |
| AMTI Accugait 测力台 ×3（1000 Hz） | 10 m 走道中段 | — | c3d analog：`Fx/Fy/Fz/Mx/My/Mz 1–3`（N、N·mm），作者做过调零，与 marker 一起裁剪 |
| GaitUp Physilog 6S ×8（256 Hz） | 躯干（`TR`）、骨盆/骶部（`SA`）、左右大腿（`LT/RT`）、小腿（`LS/RS`）、足背（`LF/RF`），各装在 marker cluster 上、绑带固定 | `*_<site>_Inertial_sensor.BIN`：加速度（±16 g）、角速度（±2000 deg/s）、磁场、气压；文件头含起始时刻；slave 的文件里有与 master 的无线同步记录 | 无 |
| Moticon OpenGo 鞋垫（Insole3，100 Hz） | 两只凉鞋内（受试者光脚穿凉鞋） | `*_Sensor_insoles.go`（Moticon 的 HDF5）：每脚 `start_time`（Unix ms）和逐样本 `time`（ms）、16 格压力（N/cm²）、`acceleration`（g，含重力）、`angular`（deg/s）、`total_force`（N）、CoP | `*_Sensor_insoles.txt`：OpenGo 文本导出（不用于读取鞋垫时间轴） |
| 作者同步 | — | — | `SYNC_DATA/*.csv`：每个 trial 一个，marker、Physilog、鞋垫列放在 c3d 帧上（不作为对齐基准） |
| 受试者与任务 | — | 三个 Excel：人体测量、各 session 的 master Physilog（`Method[Master]`）、任务清单与备注 | — |

使用 `RAW_DATA` 的连续可穿戴录制和 c3d，不把 `SYNC_DATA` 当作对齐基准。P01 没有鞋垫，P05 的 LT Physilog 文件缺失；数据集纳入与每条流可否校正分开记录。

- `.go` 为 HDF5，每脚有独立 `start_time`（Unix ms）和逐样本 `time`（相对 ms）。时间步长不完全均匀且有缺口，不能按文本导出的行号代替该时钟。鞋垫放到 100 Hz 自身网格，每帧只取半帧内最近样本；无样本的帧不参与拟合和指标。
- `.BIN` 按 `data.load_physilog()` 解码：512 字节头，之后为带类型与 tick 的记录。使用标称标定量纲，未解析的个体标定限制幅值解释。512 Hz tick 计数用于时间，传感器以 256 Hz 输出；slave 的无线同步记录连接自身与 master tick。
- master 由随数据的 Excel `Method[Master]` 给出。每个 slave 对 master 拟合一条直线；master 文件头只给粗略墙钟起点，不作为精确同步证据。
- c3d 的 QTM 起点是裁剪前墙钟；已裁剪录制没有可靠的原始起始帧。marker、测力台随裁剪一起截取。`SYNC_DATA` 的可穿戴映射存在时间压缩，不能直接据此建立逐帧对应。
- 压力为 N/cm²、总力为 N、鞋垫加速度为 g（含重力）、角速度为 deg/s。传感器削顶及 `smoothing.clip_margin_s` 邻域不参与比较。

## 2. 时钟关系与证据边界

以 QTM 为时间基准。每只鞋垫先按 IMU 的加速度和角速度模长对同脚 Physilog 拟合；每只鞋垫各自一个时钟。各侧分别排除自身录制滤波边缘，包括 Physilog 在 master 时钟上的记录起止。

master 对 QTM 的直线由未裁剪录制提供锚点：杆敲击使用杆 marker 与 master 加速度，普通 trial 使用 cluster 与对应 Physilog。每条锚点保留 NCC 曲线，联合搜索会话直线。只有有限锚点的会话无法独立检验速率；缺少足够锚点时使用配置定义的先验，并明确标记。

逐 trial 展示的足部 OMC frame 原点为 TOE，`x = normalize(TOE − AJC)`；
y 是 HEE/AJC/TOE 平面法向，取 `y = normalize(x × (HEE − AJC))`，
`z = x × y` 朝脚背外侧（自然站立时向上），组成右手坐标系；FMH 仅用于确定法向正负，不改变 HEE/AJC/TOE 平面。
加速度参考点为 `P = TOE + R @ omc.foot_offset_m`，R 的列为 x/y/z；
默认偏移 `[-0.035, 0, -0.035] m`，与 WHIP、STEP2MOTION、HUMAPS 的固定局部偏移公式一致。
角速度来自此 frame 的旋转。三角形三个内角正弦的最小值须达到 `omc.foot_min_triangle_sine`（默认 0.05，适用于 HEE/AJC/TOE 的较瘦三角形，同时作为脚背方向投票的绝对余弦下限），相邻旋转不得超过 `omc.foot_max_angular_speed_rad_s`（默认 60 rad/s）；法向正负沿时间连续展开，FMH 的归一化脚背方向以区间中位数投票确定整体正负，缺失或方向模糊的 FMH 不投票；超过 dropout margin 的姿态缺口开始新投票区间。FMH 不逐帧改变法向正负。不可靠姿态、缺点、全零及其 `omc.dropout_margin_s` 邻域排除，插值只用于处理。足部去异常采用旋转等变的向量几何中位数；杆与 cluster 的去异常路径保持原定义。
力台归属仍用 HEE/TOE/FMH 中心。鞋垫时钟拟合使用同脚 Physilog，cluster 锚点也保留原定义。
执行配置使用 `omc.foot_offset_m`（三个有限米坐标，各在 `[-0.25, 0.25]`）；
alignment 的 `model.omc_point` 描述该 frame 与参考点，已保存的时间映射可独立重建。

裁剪起始帧按 cluster 与 Physilog 的内容搜索；清楚且各 cluster 一致时记为 found，否则保留 most likely 和歧义说明。周期步行或跑步可能相差一个周期，短录制尤其不确定。没有 cluster 的纵跳以测力台竖直力对鞋垫总力放置；未裁剪纵跳只检验会话直线，不参与其拟合。牛顿校核使用骶部 Physilog 与双脚总力，只作验证。

### 定性发现与局限

鞋垫与足部 Physilog 经时间校正后通常能较好对应；稳定漂移可能使常量位移的断点搜索提名多段，需通过分段复核判断。逐 trial 的 cluster 指标复用拟合信号，不是独立验证；牛顿校核较间接且波形相关偏弱。

QTM 跨录制墙钟与录制内相机帧钟并非同一时钟，墙钟调整可能影响会话直线；锚点可疑时不能仅据此确认原因。只有有限锚点的会话，其速率依赖先验。锚点超出鞋垫覆盖且没有 cluster 时不强行放置。取得未裁剪 c3d 或作者裁剪起始帧仍是验证内容匹配的直接办法。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_hgom.yaml`（顶层 `audit: hgom`）即运行本审计；数据集实现在 `src/audits/hgom/`（`run.py` 为审计流程）；共享算法见 `src/audit_core/`。

- **估计窗口**：传感器和参照各自排除记录两端的 `edge_s` 滤波边缘，使用独立有效性掩码，不按 `max_shift_s` 预裁；决策评分、质量判定及辅助检查同样不预留搜索半径。参照查询可以越过传感器分段的数值边界，但不得使用记录外端点复制或无效观测。
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`；候选切点还须在两侧各相邻的一个 `breakpoints.min_common_s` 窗口内有至少 `breakpoints.local_support_fraction` 的公共样本覆盖，采样缺口内不提名切点。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。收益曲线先做中心锚定中值滤波（`breakpoints.median_window_s`，默认 0.25 s，按帧率换算为奇数帧窗）；选中切点取滤波后第一段严格相等最大平台的中点，接受检验使用该切点上的未滤波收益。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则该断点无条件删除；共同样本 NCC 更高不能抵消不可辨识的拟合。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；物理运动证据按选定通道原始连续观测及 `correction.motion_thresholds` 计算；`min_active_s` 不足时标记 weak motion；有限单段仍应用，但相邻断点不保留。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：选定通道无法归一化、样本不足或 NCC 无定义时不拟合速率，原因见 `fit_status`。一般保留整帧 NCC 搜索位移，不补造速率。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：先删除相邻段不可计算、weak motion 或 active rate 平台触边的断点，再按台阶与 NCC 损失合并漂移造成的冗余断点，最后以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS、共同样本、质量标记和 merge/misfit 的口径统一见[成对报告指标](../reporting_metrics.md)；参考插值与配置约束见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`hgom_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats；仓库中的独立 `src/reconstruct.py` 从原始数据应用这些映射（不复制到输出目录）。

速率网格细化、`rate_search` 字段、回退与 `rate refinement undefined` 约定见[速率网格细化](../reference_interpolation.md#速率网格细化)。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。
