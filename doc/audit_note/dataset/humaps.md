# HUMAPS-4D

页面 staging 默认位于仓库的 `scratch/humaps-pages/`。源码只读时，可通过
`AUDIT_SCRATCH_DIR=SCRATCH_DIR` 显式指定可写的 scratch 根目录；相对路径按仓库根解析。
此目录只用于临时工作，不能位于发布输出目录或 `audit_ws` 内，也不会自动回退到这些位置。

鞋垫 acc 默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（鞋垫系逐轴滤波后取模）；均保留重力，角速度和参照端处理不变。
配置、依赖和发布字段见[鞋垫加速度信号选择](../insole_acc_signals.md)。

来源：Dabrowski et al. 2026，CVPR，[项目网站](https://humaps4d.wp.imt.fr/)。签署数据使用协议并经人工审核后下载，仅限非商业科研与教学，无数据集 DOI。`DATA_DIR` 为包含 `Pressure/`、`IMU/`、`Motion_Capture/` 和 `Measures/` 的解压根目录；设备位置参考随数据发布的 `Informations/Sensors.png`。

NCC delta 使用共享缺样处理：`ncc_delta.max_gap_s` 默认 0.1 s，只插值内部小缺口；
保留原始传感器与参照的有效性掩码，大缺口和缺失端点不填。诊断低通在有效连续段内运行，
无法计算的窗口断线，灰色 shading 标出这些窗口中心的并集，其他有效曲线仍显示。
Force 诊断从原始总力开始；此规则不改变拟合、正式 NCC/RMS、validation 分数或重建。

## 1. 传感器、字段与读取

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Delsys Trigno 无线系统（16 电极，每电极含 EMG 与 IMU） | 上臂（`Arm_L/R`）、前臂（`Forearm_L/R`）、大腿前/外/后（`Thigh-Front/Outward/Back_L/R`）、小腿外/内/后（`Leg-Outward/Inward/Back_L/R`） | `EMG/S*/Sequence_*/emg.csv`：`EMG TIME`（s）+ 16 通道 EMG（mV），1259.287 Hz；`IMU/S*/Sequence_*/imu.csv`：`ACC_GYRO TIME`（s）+ 每传感器 `ACC X/Y/Z`（g，含重力）、`GYRO X/Y/Z`（deg/s），148.148 Hz | 未发布 |
| Moticon OpenGo 鞋垫 | 两只鞋内（IMU 在前足，`Sensors.png`） | `Pressure/S*/Sequence_*/insoles.csv`：`Time`（10 ms 网格，部分 take 丢样）+ 每脚 16 格 `pressure`（N/cm²）、`acceleration X/Y/Z`（g，含重力）、`angular X/Y/Z`（dps）、`total force[N]`、`center of pressure X/Y`（比例，±0.5） | 未发布（论文中的按步/按体重归一化是分析时做的） |
| Qualisys（11 台 Miqus M3：3 RGB+IR、8 IR） | 全身动捕（贴 marker 的动捕服；marker 未发布） | `Motion_Capture/Landmarks/S*/Sequence_*/skeleton_landmarks.csv`：24 个关节的 XYZ（mm）；`Motion_Capture/Skeleton/S*/Sequence_*/skeleton.csv`：同样位置 + 各关节四元数 | 无 |
| 事件与语义 | — | `Events/classif.csv`：动作名、类号、起止帧/时间戳；`Semantic_Description/Atomic/S*/Sequence_*/description.json`：动作级 + 阶段级描述 | — |
| 受试者信息 | — | `Measures/S*/measures.txt`：年龄、性别、体重（kg）、身高（m）、左右大腿/小腿/足跟/足长（cm） | — |
| 视频与临床 | — | 视频只覆盖 S01：`Videos/S01/`；`Informations/camera_intrinsics`、`camera_extrinsics`、`Semantic_Description/Clinical` 为空 | — |

- 鞋垫 `Time` 按 10 ms 网格恢复帧号，缺失行不合拢；只为滤波桥接缺口，缺失帧不参与拟合和指标。每脚独立对齐，共用时间列不保证内容同步。
- Delsys `ACC_GYRO TIME` 是均匀采样轴，可能有非零首值；审计从各流首样本起算，首值保存为 `time_column_start_s`。骨架以 `(Frame−1)/120` 为时间，位置为 mm，Z 向上。`skeleton.csv` 为制表符分隔，其他表使用各自分隔符，读取时处理列名前导空格。
- `Landmarks` 和 `Skeleton` 发布的是关节位置，没有原始 marker。丢跟踪关节写成零坐标，另有毛刺与跳变；插值仅供滤波，各受影响配对按所用关节排除坏帧及 `omc.dropout_margin_s` 邻域。参照记录自身起止也排除滤波边缘。
- 总力主要遵循整牛顿量化、压力遵循原生量化，部分帧可能经过插值。加速度含重力；鞋垫与 Delsys 的削顶影响大幅动作比较。鞋垫总力存在尺度和漂移问题，牛顿校核只解释波形，不作绝对载荷标定。
- `Pressure/S06/Sequence_01/insoles.csv` 是 Sequence_02 的副本，内容与后者骨架相符。前者的双脚及牛顿结果扣留，其他模态照其自身数据处理；文件归属规则及 `withheld` 随发布物报告。
- 视频、相机参数及临床描述的覆盖不足，不做逐 take 视频校验。事件表和语义描述可辅助定位动作，不能替代独立时间参照。

## 2. 参照、配对与定性发现

以 Qualisys 光学动捕为时间基准。没有测力台、压力步道或其他独立力参照。

- **鞋垫**：每脚用加速度模长和角速度模长对光学足部。与 Step2Motion、WHIP 共用三点右手足坐标系：`x = unit(ToeBase − Foot)`，`y = unit((Leg − Foot) × x)`，`z = x × y`，`R = [x y z]`。加速度参照点为 `P = ToeBase + R @ omc.foot_offset_m`，默认 `[-0.035, 0, -0.035]` 米；它是固定安装点近似。参考角速度继续使用发布的 Foot 四元数及原有求导、滤波。站立俯角 `foot_sole_pitch_deg` 仅用于诊断和质量标记，不改变参考点。两侧平滑匹配，减少求导带宽差异。

执行配置用 `omc.foot_offset_m` 替代旧的 `methods.foot_sole_offset_m`；旧配置需删除后者并添加三维偏移。`methods.still_*` 保留为站立俯角诊断参数，已有 alignment 的时间映射仍可直接重建。
三个偏移分量必须有限且分别位于 `[-0.25, 0.25]` 米内，以防把毫米数值误填为米。
- **Delsys**：默认检查 `Arm_Left`，用加速度模长对上臂中点的光学参照，位置由 `methods.site_point` 设置。电极与骨轴点可能有软组织与安装偏心差异；未逐个检查的传感器及 EMG 只在 coverage 中说明同系统关系，不当作逐流已验证。
- **牛顿校核**：每脚力按该脚校正移动后求和，对 de Leva 节段法质心和 `Hips` 的 `g + a_z`，只作验证。质心基于关节及群体参数近似；坐、平衡等动作信号弱。

鞋垫的内容时刻可明显偏离光学，Delsys 与光学通常更接近；左右鞋垫也有各自偏移，不能共用校正。触发链的名义起停不等于采样内容同时；校正后的流首末样本与光学端点的关系随逐记录页面报告。Moticon 文档说明开始与停止命令延迟可能不同，这可解释部分现象，但不能据此唯一确定原因。

骨架足部姿态异常或从未站平时参照可能偏差，相关质量标记保留。多数有效配对校正后相关良好，个别 take 相对较弱，需结合参照质量和质量标记判断。牛顿波形可提供额外支持，但不能把它等同于绝对时间真值。

论文基准任务未公开实现；相关探索只能提示动作识别或姿态回归可能对时间错位不敏感，不能用预测表现证明同步，不能替代时序审计。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_humaps.yaml`（顶层 `audit: humaps`）即运行本审计；数据集实现在 `src/audits/humaps/`（`run.py` 为审计流程）；共享算法见 `src/audit_core/`。

- **估计窗口**：传感器和参照各自排除记录两端的 `edge_s` 滤波边缘，使用独立有效性掩码，不按 `max_shift_s` 预裁；决策评分、质量判定及辅助检查同样不预留搜索半径。参照查询可以越过传感器分段的数值边界，但不得使用记录外端点复制或无效观测。
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；运动时间另由 `correction.min_active_s` 检查，粗搜先在可用传感器样本上检查，细搜再在共同样本上检查。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：运动或样本不足、NCC 无定义时不拟合速率，原因见 `fit_status`。一般保留整帧 NCC 搜索位移，不补造速率。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：按台阶与 NCC 损失合并漂移造成的冗余断点，再以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS 报告使用 before/after 共同有效样本，不再按搜索半径裁切；仅对录制首尾采用独立的经验滤波保护；排除原始缺失点，不额外扩大内部缺口，保留既有质量掩码。估计过程保留原有样本与目标；质量标记使用所选模型自己的 decision 评分；merge/misfit 在两个候选原有 decision 掩码的交集上比较，共同样本不足或 NCC 未定义时保留当前模型。详见[成对报告指标](../reporting_metrics.md)。参考插值与旧配置迁移见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`humaps_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats，旁边的独立 `reconstruct.py` 从原始数据应用这些映射。

速率网格按 `correction.rate_refinement` 自适应细化：选中峰的平台内不足配置的连续格点数时，
保留所有近优速率候选及两侧各一行余量，局部将步长减半。原精搜盒冻结的共同样本保持不变，
已有格点复用，只计算新增中点；offset 步长保持配置值。达到格点目标或下一次减半将低于
最小步长时停止。`rate_search` 保存实际步长、细化次数、平台格点数、停止原因与原支撑盒边界；
达到步长限制仍采样不足时标记 `rate grid unresolved`，不保存峰椭圆。平台跨度是局部 NCC 诊断，不是统计置信区间；
细化不能排除初始网格未采到的其他峰。

最小步长限制的是下一次减半，可能阻止第一次细化；显式关闭应使用 `enabled: false`。
`resolved` 只表示平台采样密度足够，速率全局边界仍单独检查。新增中点 NCC 未定义时保留
最近一级有限网格；亚网格评分未定义时使用已评过分的最佳联合 rate／offset 格点。
这些回退不更换冻结样本，保留有效段，在 `rate_search.failures` 记录阶段、尝试步长、
未定义格点数及原因，并标记 `rate refinement undefined`、不保存峰椭圆。
粗搜 NCC 或初始共同样本网格就无效时仍没有可保留的细搜拟合。

原生 reference 有效掩码表示连续插值支持：非原生帧查询须有两个有效邻点，精确原生帧只要求该帧有效。首次重采样的三次样条按原生有效连续段构造；搜索、修正后决策及报告使用同一连续支持语义，不采用最近帧填充，也不因搜索范围扩大缺口。
