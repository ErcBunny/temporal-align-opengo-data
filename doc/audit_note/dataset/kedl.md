# KEDL（Wang 2023）

鞋垫 acc 默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（鞋垫系逐轴滤波后取模）；均保留重力，角速度和参照端处理不变。
配置、依赖和发布字段见[鞋垫加速度信号选择](../insole_acc_signals.md)。

来源：Wang, Basu, Durandau & Sartori 2023，Wearable Technologies，DOI 10.1017/wtc.2023.7；[Zenodo 数据入口](https://doi.org/10.5281/zenodo.6457662)，无需注册。解压得到并列的 `Processed_data/` 与 `Raw_data/`，`DATA_DIR` 指向 `Processed_data/`。处理代码为 BioMechPro（`src/public/BioMechPro`），系统搭建说明在 `HuaweiWang/WearableMeasurementSystem`。论文为 CC BY 4.0，数据记录未明确数据许可证；视频另行发布，不纳入时序审计。

NCC delta 使用共享缺样处理：`ncc_delta.max_gap_s` 默认 0.1 s，只插值内部小缺口；
保留原始传感器与参照的有效性掩码，大缺口和缺失端点不填。诊断低通在有效连续段内运行，
无法计算的窗口断线，灰色 shading 标出这些窗口中心的并集，其他有效曲线仍显示。
Force 诊断从原始总力开始；此规则不改变拟合、正式 NCC/RMS、validation 分数或重建。

## 1. 传感器、字段与读取

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Qualisys（8 台 Oqus 6+，128 Hz） | 33 个 marker：双侧 1MT、5MT、CAL（足）、LM、MM（踝）、LFE、MFE（膝）、ASI、SACR、ACR、CLAV、C7，大腿和小腿各一个 3-marker cluster（T1–3、S1–3） | `Raw_data/Subj<nn>/Qualisys/qtm/<trial>.qtm`（私有） | `Processed_data/Subj<nn>/Qualisys/<trial>.mat`（QTM 的 Matlab 导出）：`Trajectories.Labeled`（33 × 4 × 帧，mm，第 4 行为残差；y 向上）、`Analog`、`Force`、`Timestamp` |
| Motek-Forcelink 分带测力跑台 | 左右两条带 | QTM 模拟板（USB-2533，2048 Hz，每帧 16 个样本）上每条带 8 路：`Rx1, Rx2, Ry1, Rz1–Rz4, RZero`（左 `L…`） | QTM 导出的 `Force(1/2)`：'Force-plate Right' / 'Left' 的 `Force`、`Moment`、`COP`（2048 Hz，板坐标；`Force[2]` 为竖直力，N） |
| Delsys Trigno EMG ×9 | 优势腿：比目鱼肌、腓肠肌内外侧、胫骨前肌、半膜肌、股二头肌长头、股外侧肌、股直肌、股内侧肌 | 同一模拟板上的 `EMG1–EMG9`（2048 Hz，V）；Trigno 传感器自带的加速度计（Avanti 为 IMU）没有接到模拟板，发布的 QTM 导出只含模拟通道，也没有 Delsys 自己的导出文件 | BioMechPro 的原始 EMG 和线性包络（`Datastr.EMG`，与 QTM 导出逐样本相同） |
| Xsens MVN Link（8 个 IMU，240 Hz） | 下肢加胸骨配置（MVNX `configuration="LowerBodyPlus"`）：骨盆、T8、双侧大腿、小腿、足 | `Raw_data/.../Xsens/<trial>.mvn`（私有）。论文说明所用的 MVN 软件不能导出原始角速度 | `Processed_data/.../Xsens/<trial>.mvnx`（MVN 2021.0 导出）：每个传感器的 `sensorFreeAcceleration`（m/s²，全局系 z 向上，已去重力）、`sensorOrientation`（四元数）、`sensorMagneticField`；23 个 segment 的 `position`、`orientation`，`jointAngle*`，`centerOfMass`（位置、速度、加速度） |
| Moticon 鞋垫 | 两只鞋内 | `<trial>.txt`：每行一只脚的一个样本，`time`（ms，该鞋垫自己的计数）、`side`（0 左、1 右）、`pressure1–16`、`acc1–3`（g，含重力）、`ang1–3`（deg/s）、`totalForce`（N）、`cop1–2`（比例） | BioMechPro 按时间列重采样到 100 Hz、12 Hz 低通 |
| 视频（2 台 Miqus Video） | 矢状面、冠状面 | 另一个 Zenodo 记录 | — |
| 作者的处理结果 | — | — | `Processed_data/Subj<nn>/Subj<nn>_<trial>.mat`（BioMechPro 的 `Datastr`：各流原始和重采样数据、同步 `Resample.Sych`，其中 `DeltaT` 为作者的同步平移）；`OS/`（OpenSim 的 `.trc`、IK `.mot`、ID `.sto`、外力 `.mot`）；`Figures/` |

- 每脚文本时间戳为独立计数器，没有共同起点。以自身首样本为原点，放到 100 Hz 网格，每帧取半帧内最近样本。Subj05 的鞋垫只在 `Raw_data/Subj05/Insole/`；各文件按实际可用位置读取，不要求私有格式转换。
- QTM marker 为 mm，y 向上；跑台、EMG 与 marker 由 QTM 硬件同步。Xsens 由 `sensorOrientation` 求角速度，不把 MVNX 的整毫秒时间显示当作不规则采样。
- 四元数丢失、marker 缺失及邻域从相关配对中排除。Subj06/run_81 缺足部 marker，该脚不拟合；缺少其他关节也会限制质心校核或对应站点的覆盖。
- 鞋垫总力为 N，加速度为 g、含重力，角速度为 deg/s；压力字段未注明可直接解释的物理单位。力的尺度有偏差，主要比较波形。

### 作者的放置

作者 `Datastr` 的 `DeltaT.Force` 来自双脚鞋垫力对跑台，双脚共用平移；`DeltaT.Motion` 来自 Xsens 与光学的关节角。鞋垫帧 `i` 放在 `i/100 − DeltaT.Force`，Xsens 帧 `k` 放在 `k/240 − DeltaT.Motion`；审计在此基础上估计残余偏移与速率。

EMG 通过模拟板采样，作者另有固定无线延迟补偿。未发布随 EMG 传感器的惯性数据，审计无法核验这一补偿。墙钟和触发链只给初始放置，不替代内容对齐。

## 2. 配对、校核与定性发现

以 QTM 为时间基准。

- **鞋垫 IMU**：逐脚比较加速度与角速度模长。每帧优先用可观测、非近共线的 LM、1MT、5MT 建立平面；LM 缺失或不可靠时尝试 MM、1MT、5MT；两者都不可靠时标为退化，不参与评分。将 CAL 投影到所选平面，得到 `CAL_proj`；1MT、5MT 已在平面上，`M = (1MT + 5MT)/2`。足部 frame 原点为 M，`x = normalize(M − CAL_proj)`，z 为朝脚背外侧的平面法向（自然站立时向上），`y = z × x`，组成右手坐标系。加速度参考点为 `P = M + R @ omc.foot_offset_m`，R 的列为 x/y/z；默认偏移 `[-0.035, 0, -0.035] m`，与 WHIP、STEP2MOTION、HUMAPS 使用同一固定局部偏移公式。角速度来自此 frame 的旋转，不依赖偏移。传感器与参照平滑匹配。
- **几何与运动可靠性**：三角形三个内角正弦的最小值须不小于 `omc.foot_min_triangle_sine`（默认 0.15，同时作为法向与脚背引导方向的绝对余弦下限）；超过 `omc.foot_max_angular_speed_rad_s`（默认 60 rad/s）的相邻旋转、缺失/全零/退化姿态，以及 LM/MM 切换邻域，按 `omc.dropout_margin_s` 排除。未被选中的踝点缺失不影响可用性。插值只用于处理。足部去异常采用向量几何中位数，保证固定换轴前后的结果一致；其他参照保留既有去异常路径。rate 还要求鞋垫自身在物理单位下具有足够运动：在配置的时移间隔内，acc 变化达到 `methods.min_acc_motion_m_s2` 或 gyro 变化达到 `methods.min_gyro_motion_rad_s`，并与可靠参照运动共同满足 `correction.min_active_s`。运动不足仍保留整帧回退位移，不估计 rate。
- **Xsens**：足、小腿、大腿、骨盆的角速度模长标准化后联合拟合整套时钟，覆盖不足 `xsens.min_coverage` 的站点不进入联合拟合；同时各站点独立拟合，报告与整套的内部时间线差异。T8 缺少可靠刚性 marker 组，不纳入。
- **跑台**：每脚力按其 IMU 校正移动后与同侧带竖直力比较，只验证，不拟合。脚踩到另一条带或实验者施力时不可作直接校验。
- **牛顿校核**：双脚力之和除以体重，对光学 de Leva 质心和骨盆中心的 `g + a_z`。上肢与头部缺 marker，质心近似不能完整描述摆臂；低运动量动作也限制计时分辨率。

执行配置改用 `omc.foot_offset_m`（三个有限米坐标，各在 `[-0.25, 0.25]`）；
迁移旧配置时移除 `omc.sole_point`、`omc.flat_min_force_n`、`omc.flat_max_angvel`。
alignment 的每脚 `omc_point` 保存 `origin: M` 和 `offset_m`；旧版已保存的时间映射仍可独立重建。
所选三点平面与 CAL 必须有效；备用踝点不要求同时可见。LM/MM 切换会触发保护区间，防止不同平面之间的切换污染导数。

鞋垫 IMU 校正通常改善足部运动学对应，但步行中的力校核可能变差；跑步中的表现不同。这提示鞋垫力响应与 IMU 时钟不能混为一谈，不能为了提高力的相关性再次整体平移鞋垫。可能机制与文献见 [鞋垫力信号滞后](../observation/insole_force_lag.md)，这里不引用探索中的具体测量值。

Xsens 整套与光学通常已接近对齐。单站点的周期歧义、软组织和参照质量可能造成内部检查差异，不能一概解释为传感器失步。短 take 的速率可能难以识别，平台宽度须逐段查看；深蹲等足部少动动作可能没有可拟合速率。

### MVC 与 static_pose

作者未同步这些录制。MVC 以同受试者其他动作的 `DeltaT` 中位数及人体测量为初始信息，先在 `methods.coarse_search_s` 范围按 NCC 做粗平移，再执行共享分段流程。MVC 的非周期动作有助于降低步态周期歧义，但受阻踢腿使跑台和牛顿校核解释受限。`static_pose` 因运动不足不纳入正式校正，不能强行拟合时钟速率。

粗搜索对左鞋垫、右鞋垫和整套 Xsens 分别估计一个偏移。每次 NCC 比较只计入所有参与 sensor 通道共同有效、且对应 OMC 观测可信的帧；缺失 sensor 样本不作为标准化后的零值观测参与评分。各通道仍按自身有效帧标准化。每个候选平移至少需要匹配共同有效 sensor 帧的 50%，分母为有效帧数，不是原始记录总帧数。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_kedl.yaml`（顶层 `audit: kedl`）即运行本审计；数据集实现在 `src/audits/kedl/`（`run.py` 为审计流程）；共享算法见 `src/audit_core/`。

- **估计窗口**：传感器和参照各自排除记录两端的 `edge_s` 滤波边缘，使用独立有效性掩码，不按 `max_shift_s` 预裁；决策评分、质量判定及辅助检查同样不预留搜索半径。参照查询可以越过传感器分段的数值边界，但不得使用记录外端点复制或无效观测。
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；运动时间另由 `correction.min_active_s` 检查，粗搜先在可用传感器样本上检查，细搜再在共同样本上检查。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：运动或样本不足、NCC 无定义时不拟合速率，原因见 `fit_status`。一般保留整帧 NCC 搜索位移，不补造速率。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：按台阶与 NCC 损失合并漂移造成的冗余断点，再以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS 报告使用 before/after 共同有效样本，不再按搜索半径裁切；仅对录制首尾采用独立的经验滤波保护；排除原始缺失点，不额外扩大内部缺口，保留既有质量掩码。估计过程保留原有样本与目标；质量标记使用所选模型自己的 decision 评分；merge/misfit 在两个候选原有 decision 掩码的交集上比较，共同样本不足或 NCC 未定义时保留当前模型。详见[成对报告指标](../reporting_metrics.md)。参考插值与旧配置迁移见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`kedl_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats，旁边的独立 `reconstruct.py` 从原始数据应用这些映射。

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
