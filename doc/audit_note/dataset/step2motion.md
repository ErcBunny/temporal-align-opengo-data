# Step2Motion

来源：Ponton et al. 2026，*Step2Motion: Locomotion Reconstruction from Pressure Sensing Insoles*，Eurographics。
数据需注册并审核，作者代码见 `src/public/Step2Motion`。`DATA_DIR` 为包含
`<recording>/<take>.bvh` 以及同名 `.txt`、`.json` 的数据根目录。本审计覆盖这些三文件配对，
不含另行发布的 Dancing 数据集。

## 1. 传感器、字段与读取

| 来源 | 字段 | 单位与用途 |
|---|---|---|
| OpenGo 鞋垫 TXT | `time`；每脚 16 路 pressure、三轴 acceleration、三轴 angular、total force、二维 center of pressure | 时间为秒；压力 N/cm²，加速度 g、含重力，角速度 deg/s，总力 N，CoP 为导出列注明的归一化坐标 |
| BVH | 根平移、关节 OFFSET、按声明顺序排列的旋转通道 | 毫米转米，旋转为度，Y 轴朝上；按骨架层级计算世界位置与姿态 |
| 同步 JSON | `insoles.start_calibration_ISO` | 与 TXT 头部开始时间之差建立 BVH 的名义原点 |

鞋垫保留 100 Hz 时间戳网格，漏掉的时间戳重新放回空帧，单脚空值继续留缺。BVH 使用文件声明的
帧数与帧时间；求导在原生动捕网格上完成，插值只用于查询，不增加独立动捕观测。

名义原点保留精确时间差，并计入首个鞋垫时间戳相对 TXT 头部的偏移，不四舍五入成文件行号。
作者训练预处理另有按行数裁切、按时长截尾和重采样；本审计的 before 是依据同步元数据建立的名义放置，
不应解释为作者最终训练张量的对齐。

## 2. 配对、校核与定性发现

- **左右脚 IMU**：每脚用加速度与角速度模长共同拟合一个时间映射。加速度参考点为
  `P = ToeBase + R @ omc.foot_offset_m`，默认 `[-0.035, 0, -0.035]` 米。与 HUMAPS、WHIP 共用
  三点右手足坐标系：`x = unit(ToeBase − Foot)`，`y = unit((Leg − Foot) × x)`，`z = x × y`，`R = [x y z]`。
  这是骨骼上的安装点近似，未经空间标定。位置逐次低通、求导后加入 Y 向上的重力补偿；参考角速度
  继续使用 BVH Foot 世界姿态的相对旋转及原有求导、滤波。
- **鞋垫 acc 处理**：复用 `methods.insole_acc_signal`，默认 `vqf_world`，可选 `mahony_world` 或 `body`。
  均保留重力；角速度处理不变。传感器的匹配滤波使用原生 BVH 帧步长。详见
  [实测 IMU 加速度信号选择](../insole_acc_signals.md)。
- **Newton validation**：每脚总力在原生鞋垫网格上低通，按各自 IMU 时间映射放到 BVH 原生帧，
  相加后与 Hips 的 `g + a_y` 比较。前后 NCC 使用相同有效帧，缺口与分段边界不跨越插值。
  力和 Hips 不参与 IMU 参数选择；Hips 只是骨盆质心代理，没有采用全身 CoM 模型或实测体重。
  力曲线用名义总力与参照的均值比例作显示缩放，同一比例用于前后曲线，不代表绝对力学校验。

同步元数据之后的残余平移、漂移和可能的时间跳变，由共享拟合与质量诊断描述。
周期性动作的竞争峰、骨骼跟踪和鞋垫安装点误差会影响匹配；Newton 波形用于提供独立支持，
不能据此保证所有缺失区间或局部动作的时间关系。

压力、总力和 CoP 跟随本脚 IMU 的校正；BVH 与同步 JSON 保持为参考输入。

执行配置使用 `omc.foot_offset_m`。
三个偏移分量必须有限且分别位于 `[-0.25, 0.25]` 米内，以防把毫米数值误填为米。
已有 alignment 的帧网格和时间映射不变，可继续用独立重建脚本读取。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_step2motion.yaml`（顶层 `audit: step2motion`）
即运行本审计；数据集实现在 `src/audits/step2motion/`（`run.py` 为审计流程），共享算法见
`src/audit_core/`。设置 `data.dir` 后运行；`data.subject` 选择记录目录，`data.take` 选择文件名主干，
空值表示全部。部分运行保留上次完整运行的 index 和 alignment。本审计的 alignment 也是共享 L/R 模型训练语料
的一路（`cfg/train_lr.yaml` 的 `corpus.datasets.step2motion`）：左右鞋垫按逐脚映射放到 BVH 时钟后，与其余
已审查数据集一样重采样到 10 ms 网格。

断点提名、共同样本 SSE 接受检验、逐段 offset/rate 搜索、漂移合并、可辨识性筛选、分段失配复核及质量标记均调用
`audit_core.fitting`，沿用共享阈值。精搜盒冻结共同有效样本；扩盒重新选样，自适应速率细化复用已有格点。
平台与椭圆描述局部峰形，不是统计置信区间；不可识别段记录原因并保留搜索位移，不补造速率。
NCC、RMS、共同样本、质量标记和 merge/misfit 的口径统一见[成对报告指标](../reporting_metrics.md)；参考插值与配置约束见[参考信号的直接三次样条求值](../reference_interpolation.md)。

拟合使用鞋垫原生样本，保持测量值、改变所属时刻；参照在这些时刻查询。时间模型为
`q = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s) − delta_s`，
`t` 从首个鞋垫时间戳算起，`q` 从 BVH 首帧算起。正偏移表示鞋垫相对名义放置偏晚。

index 使用共享左右脚校正、NCC、margin、RMS 列及 Newton 前后 NCC 列；take/search 使用共享页面、面板和交互。
take 的曲线开关与其他动捕审计一致：鞋垫端在导出模长与拟合信号间切换，BVH 参照在原始求导与
去毛刺求导间切换，参照曲线始终画在原生 BVH 帧上；Newton 在未低通与 NCC 低通曲线间切换。
NCC delta 保持共享线型。`ncc_delta.max_gap_s` 默认 0.1 s：只插值两端都有观测且不超过该长度的
内部缺口；更长缺口和记录外边界不补值。低通及滑窗 NCC 在各有效连续段内分别计算，受大缺口影响的
窗口留空并断线。灰色 shading 标出至少一组比较无法计算的窗口中心范围，因此宽度包含滑窗影响，
不等于原始缺口的长度；其他仍有效的曲线继续显示。总力的该诊断使用原始总力和 Hips 信号，
在有效连续段内统一低通。此规则仅用于 NCC delta，不改变 IMU 拟合、正式 NCC/RMS、Newton 校核或重建。
`step2motion_alignment.json` 保存逐脚映射、原生帧率、精确原点、来源、覆盖范围及 caveats；仓库中的
独立 `src/reconstruct.py` 只需 NumPy、pandas、原始 TXT 和 alignment，在 BVH 原生网格上重建全部鞋垫采样列（不复制到输出目录）。
重建逐段进行，缺失数据继续留空，不复现作者按总时长重采样的训练处理。

`newton_support_frames` 记录报告的 before/after 共同帧数；原决策 NCC 保存在 `decision_metrics`，该字段不改变拟合或重建。

决策评分仅排除 `breakpoints.edge_s` 和实际无效支持；`breakpoints.max_shift_s` 仅控制 lag 搜索范围，不裁剪模型选择、质量判定或 Newton 评分样本。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。
