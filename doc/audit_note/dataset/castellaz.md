# Castellaz ADL

来源：Castellaz et al. 2025，*Estimating 3D Ground Reaction Forces During Daily Activities:
A Reduced Sensor Setup and Virtual Pivot Point Approach*，
[4TU.ResearchData](https://doi.org/10.4121/3a5923e1-bf6b-4825-bc43-2a73bb7006cd)。`DATA_DIR` 为解压后的
`Data/` 目录，含 `Subject*/raw/`；发布代码中的 `getSubjectData.m` 在 `Data/` 同级。

全部 6 位参与者各有一条 `AllTrials` 连续记录，包含 TUG、自由行走、上下楼梯、慢速和快速跑台行走。
作者每人定义 13 个活动 trial，共 78 个；审计把每条连续记录当作一个 take，保留准备、转换、坐姿阶段，
不按 78 个 trial 分别拟合。

窗口 NCC delta 的缺口、低通和 shading 约定见[窗口 NCC delta](../reporting_metrics.md#窗口-ncc-delta)。

## 1. 传感器位置与数据字段

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Moticon OpenGo 鞋垫 | 两只鞋内；IMU 位置未在发布数据中单独标定 | `PI/dataFiles/AllTrials.txt`，100 Hz：`time`（s）、左右脚 `acceleration X/Y/Z`（g，含重力）、`angular X/Y/Z`（dps）、16 格 `pressure`（N/cm²）、`total force[N]`、`center of pressure X/Y`（归一化到 [-0.5, 0.5]） | 未发布独立的派生信号；作者在同步前按列线性填补 NaN、两端线性外推；本审计把导出行放在原生 100 Hz 时间戳网格上，缺失整行保留为 NaN 空帧（不插值、不前移后续数据），线性填补仅用于滤波/姿态/延迟搜索计算 |
| Xsens ForceShoe v2 | 每只鞋内前、后各一个 IMU；左脚 `01321169`（前）、`01322259`（后），右脚 `01322316`（前）、`01322260`（后；`metadataFS.csv` 标反了，已用 acc–MVN 足跟/前掌匹配核对） | `FS/dataFiles/<serial>.txt`，100 Hz：`Counter`、`Acc_X/Y/Z`（m/s²，含重力）、`Gyr_X/Y/Z`（rad/s）、`Mag_X/Y/Z`、`Fx/Fy/Fz`（N）、`Tx/Ty/Tz`；四个传感器的展开计数器一致 | 未发布独立的派生信号；右脚总力的作者偏移由 `getSubjectData.m` 的 `settings.offset` 给出，只用于力总和校核 |
| Xsens MVN Link（MVN） | 全身 23 个 segment；配置 `LowerBodyPlus` | `MVN/dataFiles/AllTrials.mvnx`，120 Hz normal 帧：每个 segment 的 `position`（m，Z 向上）和 `orientation`（四元数 w,x,y,z，body → world）；`centerOfMass` 的位置、速度和加速度；`sensorFreeAcceleration`、`sensorOrientation`；每个 segment 的静态 `<points><pos_b>` 解剖点 | MVN 软件输出的运动学估计；MVNX 提供 segment 运动学和 `sensorFreeAcceleration` / `sensorOrientation`，不是原始 IMU acc/gyro，也不是光学动捕 |
| 受试者信息 | — | `metadataSubject.csv`：测量体重（kg）；`metadataFS.csv`：前后 ForceShoe 与 serial 的对应；`getSubjectData.m`：右脚 ForceShoe 力偏移 | — |

MVN 足部涉及四个 segment：`LeftFoot` / `RightFoot`（origin 为踝关节 `j*Ankle`）和
`LeftToe` / `RightToe`（origin 为跖趾关节 `j*BallFoot`）。审计使用的足部点都来自每条记录自己的
`<points><pos_b>`，不使用固定受试者坐标：

| 点 | 含义 |
|---|---|
| `p*HeelFoot` | 足跟最后端 |
| `p*HeelCenter` | 足跟中心，位于踝正下方、足中线上 |
| `j*BallFoot` | 跖趾关节 |
| `p*Toe` | Toe segment 上的脚尖点 |
| `j*Ankle` | Foot segment origin（踝） |
| `p*FirstMetatarsal`、`p*FifthMetatarsal`、`p*PivotFoot`、`p*TopOfFoot` | 其他可用足部解剖点 |

## 2. 基于参照系统的对齐：哪些能做

**before 是作者同步算法的状态（Moticon 缺失时间戳行保留为空帧）。** 先复现发布的 `resample_data.m` 和 `synchronize_data.m`：
ForceShoe 为固定 100 Hz 参考时钟；MVN 从 120 Hz 重采样到 100 Hz；Moticon 导出行的 `time` 列决定其原生
100 Hz 帧号，缺失整行补为 NaN 空帧，后续行不前移；记录前约 10% 的左脚
ForceShoe Fz 总和与左鞋垫总力、左脚 ForceShoe acc 模长与 MVN 第 8 个 sensor 的 free acc 模长
分别调用 `finddelay`；尾部再算 Final shift；按 MATLAB 一基索引裁剪，并用 `interp1` 做线性漂移。
作者 MATLAB 代码按导出文件行序连续处理，本审计在缺失整行处保留缺口，这是与作者实现的差异。
所有残余对齐都在这个共同 100 Hz 网格上进行。鞋垫和 ForceShoe 在参数上各自独立对齐到 MVN：
两套 pair 不共享 offset、rate 或断点，只在 MVN 参考上汇合。

观测数据在缺失帧以及跨缺失帧的插值查询处为空；原始 NaN 单元与缺失整行都计入观测掩码，不参与
拟合、力校核和报告。按列线性填补与桥接只用于低通滤波、姿态解算和 `finddelay` 延迟搜索等计算，
不产生观测帧，也不写入重建结果。

| 能做 | 传感器 | MVN 参考点 | 配置 |
|---|---|---|---|
| 逐脚鞋垫 vs MVN | Moticon 鞋垫的 `|acc|` 与 `|angular velocity|` | UnderPressure 方式：`pHeelFoot + f · (toe − pHeelFoot)`，`toe = jBallFoot + pToe` | `f = 0.5` |
| 逐脚 ForceShoe vs MVN | 每脚后侧 ForceShoe 的 `|acc|` 与 `|angular velocity|`；前侧只参与力总和 | `pHeelCenter + d · unit(pHeelCenter − jAnkle)` | `d = 0.02 m` |

- **鞋垫 vs MVN**：鞋垫 acc（g → m/s²）与 gyro（dps → rad/s）按共享的 `methods.insole_acc_signal`
  处理；MVN 参考点是 `Foot` segment 原点加旋转后的足底点，acc 是点位置二阶导加重力，
  angular velocity 是 Foot orientation 的体角速度模长。逐脚拟合断点、offset、rate、plateau、
  margin 和质量标记。
- **ForceShoe vs MVN**：每脚用后侧 IMU（左 `01322259`，右 `01322260`）作为计时传感器；
  前侧 IMU 只用于力总和。参考点是 `pHeelCenter` 沿 `jAnkle → pHeelCenter` 方向继续向下的延长点，
  距离 `pHeelCenter` 为 `d`。ForceShoe 的 acc 按导出数值为 m/s²、gyro 为 rad/s，处理方式与鞋垫一致。
  ForceShoe 也有自己的逐脚残差 correction，不再被假定为完全固定。这个 correction 叠加在作者同步的 ForceShoe 100 Hz 参考网格上，不重新定义参考时钟；同一脚的前、后两个 sensor 共用这个 correction。
- **Newton validation（鞋垫）**：`(F_L + F_R) / mass` 对 MVN CoM 的 `g + a_z`；每脚鞋垫力先低通，
  再按该脚鞋垫 correction 放到共同网格。质量来自 `metadataSubject.csv`。
- **Newton validation（ForceShoe）**：`(F_L + F_R) / mass` 对 MVN CoM 的 `g + a_z`；每脚力是前、后
  `Fz` 之和，右脚总和加作者 `getSubjectData.m` 的竖直偏移，再按该脚 ForceShoe correction 放到
  共同网格。
- **鞋垫 vs ForceShoe validation**：逐脚 Moticon 总力对 ForceShoe 前、后 `Fz` 之和（右脚加作者
  偏移），ForceShoe 力保持作者同步位置，报告 insole as released / corrected 两个状态，方式类似
  WGPD 的 insole vs walkway。两条力
  路径各自低通，NCC 使用相同有效样本。

**依据：**

- Castellaz 的 MVNX 与 UnderPressure 使用同一 Xsens MVN 导出格式（MVNX v4、MVN 2021.2.0、
  23 个 segment），`LeftFoot` / `RightFoot` / `LeftToe` / `RightToe` 的点标签也一致，
  `pHeelFoot`、`pHeelCenter`、`jBallFoot`、`pToe` 都存在；UnderPressure 的足底参考点公式
  可以直接使用，只是 `pos_b` 必须取每条记录自己的值。
- MVN 提供足部 segment 的 origin、orientation 和静态点，足以构造两个足部参考点的
  `|acc|`、`|angular velocity|`；`centerOfMass` 另有加速度字段，用于 Newton 的 `g + a_z`。
- ForceShoe 每个 sensor 都有 acc、gyro 和 `Fz`；后侧 IMU 足以做计时 pair，前、后 `Fz` 之和
  足以做力校核。右脚串号用 acc 与 MVN 足跟/前掌参考点的加速度相关性核对：`01322260` 与足跟点
  匹配、`01322316` 与前掌点匹配，和 README / `getSubjectData.m` 一致。

**需要注意：**

- MVN 是惯性运动学模型，不是光学真值；segment 位置、朝向和 CoM 都是模型估计，足部点是 MVN 模型标定点，
  不是影像测量的真实解剖点。它不能用来声称绝对时间或绝对力准确。
- 鞋垫参考点的 `f = 0.5` 是“鞋垫 IMU 大约在足底中点”的假设，不是实测坐标；ForceShoe 的
  `d = 0.02 m` 也是假设的鞋内传感器位置，不是压力中心。脚尖按脚趾伸直的
  `jBallFoot + pToe` 近似，参考点固定在 Foot segment，不随脚趾关节运动。
- `display.max_points` 只限制 take 页面曲线的嵌入点数：有限段分别降采样，保留每段首尾和每个
  bin 的最小/最大值，尖峰不丢；拟合、指标和 alignment 仍使用全部帧。
- 本审计的 ForceShoe 计时只用后侧 IMU；前侧 IMU 没有自己的参考点，同一个 heel-center 参考点不能直接用于
  前掌。若要把前侧也作为独立 pair，需要另设前掌参考点。
- 作者同步用左脚 ForceShoe Fz 与左鞋垫总力求鞋垫延迟，用左脚 ForceShoe acc 与 MVN 第 8 个
  sensor 的 free acc 求 MVN 延迟。Newton 和鞋垫 vs ForceShoe
  比较的是“作者同步的 before”与“逐脚残差校正后的 after”，用来评价我们的校正是否改善力波形；
  它们是相对比较，不是对作者同步是否正确的独立证明。
- 座椅、扶手、手部等外力不由鞋垫或 ForceShoe 测量；鞋局部 `Fz` 不是世界竖直力。Newton
  在坐姿、慢动作或弱竖直运动时分辨能力有限。
- 没有光学动捕、测力台或独立力真值；无法验证绝对力精度、绝对时间误差或足底压力中心精度。
- ForceShoe 的右脚力偏移只加在总和上，不能分配给单个 sensor；单个 sensor 的 `Fz` 也不等于
  该脚总力。
