# Grouvel 2023（hgom）

- **来源**：Yareta 数据集 "Human gait and other movements – markers / inertial sensors / pressure insoles / force plates"（DOI 10.26037/yareta:xkxgaw6ewjdhfntdhtj7upepxy）；10 名无症状受试者，每人一个约 1 h 的 session（`P01_S01`–`P10_S01`），共 337 个 QTM 录制。论文 Grouvel et al. 2023（Scientific Data 10:180，DOI 10.1038/s41597-023-02077-3，`doc/paper/opengo_dataset/`）；数据说明在数据集根目录的三个 Excel（`Supplementary File 1_Optoelectronic`、`2_Inertial sensors`、`3_Insoles`）。
- **获取方式**：Yareta 公开下载，无需注册；CC BY 4.0（`Yareta-datacite.xml`）。作者的预处理代码（Matlab）在 `gitlab.unige.ch/KLab`，同步脚本未发布。
- **型号归属**：论文写 “Insole3, Moticon ReGo AG”；Moticon 官方把 OpenGo Sensor Insole 的型号列为 Insole3，故按 OpenGo 计。

## 1. 传感器位置与数据字段

论文 Methods 给出设备、位置和协议（图 1–2）。每个 session 的 `RAW_DATA/` 是一整条连续的可穿戴录制（8 个 Physilog、一对鞋垫）加若干段 QTM 录制；`SYNC_DATA/` 是作者按 trial 切好、重采样到 100 Hz 的 csv。

### 设备与字段

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Qualisys（12 台 Oqus 7+，100 Hz） | 69 个 marker：CGM 1.0 下肢 + Plug-in Gait 上肢 + `L/RFMH`，以及 8 个 Physilog 各一个 4-marker cluster（`TR1–4`、`SA1–4`、`L/RT1–4`、`L/RS1–4`、`L/RF1–4`） | 未发布（`.qtm` 工程不在数据集中） | `RAW_DATA/*.c3d`：marker 轨迹（mm，已补缺，`PROCESSING` 组记有补缺方法 `intercor`）、8 个虚拟点（`L/RHJC`、`L/RKJC`、`L/RAJC`、`SACR`、`midASIS`）；多数录制已裁剪（见下） |
| AMTI Accugait 测力台 ×3（1000 Hz） | 10 m 走道中段 | — | c3d analog：`Fx/Fy/Fz/Mx/My/Mz 1–3`（N、N·mm），作者做过调零，与 marker 一起裁剪 |
| GaitUp Physilog 6S ×8（256 Hz） | 躯干（`TR`）、骨盆/骶部（`SA`）、左右大腿（`LT/RT`）、小腿（`LS/RS`）、足背（`LF/RF`），各装在 marker cluster 上、绑带固定 | `*_<site>_Inertial_sensor.BIN`：加速度（±16 g）、角速度（±2000 deg/s）、磁场、气压；文件头含起始时刻；slave 的文件里有与 master 的无线同步记录 | 无 |
| Moticon OpenGo 鞋垫（Insole3，100 Hz） | 两只凉鞋内（受试者光脚穿凉鞋） | `*_Sensor_insoles.go`（Moticon 的 HDF5）：每脚 `start_time`（Unix ms）和逐样本 `time`（ms）、16 格压力（N/cm²）、`acceleration`（g，含重力）、`angular`（deg/s）、`total_force`（N）、CoP | `*_Sensor_insoles.txt`：OpenGo 文本导出（见下，不用） |
| 作者同步 | — | — | `SYNC_DATA/*.csv`：每个 trial 一个，marker、Physilog、鞋垫列放在 c3d 帧上（见下，不可用） |
| 受试者与任务 | — | 三个 Excel：人体测量、各 session 的 master Physilog（`Method[Master]`）、任务清单与备注 | — |

- **任务**（论文 Table 7）：Synchronization（2–5 个）、Static、Sitting、CalibrationTask ×5、Gait（8–12）、SlowGait ×2、FastGait（0–2）、Running（1–2）、2minWalk（0–4，相机视野只有 5 m，每趟一段录制）、SitToStand、TUG ×2。
- **Synchronization 录制有两种**：开头和结尾的是**杆敲击**（一根装了 master Physilog 和两个 marker 的杆，竖直敲击地面；c3d 里只有两个 marker），中间的 Synchronization_02–04 是**纵跳**（全身 marker 和鞋垫，但没有 Physilog 的 cluster marker）。论文把纵跳写成"鞋垫对 IMU"的同步，审查用它对测力台。
- **缺失**：P01 没有鞋垫（设备晚到）；P05 的左大腿 Physilog（LT）中途停了，整个文件缺失，只有 7 个；P03 的 2minWalk 因 QTM 崩溃没有保存。

### 时钟与时间戳（实测）

四套设备没有硬件同步，各自一个时钟：

| 流 | 时间戳 | 实测情况 |
|---|---|---|
| QTM | c3d 的 `TRIAL:DATECAPTURESTART/TIMECAPTURESTART`（QTM 电脑的本地时间，到 ms）+ 帧号 / 100 | 起点是**裁剪前**录制的起点；裁剪后的第一帧在其后 0–10 s 的某处，起始帧没有记录 |
| Physilog | `.BIN` 文件头的起始时刻（本地时间，只到秒）+ 512 Hz tick 计数 | 文件头比 QTM 慢 5–28 s：P01–P04 约 25–28 s，P05–P10 约 5–7 s，恰好在 master 由 LT 换成 RT 的地方分组 |
| 鞋垫 | 每脚 `start_time`（UTC，ms，来自手机）+ 逐样本 `time` 列 | 比 QTM 慢 0.02–3.9 s，左右脚只差几十 ms |

- **Physilog `.BIN` 的格式没有公开**，审查按推断解码（`src/audits/hgom/data.py` 的 `load_physilog()`）：512 字节文件头，之后是 8 字节记录（类型、tick 偏移、三个大端 int16）。每个 512 字节块以一条类型 0 记录开头，其末 4 字节是块的 tick 计数；加速度（0x13）、角速度（0x14）每 2 tick 一个（256 Hz）。文件头里有逐传感器的标定字段（同一传感器在各 session 中相同），但没能解出来，所以按标称量纲换算（2048 LSB/g、16.4 LSB/(deg/s)）：静止时 |acc| 为 0.96–1.08 g，影响幅值、不影响计时。加速度在 32764 LSB 处饱和（不到 int16 上限）。
- **Physilog 内部同步**：8 个传感器的 tick 计数器各自从 0 开始，没有共享时基；但每个 slave 的文件里大约每分钟有一条类型 0x1a 记录，同时写有自己的 tick 和 master 的 tick（字节 2–5，大端）。每个 session 的 master 由 Excel 的 `Method[Master]` 给出：P01–P04 为 LT，P05–P10 为 RT。
- **鞋垫 `.go` 的 `time` 列**：每个样本平均走 10.0098 ms，不是 10 ms，步长不均匀（10–37% 的步长是 8/9/11/12/13 ms，8 与 12 常成对，像传输量化），另有丢样空档。它就是鞋垫自己的时钟，审查把每个样本放在自己的时间戳上。
- **鞋垫 `.txt` 导出不用**：OpenGo 文本导出按样本数每 10 ms 放一行，比 `time` 列慢约 977 ppm，到 P02 录制结束相差 1.78 s；表头的起始时刻是两只鞋垫中较早的那个（例如 P04 写的是右脚，右脚比左脚早 478 ms），不是左脚的。
- **c3d 已经裁剪和处理过**：337 个录制中 294 个被裁剪（例如 P02 Gait_01：1458 帧裁到 451 帧；Static 从 10 s 裁到 0.5 s），测力台 analog 一起裁（样本数恰为帧数的 10 倍）。论文写的是光学数据 "not cut"，与文件不符。`TRIAL:ACTUAL_START_FIELD` 都是 1，`SYNC_DATA` 的行也是裁剪后的帧，所以起始帧在任何文件里都推不出来，只能按内容找（第 3 节）。

### 作者的同步（`SYNC_DATA`）

- **方法**（论文 Data processing）：Matlab 程序手动检测杆敲击和纵跳的峰，按峰对齐、重采样到 100 Hz 后按 trial 裁剪；论文自述精度约 0.1 s，并建议用户自行重新同步。
- **不可用**：被裁剪的 trial 中，作者把整段**未裁剪**录制时长的可穿戴数据压缩到了裁剪后的帧数上。279 个有 `x_Time` 列的 trial，其步长都等于（裁剪前帧数 − 1）/（帧数 − 1）× 10 ms（误差不超过 0.005 ms），其中 258 个大于 10.05 ms。例如 P02 Gait_01，csv 中的步态周期约 0.4 s，OMC 约 1.2 s。另外左右鞋垫共用一个映射。所以 `SYNC_DATA` 不能作为"按发布"的基准，审查的"校正前"改用各流自己的墙钟（第 3 节）。

## 2. 基于参照系统的对齐：哪些能做

**时间基准是 QTM 时钟**。所有可穿戴流先放到 master Physilog 的时钟上，再由每个 session 一条直线放到 QTM 上。

| 方法 | 能否做 | hgom 中用的信号 |
|---|---|---|
| Physilog 内部同步 | 能，逐 slave | slave 文件里的无线同步记录（自己的 tick 对 master 的 tick） |
| 鞋垫 IMU vs 同一只脚的 IMU（下称鞋垫–Physilog） | 能，逐脚，覆盖整条鞋垫录制（约 0.5–0.7 h） | 鞋垫 |acc| 和 |ω| vs 足背 Physilog（LF/RF）的 |acc| 和 |ω| |
| master vs 光学（QTM 直线） | 能，每个 session 一条直线 | 杆敲击：杆上两个 marker 的 |a + g| vs master 的 |acc|；未裁剪的 trial：每个 cluster 中心的 |a + g| 和 cluster 的 |ω| vs 对应 Physilog |
| 被裁剪 trial 的起始帧 | 能，非周期动作可唯一确定 | 同上（cluster vs Physilog），在可能的起始帧范围内搜索 |
| 鞋垫力 vs 测力台 | 能，只用纵跳 | 三块板的竖直力之和 vs 两只鞋垫总力之和：未裁剪的纵跳检验 QTM 直线，被裁剪的确定起始帧 |
| 鞋垫力 vs 质心竖直加速度（牛顿校核） | 能，只作验证（不参与求解） | 两脚总力之和 vs 骶部 Physilog（SA）的 |acc| |
| 光学 cluster vs Physilog（逐 trial 指标） | 能，但不独立 | 与 QTM 直线和起始帧同一组信号，只反映联合拟合的结果 |

### 鞋垫–Physilog

- 鞋垫 IMU 在前足下方，足背 Physilog 在同一只脚的足背上。|ω| 对刚体上各点相同；|acc| 两侧都含重力，与安装朝向无关。两路出自同一个 IMU，共用一套校正，各自标准化后做一个多通道 NCC（与 WGPD 的足部 IMU 相同）。
- 两侧都用 OMC 式平滑：向量先低通（7 Hz 零相位 Butterworth），再取模；加速度另乘两次中心差分对应的 [1, 4, 1]/6 核。饱和样本（某轴达到该录制的极值且不止一次）及其前后 0.3 s 不参与任何 NCC：足部 Physilog 在快走和跑步的冲击处饱和。
- 鞋垫样本放到 `.go` 时钟的均匀 100 Hz 网格上：每帧取最近的样本，相距超过半帧则为空（鞋垫时钟略慢于网格，周期性空出一帧）。
- 鞋垫与 master 都是长录制：鞋垫对 master 的速率差约 −190/−236 ppm，一个 session 内累积漂移 0.4–0.8 s，断点搜索的平移范围因此取 ±0.5 s，速率网格 ±2000 ppm。

### QTM 直线

- **锚点**：起点在 QTM 时钟上已知的录制，即未裁剪的录制：首尾两次杆敲击（P09 的结尾敲击被裁剪），以及少数未裁剪的 trial（P01–P03 有，P04–P10 没有）。
- **初始放置**：各自按墙钟（QTM 的 `TIMECAPTURESTART`、master 的文件头起点）放置，在 ±45 s 内求 NCC 曲线。NCC ≥ 0.7 且 margin ≥ 0.1 的锚点才用；P05 开头的杆敲击（NCC 0.993，margin 0.092，次峰是板上的另一次撞击）经人工复核接受（`qtm.accepted_anchors`）。
- **一个录制只算一次**：同一个 trial 的各 cluster 共享该录制起点的误差（它们彼此相差几 ms，trial 之间约 10 ms），所以取各 cluster NCC 曲线的平均，放在录制中点。
- **联合拟合**：直线 \(d(m) = d_0 + \rho\,(m - m_0)\)（master 本地时间减 QTM 时间）取使各录制 NCC 曲线（三次样条读取）之和最大的 \((d_0, \rho)\)，所有录制一次搜索，起点为过各自峰值的直线。
- **只有一侧锚点**（P09）：速率用同一 master 其他 session 的中位数（RT，54.5 ppm），只拟合偏移。

### 起始帧

- 被裁剪 trial 的帧按 QTM 直线（含速率）放到 master 时钟上，在每个整帧起点（0 到裁剪前帧数减帧数，两侧各多搜 2 s）计算各 cluster 的 NCC，再取平均（某个 cluster 在某起点没有 NCC 时不计入平均，因为饱和的足部 Physilog 不是反对该起点的证据）。
- **found**：平均曲线的峰 NCC ≥ 0.7、margin ≥ 0.1，落在可能范围内（或差 1 帧，取端点：QTM 的起点时间戳偶尔差一帧），且每个 cluster 自己的峰都在其 1 帧以内。
- **most likely**：没有找到时，取可能范围内 NCC 最高的起点。周期动作（步行、跑步）平移一个周期同样吻合，峰很少清楚；margin 用来区分清楚与否，不另设判据。
- 被裁剪的纵跳用测力台对鞋垫力同法确定；被裁剪的杆敲击用杆 marker 对 master |acc|。

### 牛顿校核

两脚总力之和 vs SA Physilog 的 |a + g|（≈ g + a_z，竖直加速度占主导时），两侧 10 Hz 低通，在 master 时钟上。SA Physilog 不参与鞋垫拟合，所以是独立检验。|a + g| 不等于 g + a_z，SA 只是质心附近的一点，鞋垫力的尺度也未标定，NCC 本身不高，只看校正前后的变化。

## 3. 具体实施与结果

### 实现

实现为 `src/audit_hgom.py`（入口）和 `src/audits/hgom/`（断点检测、分段校正、画图、页面、对齐文件用共享包 `src/audit_core/`），全部设置在 `cfg/audit_hgom.yaml`。

每个候选断点两侧分别取多通道 NCC 最大的整帧偏移，再以对应的平方残差和整段最小平方残差计算下降比例，选择最佳候选并检验接受条件；候选搜索结束后，各段整帧粗移位在原搜索窗口内取多通道 NCC 最大值，作为偏移与速率细拟合的中心。

1. **数据读取**：`.go`（HDF5）、`.BIN`（自行解码）、c3d（ezc3d）。c3d 按 marker 分为杆敲击（没有足部 marker）、trial（有 cluster）、纵跳（有足部 marker、没有 cluster）；Static（0.5 s）不用。cluster 的 OMC 参照：4 个 marker 中心二次差分的 |a + g|，以及最小二乘刚体旋转（Kabsch）求得的 |ω|；marker 丢失的帧及前后 0.3 s 不比较；帧间步长先过 Hampel 滤波去掉标注毛刺（杆敲击不做，冲击不是毛刺）。
2. **Physilog 内部同步**：每个 slave 一条最小二乘直线 master 时间 = a + b × 自身时间，过它的同步记录。
3. **鞋垫–Physilog**：先按墙钟放置（master 文件头起点、鞋垫 `start_time`），在 ±70 s 内（两个墙钟的搜索范围相加）求整条录制的 NCC 最大值作为粗平移；然后是共享的断点搜索、漂移合并、失配检验（候选断点要把不分段的失配 1 − NCC 至少减少 10% 才保留）和逐段偏移与速率校正（速率 ±2000 ppm，先 100 ppm × 4 ms 粗扫，再 5 ppm × 0.5 ms 细算）。
4. **QTM 直线**、**起始帧**、**纵跳**：如第 2 节。程序跑两遍：第一遍得到各 session 的直线，第二遍给只有一侧锚点的 session 套用先验速率。
5. **逐 trial 指标**：每个 trial 各 cluster 对其 Physilog 的多通道 NCC、margin 和 RMS，校正前按墙钟（被裁剪的按起始帧 0）、校正后按 QTM 直线和起始帧。RMS 用 OMC cluster |a + g| 的标准差作固定尺度（校正前后相同），各 cluster 等权：若按 Physilog 的尺度或按样本数加权，静止段和饱和样本会让校正前后比较的样本不同，个别快走 trial 会出现假的 RMS 回退。
6. **产物**：每个 session 的交互页面（横轴为 QTM 时钟；Physilog 同步残差、QTM 直线与锚点、杆敲击、逐脚鞋垫与足部 Physilog 及各 trial 的 OMC 足部、鞋垫总力与测力台、牛顿校核、断点搜索及校正后复查；trial 画成色带，颜色区分原本是否裁剪，起点只是 most likely 的标 `*`）和搜索页（鞋垫粗平移曲线、校正热力图、QTM 直线联合搜索热力图、各锚点 NCC 曲线、纵跳和起始帧搜索曲线）；index（列组：Physilog sync、Master + insoles on QTM、Clusters vs Physilogs（每个 trial 一行）、左右脚校正（与其他数据集同样的列）、牛顿校核）；对齐文件 `hgom_alignment.json`：每个 Physilog 的直线、每个 session 的 QTM 直线及锚点、每个录制的起点、裁剪前后帧数、起始帧及其状态、逐脚鞋垫网格与分段校正，足以把每条流放到 QTM 时钟上重建对齐后的数据。

### 结果

全部 10 个 session；鞋垫和牛顿校核 9 个（P01 没有鞋垫）。

- **Physilog 内部同步**：slave 对 master 的速率 −6.4 到 14.7 ppm，同一 master 下同一传感器在各 session 间相差约 1 ppm；每个 slave 25–79 条记录，直线残差 RMS 最大 1.36 ms。
- **鞋垫–Physilog**：

| 脚 | 速率（对 master） | 速率平台宽 | NCC 校正前 → 后（中位） | 差值 RMS 前 → 后（中位） | NCC 峰 margin |
|---|---|---|---|---|---|
| 左 | −183 到 −191 ppm | 7–14 ppm | 0.79 → 0.976 | 4.00 → 1.29 m/s² | 0.24–0.30 |
| 右 | −232 到 −245 ppm | 8–14 ppm | 0.75 → 0.975 | 4.38 → 1.33 m/s² | 0.24–0.29 |

  校正前指粗平移后。18 只脚都没有保留断点，每只鞋垫使用一个偏移和一个速率，校正后复查也没有剩余台阶。仅按每段常数平移进行二分搜索时，0.4–0.8 s 的线性漂移会被分成 2–4 段；这些候选段的速率差为 10–40 ppm，只在整体直线上叠加几 ms 的弯曲，分段 NCC 不比一条直线高。候选断点附近 Physilog 没有数据缺口，同步记录正常。共享审计方法通过围绕整体直线拟合的漂移合并与失配检验拒绝这些候选断点。

- **QTM 直线**：

| session | master | 偏移 \(d_0\) | 速率 | 用到的录制 | 残差 RMS |
|---|---|---|---|---|---|
| P01 | LT | −25.70 s | 52.0 ppm | 2 杆 + 3 trial | 3.5 ms |
| P02 | LT | −28.31 s | 56.3 ppm | 2 杆 + 9 trial | 1.0 ms |
| P03 | LT | −24.97 s | 54.3 ppm | 2 杆 + 1 trial | 2.6 ms |
| P04 | LT | −25.05 s | 55.2 ppm | 2 杆 | — |
| P05–P08、P10 | RT | −5.38 到 −6.60 s | 49.1–55.8 ppm | 2 杆 | — |
| P09 | RT | −5.95 s | 54.5 ppm（先验） | 1 杆 | — |

  - master 相对 QTM 快约 49–56 ppm；鞋垫相对 QTM 因此约慢 130 ppm（左）和 180 ppm（右）。两者相对 QTM 都是直线，残差几 ms。
  - 只有两个锚点的 session（P04–P08、P10），直线正好过两点，速率没有检验。
  - **P06** 的速率（49.1 ppm）比同一 master 的中位数（54.5）低约 5 ppm。两次杆敲击都清楚（NCC 0.997/0.995），而 RT 对其他 6 个 Physilog 和左鞋垫的速率都与其他 RT session 一致，所以更可能是 QTM 电脑的系统时间在两次敲击之间被校正过约 15 ms；若如此，session 中段的 trial 最多偏约 7 ms。
  - **P01** 的残差最大（3.5 ms，CalibrationTask_04 −5.6 ms、CalibrationTask_05 +4.6 ms），附近两个 trial（CalibrationTask_02、_03）的起始帧正好落在可能范围的端点，像是那一段 QTM 起点时间戳差了约一帧。该 NCC 检查同时排除 Physilog 无效样本和杆 marker 丢失帧；只使用 Physilog 一侧的掩码会把光学缺失帧计入窗口，造成敲击峰的位置偏差。
  - **P09**：结尾杆敲击被裁剪，按先验直线放置后其起始帧在第 68 帧（可能范围 0–145），NCC 0.998，与先验不矛盾；但 1.45 s 的范围只能排除很离谱的速率。离开头敲击越远误差越大，结尾处最多约 ±9 ms。
- **起始帧**：269 个被裁剪的 trial 中 96 个 found，173 个 most likely（其中 162 个 margin < 0.1，基本是步行和跑步）。被裁剪的 14 个纵跳中 13 个 found（NCC 0.91–0.97，margin 0.44–0.72）；剩下的 P03 Synchronization_04 在鞋垫录制结束之后，又没有 cluster，没有放置。P09 的结尾杆敲击 found。
- **逐 trial 的 cluster vs Physilog**（中位）：未裁剪 13 个 trial NCC −0.00 → 0.977，margin 0.64；found 96 个 −0.01 → 0.975，margin 0.61；most likely 173 个 −0.05 → 0.962，margin 0.05。所有 trial 的 RMS 都下降。这一项与拟合用的是同一组信号，不是独立检验。
- **纵跳检验 QTM 直线**：11 个未裁剪的纵跳，测力台与鞋垫力的 NCC 0.88–0.97，残差中位 −9.1 ms（−21.4 到 −6.6 ms）。全部为负：鞋垫力比测力台早，这部分是鞋垫力相对其 IMU（鞋垫按 IMU 拟合）的固定偏差。同一 session 内相差约 ±7 ms，没有随时间的趋势，与直线的速率不矛盾，但精度不够把速率校到 ppm 级。
- **牛顿校核**：NCC 中位 0.24 → 0.32（0.17–0.32 → 0.27–0.42），9 个 session 全部提升。

### 局限与未做

- **周期动作的起始帧**：步行、跑步 trial 平移一个步态周期同样吻合，most likely 位置可能差一个周期，靠 margin 标出。很短的快走和跑步 trial（1–2 s，如 P09 的 FastGait、Running）各 cluster 指向不同位置，most likely 基本不可信。
- **速率的检验**：6 个 session 只有两个锚点，速率无从检验；P09 的速率是先验。QTM 的跨录制时间来自电脑系统时间，录制内的时间来自相机帧钟，两者不是同一个时钟，系统时间被校正时直线会被拉偏（P06）。
- **作者的起始帧**：最可靠的出路是向作者索取每个 trial 的裁剪起始帧（或未裁剪的 c3d），可以直接检验按内容找到的起始帧。尚未联系。
- **Physilog 幅值**：标定字段没有解出，按标称量纲换算（静止 |acc| 0.96–1.08 g），只影响幅值，不影响计时。
- **牛顿校核**在完整有效时段上计算，不仅取站立相；波形相关性偏弱。
