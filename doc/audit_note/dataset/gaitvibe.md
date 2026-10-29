# GaitVibe（Dong 2026）

- **来源**：Dong, Rose & Noh 2026，*GaitVibe: A Floor Vibration Dataset for Accessible Gait Analysis in Daily Living*（Scientific Data，DOI 10.1038/s41597-026-07907-8）；Zenodo 记录 18345014（DOI 10.5281/zenodo.18345014；父记录 14574889；CC BY 4.0），解压在 `data/public/GaitVibe`：`Instructions.pdf`、`MATLAB scripts/`、`Stage 1_Gait Parameter Estimation/`、`Stage 2_ Kinematic and Kinetic Gait Analysis/`、`_extraction_complete.json`。
- **两阶段**：Stage 1 是 21 名成年人的正常步行（787 个 Vicon trial），只有 Vicon 与 4 个 geophone，**没有鞋垫**，不在本审查；Stage 2 是另外 21 名成年人、1049 个 Vicon trial，其中 19 人有 Moticon OpenGo 鞋垫（P1–P7、P10–P21，P8/P9 没有鞋垫），每人做正常步行和三种模拟异常步态（屈膝、足尖、拖足）。
- **本审查只做鞋垫**：Stage 2 `P<k>/Pressure Insole/` 的 OpenGo 文本导出，74 个 session（每人每个 condition 一段长记录，不是单个 trial），按 txt 头 duration 合计 4.13 h。鞋垫与 Vicon/geophone **不同步**（说明书 §4 与数据论文都写明），本审查不做 trial matching，只做**左右鞋垫之间的对齐**（第 2 节；为什么不做 mocap/geophone 对应见同节）。

## 1. 传感器位置与数据字段

### 设备与字段

| 设备 | 位置 | 原始测量 | 发布形式 |
|---|---|---|---|
| Moticon OpenGo 鞋垫（Insole3） | 两只鞋内 | 每脚 16 个压力传感器、三轴加速度计、三轴陀螺仪；总力与压力中心由鞋垫计算 | `P<k>/Pressure Insole/<condition>.txt`：OpenGo 软件的文本导出，表头为测量时间、duration、左右序列号、尺码；每行一个时刻，左右各 `pressure 1–16`（N/cm²）、`acceleration X/Y/Z`（g，含重力）、`angular X/Y/Z`（dps）、`total force`（N）、`center of pressure X/Y`（−0.5…+0.5），以及 P18 才有的 `steps[]` 列 |
| Vicon Nexus（10 台红外相机，100 Hz） | 走道两侧金属架 | 16 个下肢 marker 的轨迹、Plug-in Gait 关节角/力/力矩、步态参数与事件 | `P<k>/Vibe_MoCap/<trial>.csv`，5 段：`Gait Cycle Parameters`、`Events`、`Devices`（4 个 geophone，500 Hz）、`Model Outputs`、`Trajectories`。**本审查不读这些** |
| SM-24 geophone ×4（500 Hz） | 7 m × 2 m 走道两侧 | 4 通道原始电压（0–5 V，约 2.5 V 偏置，单位行误写 mm/s） | 与 Vicon 同一个 CSV 的 `Devices` 段。**本审查不读这些** |

本审查只使用鞋垫的每脚 6 个通道：`total force`、`acceleration X/Y/Z`、`center of pressure X/Y`，与 ImbalanSense 审计训练 L/R 编码器时的输入通道、单位一致（N、g、−0.5…0.5）。16 个压力格与陀螺仪不参与评分，但**右脚的这些列同样随校正在行方向平移**（见第 3 节的修正数据约定）。

### 文件结构与字段（实测）

- Stage 2 鞋垫文本：`P<k>/Pressure Insole/{walk,flex knee,toe walk,foot drag}.txt`，**74 个**：P1–P7、P10–P21 共 19 人；P7 只有 `walk`；P2 的 flex 拆成 `flex_knee_1.txt`、`flex_knee_2.txt`，其余人四个 condition 各一段。
- 70 个 txt 是 51 列（time + 左右各 25 列），P18 的 4 个是 53 列：末尾多出 `right steps[]`、`left steps[]`，是 App 的稀疏步事件代码，**不是测量值**；本审查不读、也不平移这两列。
- 每个 txt 是一次 condition 的长记录（86–386 s，中位 200 s），覆盖该 condition 下的多个 Vicon trial（名义 20 个正常 + 10 个异常 ×3），并包含站立、休息；所以左右审查以"一段导出"为单位，不是单个 trial。
- condition 与文件名一一对应：`walk`（正常步行）、`flex knee`（屈膝步态）、`toe walk`（足尖行走）、`foot drag`（拖足步态）；本审查的 74 个 session 按 P 编号与 condition 命名（`P1/walk`…）。

### 时间戳（实测，74 条）

- **共同网格**：每行 10 ms（`time` 列）；OpenGo 把两只鞋垫放到同一条时间轴上。16 个文件有整行时间戳缺失，共 196 行（这些时间点补 NaN 帧）。
- **两只脚的起止**：由每只脚第一个和最后一个有效帧，得右脚相对左脚的起点差 `start_off`、时长差 `span_diff` 与终点差 `end_off = start_off + span_diff`（ms）。
  - `start_off` 中位 −40 ms（−1400…+240 ms）；`end_off` 中位 +10 ms（−1060…+550 ms）；这些差异主要来自两只鞋垫各自采集的起止与缺样，**不是时钟偏差的代理**（第 3 节与 ImbalanSense 的关键区别）。
- **时序类别**（按 40 ms）：两端都对齐 23 条；只有起点对齐 8 条；只有终点对齐 22 条；都不对齐但时长相同 2 条；都不对齐 19 条。
- **缺样**：每脚在 `[first, last]` 内的空字段帧合计 4327（左）/ 4635（右）；99.4% 的空缺段长度 ≤ 5 帧，线性补齐；更长的缺口（>5 帧）共 1029 帧、分布在 24 个文件，不参与任何评分窗口（`bad` 帧）。

## 2. 基于参照系统的对齐：哪些能做

| 类别 | 方法 | 能否做 | 说明 |
|---|---|---|---|
| 鞋垫 vs Vicon/geophone | 对齐、校核 | 不能（本审查不做） | 没有共同的参考时钟（mocap/geophone 分 trial 录制、每个 trial 没有精确开始时间），只能把 mocap/geophone 信号“贴”到 OpenGo session 上且有歧义；见下。 |
| 左右鞋垫 | 左右同步评分（L/R sync score） | 能，逐 session | 判断导出的左右脚是否同时；不同步时给出右脚应移动的量。 |

**鞋垫 vs Vicon/geophone 为什么不做**：

1. **没有参考时钟**：Vicon 与 geophone 同属一次 Nexus 录制、彼此硬件同步（同一 CSV 的 100 Hz 帧与 500 Hz 子帧），但鞋垫是独立平台、与它们没有共同时钟；mocap/geophone 是**按 trial 分别录制**的，每个 trial 的 CSV 只有帧号/子帧、没有精确的开始时间（也没有跨 trial 的墙钟），因此无法给鞋垫 session 一个可验证的绝对时间基准。
2. **只能尝试“贴”且有歧义**：要建立对应，只能把 mocap/geophone 的信号（足部 marker 加速度、关节角、geophone 波形等）往 OpenGo 的 condition 长记录上做信号层面的搜索匹配。歧义来自：一次鞋垫记录覆盖该 condition 的多个 trial；步态周期性使平移一个/半个步幅时同样吻合；左右脚也可能各自贴到不同位置；即使贴出一个候选，也没有独立时钟可以校验。因此本审查不做这项对应（它属于另一项工作），只做左右鞋垫之间的对齐。

**左右同步评分**（方法与 ImbalanSense 审计相同，详见 `doc/audit_note/dataset/imbalansense.md` 第 2 节）：左右两只鞋垫的波形不同（步态交替），不能直接互相关；用学习的对齐评分——一个保留时间分辨率的编码器（MoCo v3，CNN 主干不池化）把左脚窗口与右脚窗口各编码为嵌入序列，评分是逐时刻余弦的均值，只有两脚在同一时刻读取时才高。

- **正样本/负样本**：六个已审查公开数据集（hgom、humaps、kedl、prism、underpressure、wgpd；58.4 h，各自有参照时钟）按各自审查校正把双脚放到参照时钟后的窗口为正样本；同一窗口右脚平移 30–200 ms 为负样本（避开整步幅/半步幅 ±40 ms）。只用双脚都在动的窗口（每脚力标准差 ≥ 50 N、至少 3 次加载起始）。
- **一条 session 的评分**：均匀放最多 9 个 7.68 s 窗口，右脚在 ±2.2 s 内逐 10 ms 平移，求各平移的评分并对窗口平均，得到评分曲线。P(desync) 由两个判别头给出：Platt（零平移评分的逻辑回归）与 logistic（±200 ms 扫描的零平移评分、最高评分、最佳平移绝对值、峰尖锐度）；同步 ≤ 10 ms、不同步 ≥ 30 ms（10–30 ms 为灰区）。
- **校正**：候选平移为 0（照导出）、+`start_off`（两只脚同时开始，head）、+`end_off`（两只脚同时结束，tail）；每个候选在 ±50 ms 内取评分曲线的局部峰，评分最高者为校正；候选超出 ±2.2 s 扫描时，以它为中心另做一次扫描。约定 `R'[i] = R[i + c]`：正 c 表示右脚在导出中偏晚、其数据前移。校正后再评分（P(desync) after）。
- **与 ImbalanSense 的关系**：训练与校准**只用了上述六个公开数据集**；ImbalanSense 与 GaitVibe 都不在训练语料、也不在校准集里（两者都没有 L/R 真值），它们只是这套模型的**应用对象**。模型由 ImbalanSense 审计训练并持有（`src/audits/imbalansense/`、`audit_ws/imbalansense/`）；本审查把它复制到 `audit_ws/gaitvibe/model/`（best.pt、norm.npz、heads.json 与源文件 md5 相同），**不重训**。这也是 GaitVibe 页面 `training.html`/`calibration.html` 展示的是那六个数据集上的训练/校准、而不是 GaitVibe 自身的原因。

## 3. 具体实施与结果

### 实现

实现为 `src/audit_gaitvibe.py`（入口）和 `src/audits/gaitvibe/`（settings、data、fit、report、pages），设置在 `cfg/audit_gaitvibe.yaml`，在 mamba 环境（PyTorch CUDA、scikit-learn、pandas、plotly）中运行：

```sh
mamba run -n gcs python src/audit_gaitvibe.py cfg/audit_gaitvibe.yaml [stage ...]
```

阶段依次为 model（把 ImbalanSense 审计的模型、heads 与模型级表复制到 `audit_ws/gaitvibe/model/`，含报告用的六数据集语料表）、fit、report、pages。整条流水线约 12 s（RTX 5090：模型复制与 74 个 session 评分 9 s，report + 74 个 session 页面约 2 s），因为只做**推理**、没有训练阶段。

产物在 `audit_ws/gaitvibe/`：

- `index.html`：74 个 session 一行。列为 session（Subject/Condition）、Timing、导出时的 P(desync)（两个判别头）、我们的校正（平移、候选、校正后 P(desync)）和左右起止差；每个 session 一页（交互式）：导出时与校正后的左右总力在同一时间轴上，下方是评分对右脚平移的曲线、三个候选与校正；
- `gaitvibe.html`、`training.html`、`calibration.html`：GaitVibe 汇总（最佳平移 vs 终点差、校正前后 P、注入平移的标记率、候选分布）；共享模型在六数据集上的训练曲线与留出会话校准（两页都注明无 ImbalanSense/GaitVibe 数据）；
- `report.md`；`gaitvibe.csv`（逐 session × 注入平移的评分与 P）、`gaitvibe_corrected.csv`（逐 session 的校正与校正前后 P）、`gaitvibe_curves.npz`（评分曲线）；
- `gaitvibe_alignment.json` 与 `reconstruct.py`（修正数据的发布，见下）。

测试：`src/tests/test_gaitvibe.py`（读取层不变量，约 6 s）与 `src/tests/test_reconstruct.py`（含 GaitVibe 的读格点校验与 tail 修正复原，约 5 s）。

### 结果

- **74 个 session 全部可判**（至少有一个双脚都在动的窗口）。
- **照导出的 P(desync)**：logistic 判 39 条（53%）不同步，Platt 28 条（38%）。

| 时序类别 | 条数 | logistic | Platt |
|---|---|---|---|
| 两端都对齐 | 23 | 35% | 17% |
| 只有起点对齐 | 8 | 62% | 50% |
| 只有终点对齐 | 22 | 45% | 32% |
| 整段平移，时长相同 | 2 | 100% | 50% |
| 都不对齐 | 19 | 74% | 63% |

| condition | 条数 | logistic | Platt |
|---|---|---|---|
| walk | 19 | 42% | 32% |
| toe_walk | 18 | 39% | 28% |
| flex_knee | 17 | 71% | 41% |
| flex_knee_1 / flex_knee_2 | 2 | 0% | 0% |
| foot_drag | 18 | 67% | 56% |

  两个判别头的标记一致率 82%（彼此不同的 session 集中在判别边界附近）。按 condition 看，flex_knee 与 foot_drag 的 logistic 标记率明显更高。

- **残差与时间戳假设**：评分峰偏离零、且时间戳假设落在扫描范围内（30–200 ms）的 session 中，最佳平移落在 tail（`end_off`）±20 ms 内的占 59%（22 个），落在 head（`start_off`）±20 ms 内的只占 13%（30 个），最佳平移中位数 35 ms——与 ImbalanSense"两只鞋垫同时结束"的单一模式不同，GaitVibe 的左右偏移没有统一的时间戳解释。
- **时间戳代理标签**：以 `|end_off|` 为代理（≤ 10 ms 为同步 19 条，≥ 30 ms 为不同步 42 条）时，logistic AUROC 0.630、Platt 0.586，远低于 ImbalanSense 的 0.97/0.99。**这不是模型退化**：GaitVibe 的 `start/end_off` 主要是两只鞋垫各自采集的起止差与缺行，不是时钟偏差的代理（ImbalanSense 里两只鞋垫总是同时结束，`end_off` 才是可信代理）。
- **校正**：74 个 session 都给出校正。
  - 校正量：中位 +15 ms（5–95%：−50…+135 ms）；58 条 |c| ≤ 50 ms、66 条 ≤ 100 ms、35 条 ≥ 30 ms；8 条 |c| ≥ 100 ms（其中 7 条 ≥ 150 ms）；47 条为正（右脚偏晚，数据前移）、16 条为负、11 条为零。
  - 候选：`as exported = head = tail` 33 条、`as exported = tail` 24 条、`tail` 8 条、`head = tail` 4 条、`as exported` 3 条、`as exported = head` 2 条。绝大多数候选一致，落到单一 `tail`/`head` 的是偏移较大的 session。
  - 大修正（|c| ≥ 100 ms）：

| session | 校正 | 候选（`start_off` / `end_off`） | 说明 |
|---|---|---|---|
| P13/toe_walk | −1050 ms | tail（−1400 / −1060） | 全场最大；两个时间戳锚点都指向约 −1 s |
| P6/toe_walk | −610 ms | tail（−530 / −600） | ≈ 1 个半步长（该 session 步幅约 1250 ms，半步 625 ms，差 15 ms），见局限 |
| P11/flex_knee | +300 ms | head = tail（240 / 310） | 两个锚点一致，但评分峰只有 0.31、校正后 Platt 仍 0.60 |
| P6/walk | +280 ms | head = tail（230 / 240） | 两个锚点一致 |
| P1/foot_drag | −240 ms | tail（−330 / −240） | 终点锚点精确 |
| P11/walk | +220 ms | tail（90 / 220） | start 与 end 锚点差 130 ms，取 tail |
| P16/foot_drag | +180 ms | head = tail（150 / 200） | 评分峰 0.30、校正后 Platt 仍 0.64 |
| P5/foot_drag | +110 ms | tail（−120 / +90） | start 与 end 符号相反，取 tail |

  - 校正后：logistic 0 条判不同步；Platt 仍有 10 条 ≥ 0.5（P11/flex_knee、P14/flex_knee、P16/foot_drag、P17/flex_knee、P18/flex_knee、P19/flex_knee、P20/flex_knee、P19/foot_drag、P20/foot_drag、P21/foot_drag），这些 session 的评分峰低、峰形平缓，是**弱证据**，不宜当作"已确证同步"。
  - 校正后残余：73/74 的 |best shift| ≤ 10 ms（唯一例外 P4/foot_drag 为 20 ms，其候选 `as exported = tail` 说明曲线在 0/20 ms 附近有双峰）。

### 值得人再看一眼的 session

- **大修正**（上一小节表）：优先看 P6/toe_walk（−610 ms ≈ 半步长，周期性歧义最需要人确认）、P13/toe_walk（−1050 ms）、P11/flex_knee 与 P16/foot_drag（大修正但评分证据弱）。
- **弱证据**：校正后 Platt 仍 ≥ 0.5 的 10 个（见上），尤其 P11/flex_knee、P16/foot_drag、P19/foot_drag；这些 session 的评分曲线较平。
- **单点**：P2/flex_knee_1（校正选 0，但两脚仍偏同相）；P4/foot_drag（校正后残余 20 ms，候选 `as exported = tail`）；P16/toe_walk（`end_off` = +550 ms 但只修 +60 ms，且该文件缺 31 行时间戳——大 end 差更像尾部数据缺失）；P7/walk（`start/end_off` −250/−190 ms，但只修 −50 ms）。

### 局限与未做

- **没有真值**：GaitVibe 没有鞋垫的左右参考系统。检验靠留出公开数据（ImbalanSense 审计的训练/评估），以及双支撑比例与 Vicon 步态参数的定性对照；这些是支持性证据，不是 L/R 真值。
- **周期性歧义**：稳态步行的评分在平移一个步幅或半步幅时也可能高（训练负样本避开了这些平移，但推理时不能排除）。P6/toe_walk 的 −610 ms 恰约半步长；P13/toe_walk 的 −1050 ms 接近一个步幅（约 1220 ms）。前者有双支撑回落的支持，后者有双支撑略降与 Vicon 步时不对称改善的支持，但都无法仅凭评分区分"真实偏移"与"周期混叠"。
- **只检常数平移**：每个 session 只给一个行平移，session 内的时钟漂移、丢样造成的跳变不在判别范围内（一段 condition 记录最长 386 s，漂移可能不可忽略但无法从数据中单独识别）。
- **校正在三个候选附近取分，不做全局搜索**：算法先对 0（照导出）、+`start_off`（head）、+`end_off`（tail）三个时间戳假设**各在 ±50 ms 内取评分曲线的局部峰**，再在这三个峰里取评分最高者——所以取的是"三个候选邻域里的最高峰"，不是整条 ±2.2 s 曲线的全局最高峰。离三个假设都超过 50 ms 的位置（例如周期混叠处）即使评分更高也不会成为候选；如果真实偏移落在那里，校正只能退而取某个锚点邻域内的峰，可能因此取错。**ImbalanSense 审计用的是同一个算法**（其审查记录里同一句已经写明"校正只在三个候选附近找峰，不做全局搜索"）；区别在锚点的可靠性：ImbalanSense 的两只鞋垫同时结束（评分与时间戳一致支持这一点），`end_off` 是可信的时钟偏差代理（相关记录中 87% 的评分峰落在 `end_off` ±20 ms 内，718/720 条校正落在 tail 候选上），三个候选因此可信；GaitVibe 的 `start/end_off` 主要来自两只鞋垫各自采集的起止与缺样、不是时钟偏差代理，真实偏移可能不在任一候选邻域内，这个限制在这里更实质（见上面的周期混叠讨论）。
- **弱证据 session**：10 个校正后 Platt 仍 ≥ 0.5；这些 session 的校正应视为"最佳猜测"而非确定值（见上）。
- **数据质量**：16 个文件缺 196 行时间戳、24 个文件有 1029 帧长缺口；这些帧不参与窗口。P18 的 4 个文件多两个 `steps[]` 列（不读、不平移）。`total force` 未按体重标定，stance/双支撑会系统性偏高。
- **异常步态是模拟的**：Stage 2 的四种步态由典型发育成年人在专家指导下模仿，不是患者；condition 层面的结论只说明"模拟模式"与文献/ Vicon 一致，不能直接外推到临床人群。
- **与 Vicon/geophone 没有对应**：本审查不建立 mocap/geophone 与鞋垫的时间对应（没有参考时钟、分 trial 录制且没有精确开始时间、只能信号“贴”且有歧义，见第 2 节）；`Model Outputs` 的关节力是模型输出、不是测力台 GRF，也不能作为鞋垫力的参照。
- **步行段检测的空白**：P20/foot_drag 的鞋垫记录未得到可用的步行段（长缺口/记录结构），该 session 的步态参数无法计算。

### 修正数据的发布

- `audit_ws/gaitvibe/gaitvibe_alignment.json`：每个 session 的 `correction_ms` / `correction_rows`、候选、校正前后的 P(desync)（两个判别头）、时序与缺样信息、`file`（原始 txt 的相对路径）。先把缺失时间行恢复为 NaN 帧，再按完整 10 ms 网格平移：**校正后的右脚第 i 帧取该网格上右脚第 i + c 帧**（`R'[i] = R[i + c]`）；这里的帧号不是原始文件的行号。正 c 表示右脚在导出中偏晚；超出导出边界的帧留空。所有右脚列（16 压力、加速度、角速度、总力、CoP）一起平移；P18 的 `right steps[]` 不平移，左脚样本与事件代码保留原始时间和值（左脚为参照）。
- 重建兼容性：相对于旧版直接按现存文件行平移，16 条缺时间行的记录共补回 196 帧；其中 8 条在原有时间点上的右脚值也会变化。其余 58 条重建结果完全一致。这修复了重建脚本与审计读取器的网格差异；校正参数表、评分曲线、模型及校正量不变。下游应使用 `time` 列定位样本，不能假定重建 CSV 与原始导出逐行对应。
- `coverage`：左脚列 = reference；右脚列 = corrected；P18 的 `steps[]` 列 = not corrected（稀疏步事件代码）；Vicon/geophone CSV = not corrected（本审查不使用、也无需修正）；`P<k>.go` = not corrected（本审查读 txt 导出）。
- `caveats`：`no ground truth` 74；`out of sync as exported (logit)` 39；`still out of sync after the correction` 10；`long gaps` 24；`step event columns` 4。
- `reconstruct.py`（与 alignment 文件放在一起，独立于本仓库；仓库内同一脚本为 `src/reconstruct.py`）：`python src/reconstruct.py audit_ws/gaitvibe/gaitvibe_alignment.json data/public/GaitVibe P13/toe_walk --out corrected.csv`，从原始 txt 与 alignment 文件重建修正后的数据；`--list` 列出 74 个 session。
- 复现：`mamba run -n gcs python src/audit_gaitvibe.py cfg/audit_gaitvibe.yaml`；测试 `src/tests/test_gaitvibe.py`、`src/tests/test_reconstruct.py`。


### 对校正后高 P(desync) 的进一步检查（2026-10-29）

10 条 Platt 标记全部已在完整 ±2.2 s 扫描的最高平均评分处（0.190–0.343），±200 ms 检查的最佳残差均为 0；logistic 全部低于 0.5。Platt 只读零点绝对评分，在约 0.343 处达到 P=0.5，因此仍给出高值。部分记录各窗口最佳位置变化明显（例如 P14/flex_knee 为 −120…+100 ms）；这可能是时间非平稳或模型响应不稳定，无法仅靠这些弱评分认定漂移。没有更好的常数平移证据，保留校正与概率，不修改判别头或阈值。

index 保持原来的栏目，`P(desync) after` 列仍表示 logistic；其含义在说明中明确，两个 head 的 after 值保留在单记录页面、逐记录报告与 alignment 中。逐记录校正参数表 `gaitvibe_corrected.csv`、评分曲线与模型参数未因此改变；重建波形 CSV 的网格修复见上一节。本节是 2026-10-29 的专项分析结论；报告与 index 的标记数、评分范围和局部残差统计从当前结果计算，不把本节的全局峰结论套用到后续运行。三数据集评估中的 P4/foot_drag +70→+90 ms 是另一个非高概率会话的候选改善，尚未替换 GaitVibe 现有数值发布。

详见 `doc/audit_note/observation/lr_high_desync.md`；机器可读的逐窗口和逐会话结果在 `audit_ws/lr_refinement_evaluation/high_after*.csv`。
