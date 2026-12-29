# GaitVibe（Dong 2026）

- **来源**：Dong, Rose & Noh 2026，*GaitVibe: A Floor Vibration Dataset for Accessible Gait Analysis in Daily Living*（Scientific Data，DOI 10.1038/s41597-026-07907-8）；Zenodo 记录 18345014（DOI 10.5281/zenodo.18345014；父记录 14574889；CC BY 4.0），`DATA_DIR` 为解压后的数据集根目录，包含：`Instructions.pdf`、`MATLAB scripts/`、`Stage 1_Gait Parameter Estimation/`、`Stage 2_ Kinematic and Kinetic Gait Analysis/`。
- **两阶段**：Stage 1 是 21 名成年人的正常步行（787 个 Vicon trial），只有 Vicon 与 4 个 geophone，**没有鞋垫**，不在本审查；Stage 2 是另外 21 名成年人、1049 个 Vicon trial，其中 19 人有 Moticon OpenGo 鞋垫（P1–P7、P10–P21，P8/P9 没有鞋垫），每人做正常步行和三种模拟异常步态（屈膝、足尖、拖足）。
- **本审查只做鞋垫**：Stage 2 `P<k>/Pressure Insole/` 的 OpenGo 文本导出，74 个 session（每人每个 condition 一段长记录，不是单个 trial）。鞋垫与 Vicon/geophone **不同步**（说明书 §4 与数据论文都写明），本审查不做 trial matching，只做**左右鞋垫之间的对齐**（第 2 节；为什么不做 mocap/geophone 对应见同节）。

## 1. 传感器位置与数据字段

### 设备与字段

| 设备 | 位置 | 原始测量 | 发布形式 |
|---|---|---|---|
| Moticon OpenGo 鞋垫（Insole3） | 两只鞋内 | 每脚 16 个压力传感器、三轴加速度计、三轴陀螺仪；总力与压力中心由鞋垫计算 | `P<k>/Pressure Insole/<condition>.txt`：OpenGo 软件的文本导出，表头为测量时间、duration、左右序列号、尺码；每行一个时刻，左右各 `pressure 1–16`（N/cm²）、`acceleration X/Y/Z`（g，含重力）、`angular X/Y/Z`（dps）、`total force`（N）、`center of pressure X/Y`（−0.5…+0.5），以及 P18 才有的 `steps[]` 列 |
| Vicon Nexus（10 台红外相机，100 Hz） | 走道两侧金属架 | 16 个下肢 marker 的轨迹、Plug-in Gait 关节角/力/力矩、步态参数与事件 | `P<k>/Vibe_MoCap/<trial>.csv`，5 段：`Gait Cycle Parameters`、`Events`、`Devices`（4 个 geophone，500 Hz）、`Model Outputs`、`Trajectories`。**本审查不读这些** |
| SM-24 geophone ×4（500 Hz） | 7 m × 2 m 走道两侧 | 4 通道原始电压（0–5 V，约 2.5 V 偏置，单位行误写 mm/s） | 与 Vicon 同一个 CSV 的 `Devices` 段。**本审查不读这些** |

本审查只使用鞋垫的每脚 6 个通道：`total force`、`acceleration X/Y/Z`、`center of pressure X/Y`，与共享 L/R 模型训练时的输入通道、单位一致（N、g、−0.5…0.5）。16 个压力格与陀螺仪不参与评分，但**右脚的这些列同样随校正在行方向平移**（见第 3 节的修正数据约定）。

### 文件结构与字段

- Stage 2 鞋垫文本：`P<k>/Pressure Insole/{walk,flex knee,toe walk,foot drag}.txt`，**74 个**：P1–P7、P10–P21 共 19 人；P7 只有 `walk`；P2 的 flex 拆成 `flex_knee_1.txt`、`flex_knee_2.txt`，其余人四个 condition 各一段。
- 大多数 txt 是 51 列（time + 左右各 25 列）；P18 的文件末尾多出 `right steps[]`、`left steps[]`，是 App 的稀疏步事件代码，**不是测量值**；拟合不读这两列；带类型的 alignment 中，右脚事件码随右脚准确平移，左脚事件码保留在参考时钟。
- 每个 txt 是一次 condition 的长记录，覆盖该 condition 下的多个 Vicon trial（名义 20 个正常 + 10 个异常 ×3），并包含站立、休息；所以左右审查以“一段导出”为单位，不是单个 trial。
- condition 与文件名一一对应：`walk`（正常步行）、`flex knee`（屈膝步态）、`toe walk`（足尖行走）、`foot drag`（拖足步态）；本审查的 74 个 session 按 P 编号与 condition 命名（`P1/walk`…）。

### 时间戳与缺样

- **共同网格**：每行 10 ms（`time` 列）；OpenGo 把两只鞋垫放到同一条时间轴上。部分文件有整行时间戳缺失，这些时间点补 NaN 帧。
- **两只脚的起止**：由每只脚第一个和最后一个有效帧，得右脚相对左脚的起点差 `start_off`、时长差 `span_diff` 与终点差 `end_off = start_off + span_diff`（ms）。这些差异主要来自两只鞋垫各自采集的起止与缺样，**不是时钟偏差的代理**（与 ImbalanSense 的关键区别）。
- **缺样**：每脚在 `[first, last]` 内的单侧空字段帧线性补齐（不超过 5 帧）；更长缺口标记为 `bad` 帧，不进入候选选择窗口，诊断扫描中则按编码器精确感受野屏蔽受其影响的输出步（判别头特征在窄切片内取公共干净步交集）。

## 2. 基于参照系统的对齐：哪些能做

| 类别 | 方法 | 能否做 | 说明 |
|---|---|---|---|
| 鞋垫 vs Vicon/geophone | 对齐、校核 | 不能（本审查不做） | 没有共同的参考时钟（mocap/geophone 分 trial 录制、每个 trial 没有精确开始时间），只能把 mocap/geophone 信号“贴”到 OpenGo session 上且有歧义；见下。 |
| 左右鞋垫 | 左右同步评分（L/R sync score） | 能，逐 session | 判断导出的左右脚是否同时；不同步时给出右脚应移动的量。 |

**鞋垫 vs Vicon/geophone 为什么不做**：

1. **没有参考时钟**：Vicon 与 geophone 同属一次 Nexus 录制、彼此硬件同步（同一 CSV 的 100 Hz 帧与 500 Hz 子帧），但鞋垫是独立平台、与它们没有共同时钟；mocap/geophone 是**按 trial 分别录制**的，每个 trial 的 CSV 只有帧号/子帧、没有精确的开始时间（也没有跨 trial 的墙钟），因此无法给鞋垫 session 一个可验证的绝对时间基准。
2. **只能尝试“贴”且有歧义**：要建立对应，只能把 mocap/geophone 的信号（足部 marker 加速度、关节角、geophone 波形等）往 OpenGo 的 condition 长记录上做信号层面的搜索匹配。歧义来自：一次鞋垫记录覆盖该 condition 的多个 trial；步态周期性使平移一个/半个步幅时同样吻合；左右脚也可能各自贴到不同位置；即使贴出一个候选，也没有独立时钟可以校验。因此本审查不做这项对应（它属于另一项工作），只做左右鞋垫之间的对齐。

**左右同步评分**（方法与 ImbalanSense 审计相同，详见 [ImbalanSense](imbalansense.md) 第 2 节）：左右两只鞋垫的波形不同（步态交替），不能直接互相关；用学习的对齐评分——一个保留时间分辨率的编码器（MoCo v3，CNN 主干不池化）把左脚窗口与右脚窗口各编码为嵌入序列，评分是逐时刻余弦的均值，只有两脚在同一时刻读取时才高。

- **正样本/负样本**：已审查公开数据集（hgom、humaps、kedl、prism、underpressure、wgpd、step2motion；各自有参照时钟）按各自审查校正把双脚放到参照时钟后的窗口为正样本；同一窗口右脚平移 30–200 ms 为负样本（避开整步幅/半步幅 ±40 ms）。只用双脚都在动的窗口（每脚力标准差 ≥ 50 N、至少 3 次加载起始）。
- **一条 session 的评分**：均匀放最多 9 个 7.68 s 窗口，右脚在 ±2.2 s 内逐 10 ms 平移，求各平移的评分并对窗口平均，得到评分曲线；记录放不下宽扫描时使用共享的 400 ms short sweep，未搜索的外侧保持 NaN。P(desync) 由两个判别头给出：Platt（零平移评分的逻辑回归）与 logistic（±200 ms 扫描的零平移评分、最高评分、最佳平移绝对值、峰尖锐度）；同步 ≤ 10 ms、不同步 ≥ 30 ms（10–30 ms 为灰区）。
- **校正**：候选锚点为 0（照导出）、+`start_off`（head）和 +`end_off`（tail），L/R 审计共用 `audit_core.lr_refine`。默认策略（`selection_mode: simple`）先过滤掉 `±common_support_radius_ms`（默认 ±300 ms）邻域内没有可用共同窗口的无效锚点，再在剩余所有候选平移的共同支撑窗口上（在 2.56–7.68 s 内取最大可行窗长，而非折半缩窗）统一打分并取平均分最高者（完全并列时取绝对位移最小者）。通过配置切换 `selection_mode: legacy` 可启用旧版受限自适应搜索（从 ±50 ms 起步、边界扩展至 200 ms / 25% 步幅周期、最小增益 0.02、整半步排除及弱峰窗口确认回退）。P(desync) 不参与选峰；候选超出宽扫描时另做局部扫描，校正后概率只是一致性检查。约定 `R'[i] = R[i + c]`，正 c 表示右脚数据前移。
- **与 ImbalanSense 的关系**：训练与校准**只用了 `cfg/train_lr.yaml` 中列出的已审查公开数据集**；ImbalanSense 与 GaitVibe 都不在训练语料、也不在校准集里（两者都没有 L/R 真值），它们只是这套模型的**应用对象**。模型由独立的训练入口 `src/train_lr.py` 训练并写到 `audit_ws/lr_model`；本审查在 `model` 阶段把模型包（编码器、归一化、两个判别头的权重、配置与模型级表）原样复制到输出目录的 `model/`，**不重训**。这也是 GaitVibe 页面 `training.html`/`calibration.html` 展示的是那些数据集上的训练/校准、而不是 GaitVibe 自身的原因。

## 3. 具体实施与发布

### 实现

统一入口为 `src/run_audit.py`，输入 `cfg/audit_gaitvibe.yaml`（顶层 `audit: gaitvibe`）即运行本审计；数据集实现在 `src/audits/gaitvibe/`（settings、data、fit、report、pages，`run.py` 为审计流程），共享算法见 `src/audit_core/`。安装 PyTorch（支持 CUDA）、scikit-learn、pandas 和 plotly 后运行：

```sh
python src/run_audit.py cfg/audit_gaitvibe.yaml [stage ...]
```

阶段依次为 model（把 `paths.model` 的模型包、heads 与模型级表复制到输出目录的 `model/`，含报告用的已审查数据集语料表）、fit、report、pages。本审计只做**推理**，没有训练阶段；模型由 `src/train_lr.py cfg/train_lr.yaml` 准备。

输出目录生成：

- `index.html`：74 个 session 一行。列为 session（Subject/Condition）、Timing、导出时的 P(desync)（两个判别头）、我们的校正（平移、候选、校正后 P(desync)）和左右起止差；每个 session 一页（交互式）：导出时与校正后的左右总力在同一时间轴上，下方是评分对右脚平移的曲线、三个候选与校正；
- `gaitvibe.html`、`training.html`、`calibration.html`：GaitVibe 汇总（最佳平移 vs 终点差、校正前后 P、注入平移的标记率、候选分布）；共享模型在已审查数据集上的训练曲线与留出会话校准（两页都注明无 ImbalanSense/GaitVibe 数据）；
- `report.md`；`gaitvibe.csv`（逐 session × 注入平移的评分与 P）、`gaitvibe_corrected.csv`（逐 session 的校正与校正前后 P）、`gaitvibe_curves.npz`（评分曲线）；
- `gaitvibe_alignment.json`（修正数据的发布，见下）。alignment 与校正 CSV 包含 `initial_correction_ms`、搜索半径/上限、`refinement_status`、`score_gain`、`stride_ms`、边界/周期标记与 `rescue_*` 窗口确认诊断；单记录图标出初始和最终校正。

测试：`src/tests/test_gaitvibe.py`（读取层不变量）与 `src/tests/test_reconstruct.py`（含 GaitVibe 的读格点校验与 tail 修正复原）。

### 局限与未做

- **没有真值**：GaitVibe 没有鞋垫的左右参考系统。检验靠共享模型的留出公开数据训练/评估（`src/train_lr.py`），以及双支撑比例与 Vicon 步态参数的定性对照；这些是支持性证据，不是 L/R 真值。
- **周期性歧义**：稳态步行的评分在平移一个步幅或半步幅时也可能高（训练负样本避开了这些平移，但推理时不能排除），单凭评分无法区分“真实偏移”与“周期混叠”。
- **只检常数平移**：每个 session 只给一个行平移，session 内的时钟漂移、丢样造成的跳变不在判别范围内；长记录中的漂移可能不可忽略，但无法从数据中单独识别。
- **校正在三个候选的邻域取峰，不做全局搜索**：默认 `simple` 策略只在有效 0/head/tail 锚点的 `±common_support_radius_ms` 共同支撑集上选峰（`legacy` 模式下另加步幅周期、增益与窗口确认约束），邻域之外的高峰不会自动成为校正。ImbalanSense、GaitVibe 与 Wipperman 使用同一搜索规则，但端点锚点的可信程度不同：ImbalanSense 的评分支持两脚同时结束的假设，GaitVibe 的起止差还可能来自各自采集范围和缺样，因此不是独立的时钟偏差真值。
- **弱证据 session**：部分 session 校正后 Platt 仍高于阈值；这些校正应视为“最佳猜测”而非确定值，详见[校正后高概率检查](../observation/lr_high_desync.md)。
- **数据质量**：部分文件缺整行时间戳、部分文件有长缺口；这些帧不进入候选选择窗口，诊断评分中按编码器感受野屏蔽受影响的输出步。P18 的文件多两个 `steps[]` 列（拟合不读；重建时右脚事件码随流平移）。`total force` 未按体重标定，stance/双支撑会系统性偏高。
- **异常步态是模拟的**：Stage 2 的四种步态由典型发育成年人在专家指导下模仿，不是患者；condition 层面的结论只说明“模拟模式”与文献/ Vicon 一致，不能直接外推到临床人群。
- **与 Vicon/geophone 没有对应**：本审查不建立 mocap/geophone 与鞋垫的时间对应（没有参考时钟、分 trial 录制且没有精确开始时间、只能信号“贴”且有歧义，见第 2 节）；`Model Outputs` 的关节力是模型输出、不是测力台 GRF，也不能作为鞋垫力的参照。
- **步行段检测的空白**：个别记录因长缺口或记录结构无法得到可用的步行段，其步态参数无法计算。

### 修正数据的发布

- 发布目录中的 `gaitvibe_alignment.json`：每个 session 的 `correction_ms` / `correction_rows`、候选、校正前后的 P(desync)（两个判别头）、时序与缺样信息、`file`（原始 txt 的相对路径）。先把缺失时间行恢复为 NaN 帧，再按完整 10 ms 网格平移：**校正后的右脚第 i 帧取该网格上右脚第 i + c 帧**（`R'[i] = R[i + c]`）；这里的帧号不是原始文件的行号。正 c 表示右脚在导出中偏晚；超出导出边界的帧留空。所有右脚列（16 压力、加速度、角速度、总力、CoP）一起平移；P18 的 `right steps[]` 事件码按相同行数平移且不插值，左脚样本与事件代码保留原始时间和值（左脚为参照）；未带类型的 alignment 按行号重建。
- **时间网格与文件行号的区别**：恢复缺失时间行会改变部分记录在原有时间点上的右脚值；该差别来自时间网格，不是校正参数、评分曲线或模型变化。下游应使用 `time` 列定位样本，不能假定重建 CSV 与原始导出逐行对应。
- `coverage`：左脚列 = reference；右脚列 = corrected；P18 的右脚 `steps[]` 列 = corrected（离散步事件代码随所属脚平移）；Vicon/geophone CSV = not corrected（本审查不使用、也无需修正）；`P<k>.go` = not corrected（本审查读 txt 导出）。
- `caveats` 记录无真值、导出时不同步、校正后仍不同步、长缺口与步事件列等状态，逐 session 的判定见文件内容。
- 仓库中的独立 `src/reconstruct.py`（不复制到输出目录）：`python src/reconstruct.py ALIGNMENT_JSON DATA_DIR P13/toe_walk --out corrected.csv`，从原始 txt 与 alignment 文件重建修正后的数据；`--list` 列出 74 个 session。
- 复现：`python src/run_audit.py cfg/audit_gaitvibe.yaml`；测试 `src/tests/test_gaitvibe.py`、`src/tests/test_reconstruct.py`。

### 校正后概率的解释

P(desync) 是学习模型的一致性诊断，不是独立时间真值。校正后概率仍高的解释、两个判别头的差异以及搜索遗漏的识别见[校正后高概率检查](../observation/lr_high_desync.md)。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。L/R 缺样、候选比较与 selection 文件见[左右脚与独立重建](../reference_interpolation.md#左右脚与独立重建)。
