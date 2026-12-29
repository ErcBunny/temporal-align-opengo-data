# ImbalanSense（Liu 2026）

- **来源**：Liu et al. 2026, *ImbalanSense: Smart Insole Data for Gait Imbalance Detection*，Zenodo（DOI 10.5281/zenodo.20924766），`DATA_DIR` 为解压后的数据集根目录，包含：`raw_recordings/`（720 个 OpenGo 文本导出）、`metadata.csv`、`ml_data.csv`、`extracted_features/`、`code/`（压缩包也在，`extracted_features.zip`、`code.zip`）、`README.md`。
- **规模**：40 名受试者（user1–user41，缺 user33），每人 18 次步行：light、medium、heavy 三个区组，各重复两次“正常行走 → 静态 VR → VR 中模拟地震晃动”（`norm`、`vr`、`shaking`，各 240 次）。区组名只对 `shaking` 表示晃动强度。
- **只有鞋垫**：没有光学、测力台或其他参照系统，所以只能做左右审查（第 2 节）。

## 1. 传感器位置与数据字段

### 设备与字段

| 设备 | 位置 | 原始测量 | 发布形式 |
|---|---|---|---|
| Moticon OpenGo 鞋垫 | 两只鞋内 | 每脚 16 个压力传感器、三轴加速度计、三轴陀螺仪；总力和压力中心由鞋垫计算 | `raw_recordings/<id>.txt`：OpenGo 软件的文本导出，表头 `# Start timestamp`（Unix ms）、`# Duration`、左右鞋垫序列号、尺码；每行一个时刻，左右各 `pressure 1–16`（N/cm²）、`acceleration X/Y/Z`（g，含重力）、`angular X/Y/Z`（deg/s）、`total force`（N）、`center of pressure X/Y`（−0.5…0.5），以及步态事件标记 |

文件名为 `<受试者>-<区组><重复>-<条件>.txt`（如 `user31-medium2-shaking`）。`metadata.csv` 每条一行：受试者、身高、鞋码、腿长、鞋垫尺码、条件、区组、时长、左右步态周期数。单位与 OpenGo 的 `.go` 文件一致，与第 3 节训练用的公开数据集一致（核对过各通道的均值和标准差）。

### 时间戳与丢样

- **时间轴**：每行 10 ms（`time` 列，100 Hz）。OpenGo 把两只脚都按各自鞋垫的绝对时间戳放到同一条时间轴上；某只脚还没开始、已经结束或丢样的行，该脚为空。
- **两只脚的起止**：由每只脚第一个和最后一个非空行，得到右脚相对左脚的起点差 `start_off`、时长差 `span_diff` 和终点差 `end_off = start_off + span_diff`（ms）。`start_off` 与 `end_off` 因记录而异，同一受试者的各次记录之间也没有固定偏移；不能把某个设备的常数平移当作这两条时间戳的替代。
- **丢样**：两只脚中间都可能有空行。不超过 5 行（50 ms）的缺口线性补齐；更长缺口不进入候选选择窗口，诊断扫描中则按编码器精确感受野屏蔽受缺口影响的输出步（判别头特征在窄切片内取公共干净步交集）。

## 2. 配对与左右同步评分

| 类别 | 方法 | 能否做 | 说明 |
|---|---|---|---|
| 鞋垫 vs 参照系统 | — | 不能 | 没有光学、测力台或其他传感器 |
| 左右鞋垫 | 左右同步评分（L/R sync score） | 能，逐条记录 | 判断导出的左右脚是否同时；不同步时给出右脚应移动的量 |

**左右同步评分**：左右两只鞋垫的波形不同（步态交替），不能直接互相关。改用学习的对齐评分：一个保留时间分辨率的编码器（MoCo v3，CNN 主干不做池化）把左脚窗口和右脚窗口各编码成嵌入序列，评分为逐时刻余弦的均值，只有两只脚在同一时刻读取时才高。

- **正样本**：已审查的公开数据集（hgom、humaps、kedl、prism、underpressure、wgpd、step2motion），每只脚按其审查校正放到参照时钟上，再把两只脚重采样到同一 10 ms 网格：按构造同步（误差为校正的几毫秒）。校正较弱或带质量标记的 take 不用（两脚校正后 NCC 达到 `cfg/train_lr.yaml` 的 `corpus.min_ncc`，且没有 small margin 之外的质量标记）。各审查的对齐参数文件都给出逐脚标记；small margin 不参与排除：周期步态（跑台、步道）平移一个步幅几乎同样吻合，但各审查都从作者的放置出发，误差远小于一个步幅，这个标记不说明校正可疑。通道为每脚总力、加速度 X/Y/Z、压力中心 X/Y。单位统一为 OpenGo 的：WearGait-PD 的加速度由 m/s² 换成 g；PRISM 的力（N/kg）乘体重，其加速度 X、Y 互换（静立时各轴均值和标准差与 OpenGo 的 X、Y 互换后一致）。
- **负样本**：同一窗口，右脚平移 30–200 ms；平移落在窗口步幅（由力的自相关求得）的整数倍或半倍 ±40 ms 内的重抽，避免右脚对上另一步而看似同步。
- **只用双脚都在动的窗口**：每脚力的标准差至少 50 N、窗口内至少 3 次加载起始。站立、坐姿没有时间信息，不学也不判。
- **一条记录的评分**：在记录上均匀放最多 9 个窗口（7.68 s；只用可用的），右脚在 ±2.2 s 内逐 10 ms 平移，求各平移的评分并对窗口取平均，得到评分曲线；记录放不下宽扫描时使用共享的 400 ms short sweep，未搜索的外侧保持 NaN。
- **两个判别头**，输出 P(desync)：
  - Platt：零平移评分的逻辑回归；
  - logistic：±200 ms 扫描内的零平移评分、最高评分、最佳平移的绝对值和峰的尖锐度。
  - 两者都在留出受试者的 20 s 会话上拟合，同步与不同步两类等权（相当于 50% 先验）。同步：平移 ≤ 10 ms；不同步：≥ 30 ms（到 2 s）；10–30 ms 为灰区，不参与拟合。
  - 每个注入的平移从该会话的评分曲线上读出（窗口固定），不是对右脚实际平移后重算；两者的差别只在可用窗口的选取和会话两端。
- **校正**：候选锚点为 0（照导出）、+`start_off`（head）和 +`end_off`（tail），L/R 审计共用 `audit_core.lr_refine`。默认策略（`selection_mode: simple`）先过滤掉 `±common_support_radius_ms`（默认 ±300 ms）邻域内没有可用共同窗口的无效锚点，再在剩余所有候选平移的共同支撑窗口上（在 2.56–7.68 s 内取最大可行窗长，而非折半缩窗）统一打分并取平均分最高者。通过配置切换 `selection_mode: legacy` 可启用旧版受限自适应搜索（从 ±50 ms 起步、边界扩展至 200 ms / 25% 步幅周期、最小增益 0.02、整半步排除及弱峰窗口确认回退）。P(desync) 不参与选峰；候选超出宽扫描时另做局部扫描，校正后概率只是一致性检查。

## 3. 具体实施与发布

### 实现

本审计只做推理。共享模型由独立训练入口准备：

```sh
python src/train_lr.py cfg/train_lr.yaml [stage ...]
```

训练配置 `cfg/train_lr.yaml` 显式列出使用的已审查数据集（`corpus.datasets`：hgom、humaps、kedl、prism、underpressure、wgpd、step2motion）及其 alignment 文件与原始数据根目录；任一数据集的输入缺失、不可读或没有可用 run 时，训练入口列出问题并退出，不进入耗时阶段。训练阶段依次为 corpus（正样本语料，写到配置的语料目录：每个数据集一个 `.npz` 和一个 `.csv`）、train、calibrate、evaluate、readoff（注入平移的读出与实际平移的对照）。模型包写到 `cfg/train_lr.yaml` 的 `paths.out`（配置为 `audit_ws/lr_model`）。

本审计的统一入口为 `src/run_audit.py`，输入 `cfg/audit_imbalansense.yaml`（顶层 `audit: imbalansense`）；数据集实现在 `src/audits/imbalansense/`（`run.py` 为审计流程），共享算法见 `src/audit_core/`。安装 PyTorch（支持 CUDA）、scikit-learn、pandas、h5py 和 plotly 后运行：

```sh
python src/run_audit.py cfg/audit_imbalansense.yaml [stage ...]
```

阶段依次为 model（把 `paths.model` 的模型包、heads 与模型级表复制到输出目录的 `model/`）、fit、report、pages。输出目录生成：

- `index.html`：每条记录一行。列为导出时的 P(desync)（两个判别头）、我们的校正（平移、候选、校正后 P(desync)）和左右起止差；每条记录一页（交互式）：导出时与校正后的左右总力在同一时间轴上，下方为评分对右脚平移的曲线和各候选；
- `training.html`、`calibration.html`、`imbalansense.html`：共享模型的训练曲线、留出会话的校准（可靠性、ROC、各平移的标记率、评分分布），以及 ImbalanSense 的汇总；
- `report.md`；`imbalansense_corrected.csv`：每条记录的校正和校正前后的 P(desync)，足以重建左右对齐的数据。

各阶段可单独运行；使用已有模型更新校正时，只需运行 `model fit report pages`，无需重训或重新校准。

模型报告使用模型包保存的 `corpus/*.csv`。训练同时保存对应 NPZ 数组，后续校准直接读取这些数组。
模型包可以不含原训练数组；此时保留原权重、归一化和分类头用于推理，重建的语料不能替代其校准输入。
实现见 [lr_snapshot.py](../../../src/audit_core/lr_snapshot.py)。

alignment 使用 `grid_version: 2`：按 time 的 10 ms 网格补回整行缺失；未带版本的 alignment 按行号重建。模型沿用已保存的权重、归一化与 head。没有训练数组时校准输入不可完整复现，校准与评估按已保存产物解释。

### 模型与训练

- **训练入口**：`python src/train_lr.py cfg/train_lr.yaml`；训练逻辑在 `src/lr_train/`（corpus、train、calibrate），共享编码器与评分的实现仍在 `src/audit_core/`。
- **训练数据**：`cfg/train_lr.yaml` 的 `corpus.datasets` 显式列出的已审查公开数据集（hgom、humaps、kedl、prism、underpressure、wgpd、step2motion）按第 2 节构造正负窗口；按受试者分训练/验证/测试（70/15/15，各数据集内分）。训练与校准不使用 ImbalanSense、GaitVibe 或 Wipperman 的 L/R 判断；三个 L/R 审计都只应用模型包。
- **编码器**：MoCo v3，CNN 主干不做池化，保留时间分辨率；输入为每脚总力、加速度 X/Y/Z、CoP X/Y，单位统一为 OpenGo。正负窗口对比学习，按验证集早停。
- **评估范围**：留出受试者的会话、注入平移的读出与实际平移对照，只说明模型在训练分布内的行为，不是目标数据集的真值。ImbalanSense 没有参照系统，只能做左右审查；训练与目标数据不重叠。

### 局限与未做

- **没有真值**：ImbalanSense 没有参照系统。检验靠留出的公开数据（已知平移）和时间戳代理标签；后者由模型的峰与 `end_off` 一致得到支持，但不是独立的真值。
- **只检常数平移**：模型判断一条记录内的常数左右平移；记录内的时钟漂移和丢样后的跳变不在判别范围内。记录较短时漂移通常可忽略，但仍不能用单一平移描述整段。
- **周期性**：稳态行走平移一个步幅（或半个）可能看似同步。训练的负样本避开了这些平移，但扫描外的偏移若恰好接近步幅倍数，零平移评分可能偏高；校正只在三个候选附近找峰，不做全局搜索。
- **灰区**：10–30 ms 的平移不参与拟合，10 ms 的网格本身限制了更小偏移的判别。
- **校准的先验**：判别头按两类等权拟合（50% 先验）。P(desync) 应结合实际不同步比例理解，不能直接当作真实不同步比例。
- **训练数据的差异**：正样本来自不同型号和导出方式的 Moticon 鞋垫，单位已统一，坐标轴只核对了均值和标准差（PRISM 交换 X、Y）。UnderPressure 的 S3 导出把压力中心的表头写成 `[%]`，数值范围和离散程度与其他受试者相同，按 −0.5…0.5 读入。
- **原因**：两只鞋垫的记录为何同时结束而开始时间戳不一致，从数据看不出；推测是 OpenGo 结束记录时两只鞋垫一起停止，而各自的起始时间戳记录的是各自开始传数的时刻（推断，未核实）。

校正后概率仍高时的解释见[校正后高概率检查](../observation/lr_high_desync.md)。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。L/R 缺样、候选比较与 selection 文件见[左右脚与独立重建](../reference_interpolation.md#左右脚与独立重建)。
