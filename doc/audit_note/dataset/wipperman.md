# Wipperman（2024）左右鞋垫对齐

来源：[论文（eLife 13:e86132）](https://elifesciences.org/articles/86132)、[原始数据与作者代码](https://github.com/regeneron-mpds/wipperman_digital_wearable_insole_ML)。`DATA_DIR` 为下载的数据仓库根目录，使用 `data/Moticon_timeseries/raw/*.txt`，使用条件见数据仓库的 `LICENSE`。

## 范围与读取

原始导出共 **831 条**，来自 **53 名参与者**（21 HC、32 OA）；除下列 3 条外均有双脚有效数据。HC 为不同速度、不同重复的记录；OA 为 D1 / D85 两次访视。每份 txt 单独评分，编号为 `HC_01/00_f` 或 `OA_01/D1`；组别包含在参与者编号内，避免 HC/OA 同号相混。

以下 3 条没有双脚有效数据，明确排除，列在 index、report 与 alignment 文件的 `excluded` 中：

| 记录 | 原因 |
|---|---|
| HC_12/01_n | 有双脚表头，但右脚样本全空 |
| HC_14/11_n | 缺少右脚通道 |
| HC_17/07_f | 缺少左脚通道 |

每脚输入为总力（N）、三轴加速度（g）、二维 CoP。原始导出的 CoP 表头虽写 `[%]`，数值已经是比例，与训练输入一致，**不乘除 100**。保留 `time` 的 **10 ms 网格**；缺失时间行先恢复为空帧，不能把相邻现存行当成连续 10 ms。≤5 帧缺口插值；更长缺口不进入候选选择窗口，诊断扫描中则按编码器精确感受野屏蔽受缺口影响的输出步（判别头特征在窄切片内取公共干净步交集）。

只做 **L/R 对齐**。`data/GaitREC/*.csv` 是另一个队列的测力台数据，不是这些鞋垫记录的同时参考；Moticon 的 vGRF CSV 是支撑相归一化曲线，summary CSV 是步态统计参数，均不进行时序校正。没有独立的左右时间真值。

## 模型与校正

**仅推理，不训练、不重新校准**。编码器、归一化与两个判别头来自独立训练入口 `src/train_lr.py` 准备并持有的模型包（权重、配置与模型级表，`paths.model` 配置为 `audit_ws/lr_model`），原样复制到本审计输出目录的 `model/`。报告使用随模型保存的训练表；推理沿用既有权重、归一化与分类头。

方法沿用 ImbalanSense / GaitVibe：最多 9 个 7.68 s 活动窗口，每脚力标准差至少 50 N、至少 3 次加载起始；必要时缩短到至少 2.56 s（`simple` 选偏移阶段取最大可行窗长，诊断宽扫与 `legacy` 阶段保留折半缩窗）。右脚以 10 ms 为步长扫描 ±2.2 s，模型评分在窗口间平均。短记录放不下宽扫描时，退到 ±400 ms，仍完整覆盖判别头的 ±200 ms 与所有注入平移；未搜索的外侧保持 NaN。该分支不改变模型或判别阈值。

默认策略（`selection_mode: simple`）针对 0（as exported）、`+start_off`（head）、`+end_off`（tail）三个候选锚点，先过滤掉各自 `±common_support_radius_ms`（默认 ±300 ms）邻域内无可用共同窗口的无效锚点，再在剩余所有候选平移的共同支撑窗口上（在 2.56–7.68 s 内取最大可行窗长）统一评分并取平均分最高者（完全并列时取绝对位移最小者）。如需切回旧版受限自适应扩展与弱峰回退，可在配置中设置 `selection_mode: legacy`。不以最小化 P(desync) 为目标；越界的候选另做局部扫描。定义 `R'[i] = R[i + correction_rows]`，`correction_ms = 10 × correction_rows`；正值表示右脚数据前移。左脚保持原值；右脚全部波形通道一起移，包括压力、加速度、角速度、力与 CoP。稀疏 `steps[]` 事件代码随所属脚准确平移且不插值（HC_04/04_f 有此列）；未带类型的 alignment 按行号重建。

### 旧版（`legacy`）自适应与弱内部峰回退

当配置 `selection_mode: legacy` 时，搜索从各锚点 ±50 ms 开始，仅在最高分落在仍在上升的边界时扩大邻域（50→100→200 ms，受 25% 步幅周期限制，最小原始增益 0.02，拒绝整半步 ±40 ms 跳转）；仅当选中原始评分 <0.1 时，才在原始 0/head/tail 候选完整邻域中跨低谷搜索（上限 `min(300 ms, 估计步幅周期 ×30%)`，新峰须 ≥0.5 并获至少 3 个窗口、至少 75% 窗口支持“新零点评分 ≥0.5、最佳残差 ≤30 ms”）。窗口可能重叠，这是一致性证据，不是独立时间真值。

alignment JSON 中的 `rescue_*` 字段保留与既有发布表格兼容的格式（`simple` 模式下均标记为未启用回退）。index 主表的 after 列表示 logistic，两个判别头的完整结果在单记录页面、诊断报告和 alignment 中。

### 共享选择实现

L/R 审计（ImbalanSense、GaitVibe、Wipperman）共用同一套候选选择实现（[lr_refine.py](../../../src/audit_core/lr_refine.py)），支持 `selection_mode: simple`（默认共同支撑选择）与 `selection_mode: legacy`（受限自适应搜索）；窗口评估和候选局部扫描共用 [lr_score.py](../../../src/audit_core/lr_score.py) 与 [lr_support.py](../../../src/audit_core/lr_support.py)。各 L/R 审计使用的编码器、归一化和判别头相同。

## 运行与产物

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python src/run_audit.py cfg/audit_wipperman.yaml [stage ...]
```

统一入口为 `src/run_audit.py`，输入 `cfg/audit_wipperman.yaml`（顶层 `audit: wipperman`）即运行本审计；数据集实现在 `src/audits/wipperman/`（`run.py` 为审计流程）。阶段 `model fit report pages` 可单独运行；没有训练阶段。模型与判别头由独立训练入口 `src/train_lr.py cfg/train_lr.yaml` 准备（`paths.model`），本审计只复制使用；读取格点、编码器与评分器的共享实现分别位于 `audit_core.opengo`、`audit_core.lr_model` 和 `audit_core.lr_score`，候选选择位于 `audit_core.lr_refine`。

运行后在输出目录生成：`index.html`、每条记录一份 before / after / shift-search 交互图、`wipperman.html` 汇总图、`training.html` 与 `calibration.html`（共享模型在已审查数据集上的训练与评估结果）、`report.md`、逐记录分数与校正 CSV、评分曲线 NPZ 和 `wipperman_alignment.json`。alignment 包含 sources、coverage、caveats、excluded，以及 `initial_correction_ms`、`refinement_ms`、`refinement_limit_ms`、`refinement_status`、`score_gain`、`stride_ms`、`search_boundary` 和 `periodic_rejected`。index 主表给出校正与概率；邻域半径和搜索状态见说明、单记录页面及 alignment。

```sh
python src/reconstruct.py ALIGNMENT_JSON DATA_DIR HC_16/01_s --out corrected.csv
```

仓库中的重建脚本 `src/reconstruct.py`（不复制到输出目录）只依赖 NumPy / pandas（其他数据集的 hgom 另需 h5py），不导入本仓库包；先恢复缺失时间行为 NaN 帧，再在完整 10 ms 网格上移动右脚数据，移出边界留空。`correction_rows` 的单位是该网格上的帧，不是原始文件行；重建 CSV 可能比原始文件多行，左脚样本和稀疏事件代码保留原始时间和值。GaitVibe 使用同一重建逻辑，网格定义见 [GaitVibe：修正数据的发布](gaitvibe.md#修正数据的发布)。

验证：`src/tests/test_lr_refine.py` 检查边界峰恢复、周期半径上限、整步/半步跳转拒绝、微小增益拒绝、平坦峰及弱峰回退必须有窗口确认；`src/tests/test_wipperman.py` 检查全部可用记录、排除项、单位、格点、短记录评分与分类头输出；`src/tests/test_reconstruct.py` 检查所有已发布数据集的重建，并覆盖 Wipperman 的正负零平移、缺失时间行、长缺口与稀疏事件保留；`src/tests/test_gaitvibe.py` 回归共享 reader。

其他数据集的高概率分析见[校正后高概率检查](../observation/lr_high_desync.md)。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。L/R 缺样、候选比较与 selection 文件见[左右脚与独立重建](../reference_interpolation.md#左右脚与独立重建)。
