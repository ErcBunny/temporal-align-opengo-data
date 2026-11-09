# Wipperman（2024）左右鞋垫对齐

来源：[论文（eLife 13:e86132）](https://elifesciences.org/articles/86132)、[原始数据与作者代码](https://github.com/regeneron-mpds/wipperman_digital_wearable_insole_ML)。`DATA_DIR` 为下载的数据仓库根目录，使用 `data/Moticon_timeseries/raw/*.txt`，使用条件见数据仓库的 `LICENSE`。

## 范围与读取

原始导出共 **831 条**。828 条有双脚有效数据，来自 **53 名参与者**（21 HC、32 OA），共同覆盖时长 **7.61 h**。HC 为不同速度、不同重复的记录；OA 为 D1 / D85 两次访视。每份 txt 单独评分，编号为 `HC_01/00_f` 或 `OA_01/D1`；组别包含在参与者编号内，避免 HC/OA 同号相混。

以下 3 条没有双脚有效数据，明确排除，列在 index、report 与 alignment 文件的 `excluded` 中：

| 记录 | 原因 |
|---|---|
| HC_12/01_n | 有双脚表头，但右脚样本全空 |
| HC_14/11_n | 缺少右脚通道 |
| HC_17/07_f | 缺少左脚通道 |

每脚输入为总力（N）、三轴加速度（g）、二维 CoP。原始导出的 CoP 表头虽写 `[%]`，数值已经是比例（实测 −0.46…+0.41），与训练输入一致，**不乘除 100**。保留 `time` 的 **10 ms 网格**；共缺 467 个时间行，先恢复为空帧，不能把相邻现存行当成连续 10 ms。≤5 帧缺口插值，更长缺口不进入评分窗口；103 条记录共 2398 个长缺口帧。

只做 **L/R 对齐**。`data/GaitREC/*.csv` 是另一个队列的测力台数据，不是这些鞋垫记录的同时参考；Moticon 的 vGRF CSV 是支撑相归一化曲线，summary CSV 是步态统计参数，均不进行时序校正。没有独立的左右时间真值。

## 模型与校正

**仅推理，不训练、不重新校准**。编码器、归一化与两个判别头来自 ImbalanSense 审计训练并持有的模型（`best.pt`、`norm.npz`、`heads.json`），原样复制到本审计输出目录的 `model/`。`model/provenance.json` 记录模型来源名称与 SHA-256，不记录本机存储路径，alignment 文件也包含该 provenance；测试核对源和副本哈希一致。

方法沿用 ImbalanSense / GaitVibe：最多 9 个 7.68 s 活动窗口，每脚力标准差至少 50 N、至少 3 次加载起始；必要时缩短到至少 2.56 s。右脚以 10 ms 为步长扫描 ±2.2 s，模型评分在窗口间平均。短记录放不下宽扫描时，退到 ±400 ms，仍完整覆盖判别头的 ±200 ms 与所有注入平移；未搜索的外侧保持 NaN。这个分支用于 1 条短记录，不改变模型或判别阈值。

校正从 0（as exported）、`+start_off`（head）、`+end_off`（tail）三个候选各自 ±50 ms 开始。只有最高分落在边界、且边界外仍在上升时才扩大邻域（50→100→200 ms）；半径也受估计步幅周期的 25% 限制。新候选必须比初始校正的原始评分提高至少 0.02；与初始校正的差若落在整步/半步周期 ±40 ms 内则拒绝。不是在整条宽曲线上取全局最大值，也不以最小化 P(desync) 为目标。越界的候选另做局部扫描。定义 `R'[i] = R[i + correction_rows]`，`correction_ms = 10 × correction_rows`；正值表示右脚数据前移。左脚保持原值；右脚全部波形通道一起移，包括压力、加速度、角速度、力与 CoP。稀疏 `steps[]` 事件代码保持原时间（HC_04/04_f 有此列）。

## 校正结果与固定半径基线的比较

以下统计使用 [ImbalanSense 模型评估](imbalansense.md#结果)所标识的固定模型；概率和回退触发情况依赖该模型，不能作为其他模型必须满足的测试常量。

828 条双脚记录全部可评分并给出校正。相对固定 ±50 ms 的基线，自适应与弱峰回退共改变 33 条校正量，240 条最终选择 0 ms；最终范围 **-1000…+970 ms**，86 条绝对校正量 ≥100 ms。

| 判别头 | 导出时 P(desync) ≥0.5 | 固定 ±50 ms 基线校正后 | 边界扩展及弱峰回退校正后 | 相对基线增加的标记 |
|---|---:|---:|---:|---:|
| logistic | 308 / 828 | 28 / 828 | 0 / 828 | 0 |
| Platt | 175 / 828 | 19 / 828 | 0 / 828 | 0 |

带边界扩展和弱峰回退的校正后，两个判别头均无记录达到 0.5。HC_18/13_f 的最高评分约 0.350，校正保留初始的 +20 ms；Platt≈0.49685，logistic≈0.01485。低于概率阈值不等于独立确认同步，也不应通过调整校正或判别头把该记录推到阈值另一侧。当前模型的 HC_05/06_f、HC_05/08_s 两条记录触发经窗口确认的弱峰回退；HC_05/07_s、HC_05/11_n 则通过上升边界扩展恢复强峰。另有 3 条记录的搜索边界仍在上升，但评分改善不足 0.02，因此保留初始校正并单列 caveat。校正后的分数来自同一条模型评分曲线，是一致性检查，不是独立验证。起止差只是假设锚点，不能作为时钟偏差真值；大幅校正仍有整步/半步周期混叠歧义。每条记录仅拟合常数平移，不估计漂移或中途跳变。

### 弱内部峰的回退条件

仅当选中原始评分 <0.1，才在原始 0/head/tail 候选的完整邻域中搜索（允许越过局部低谷），上限 `min(300 ms, 估计步幅周期 ×30%)`，仍拒绝整步/半步跳转和仍在上升的边界。新峰须达到 0.5；再重新逐窗口扫描，至少 3 个窗口，至少 75% 窗口同时满足“新零点评分 ≥0.5、最佳残差 ≤30 ms”才接受。窗口可能重叠，这是一致性证据，不是独立时间真值。

| 记录 | 初始固定半径校正 | 加入弱峰回退的校正 | 回退校正的宽扫描评分 | 窗口支持 |
|---|---:|---:|---:|---:|
| HC_05/06_f | −320 ms | −600 ms | 0.842 | 9/9 |
| HC_05/08_s | +50 ms | −330 ms | 0.741 | 9/9 |

alignment JSON 中的 `rescue_status`、`rescue_correction_ms`、`rescue_score`、`rescue_vote_fraction` 和 `rescue_windows` 记录回退候选及窗口确认结果。index 主表的 after 列表示 logistic，两个判别头的完整结果在单记录页面、诊断报告和 alignment 中。

## 三数据集的固定半径与自适应搜索对照

对照包含 ImbalanSense（720 条）、GaitVibe（74 条）与 Wipperman（828 条），共 1622 条。两种搜索使用同一份预训练模型、窗口和评分曲线：**基线**仅在 0/head/tail 各自固定 ±50 ms 内取峰；**自适应方法**增加上升边界扩展和受限弱峰回退。曲线覆盖不足时补算候选局部扫描。三个审计均采用同一受限自适应方法，以下以固定 ±50 ms 搜索作为比较基线。

| 数据集 | 相对基线的校正量改变 | logistic 标记数，基线→自适应 | Platt 标记数，基线→自适应 | 相对基线增加的标记（任一头） | 接近整步/半步的额外跳转 |
|---|---:|---:|---:|---:|---:|
| ImbalanSense | 0 / 720 | 0→0 | 0→0 | 0 | 0 |
| GaitVibe | 1 / 74 | 0→0 | 9→9 | 0 | 0 |
| Wipperman | 33 / 828 | 28→0 | 19→0 | 0 | 0 |

GaitVibe 的自适应候选只有 `P4/foot_drag` 与固定半径基线不同：+70→+90 ms，模型评分约 0.553→0.574，检查窗口内的最佳残余平移从 +20 ms 变为 0。其终点差代理误差由 50 增至 70 ms，说明时间戳代理与模型评分并不总一致；评分提升不是独立验证的改善。GaitVibe 正式审计采用 +90 ms；其余 73 条与固定半径基线的校正量一致。GaitVibe index 的 after 列表示 logistic，Platt 的高值在单记录页面和诊断报告中保留。

自适应搜索实现见 [lr_refine.py](../../../src/audit_core/lr_refine.py)，由三个 L/R 审计（`src/audits/{gaitvibe,imbalansense,wipperman}`）共同调用；窗口确认和候选局部扫描共用 [lr_score.py](../../../src/audit_core/lr_score.py)。三个数据集使用的编码器、归一化和判别头哈希一致。

## 运行与产物

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python src/run_audit.py cfg/audit_wipperman.yaml [stage ...]
```

统一入口为 `src/run_audit.py`，输入 `cfg/audit_wipperman.yaml`（顶层 `audit: wipperman`）即运行本审计；数据集实现在 `src/audits/wipperman/`（`run.py` 为审计流程）。阶段 `model fit report pages` 可单独运行；没有训练阶段。直接使用 ImbalanSense 审计训练的模型与判别头；读取格点、编码器与评分器的共享实现分别位于 `audit_core.opengo`、`audit_core.lr_model` 和 `audit_core.lr_score`，自适应校正位于 `audit_core.lr_refine`。

运行后在输出目录生成：`index.html`、828 份每记录 before / after / shift-search 交互图、`wipperman.html` 汇总图、`training.html` 与 `calibration.html`（原模型在六个参考数据集上的训练与评估结果）、`report.md`、逐记录分数与校正 CSV、评分曲线 NPZ、`wipperman_alignment.json` 和独立 `reconstruct.py`。alignment 包含 sources、coverage、caveats、excluded 与模型 provenance，以及 `initial_correction_ms`、`refinement_ms`、`refinement_limit_ms`、`refinement_status`、`score_gain`、`stride_ms`、`search_boundary` 和 `periodic_rejected`。index 主表给出校正与概率；邻域半径和搜索状态见说明、单记录页面及 alignment，单记录图同时标出固定半径初始校正与自适应校正。

```sh
python src/reconstruct.py ALIGNMENT_JSON DATA_DIR HC_16/01_s --out corrected.csv
```

重建脚本只依赖 NumPy / pandas（其他数据集的 hgom 另需 h5py），不导入本仓库包；先恢复缺失时间行为 NaN 帧，再在完整 10 ms 网格上移动右脚数据，移出边界留空。`correction_rows` 的单位是该网格上的帧，不是原始文件行；重建 CSV 可能比原始文件多行，左脚样本和稀疏事件代码保留原始时间和值。GaitVibe 使用同一重建逻辑，网格定义见 [GaitVibe：修正数据的发布](gaitvibe.md#修正数据的发布)。

验证：`src/tests/test_lr_refine.py` 检查边界峰恢复、周期半径上限、整步/半步跳转拒绝、微小增益拒绝、平坦峰及弱峰回退必须有窗口确认；`src/tests/test_wipperman.py` 检查全部 828 条读取、3 条排除、单位、格点、短记录评分与模型哈希；`src/tests/test_reconstruct.py` 检查所有已发布数据集的重建，并覆盖 Wipperman 的正负零平移、缺失时间行、长缺口与稀疏事件保留；`src/tests/test_gaitvibe.py` 回归共享 reader。

其他数据集的高概率分析见[校正后高概率检查](../observation/lr_high_desync.md)。
