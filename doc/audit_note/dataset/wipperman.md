# Wipperman（2024）左右鞋垫对齐

来源：[论文（eLife 13:e86132）](https://elifesciences.org/articles/86132)、[原始数据与作者代码](https://github.com/regeneron-mpds/wipperman_digital_wearable_insole_ML)。本地数据根目录为 `data/public/wipperman_digital_wearable_insole_ML`，使用 `data/Moticon_timeseries/raw/*.txt`，使用条件见数据仓库的 `LICENSE`。

## 范围与读取

原始导出共 **831 条**。828 条有双脚有效数据，来自 **53 名参与者**（21 HC、32 OA），共同覆盖时长 **7.61 h**。HC 为不同速度、不同重复的记录；OA 为 D1 / D85 两次访视。每份 txt 单独评分，编号为 `HC_01/00_f` 或 `OA_01/D1`；组别包含在参与者编号内，避免 HC/OA 同号相混。

以下 3 条没有双脚有效数据，明确排除，列在 index、report 与 alignment 文件的 `excluded` 中：

| 记录 | 原因 |
|---|---|
| HC_12/01_n | 有双脚表头，但右脚样本全空 |
| HC_14/11_n | 缺少右脚通道 |
| HC_17/07_f | 缺少左脚通道 |

每脚输入为总力（N）、三轴加速度（g）、二维 CoP。旧导出的 CoP 表头虽写 `[%]`，数值已经是比例（实测 −0.46…+0.41），与训练输入一致，**不乘除 100**。保留 `time` 的 **10 ms 网格**；共缺 467 个时间行，先恢复为空帧，不能把相邻现存行当成连续 10 ms。≤5 帧缺口插值，更长缺口不进入评分窗口；103 条记录共 2398 个长缺口帧。

只做 **L/R 对齐**。`data/GaitREC/*.csv` 是另一个队列的测力台数据，不是这些鞋垫记录的同时参考；Moticon 的 vGRF CSV 是支撑相归一化曲线，summary CSV 是步态统计参数，均不进行时序校正。没有独立的左右时间真值。

## 模型与校正

**仅推理，不训练、不重新校准**。编码器、归一化与两个判别头来自 `audit_ws/imbalansense/{best.pt,norm.npz,heads.json}`，原样复制到 `audit_ws/wipperman/model/`。`model/provenance.json` 记录源目录与 SHA-256，alignment 文件也包含该 provenance；测试核对源和副本哈希一致。

方法沿用 ImbalanSense / GaitVibe：最多 9 个 7.68 s 活动窗口，每脚力标准差至少 50 N、至少 3 次加载起始；必要时缩短到至少 2.56 s。右脚以 10 ms 为步长扫描 ±2.2 s，模型评分在窗口间平均。短记录放不下宽扫描时，退到 ±400 ms，仍完整覆盖判别头的 ±200 ms 与所有注入平移；未搜索的外侧保持 NaN。这个分支用于 1 条短记录，不改变模型或判别阈值。

校正从 0（as exported）、`+start_off`（head）、`+end_off`（tail）三个候选各自 ±50 ms 开始。只有最高分落在边界、且边界外仍在上升时才扩大邻域（50→100→200 ms）；半径也受估计步幅周期的 25% 限制。新候选必须比初始校正的原始评分提高至少 0.02；与初始校正的差若落在整步/半步周期 ±40 ms 内则拒绝。不是在整条宽曲线上取全局最大值，也不以最小化 P(desync) 为目标。越界的候选另做局部扫描。定义 `R'[i] = R[i + correction_rows]`，`correction_ms = 10 × correction_rows`；正值表示右脚数据前移。左脚保持原值；右脚全部波形通道一起移，包括压力、加速度、角速度、力与 CoP。稀疏 `steps[]` 事件代码保持原时间（HC_04/04_f 有此列）。

## 本次结果

828 条双脚记录全部可评分并给出校正。固定 ±50 ms 的原始结果保存在 `audit_ws/wipperman/baseline_fixed_refine/`；自适应与弱峰回退共改变 32 条校正量，240 条最终选择 0 ms；最终范围 **-1000…+970 ms**，86 条绝对校正量 ≥100 ms。

| 判别头 | 导出时 P(desync) ≥0.5 | 固定半径校正后 | 自适应校正后 | 新增标记 |
|---|---:|---:|---:|---:|
| logistic | 309 / 828 | 28 / 828 | 0 / 828 | 0 |
| Platt | 175 / 828 | 19 / 828 | 1 / 828 | 0 |

最终仍被判别头标记的仅 **1 条**（HC_18/13_f，Platt≈0.511，logistic≈0.021）。它的 0.340 已是整条扫描最高评分，保留校正与概率。上一版只扩大上升边界，留下 4 条 logistic≈0.97 的弱内部峰；进一步检查发现远处有强峰，因此原先概括为“模型证据弱”并不充分。新增弱峰回退后这 4 条也得到评分支持的修复。4 条仍在上升边界但评分改善不足 0.02 的记录保留初始校正，单列 caveat。校正后的分数来自同一条模型评分曲线，是一致性检查，不是独立验证。起止差只是假设锚点，不能作为时钟偏差真值；大幅校正仍有整步/半步周期混叠歧义。每条记录仅拟合常数平移，不估计漂移或中途跳变。

### 弱内部峰的第二阶段修复

仅当选中原始评分 <0.1，才在原始 0/head/tail 候选的完整邻域中搜索（允许越过局部低谷），上限 `min(300 ms, 估计步幅周期 ×30%)`，仍拒绝整步/半步跳转和仍在上升的边界。新峰须达到 0.5；再重新逐窗口扫描，至少 3 个窗口，至少 75% 窗口同时满足“新零点评分 ≥0.5、最佳残差 ≤30 ms”才接受。窗口可能重叠，这是一致性证据，不是独立时间真值。

| 记录 | 上一版校正 | 最终校正 | 最终宽扫描评分 | 窗口支持 |
|---|---:|---:|---:|---:|
| HC_05/06_f | −340 ms | −600 ms | 0.836 | 9/9 |
| HC_05/07_s | 0 ms | −280 ms | 0.733 | 9/9 |
| HC_05/08_s | −50 ms | −330 ms | 0.728 | 9/9 |
| HC_05/11_n | −10 ms | −290 ms | 0.817 | 9/9 |

固定半径基线保存在 `baseline_fixed_refine/`，仅扩大上升边界的中间版本保存在 `baseline_boundary_refine/`。当前 JSON 额外记录 `rescue_status`、`rescue_correction_ms`、`rescue_score`、`rescue_vote_fraction` 和 `rescue_windows`。index 保持原来的栏目，主表 after 列表示 logistic，两个判别头的完整结果在单记录页面、诊断报告和 alignment 中。

## 三数据集对照评估

用同一组参数和同一份预训练模型评估 ImbalanSense（720 条）、GaitVibe（74 条）与 Wipperman（828 条），共 1622 条。优先复用基线评分曲线，保证窗口一致；曲线覆盖不足时只补算候选局部扫描（ImbalanSense 10 次、Wipperman 7 次）。所有记录的初始候选与旧版校正量一致。步幅估计用一批 CPU worker 完成并关闭，之后才可能启动单进程 GPU 推理。

| 数据集 | 校正量改变 | logistic 标记数，旧→新 | Platt 标记数，旧→新 | 新增标记（任一头） | 接近整步/半步的新增跳转 |
|---|---:|---:|---:|---:|---:|
| ImbalanSense | 0 / 720 | 0→0 | 0→0 | 0 | 0 |
| GaitVibe | 1 / 74 | 0→0 | 10→10 | 0 | 0 |
| Wipperman | 32 / 828 | 28→0 | 19→1 | 0 | 0 |

GaitVibe 唯一变化是 `P4/foot_drag`：+70→+90 ms，模型评分 0.5366→0.5650，检查窗口内的最佳残余平移从 +20 ms 变为 0。其终点差代理误差由 50 增至 70 ms，说明该代理与评分并不总一致；不能把这次变化当作独立验证的改善。本次更新 Wipperman 校正量；ImbalanSense / GaitVibe 校正量保留，GaitVibe index 保持原有栏目，并明确主表 after 列是 logistic；Platt 的高值在单记录页面和诊断报告中保留。

专项对照已经完成，结果保存在 `audit_ws/lr_refinement_evaluation/`（index、报告、逐记录表与模型哈希），不属于正式审计流水线。正式算法在 `src/audit_core/lr_refine.py`；正式运行只使用 `python src/audit_wipperman.py cfg/audit_wipperman.yaml`。所有数据集的编码器、归一化和 heads 哈希一致。

## 运行与产物

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/lyq/miniforge3/envs/gcs/bin/python src/audit_wipperman.py cfg/audit_wipperman.yaml
```

入口 `src/audit_wipperman.py`，包 `src/audits/wipperman/`，配置 `cfg/audit_wipperman.yaml`。阶段 `model fit report pages` 可单独运行；没有训练阶段。读取格点复用 GaitVibe 的 OpenGo reader，编码器与评分器复用 ImbalanSense，自适应校正复用共享模块 `audit_core.lr_refine`。

输出在 `audit_ws/wipperman/`：`index.html`、828 份每记录 before / after / shift-search 交互图、`wipperman.html` 汇总图、`training.html` 与 `calibration.html`（明确标注为原模型在六个参考数据集上的既有结果）、`report.md`、逐记录分数与校正 CSV、评分曲线 NPZ、`wipperman_alignment.json` 和独立 `reconstruct.py`。alignment 包含 sources、coverage、caveats、excluded 与模型 provenance，以及 `initial_correction_ms`、`refinement_ms`、`refinement_limit_ms`、`refinement_status`、`score_gain`、`stride_ms`、`search_boundary` 和 `periodic_rejected`。index 保持原有栏目，邻域半径和状态留在说明、单记录页面及 alignment 中；单记录图同时标出初始与最终校正。专项对照的历史表保留在审计工作目录，不作为生成正式报告的输入。

```sh
python audit_ws/wipperman/reconstruct.py audit_ws/wipperman/wipperman_alignment.json \
  data/public/wipperman_digital_wearable_insole_ML HC_16/01_s --out corrected.csv
```

重建脚本只依赖 NumPy / pandas（其他数据集的 hgom 另需 h5py），不导入本仓库包；先恢复缺失时间行为 NaN 帧，再在完整 10 ms 网格上移动右脚数据，移出边界留空。`correction_rows` 的单位是该网格上的帧，不是原始文件行；重建 CSV 可能比原始文件多行，左脚样本和稀疏事件代码保留原始时间和值。GaitVibe 使用同一重建逻辑，也恢复缺失时间行；相对旧脚本的兼容性变化见其审查记录。

验证：`src/tests/test_lr_refine.py` 检查边界峰恢复、周期半径上限、整步/半步跳转拒绝、微小增益拒绝、平坦峰及弱峰回退必须有窗口确认；`src/tests/test_wipperman.py` 检查全部 828 条读取、3 条排除、单位、格点、短记录评分与模型哈希；`src/tests/test_reconstruct.py` 检查所有已发布数据集的重建，并覆盖 Wipperman 的正负零平移、缺失时间行、长缺口与稀疏事件保留；`src/tests/test_gaitvibe.py` 回归共享 reader。

其他数据集的高概率分析见 `doc/audit_note/observation/lr_high_desync.md` 和 `audit_ws/lr_refinement_evaluation/high_after.html`。
