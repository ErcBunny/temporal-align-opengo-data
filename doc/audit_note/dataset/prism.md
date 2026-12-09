# PRISM

原始实测 IMU acc（包括鞋垫及实测参照）默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（传感器系逐轴滤波后取模）；均保留重力。已是世界系或位置求导的信号保留原坐标，角速度在局部系滤波后取模。
配置、依赖和发布字段见[实测 IMU 加速度信号选择](../insole_acc_signals.md)。

来源：Hori et al. 2026，GRIP，CVPR，补充材料中的 PRISM 数据集说明。填表申请下载，无 DOI。`DATA_DIR` 为解压后的 pkl 数据根目录。作者仓库为 `src/public/PRISM`（数据说明、`data_viewer.py`）和 `src/public/GRIP`（下游方法）。

窗口 NCC delta 的缺口、低通和 shading 约定见[窗口 NCC delta](../reporting_metrics.md#窗口-ncc-delta)。

## 1. 传感器、字段与读取

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Moticon OpenGo 鞋垫 | 两只鞋内 | `insole.{L,R}_Foot.force`（总力，N/kg）、`forces`（16 格压力，单位不明）、`CoP`（鞋垫坐标系）；`imu.{L,R}_Foot.acc_local_raw`（g，含重力）、`gyr_local_raw`（deg/s） | `imu.{L,R}_Foot.acc_world_raw/filt`、`ori_world`；`insole.*.contacts`、`force_world`、`CoP_world`；`insole.combined` |
| Apple Watch | 双腕 | 未发布 | `imu.{L,R}_Wrist.acc_world_raw/filt`、`ori_world` |
| Xsens MTw | 骨盆、双膝 | 未发布 | `imu.Pelvis`、`imu.{L,R}_Knee` 的 `acc_world_raw/filt`、`ori_world` |
| Meta Aria 眼镜 | 头 | 未发布 | `imu.Head.acc_world_raw/filt`、`ori_world`；`slam.head_traj`、`slam.points` |
| OptiTrack 光学动捕 | 全身 marker（marker 未发布） | 未发布 | `smpl_params`（Mosh++ 拟合）；`imu_gt.<8 个部位>.{pos,vel,acc,ori}_world` |

- 鞋垫 IMU 内置于同一设备，压力、总力和原始 IMU 共用该脚时钟。`acc_local_raw` 为 g、含重力，`gyr_local_raw` 为 deg/s；`force` 为 N/kg，体重见 `info.subj_info.weight`。`forces` 的物理换算关系不明，仅保留其波形。
- `ori_world` 和世界系加速度包含 VQF 姿态估计与 T-pose 配准。`force_world`、`CoP_world` 使用光学足部位姿，`insole.combined` 又融合双脚，不能整体应用某一只鞋垫的时间映射；需要时从校正后的原始流与光学位姿重建。
- Apple Watch 只有世界系派生数据，合成帧由 `info.data_info.synth_imu_frames` 指明。Aria 与 SLAM 也不在当前校正范围；缺失流在 coverage 中说明。
- `imu_gt` 来自 OMC/SMPL 顶点位置求导，使用其定义的采样率。审计核对位置、速度与 fps 的一致性，容差由 `omc.fps_tolerance` 设置。

### IMU 与光学参照对应

| 部位 | 来源 | SMPL 顶点 |
|---|---|---|
| L_Foot / R_Foot | OpenGo | 3438 / 6838 |
| L_Wrist / R_Wrist | Apple Watch | 2208 / 5669 |
| Pelvis | Xsens MTw | 3021 |
| L_Knee / R_Knee | Xsens MTw | 1176 / 4663 |
| Head | Aria | 410 |

顶点对应由作者代码定义，是安装点近似。SMPL 模型需另行注册获取，见 `src/public/smpl/readme.md`；缺模型时省略 de Leva 质心，只报告骨盆代理，并在页面说明。

## 2. 配对、校核与定性发现

以光学动捕为时间基准，没有实验室测力设备。

- **鞋垫**：逐脚用加速度和角速度模长对光学足部；参照求导前对帧间步长做 Hampel 处理。传感器采用匹配光学求导的平滑，使带宽一致。
- **Xsens**：按 `methods.xsens_sites` 选择站点，默认 Pelvis，世界系三轴加速度作多通道 NCC。未选的膝 IMU 不当作已校正；手表和 Aria 也不继承 Pelvis 的校正。
- **牛顿校核**：每脚 `force` 在自身帧上低通后按该脚时间映射放到光学帧，求和对 de Leva 质心和骨盆顶点的 `g + a_z`，只验证，不参与拟合。

鞋垫有时间跳变和漂移的情况，逐段偏移与速率用于描述断点后的独立时间线；不强制各段共用速率。短段或动作单一时速率不易识别，平台与质量标记保留。Xsens 与光学通常较接近，不能据此推断未审计设备也准确同步。

牛顿校核依赖 SMPL、群体节段参数及质心运动量；坐、平衡等动作中证据弱。原始运动参照和鞋垫派生量可能共享处理来源，应按 coverage 区分原始流与混合时钟字段。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_prism.yaml`（顶层 `audit: prism`）即运行本审计；数据集实现在 `src/audits/prism/`（`run.py` 为审计流程）；共享算法见 `src/audit_core/`。

- **估计窗口**：传感器和参照各自排除记录两端的 `edge_s` 滤波边缘，使用独立有效性掩码，不按 `max_shift_s` 预裁；决策评分、质量判定及辅助检查同样不预留搜索半径。参照查询可以越过传感器分段的数值边界，但不得使用记录外端点复制或无效观测。
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`；候选切点还须在两侧各相邻的一个 `breakpoints.min_common_s` 窗口内有至少 `breakpoints.local_support_fraction` 的公共样本覆盖，采样缺口内不提名切点。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。收益曲线先做中心锚定中值滤波（`breakpoints.median_window_s`，默认 0.25 s，按帧率换算为奇数帧窗）；选中切点取滤波后第一段严格相等最大平台的中点，接受检验使用该切点上的未滤波收益。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则该断点无条件删除；共同样本 NCC 更高不能抵消不可辨识的拟合。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；物理运动证据按选定通道原始连续观测及 `correction.motion_thresholds` 计算；`min_active_s` 不足时标记 weak motion；有限单段仍应用，但相邻断点不保留。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：选定通道无法归一化、样本不足或 NCC 无定义时不拟合速率，原因见 `fit_status`。一般保留整帧 NCC 搜索位移，不补造速率。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：先删除相邻段不可计算、weak motion 或 active rate 平台触边的断点，再按台阶与 NCC 损失合并漂移造成的冗余断点，最后以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS、共同样本、质量标记和 merge/misfit 的口径统一见[成对报告指标](../reporting_metrics.md)；参考插值与配置约束见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`prism_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats；仓库中的独立 `src/reconstruct.py` 从原始数据应用这些映射（不复制到输出目录）。

速率网格细化、`rate_search` 字段、回退与 `rate refinement undefined` 约定见[速率网格细化](../reference_interpolation.md#速率网格细化)。

最终 decision NCC/RMS 与质量判定复用模型选择阶段的实际有效配对，包含修正后 reference 查询的独立滤波边缘保护；最终评分复用该掩码，不另构造只检查有限值的掩码。

断点位置的近等分区间是敏感性诊断，不能作为统计置信区间或已确认时钟跳变。已提供的世界系三维站点加速度保持其原始坐标政策。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。
