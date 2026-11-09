# PRISM

鞋垫 acc 默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（鞋垫系逐轴滤波后取模）；均保留重力，角速度和参照端处理不变。
配置、依赖和发布字段见[鞋垫加速度信号选择](../insole_acc_signals.md)。

来源：Hori et al. 2026，GRIP，CVPR，补充材料中的 PRISM 数据集说明。填表申请下载，无 DOI。`DATA_DIR` 为解压后的 pkl 数据根目录。作者仓库为 `src/public/PRISM`（数据说明、`data_viewer.py`）和 `src/public/GRIP`（下游方法）。

NCC delta 使用共享缺样处理：`ncc_delta.max_gap_s` 默认 0.1 s，只插值内部小缺口；
保留原始传感器与参照的有效性掩码，大缺口和缺失端点不填。诊断低通在有效连续段内运行，
无法计算的窗口断线，灰色 shading 标出这些窗口中心的并集，其他有效曲线仍显示。
Force 诊断从原始总力开始；此规则不改变拟合、正式 NCC/RMS、validation 分数或重建。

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
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；运动时间另由 `correction.min_active_s` 检查，粗搜先在可用传感器样本上检查，细搜再在共同样本上检查。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：运动或样本不足、NCC 无定义时不拟合速率，原因见 `fit_status`。一般保留整帧 NCC 搜索位移，不补造速率。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：按台阶与 NCC 损失合并漂移造成的冗余断点，再以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS 报告使用 before/after 共同有效样本，不再按搜索半径裁切；仅对录制首尾采用独立的经验滤波保护；排除原始缺失点，不额外扩大内部缺口，保留既有质量掩码。估计过程保留原有样本与目标；质量标记使用所选模型自己的 decision 评分；merge/misfit 在两个候选原有 decision 掩码的交集上比较，共同样本不足或 NCC 未定义时保留当前模型。详见[成对报告指标](../reporting_metrics.md)。参考插值与旧配置迁移见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`prism_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats，旁边的独立 `reconstruct.py` 从原始数据应用这些映射。

速率网格按 `correction.rate_refinement` 自适应细化：选中峰的平台内不足配置的连续格点数时，
保留所有近优速率候选及两侧各一行余量，局部将步长减半。原精搜盒冻结的共同样本保持不变，
已有格点复用，只计算新增中点；offset 步长保持配置值。达到格点目标或下一次减半将低于
最小步长时停止。`rate_search` 保存实际步长、细化次数、平台格点数、停止原因与原支撑盒边界；
达到步长限制仍采样不足时标记 `rate grid unresolved`，不保存峰椭圆。平台跨度是局部 NCC 诊断，不是统计置信区间；
细化不能排除初始网格未采到的其他峰。

最小步长限制的是下一次减半，可能阻止第一次细化；显式关闭应使用 `enabled: false`。
`resolved` 只表示平台采样密度足够，速率全局边界仍单独检查。新增中点 NCC 未定义时保留
最近一级有限网格；亚网格评分未定义时使用已评过分的最佳联合 rate／offset 格点。
这些回退不更换冻结样本，保留有效段，在 `rate_search.failures` 记录阶段、尝试步长、
未定义格点数及原因，并标记 `rate refinement undefined`、不保存峰椭圆。
粗搜 NCC 或初始共同样本网格就无效时仍没有可保留的细搜拟合。

最终 decision NCC/RMS 与质量判定复用模型选择阶段的实际有效配对，包含修正后 reference 查询的独立滤波边缘保护；最终评分不再重新构造只检查有限值的掩码。
