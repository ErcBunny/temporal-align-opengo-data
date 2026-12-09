# WHIP

来源：Boscolo Camiletto et al. 2026，*Towards Real-World Wearable Motion Reconstruction*，ECCV。
公开数据入口：[Edmond，doi:10.17617/3.ZGVC7M](https://doi.org/10.17617/3.ZGVC7M)；
[作者实现](https://github.com/abcamiletto/whip)也收录于 `src/public/WHIP`。
`DATA_DIR` 是发布包的 `data/` 根目录，其下为 `<sequence>/actions/<action>.tar`。
本审计覆盖发布包中的全部 action TAR，每个只计一次，包括 held-out actors/actions，
不按训练滑窗重复计数。左右脚分别拟合。

## 1. 发布字段与时间范围

| 来源 | 字段 | 处理与用途 |
|---|---|---|
| `n_frames.txt` | 帧数 | 校验运动学和两脚全部字段长度 |
| `body_tracking/joints_3D.npz` | `translations`，69 个关节的世界位置 | 米，Y 向上；取 Leg、Foot、ToeBase 构造每脚参考，Hips 用于 Newton 校核 |
| `insoles/readings.npz` | 每脚 `acceleration` (3)、`angular_vel` (3)、`pressure` (16)、`force` (1)、`cop` (2) | 加速度 g 转 m/s²，角速度 deg/s 转 rad/s 后拟合；重建保留全部字段的发布单位与坐标 |

所有模态已由作者对齐并降采样至 **30 Hz**；`t = frame / 30`，发布的首帧是共同名义原点。
论文 §3.2 描述：鞋垫以应用的绝对时间戳初步对齐，再通过录制末尾的跳跃手动调整 offset 和 drift。
因此 before 表示作者预处理后的发布放置，本审计只估计该网格上的残余时差，无法恢复未发布的原生时间戳、
更高采样率或动作前的上下文。亚帧参数和搜索平台不能解释为真实时间精度。

TAR 在内存中读取，不解包、不缓存原始数据。鞋垫 NPZ 是 NumPy object 字典，读取它需要 pickle，
仅应使用可信来源的公开数据包；运行与重建均不导入作者代码。

## 2. 配对与参考信号

每脚 Leg、Foot、ToeBase 的索引来自作者完整 `DATASET_KEYPOINTS`，分别为左 60/61/62、右 65/66/67，
不是模型的缩减关节列表。以 ToeBase 为原点，构造右手足部框架：

```text
x = unit(ToeBase − Foot)
y = unit((Leg − Foot) × x)
z = x × y
R = [x y z]
P = ToeBase + R @ omc.foot_offset_m
```

默认偏移 `(-0.035, 0, -0.035)` m，即沿足尖方向后退 35 mm、在三点平面内朝膝方向的反向移动 35 mm。
三点 frame 与固定偏移算法由 `audit_core.geometry` 提供，HUMAPS、Step2Motion 也调用同一实现。
三个偏移分量必须有限且分别位于 `[-0.25, 0.25]` 米内，以防把毫米数值误填为米。
它是安装位置近似，未经测量或空间标定。加速度参考为 `|d²P/dt² + (0,g,0)|`；角速度模长来自相邻
三点足部姿态的相对旋转，不使用发布的关节旋转。两种导数均在原生发布的 30 Hz 动捕帧上计算，
复用共享零相位低通、中心差分与去毛刺处理，默认 5 Hz。

鞋垫加速度使用共享 `methods.insole_acc_signal`，默认 `vqf_world`；也支持 `mahony_world` 与 `body`，
均保留重力，详见[实测 IMU 加速度信号选择](../insole_acc_signals.md)。角速度按相同的动捕平滑规则处理后取模。
每脚两通道按共享 `foot_channels` 固定标准化，并缩放到参考加速度的标准差，联合最大化 NCC。
因此联合残差 RMS 沿用 m/s² 尺度，但不是未标准化的物理加速度误差或角速度误差；单通道另报 NCC。

非有限、全零、重合或共线的三点姿态不构造任意替代姿态。位置桥接与姿态 Slerp 仅服务于信号处理，
原始无效参考及其周围 `omc.dropout_margin_s = 0.3` s 保持无效；记录外不外推观测。
鞋垫原始 acc/gyro 联合有效性用于拟合，各通道报告保留各自原始观测要求，处理补值不会变成观测。
不添加重复首帧，也不将合成预热段纳入估计或评分。

压力、总力和 CoP 不参与参数拟合，跟随本脚 IMU 映射；手机、手表、头显及其他模态不在本审计范围内。
三点骨骼跟踪、空间偏移、周期动作竞争峰及短暂动作均可能限制可识别性。Newton 使用独立于 IMU 拟合的总力与 Hips 信号，但没有额外时钟参考。

### Newton 波形校核

Hips（完整骨架索引 0）的 `g + a_y` 作为质心加速度代理，Y 为发布数据的竖直方向。
位置先按共享 OMC 规则求二阶导数；非有限、全零 Hips 及周围 `omc.dropout_margin_s` 保持无效。
桥接仅用于求导，不能增加观测；有效支持外不外推。

左右脚 `force` 各自在原生 30 Hz 网格的有限连续段内，按 `signals.ncc_lowpass_hz`（默认 5 Hz）低通，
随后分别应用各自 IMU 的逐段映射，在发布动捕帧上求和。Hips 参考也按同一低通参数处理。
正式 Newton NCC 的 before/after 使用相同帧，要求两脚原始力在两个放置下均有有效支持、Hips 有效，
并保留原生记录首尾 `reporting.edge_guard_s`；不跨越力缺口或时间断点插值，不额外扩大内部缺口。
滤波无法处理的短连续段留空。质量保护和报告支持与 IMU 参数选择分离。

Newton 结果只报告 NCC，不用总力或 Hips 拟合时间参数、选择模型或改变 IMU 质量标记。
没有采用实测体重；显示比例为原决策共同帧上名义 Hips 参考均值 / 名义总力均值，
同一个比例用于所有校正前后、原始与低通力曲线。它不是质量估计或力幅值标定，因此不报告绝对 Newton RMS。
Hips 不等于全身质心；坐椅、手撑地、持物等动作还会有鞋垫未测量的外力，不能据此认证绝对受力或时间精度。

实现复用 `audit_core.newton`，与 STEP2MOTION 共用逐脚力映射、共同帧评分、显示比例及面板。
index 增加 Newton (Hips joint) 前后 NCC 及差值；take 页面增加总力与 Hips 曲线。
force NCC delta 从原始总力和 Hips 信号开始，在各有效连续段内统一低通，复用原有缺口处理、线型和 shading；
它仍是显示诊断，不改变正式 Newton NCC。

## 3. 估计、报告与重建

入口为 `python src/run_audit.py cfg/audit_whip.yaml`，顶层 `audit: whip`；设置 `data.dir` 后运行。
`data.subject` 选择 sequence，`data.take` 选择 action 主干，空值表示全部。
部分运行只更新所选页面，保留上次完整 index、配置副本和 alignment。实现位于 `src/audits/whip/`，
共享算法与页面组件位于 `src/audit_core/`。

每脚独立调用共享断点提名、共同样本 SSE 检验、offset/rate 精搜、漂移合并、可辨识性筛选和分段失配复核。
lag 搜索默认 ±0.5 s，`breakpoints.edge_s = 0.2` s 独立保护估计与决策的滤波边缘；搜索半径不裁剪评分支持。
精搜 rate 为 ±10,000 ppm，offset 在进入位移附近 ±50 ms：普通分段来自断点搜索，合并或整段回退来自该区间内整数 lag NCC 重搜；共同支持冻结于精搜盒，扩盒后重新选样并重算。
分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则该断点无条件删除；共同样本 NCC 更高不能抵消不可辨识的拟合。
merge/misfit 在剩余断点的两个候选 decision 掩码交集上比较，不足 `min_common_s` 或 NCC 未定义则保留当前模型。
运动不足但数值可计算的段保留有限 offset/rate，并标注 weak motion；仅不可计算的段保留进入该段的映射。平台、椭圆及网格边界是搜索诊断，不是统计置信区间。

报告的 before/after NCC 与 RMS 使用相同原始传感器帧，独立 `reporting.edge_guard_s = 0.2` s 保护记录首尾，
排除实际缺失与既有参考质量掩码，不额外扩张内部缺口。原决策指标保存在 `decision_metrics`，质量标记继续依它判定。
详见[成对报告指标](../reporting_metrics.md)和[参考插值](../reference_interpolation.md)。

```text
t′ = t − offset_ms / 1000 − rate_ppm × 1e-6 × (t − centre_s)
```

正 offset 表示鞋垫在发布放置中偏晚。逐段映射作用于本脚全部采样字段；断点之间独立插值，缺口留空，
重叠以较晚段优先。仓库中的独立 `src/reconstruct.py` 只需 NumPy、pandas、原始 TAR 和 `whip_alignment.json`，
在 30 Hz 发布动捕帧上输出 51 列：时间及两脚各 25 个采样分量；不重新估计姿态或时间参数。

index 复用左右脚校正、NCC、margin、RMS 列及 Newton (Hips joint) 前后 NCC；take/search 页面复用共享面板、曲线切换、断点与精搜显示。
NCC delta 保持共享线型和缺口 shading：`ncc_delta.max_gap_s = 0.1` s 仅补两端有观测的短内部缺口，
更长缺口或记录边界的受影响窗口留空。此诊断不改变拟合、正式评分或重建。
`newton_ncc`、`newton_support_frames` 和 `display_force_scale` 保存校核与显示结果；规范样本支撑位于
take 的 `reporting.Newton.hips`，原有决策评分位于 `decision_metrics.Newton`。重建忽略这些描述字段。

## 4. 解释边界

平台、椭圆、参数边界及断点敏感区间均属于诊断，不能作为独立同步真值。
当前校正与评分见索引及 alignment；处理差异的解释见本文。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。
