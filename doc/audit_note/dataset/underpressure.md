# UnderPressure

原始实测 IMU acc（包括鞋垫及实测参照）默认使用 `methods.insole_acc_signal: vqf_world`（offlineVQF 世界系逐轴滤波后取模），
可选 `mahony_world` 或 `body`（传感器系逐轴滤波后取模）；均保留重力。已是世界系或位置求导的信号保留原坐标，角速度在局部系滤波后取模。
配置、依赖和发布字段见[实测 IMU 加速度信号选择](../insole_acc_signals.md)。

来源：Mourot et al. 2022，CGF / SCA，DOI 10.1111/cgf.14635。原始文件由 [作者项目](https://github.com/InterDigitalInc/UnderPressure) 提供下载入口，无需注册，CC BY-NC-SA 4.0；另有 Recherche Data Gouv 数据记录（DOI 10.57745/FYXKXY）。`DATA_DIR` 包含 `moticon.txt/`、`xsens.mvnx/` 和 `sync.csv/`。审计使用可直接解析的 MVNX，不依赖私有 `.mvn` 或 FBX。

窗口 NCC delta 的缺口、低通和 shading 约定见[窗口 NCC delta](../reporting_metrics.md#窗口-ncc-delta)。

## 1. 传感器、字段与读取

| 设备 | 位置 | 设备原始测量 | 作者处理后的派生量 |
|---|---|---|---|
| Moticon OpenGo 鞋垫 | 两只鞋内 | `moticon.txt/<take>.txt`，每侧：16 格 `pressure`（N/cm²）、`acceleration X/Y/Z`（g，含重力）、`angular X/Y/Z`（deg/s）、`total force`（N）、`center of pressure X/Y`（鞋垫长宽的比例）；`time`（s，10 ms 网格） | 未发布（`preprocess.py` 本地生成：重采样到动捕帧、vGRF、接触标签） |
| Xsens MVN Link（17 个 IMU，240 Hz） | 全身套装 | 未发布（MVNX 中没有传感器层数据；原始 `.mvn` 需 Xsens 软件导出） | `xsens.mvnx/<take>.mvnx`：23 个 segment 原点的位置（m，z 向上）和朝向（四元数 w,x,y,z），240 Hz；每个 segment 上解剖点的体坐标 `pos_b` |
| 同步 | — | — | `sync.csv/<take>.csv`：`mocap`、`left_insole`、`right_insole` 各一对 start/stop 帧号 |

受试者体重等信息由作者仓库 `dataset/subjects.csv` 读取，位置通过 `data.subjects` 配置；按受试者下载的数据包本身不含该表。

- OpenGo 文本 `time` 决定帧号。官方解析器只用它估帧率，再以行号计时，因此无法保留整行缺失的时长。审计将每行放回时间网格，补回的帧只供滤波插值，不参与拟合和指标；原始单侧空单元格也按各通道的观测掩码排除；填充不成为观测。
- 左右鞋垫有各自的起止与内容时刻，必须独立对齐。CoP 表头中的百分号与归一化比例标注不一致，不能据此当百分数处理。
- MVNX 发布 segment 的位置和朝向，没有原始 IMU、加速度或全身质心。足 segment 原点在踝，审计按解剖点在足底定义随足固定的参照点，由 `xsens.foot_point` 配置。
- `sync.csv` 的 start/stop 是裁剪点，鞋垫帧号是原文件行号，动捕帧号对应 `frames[3:]`。审计先将锚点换到修复后的时间轴，用作者直线外推至整个文件；同步窗口外跳跃仍可参与估计。
- `.pth` 是作者重采样后的派生文件，不作为原始样本输入。鞋垫削顶、位置二次差分噪声和 MVN 接触处理均限制运动学比较。

## 2. 配对、校核与定性发现

以 Xsens 时钟为准，没有光学动捕和实验室测力设备。

- **足部**：逐脚用鞋垫 IMU 加速度和角速度模长，对足底点的位置二次差分加重力及足姿态角速度。两侧平滑匹配，减少带宽差异。
- **牛顿校核**：双脚总力除以体重，对按 de Leva 参数从 Xsens segment 估算的全身质心，以及骨盆原点的 `g + a_z`。躯干、手部等解剖点存在近似，坐下等有外部支撑的动作不适合自由落体解释。

作者的锚点放置可留下平移和速率残差。恢复缺失时间行是读取规则，不能用额外断点去代替。校正后的足部配对通常更吻合；牛顿校核在慢动作或弱竖直运动时分辨能力有限，下降本身不足以唯一否定足部校正。

### inactive 段的延续规则

弱运动但目标有限时保留拟合候选并标记不确定性。样本不足或 NCC 无定义时保留本段进入精搜的整帧粗位移，继续与作者的仿射映射组合；具体状态与尝试支撑数随段报告。

## 3. 估计、指标与发布

统一入口为 `src/run_audit.py`，输入 `cfg/audit_underpressure.yaml`（顶层 `audit: underpressure`）即运行本审计；数据集实现在 `src/audits/underpressure/`（`run.py` 为审计流程）；共享算法见 `src/audit_core/`。

- **估计窗口**：传感器和参照各自排除记录两端的 `edge_s` 滤波边缘，使用独立有效性掩码，不按 `max_shift_s` 预裁；决策评分、质量判定及辅助检查同样不预留搜索半径。参照查询可以越过传感器分段的数值边界，但不得使用记录外端点复制或无效观测。
- **断点**：整段和候选两侧先在各自真实配对上按多通道 NCC 提名整帧位移；每个切点冻结整段提名与分裂提名共同有效的传感器样本。两侧真实配对和共同样本分别须满足 `breakpoints.min_common_s`；候选切点还须在两侧各相邻的一个 `breakpoints.min_common_s` 窗口内有至少 `breakpoints.local_support_fraction` 的公共样本覆盖，采样缺口内不提名切点。在共同样本上，常量模型重新选择覆盖全体样本的最小 SSE 位移，收益为 `1 − 分裂 SSE / 常量最小 SSE`；两侧 NCC 也在这些样本上复核。收益曲线先做中心锚定中值滤波（`breakpoints.median_window_s`，默认 0.25 s，按帧率换算为奇数帧窗）；选中切点取滤波后第一段严格相等最大平台的中点，接受检验使用该切点上的未滤波收益。不同切点可使用不同样本。子节点围绕继承位移搜索，累计位移可超出根节点半径。分段精搜后，若相邻任一段不可计算、标记 weak motion，或 active rate 平台触及搜索网格边界，则该断点无条件删除；共同样本 NCC 更高不能抵消不可辨识的拟合。
- **分段校正**：各段独立拟合偏移和速率，模型为 `t' = t − offset_ms/1000 − rate_ppm × 1e-6 × (t − centre_s)`；正偏移表示传感器偏晚。`centre_s` 是参照导数平方加权的时刻，只是偏移的锚点。参照导数与运动窗口仅在各有效连续段内计算，缺口和孤立帧不提供权重或运动信息。粗搜提案和细搜共同样本都须满足 `breakpoints.min_common_s` 的样本下限；物理运动证据按选定通道原始连续观测及 `correction.motion_thresholds` 计算；`min_active_s` 不足时标记 weak motion；有限单段仍应用，但相邻断点不保留。
- **细搜支撑**：所有接近最高分的粗格点共同提名细框，框内冻结一批对全部候选有效的传感器样本；每个样本的整个查询时间区间须落在同一个参照有效连续段，三次样条不跨缺口。扩框后重新选样并重算全部格点，最终参数细化限于框内。粗搜不是穷举精网格，可能遗漏窄峰。粗细图层分别显示相对自身最大值的 ΔNCC。
- **不可识别段**：选定通道无法归一化、样本不足或 NCC 无定义时不拟合速率，原因见 `fit_status`。精搜失败保留本段的粗位移及进入阶段的仿射映射。 `fine_samples` 是最后尝试的冻结细框样本数；没有尝试细框时为 null，细框终止时仍保留计数。
- **不确定性**：平台是所选峰附近的局部范围，由 `rate_plateau_tolerance` 定义。椭圆仅用于可由局部二次曲面描述的单峰；以 `max(rate_plateau_tolerance, ellipse_fit_drop)` 统一确定连通性与拟合区域。不连通、区域格点过少或二次曲面没有有效峰时为 null；inactive 段没有完成细搜，自然没有椭圆。这些量描述峰形，不是统计置信区间。
- **分段复核**：先删除相邻段不可计算、weak motion 或 active rate 平台触边的断点，再按台阶与 NCC 损失合并漂移造成的冗余断点，最后以分段相对单段减少的 `1 − NCC` 检查失配收益，单段已完美拟合时不保留断点；校正后的配对再做断点检查。
- **质量标记**：低 NCC、小峰 margin、速率平台触及速率网格端点、偏移平台触及校正偏移网格端点分别报告。网格端点标记意味着峰形或拟合可能被截断；标记不等于独立确认了错误。

NCC、RMS、共同样本、质量标记和 merge/misfit 的口径统一见[成对报告指标](../reporting_metrics.md)；参考插值与配置约束见[参考信号的直接三次样条求值](../reference_interpolation.md)。

传感器样本在拟合和指标计算中保留原值，只改变所属时刻；参照在这些时刻插值。重建到公共网格时逐段插值，不跨断点或缺失帧补数据。`index.html` 和逐记录页面展示指标；`underpressure_alignment.json` 保存时间映射、来源、逐流覆盖范围和 caveats；仓库中的独立 `src/reconstruct.py` 从原始数据应用这些映射（不复制到输出目录）。

速率网格细化、`rate_search` 字段、回退与 `rate refinement undefined` 约定见[速率网格细化](../reference_interpolation.md#速率网格细化)。

默认滤波、搜索网格与保留例外遵循[共同参数规则](../reference_interpolation.md#共同参数与有理由的处理差异)，生效配置和例外理由随 alignment 及索引发布。
