# 鞋垫力信号的滞后（跑台校核在步行中下降）

在 [KEDL 审计](../dataset/kedl.md)中，鞋垫的时钟用鞋垫 IMU 对 OMC 足部对齐后，鞋垫力对跑台的校核在步行中变差、在跑步中变好。本文记录对这一现象的可能机制和文献证据。文献 PDF 在 `doc/paper/insole_force_lag/`。

## 1. 现象

KEDL 的时间基准是 QTM（marker 与分带跑台硬件同步）。每只鞋垫以 IMU（$\lvert a\rvert$ 和 $\lvert\omega\rvert$）对 OMC 足部拟合一个偏移和一个速率；作者的放置（`DeltaT.Force`）本身是按鞋垫力对跑台力拟合的。

- **跑台校核**：把鞋垫按 IMU 校正放置后，鞋垫力对跑台力的波形相关在步行中比作者放置差，在跑步中反而略好。步行速度越慢，差异越明显；跑步中两种放置接近。
- **反向实验**：改用鞋垫力对跑台力拟合（同一套断点搜索和偏移 + 速率校正），再用 IMU 校核。力的拟合几乎不动，IMU 的相关性却低于按 IMU 拟合的结果。这说明同一只鞋垫的力信号和 IMU 信号在步行中不能共用一个校正，在跑步中可以。
- **参照点**：OMC 足部加速度的取点沿足底和高度扫描，步行中的跑台校核下降不会消失。差异不是由取点位置单独造成的。
- **OMC 参照的偏差上限**：Xsens 足部传感器对同一个 OMC 足部参照，慢速步行与跑步的偏移差异很小。OMC 参照最多解释一小部分。
- **频域相位**：鞋垫按 IMU 校正放置后，鞋垫力对跑台力的互谱在步频谐波上显示相位滞后。步行中基频相位滞后近似恒定，对应的时间滞后随步频降低而增大；跑步的相位滞后小得多；高次谐波不一致，两种力的波形本身不同。
- **牛顿校核**：力的拟合使牛顿 NCC 改善，方向与跑台一致地偏向“力信号的时刻”。但牛顿校核比较的也是力信号与身体运动，不能单独作为独立真值。
- **MVC 与 static_pose**：慢速、非周期的力对跑台拟合给出的时刻比 IMU 校正早，方向与步行一致；静立时力几乎不变，只靠力无法对齐。

## 2. 可能的机制

- **排除**：
  - 时间戳或传输偏差：力和 IMU 在同一行、同一个时间戳，任何时钟或传输延迟（包括 Moticon 的“Propagation Delay”）对两者相同；而且它不随速度变化。
  - 固件中的因果滤波：低通的群延迟在低频近似恒定，只有几 ms，不随速度变化。
  - OMC 参照：见上，最多解释一小部分。
- **压力单元的粘弹性**：Moticon 的压力单元是电容式的（Insole3 规格书：每侧 16 个，0–50 N/cm²，“hysteresis ≤ 1%”），电极之间是可压缩的聚合物介质。聚合物的损耗角近似与频率无关，恒定相位滞后 δ 即时间滞后 δ/ω：δ 约为 0.1–0.2 rad 时，步频 0.5–1 Hz 对应十几到几十 ms 的滞后，跑步的力脉冲短、高频成分多，滞后只有几 ms。方向也对：力信号晚于真实载荷。规格书的 ≤ 1% 迟滞应是准静态的出厂标定，不描述动态相位。
- **压力单元覆盖不全**：Insole3 的压力单元只覆盖鞋垫面积的一部分（按尺码，规格书 Tab-4）。若后跟区的载荷登记得比前掌少，鞋垫力就低估支撑期前段、高估后段，波形重心后移；后移量随支撑期长度变化，在步频上也近似为恒定相位。可与粘弹性区分：覆盖不全改变的是两个峰的比例（鞋垫第一峰相对跑台偏小、第二峰偏大），粘弹性使加载和卸载的边沿都延迟、卸载更多。

两种机制都表明鞋垫力信号滞后于真实载荷，而不是 IMU 的时间有误。所以审查用 IMU 对齐鞋垫的时钟，并把力信号的滞后作为鞋垫力的性质单独报告，不通过平移时间戳去“修正”它。

## 3. 文献

| 文献（`doc/paper/insole_force_lag/`） | 设备 / 参照 | 与本问题相关的结果 |
|---|---|---|
| Stöggl & Martiner 2016, *J Sports Sci* 35(2):196–206 | OpenGo（13 单元，50 Hz）vs AMTI 测力台、PedarX；步行、跑步、跳 | “With OpenGo, a distinct latency in the rise and fall of the measured forces at the start and end of the ground contact was detected”；结论：“latency in the force kinetics during loading and unloading”。跑步中到第一峰的时间长 22–38%，下落跳到峰值时间长 176%；触地越短、加载越陡，差异越大（按触地时间的百分比计，与本文以 ms 计的趋势不可直接比较）。 |
| Cramer et al. 2022, *Sensors* 22:2203 | Insole3（100 Hz）vs 测力台；慢速、中速步行，跑步 | 冲量高估 4.2–5.6%，作者部分归因于“a slight time-related lag in the vGRF signal found by the Insole3 compared with the force plate in the region between terminal stance and an offloaded state”：卸载段的滞后，符合有迟滞的传感器。 |
| Nagahara et al. 2018 | 鞋垫 vs 长测力台；冲刺 | “When the greater vertical force is exerted within a short duration, the profile of plantar pressure delays”：支撑时间偏长、腾空时间偏短。 |
| Braun et al. 2015, *J Foot Ankle Res* 8:54 | OpenGo vs Zebris 压力板；跑台步行 | 支撑时间差 0.027 ± 0.028 s（不显著）。起止边沿同样延迟时支撑时间不变，所以不支持也不否定平移。 |
| Oerbekke et al. 2017（2016 年在线）, *Gait & Posture* 51:116–124 | OpenGo vs ForceLink 分带跑台；时间参数 | 支撑、步态周期时间一致；同上，不涉及平移。 |
| Dynamic Characterization … 3D Printed Capacitive Pressure-Sensing System, *Sensors* 23:8209, 2023 | 自制电容式足底传感器（TPU 介质），1–7 Hz 正弦压缩 | 迟滞 11.9–31.8%，与压力和频率有关，归因于介质的粘弹性：电容式足底传感器的一般性质。 |
| Moticon SCIENCE 与 ReGo Insole3 规格书 | — | 电容式，16 单元/侧，0–50 N/cm²，迟滞 ≤ 1%（出厂标定）；覆盖率 62.5–67.4%。 |

另见：Aalto 大学硕士论文 *Dynamic pressure sensing: Investigating the impact of the pressure application speed on the sensitivity of flexible pressure sensors*（[Aalto 学位论文记录](https://aaltodoc.aalto.fi/handle/123456789/136480)）：电容式压力传感器的灵敏度随加压速度下降，归因于介质的粘弹性延迟。

**证据范围**：上表文献提供力波形或接触时间差异的证据，没有直接给出本文所用的“鞋垫力相对同鞋垫 IMU 时钟”的滞后量及其随步速变化。步行中可见随步频变化的时间滞后，跑步中明显更小；这是这里对 KEDL 的定性观察，不应当作所有鞋垫的通用参数。可区分两种机制的测试：逐区域（后跟、前掌）比较鞋垫与跑台的波形；台架上以已知加载曲线（不同速率）测单个压力单元的相位响应。
