# 实测 IMU 加速度信号选择

Castellaz、PRISM、HUMAPS-4D、KEDL、HGOM、UnderPressure、WearGait-PD、Step2Motion 和 WHIP 的参考式审计通过
`methods.insole_acc_signal` 选择所有原始实测 IMU 用于断点搜索、校正、NCC 和残差的加速度模长。
配置键名为 `methods.insole_acc_signal`，作用范围包括鞋垫、Castellaz ForceShoe IMU、WGPD Xsens DorsalFoot、
HGOM Physilog，以及 HUMAPS Delsys 站点。HUMAPS 陀螺仪只用于姿态估计，站点拟合仍只有 acc 通道。
在对应的 `cfg/audit_<dataset>.yaml` 中设置：

```yaml
methods:
  insole_acc_signal: vqf_world
```

| 值 | 计算顺序 |
|---|---|
| `vqf_world`（默认） | 原始 acc、gyro → offlineVQF 6D 姿态 → acc 转世界系 → 原有逐轴滤波 → 取模 |
| `mahony_world` | 原始 acc、gyro → Mahony IMU 姿态 → acc 转世界系 → 原有逐轴滤波 → 取模 |
| `body` | 传感器系 acc → 原有逐轴滤波 → 取模 |

三种方式均保留重力。世界系方法在姿态估计前不对 IMU 增加滤波；所选数据集原有的匹配滤波
参数仍决定旋转后的分量滤波。禁用匹配滤波时，旋转保持向量模长，三种方式的模长在数值误差内相同。
缺失或源错误帧在姿态估计前屏蔽，只为计算桥接；世界系 acc 需要原始 acc 和 gyro 均有效，
桥接帧不参与拟合和统计。

offlineVQF 使用无磁力计的 `quat6D`、默认参数及整段数据，是非因果姿态估计。
Mahony 使用 `ahrs.filters.Mahony.updateIMU`，`k_P=1.0`、`k_I=0.3`；初始倾角来自首帧
加速度，航向任意。首帧加速度为零时从单位姿态开始。Mahony 姿态更新是因果的；
后续零相位滤波和缺口插值仍可使用未来样本。固定的世界坐标系旋转不影响最终的滤波后模长。

在已安装审计基本依赖的 Python 环境中安装姿态估计依赖：

```bash
# Orientation estimators used by methods.insole_acc_signal in reference-based audits.
python -m pip install vqf==2.1.2 ahrs==0.4.0
```

依赖版本为 VQF 2.1.2、AHRS 0.4.0。选择 `body` 时不需要这两个包；选择世界系方法而缺少
相应包时会报出安装提示，不自动切换算法。输入统一为 acc（m/s²）、gyro（rad/s）。

PRISM 站点已提供世界系三维加速度，不再次估计姿态或旋转；位置求导的参照本就在世界系。
KEDL Xsens 配对只有角速度。角速度在双方局部系滤波后取模，固定安装方向差异不影响模长。
力信号校核保留原处理。页面开启“用于对齐的曲线”时显示所选信号；关闭时仍显示原有
传感器模长。页面提示、索引说明和 alignment 的 `model.measured_acc_signal` 记录实际选择。

该选择改变时间映射的估计输入，不改变重建输出的原始传感器坐标与数值。
仓库中的独立 `src/reconstruct.py` 只应用保存的时间映射，不重新估计姿态，也不依赖 VQF 或 AHRS；它不复制到输出目录。

实现依据：[offlineVQF 接口](https://vqf.readthedocs.io/en/stable/ref_cython_offline.html)、
[AHRS Mahony 实现](https://github.com/Mayitzin/ahrs/blob/master/ahrs/filters/mahony.py)。
