# 鞋垫加速度信号选择

PRISM、HUMAPS-4D、KEDL、HGOM、UnderPressure、WearGait-PD、Step2Motion 和 WHIP 的参考式审计通过
`methods.insole_acc_signal` 选择鞋垫端用于断点搜索、校正、NCC 和残差的加速度模长。
在对应的 `cfg/audit_<dataset>.yaml` 中设置：

```yaml
methods:
  insole_acc_signal: vqf_world
```

| 值 | 计算顺序 |
|---|---|
| `vqf_world`（默认） | 原始 acc、gyro → offlineVQF 6D 姿态 → acc 转世界系 → 原有逐轴滤波 → 取模 |
| `mahony_world` | 原始 acc、gyro → Mahony IMU 姿态 → acc 转世界系 → 原有逐轴滤波 → 取模 |
| `body` | 鞋垫系 acc → 原有逐轴滤波 → 取模 |

三种方式均保留重力。世界系方法在姿态估计前不对 IMU 增加滤波；所选数据集原有的匹配滤波
参数仍决定旋转后的分量滤波。禁用匹配滤波时，旋转保持向量模长，三种方式的模长在数值误差内相同。
缺失帧只为计算桥接，原有有效性掩码仍决定哪些帧参与拟合和统计。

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

选择只作用于鞋垫的 acc 通道。角速度、光学/Xsens/Physilog 参照、HUMAPS 的 Delsys 站点以及
力信号校核保留各自原有处理。页面开启“用于对齐的曲线”时显示所选信号；关闭时仍显示原有
传感器模长。页面提示、索引说明和 alignment 的 `model.insole_acc_signal` 记录实际选择。

该选择改变时间映射的估计输入，不改变重建输出的原始传感器坐标与数值。
独立的 `reconstruct.py` 只应用保存的时间映射，不重新估计姿态，也不依赖 VQF 或 AHRS。

实现依据：[offlineVQF 接口](https://vqf.readthedocs.io/en/stable/ref_cython_offline.html)、
[AHRS Mahony 实现](https://github.com/Mayitzin/ahrs/blob/master/ahrs/filters/mahony.py)。
