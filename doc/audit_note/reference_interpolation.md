# 参考信号的直接三次样条求值

参考式审计的 offset/rate 粗搜、精搜与 NCC peak margin 使用 `audit_core.reference`。
每个由有限参考值和调用方提供的拟合 `ref_use` 掩码确定的有效区间，单独构建
not-a-knot 三次样条，并预计算原始帧区间上的系数。
查询时间为 q、所在区间左端时间为 tₖ 时，令 h = q − tₖ，直接计算：

```text
S(q) = ((aₖ h + bₖ) h + cₖ) h + dₖ
```

拟合与 peak margin 在 NumPy、本地 CUDA 和共享 CUDA 上，对相同输入和拟合参考掩码使用相同系数，
以 float64 直接求值。CUDA 使用 Horner 法，关闭乘加融合以控制设备间舍入差异；
重复的 CPU 评分查询使用 SciPy 的编译式分段多项式求值器，避免逐候选的 NumPy 系数收集开销。
CPU 的工作副本独立于原始参考，不传给 GPU；连续区间端点外不外推，孤立观测只支持自身时间。
CUDA 用保留的原始帧时间比较查询位置，修正 q × fps 舍入造成的区间归属错误，
并将固定支撑 NCC 的最终归约与归一化合并。
搜索不再先上采样再线性插值，执行配置中的 `correction.reference_upsample` 已移除。
已有 alignment 中的该旧设置仍属于历史估计元数据，独立重建继续使用保存的时间映射。

## 原始参考与评分有效性

原始非有限数据和 `ref_use` 指定的无效观测不成为样条节点。不同有效区间互不连接；
两个点形成线性段，三个点使用 SciPy 的 not-a-knot 短记录约定，单点只支持自身时间。
缺口和录制范围外的查询返回 NaN，不复制端点、不外推。
原始帧及紧邻它的浮点时间按实际原始帧时间定位，避免 q × fps 舍入造成区间归属错误。

拟合内部的查询支撑保护不会再裁掉样条节点；但数据集传入的拟合 `ref_use` 仍定义节点，
包括调用方已合入其中的录制边缘排除。当前 KEDL、HGOM、HUMAPS、UnderPressure 和
STEP2MOTION 的参考掩码包含这类边缘限制；本改动未把观测有效性和评分准入拆成两个数据集接口。
精搜仍冻结整个搜索盒子共同有效的传感器样本；
扩大盒子仍重新选样并重算全盒。模型选择与报告的样本策略保持原有定义，
见[成对报告指标](reporting_metrics.md)。统一插值不保证不同评分支撑上的 NCC 同时增加。

## 报告路径的范围

共享 reporting 路径在 CPU 上使用同一套三次样条系数表示；只有参考输入和掩码都相同时，
构建的系数才相同。不能把这项实现统一理解成所有数据集的拟合与报告都使用相同节点集。
UnderPressure 的主报告 `after_reference` 保留原生时间轴上的线性插值；逐通道报告使用共享
三次插值，但参考输入和掩码与拟合的 `search_reference` 不同。这些既有路径未在本改动中迁移。

## 旧配置迁移

`correction.reference_upsample` 已从执行配置移除。严格配置加载器会拒绝包含该旧键的配置并终止，
包括旧 release 附带的 `config.yaml`；重新运行前必须删除 `correction` 下的 `reference_upsample`。
历史 alignment 的 `settings.correction.reference_upsample` 可以保留，独立重建不会加载它来重新拟合。

## 输出与验证

alignment 的 `model.reference_interpolation` 记录上述求值约定。
它不改变逐段 offset/rate 字段、原始帧网格或独立重建的线性重采样规则。
WearGait-PD 的 walkway lag 诊断也直接查询该参考，使用相同的样条求值方式。

`test_reference.py` 以独立 SciPy 查询与 NCC 为对照，检查原始帧、亚帧、缺口、
孤立点、短记录、端点、浮点邻点、独立查询掩码和 CPU／本地 CUDA／共享 CUDA。
既有 correction、peak margin、候选比较和重建测试继续检查各自契约。
