# SECOND ORDER ACCEPTANCE AMENDMENT

**v1.0 · 已获人工批准并生效。** 这是在原始预注册之后、G2/G3 正式训练之前作出的前瞻工程验收修订，代码回执标识为 `second-order-acceptance-v1.0`。原预注册矩阵规则与 G1 实际执行的 A² 行和检查范围存在差异。本登记单独记录新规则的授权来源和适用范围。 [原预注册文字](refine-logs/FINAL_PROPOSAL.md#L50)

## 历史核查

| 核查 | 结论 |
|---|---|
| 原始实验方案 | P0 检查源汇方向、`XA²≈(XA)A` 和 AA 等价性。`atol=1e-6` 用于标准化输出比较。方案要求在数值门槛失败时停机，并引用 `FINAL_PROPOSAL.md` 的矩阵规则。 [原方案](refine-logs/EXPERIMENT_PLAN.md#L30) |
| 原始矩阵放行规则 | “每份矩阵的放行检查”先要求记录 A² 与各替代平方的边际，再规定“平方行和与理论行随机性一致到 FP32 容差”。同句明确将平方列和、自环差异列为记录项。文字未豁免 A²，也未为 A² 单独规定二阶行和的阈值或处置方式。 [最终研究方案](refine-logs/FINAL_PROPOSAL.md#L50) |
| G1 Pilot 构图 | 原始 A² 由 `a @ a` 生成，其行和只写入矩阵诊断。M² 以及随机替代的平方在替代循环内执行行和偏差 `≤ 1e-6` 的硬断言。归档回执中的 `prepare.py` 摘要与本地代码一致。已验收 G1 的 A² 和 M² 实测偏差分别为 `1.19674950838089e-07` 和 `1.1292286217212677e-07`。A² 实际处于容差内，因此该回执没有呈现超限放行是否获准的先例。 [G1 构图代码](scientific-pilot/prepare.py#L84) · [G1 矩阵回执](donor-acceptance/cuda_readiness.json) |
| G1 固定支持训练与验收 | 导入核对接受回执、donor 和图摘要、形状、FP32、有限性与非负性；训练和完成审计核对固定 buffer 与归档逐元素一致。两处均未为 A² 增加行和硬断言，M² 沿用上游构图门槛。 [训练验收](fixed-support-training/train_refit.py#L72) · [完成审计](fixed-support-training/formal-metrla-seed20261218/audit_completed_refit.py#L110) |
| 修订前的多组入口 | 对 A² 与 M² 同时检查 FP64 参考平方误差与行和误差，二者必须 `≤ 1e-6`。其中 A² 的行和断言严格于 G1 执行路径。 [修订前后差异](multi-seed/second-order-acceptance-v1.0.patch) |

G1 的 A² 实测通过 `1e-6` 容差，本次超限放行依据为新的人工裁定。该裁定会改变 A² 的放行条件，可能改变可接受 donor 的集合。G2、G3 在得到实际 donor 后，须各自在目标设备上重新审计 A² 的来源、参考误差、行和与 WARNING；合成夹具只验证代码行为。

## 已生效的规则

| 项目 | 修订前 | 修订后 |
|---|---|---|
| A² | 由实际 FP32 A 直接平方生成。归档与 FP64 参考平方最大绝对误差及行和偏差均须 `≤ 1e-6`。 | 与归档 A 的 PyTorch 直接 FP32 平方逐元素一致，且 FP64 参考误差 `≤ 1e-6`。行和偏差 `≤ 1e-6` 正常通过。高于该值、且偏差可由输入行和及 FP32 乘法舍入解释时，记录 WARNING。 |
| M² | 由实际 FP32 M 直接平方生成。归档与 FP64 参考平方最大绝对误差及行和偏差均须 `≤ 1e-6`。 | 与归档 M 的 PyTorch 直接 FP32 平方逐元素一致，且维持参考误差和行和偏差 `≤ 1e-6` 的硬门槛。 |

WARNING 在日志和图回执中保存最大行和偏差、对应行（零基索引）、一阶行和、FP32 二阶行和、FP64 参考平方行和及带符号的 FP32 舍入误差。形状、非有限、非正值、归档或平方来源错误、参考误差超限及其他既有硬门槛失败仍停止。图生成仍使用原表达式 `a @ a` 与 `b @ b`，归档四份图值、模型、训练和统计协议保持原样。 [修订后的判据](multi-seed/run_groups.py#L98)

原夹具 A² 与 PyTorch 直接 FP32 平方差为 `0`，对 FP64 参考平方最大差为 `3.796248125853552e-07`，单行行和偏差为 `1.1945958249270916e-06`。M² 的参考误差和行和偏差均在门槛内。 [逐项残差与运算路径](SECOND_ORDER_GRAPH_DIAGNOSTIC_AND_RETEST_REPORT.md#1-原夹具实测)

## 实现记录

改动限于独立多组入口与其工程测试。构图和归档重载均在相同设备类型下复算直接平方并逐元素比较，在回执中记录规则版本。 [完整代码差异](multi-seed/second-order-acceptance-v1.0.patch)

| 文件 | 修订前 SHA-256 | 修订后 SHA-256 |
|---|---|---|
| [`multi-seed/run_groups.py`](multi-seed/run_groups.py) | `3b325c8195bdfa209b087e157db28048e287d16a47fcec853b86c7f875ff499f` | `04bb86897ca7cb3e2a59de104ae172d2db95d27f2ca027e75457e1c8cc1b984c` |
| [`multi-seed/test_engineering.py`](multi-seed/test_engineering.py) | `a683079196eac1de995737440e26d3a69d8a777f6ed5e87af3fcb723e67aa6bd` | `734e7b82c959f27fb2d8209686810927f1e71f74bec4bd56c691c3c1161f5b2d` |
