# Do Learned Sensor Pairs Matter? A Strength-Matched Audit of Graph WaveNet

## 研究锚点

在 Graph WaveNet 双向物理支持、时间骨干及评价数据一致时，检验已学习的自适应图中，非对角权重所在的有向传感器对是否提供超出逐节点入权重、出权重及自环的可复现预测价值。数据限于同一传感器网络的速度预测。第一阶段使用 METR-LA 验证集。训练、付费 GPU 和正式测试需另外授权。成功标准是用可证伪的对照估计预测价值的大小与不确定性，并限定结论适用范围。

## 假设与贡献

以同一批有效 60 分钟预测为单位，定义 `Δ = MAE(替代) − MAE(原图)`，正值支持原图。预设实际意义阈值 `δ = 0.05 mph`。主贡献是对训练所得的稠密权重分配实施受控反事实，用两种 null 检验分配信息，并用配对重训检查固定支持的可用性。保持原有预测任务和骨干，审计只增加确定性矩阵构造与支持通道注入。

| 假设 | 可证伪预测 | 证据范围 |
|---|---|---|
| H1，冻结模型使用已学习的分配 | 同一 donor 的完整替换中，`Δ_M^F > δ` 且 `Δ_R̄^F > δ`，其中 R̄ 是逐个随机支持的 MAE 等权平均 | 条件于 donor、双向道路支持及本期验证数据的一、二阶自适应分支联合敏感性 |
| H2，固定的已学习分配在重训后仍有价值 | 从同一初值配对重训，固定 A 的两阶模型比固定 M 和预定 R 的模型在 `MAE@12` 上均低逾 δ。支持更窄的一阶通道主张另需一阶模型中的配对优势 | 固定图在指定骨干、数据和优化预算下的增量预测价值 |

若区间上限 ≤ δ，可排除该对照下超过 δ 的优势。若区间完整落在 `(−δ,+δ)`，可报告预设实用范围内的等效。区间跨越相关界限时，报告未决。冻结优势与重训等效同时成立时，证据支持这份模型权重对原支持的共适应敏感性。固定 A 的重训优势仍可能包含集中度、谱结构、与道路的重合或其组合。传感器间物理因果关系需要独立证据。阈值是 Pilot 的预设研究决策值，缺少运营意义标定。

## 数学定义

对 METR-LA 令 $N=207$，本地节点嵌入 $E_1\in\mathbb R^{N\times10}$，$E_2\in\mathbb R^{10\times N}$。令 $S_{ij}=\max(0,(E_1E_2)_{ij})$，原支持为

```math
A_{ij}=\frac{\exp S_{ij}}{\sum_{k=1}^N\exp S_{ik}},\qquad
(XA)_{\ldots,j}=\sum_i X_{\ldots,i} A_{ij}.
```

A 在推理中固定。源是行 $i$，汇是列 $j$。定义 $u=A\mathbf1$、$v=A^\top\mathbf1$、$d=\operatorname{diag}(A)$，数学上 $u=\mathbf1$。数值实现从实际供给模型的 FP32 A 取样后转 FP64，使用逐行实测和。对角线独立保存。定义 $r=u-d, c=v-d, T=\sum_i r_i=\sum_j c_j$，以及

```math
\mathcal P=\{W\ge 0:\; W_{ii}=0,\ W\mathbf1=r,\ W^\top\mathbf1=c\}.
```

原 A 去对角线提供可行点。A 的有限 logits 产生严格正的理论 softmax，故非对角核全正时具有全正可行支撑。固定总量时最大化归一化权重熵和最大化 $-\sum W_{ij}\log W_{ij}$ 等价。设 $0\log0=0$。最大熵替代 $M$ 与随机匹配替代 $R^{(s)}$ 为

```math
M=\operatorname{Diag}(d)+\underset{W\in\mathcal P}{\arg\max}
\left[-\sum_{i\ne j}W_{ij}\log W_{ij}\right],
```

```math
K^{(s)}_{ij}=A_{i,\pi^{(s)}_i(j)}\ (i\ne j),\quad K^{(s)}_{ii}=0,\qquad
R^{(s)}=\operatorname{Diag}(d)+\underset{W\in\mathcal P}{\arg\min}
\sum_{i\ne j}\left[ W_{ij}\log\frac{W_{ij}}{K^{(s)}_{ij}}-W_{ij}+K^{(s)}_{ij}\right].
```

`π_i^(s)` 是对该行 $N-1$ 个非自身目的节点的独立均匀置换。种子 `2026121701–2026121705`，NumPy PCG64，按固定节点索引逐行抽取。随机核保留每行非对角权重的多重集，IPF 投影后只保证指定边际与对角线。结果服从由置换和投影诱导的分布。有限个 R 用作预定对照与随机性敏感性，不能用来给 A 做交换性随机化检验。

两种投影都可写为 `diag(a) K diag(b)`，对 M 取非对角全一核。交替缩放非对角行列至 r 和 c，在 FP64 收敛后逐元素恢复 d。严格凸的 KL 目标给出唯一矩阵，最大权重熵同理由严格凹性确定。T 为零时直接返回原对角矩阵。正边际上遇到数值下溢或未收敛即阻断该实验条件，保留故障记录。理论、实现和随机配置模型的熵对象见先例。[Idel，矩阵缩放综述](https://arxiv.org/abs/1609.06349) · [Parisi et al.，加权网络重建和 IPF](https://doi.org/10.1088/1367-2630/ab74a7) · [Mastrandrea et al.，加权网络系综](https://doi.org/10.1088/1367-2630/16/4/043022)

### 每份矩阵的放行检查

- 按 checkpoint、种子和实际 dtype 记录 A、M、每个 R 的形状、哈希、有限性、最小值、非零数、逐行逐列和、逐节点对角线及总和。非对角原元素全正时替代也须全正。FP64 边际与对角线最大绝对误差分别 ≤ `1e-10`，转 FP32 后逐项 ≤ `1e-6`。对角线逐元素相同并检查总权重相对误差 ≤ `1e-7`。平方用同一实际输入矩阵计算，单独记录 A² 与各替代平方的边际、自环和最小值。平方行和与理论行随机性一致到 FP32 容差，平方列和与自环差异作为结果记录。
- 检查非对角相对 Frobenius 距离 `||off(B−A)||_F / ||off(A)||_F` 和逐行 top-5 重合率。预测前要求每个替代的距离 ≥ 0.05 且平均重合率 ≤ 0.90。对 ties 按传感器索引稳定排序。记录 A、M、各 R 及其平方的非对角行熵、HHI（行内归一分布的平方和）、道路掩码内非对角质量比例，并在正式 Pilot 导出有向道路重合、加权奇异值与 `||X B||` 诊断。用于解释 R 的预设相似度门槛为平均行熵差除以 `log(N−1)` ≤ 0.03、中位行 HHI 相对差 ≤ 20%、道路并集质量差 ≤ 0.02。门槛只用图，不看预测标签。任一 R 越界时保留全组结果，但将解释限于一阶边际与自环匹配，记录违反的诊断。
- 最大熵倾向于扩散权重。与 M 的差异可以来自稀释。R 用于检验结果在保持较相似权重量级时是否仍成立。若变化伴随显著道路重合或集中度漂移，后续可在道路内、外分组分别锁定逐节点边际，或评估基于权重集中度的进一步受控 null。先确认结构差仍足够，再登记新对照。对已记录的 Pilot 继续使用原预设方案。

## 一阶、二阶与跨层混合

在每个图卷积层，依照原代码拼接 `[X, XP_f, XP_f², XP_b, XP_b², XA, XA²]`。$P_f,P_b$ 是固定的双向道路 transition。对任意符合上述一阶约束的 B，在精确行随机设定下 $B^2\mathbf1=\mathbf1$。然而 $\mathbf1^\top B^2=v^\top B$，且 $(B^2)_{ii}=\sum_j B_{ij}B_{ji}$，二阶汇入量、回流、混合和局部范数均会变。对 $D=B-A$，$B^2-A^2=AD+DA+D^2$。直接将 A 替成 B 同时改变两个扩散通道。原样的输入、时间卷积、道路卷积、混合维度和残差路径按条件一致。[模型](../model.py#L24)

冻结四格以 M 为 B。定义 $L_{ij}$ 的两个索引分别表示一阶和二阶取 A 或 M 来源。

| 组 | 一阶槽 | 二阶槽 | 作用 |
|---|---|---|---|
| AA | A | A² | 原模型，另做等价性校验 |
| MM | M | M² | 两个通道的一致替换 |
| MA | M | A² | 原二阶槽固定时的一阶敏感性 |
| AM | A | M² | 原一阶槽固定时的二阶敏感性 |

同时记录 `L_MA−L_AA`、`L_AM−L_AA`、另一背景下各简单效应和交互 `L_MM−L_MA−L_AM+L_AA`。交叉组的二阶槽直接算 $XQ$，以免误变成两种支持的串积。这些是冻结网络内通道级受控对比，随网络深度仍包含多个传播路径和非线性交互。二阶效应若主导，可在后续用 A² 的边际与对角线对 M² 另做投影敏感性。该诊断以独立二阶槽实现。若需要一阶结论，成对从头训练 `(A,0)` 与 `(M,0)`，以及随机支持的同类条件。所有条件保留二阶槽的零特征通道和道路分支。其作用范围是一阶自适应槽，跨层和道路混合仍可产生多步传播。若需要删除检查，`(0,0)` 是可另行重训的等宽道路基线。

## 两类干预的研究结论

- **Frozen support intervention。** 同一个训练完成的 donor，固定参数、BatchNorm 缓冲、预处理和道路矩阵，使用 `eval()`。估计该 donor 对已学习图的一、二阶权重放置及共适应的使用程度。即便冻结替代后变差，替代支持配合新训练权重的性能仍待检验。
- **Matched retraining。** 从合格 donor 导出 A 和所有替代，冻结为常量，从相同初始张量重置每组骨干。固定 A 组也从头训练。每个配对内使用相同批顺序、更新步数、训练数据、标准化、损失、学习率、初始化与种子。所得结论是特定固定支持在这个训练协议下的价值。跨 donor 的结论需重复拟合 donor，跨数据集的结论需分别复制。冻结效果的时序区间只条件于一个 donor 和固定的 R 面板。实验方向、停止规则和资源见 [实验方案](EXPERIMENT_PLAN.md)。

## 最近先例与创新边界

截至 2026-12-17，围绕 `Graph WaveNet adaptive adjacency random ablation`、`joint graph inference forecasting sparse random graph METR-LA`、`strength-preserving weighted adjacency maximum entropy IPF`、`fixed adjacency spatial operator factorial` 检索，并复核原文方法、表格和相关引文。覆盖针对最接近的方法和问题。

| 先例 | 实际比较与本研究的边界 |
|---|---|
| Wu et al.，Graph WaveNet，IJCAI 2019 | Table 3 比较五种支持组合，METR-LA 平均 MAE 从双向道路 3.08 到道路加自适应 3.04。Figure 5 解读高权重列。该表改变了自适应分支有无，未固定各节点的入、出权重与自环。 [原文 Table 3、Figure 5](https://ijcai.org/proceedings/2019/0264.pdf) |
| Zügner et al.，A Study of Joint Graph Inference and Forecasting，2021 | 最接近的研究问题。§4、Tables 1–3 在 METR-LA、PEMS-BAY 等数据比较学习图、已知道路图、固定稀疏 Erdős–Rényi 及无图，MAE@12 同样是关键指标。Table 2 依网络规模设定随机图的预期度数为 30、10 或 3，模型包括 GTS、MTGNN、NRI、GDN。本研究的增量落在 Graph WaveNet 同一 donor 的稠密加权边际与自环约束，以及独立的一、二阶槽对照。 [原文 §4](https://arxiv.org/html/2109.04979#S4) |
| Cini, Zambon & Alippi，Sparse Graph Learning from Spatiotemporal Time Series，JMLR 2023 | §8.3.2、Table 3 在两个数据集比较训练的注意力模型使用学习、道路、随机和恒等邻接，随机稀疏化有时接近强基线。其对象是二值稀疏掩码及其预测结果。 [原文 pp. 24–25](https://jmlr.org/papers/volume24/22-1154/22-1154.pdf#page=25) |
| Song et al.，PRELUDE，2026 | §III-C、§IV-A/B 是最接近的冻结干预先例。在 PeMS08 三步预测中（Figure 2(a)）用共享或均匀读取权重替换多个冻结模型。其他域用于更广的诊断。本文维持 Graph WaveNet 自适应图的有向加权边际和自环，成对控制显式扩散阶，并检查重新训练后的可替代性。 [PRELUDE §IV](https://arxiv.org/html/2611.15155v1#S4) |
| thor Straten et al.，General Semantic Knowledge Infusion，2026 | 在 LargeST 对比替换或补充物理邻接，使用随机邻接对照，含 GWaveNet 固定和自适应变体。本研究固定道路分支，干预网络已学成的自适应权重矩阵。 [原文 §IV-B](https://arxiv.org/html/2608.17440v2#S4.SS2) |
| Desai et al.，2026 | METR-LA Table VII 给 DCRNN/STGCN 对比相关图、I 及同密度对称随机图。密度约束与逐节点有向加权边际、自环是不同约束。 [原文 Table VII](https://rsisinternational.org/journals/ijrsi/uploads/vol13-iss7-pg5046-5065-202608_pdf.pdf#page=15) |
| Jin et al.，TransGTR，KDD 2023。Graph-Augmented LSTM，2025 | TransGTR §5.5.1 用同密度随机图比较边连接的速度序列相似性。Graph-Augmented LSTM §3.4 报告在 METR-LA 对物理图做保持度分布的随机重连，业务终点为合成异常检测。 [TransGTR 原文](https://home.cse.ust.hk/~kaichen/papers/transgtr-kdd23.pdf#page=8) · [Graph-Augmented LSTM §3.4](https://arxiv.org/html/2503.03729v1#S3.SS4) |
| Lone, Begic & Antoniou，Spatial Operators Converge, Temporal Operators Diverge，2026。Martin et al.，Critical Audit，2026 | 前者在固定邻接上做 GCN/GAT × 时间算子的因子分析，并明确提出自适应邻接留待验证。后者分析时空基准和时间基线，用 Graph WaveNet 等预测残差。二者都限制了泛化主张。 [因子分析与局限](https://arxiv.org/html/2612.18347v1) · [Critical Audit 原文](https://arxiv.org/html/2608.20980v2) |
| SC-SAMG，2026。加权网络重建 | SC-SAMG 的配对关系消融用于未见传感器少样本预测，同时改变其支持构造。矩阵缩放、最大熵和随机图对照都有先例。 [SC-SAMG Table 10](https://pmc.ncbi.nlm.nih.gov/articles/PMC13469225/#sensors-26-04995-t010) · [加权网络重建](https://doi.org/10.1088/1367-2630/ab74a7) · [Milisav et al.，加权网络随机化](https://pmc.ncbi.nlm.nih.gov/articles/PMC11774763/) |

本次查阅的原文中暂未见同时采用 **保持道路分支 + 同一 donor 的一阶加权边际和逐点自环匹配 + 两个扩散槽分别干预 + 固定支持的配对重训**。这组联合约束是拟主张的新意，报告范围限于这个检索集和实验架构。正结果若只出现在冻结比较，则以共适应审计为结论。若两个 null 均满足实用等效判据，优先在独立数据核实这一条件性负结果。近期预印本与未索引工作仍可缩小边界。
