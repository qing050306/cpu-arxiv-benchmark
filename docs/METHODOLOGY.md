# 实验设计与指标

## 基线与三个改良方向

分类使用论文 128 维特征预测 40 个学科类别，年份回归预测连续发表年份，Louvain 使用引用关系发现社区。三个改良方向均围绕固定 50K 分类划分开展。

| 步骤 | 方法 | 主要变量 |
|---|---|---|
| 06—12 | 课程基线 | 模型、任务及线程设置 |
| 13—14 | RF 参数 | 树数 75/100/150，叶样本 1/2/5，最大深度 20/不限 |
| 15—16 | MLP 参数 | 学习率、批大小、alpha、早停耐心 |
| 17 | LR → LinearSVC | 模型与 C=0.01/0.1/1 |
| 18 | SVC 类别权重 | none、sqrt、balanced |
| 19 | 线性重复验证 | LR、SVC、sqrt SVC，各三轮 |
| 20—22 | 最终评价 | 固定配置，35K 重新训练，15K 测试 |

参数值和执行顺序完整列于 `configs/course.json`。最终候选依据原验证阶段确定；复现运行直接重做这些固定比较。

## 预处理

原始特征读为 float32。RF/HGBR 直接使用原始特征；MLP、LR、SVC 转为 float64，再按训练集均值和方差标准化。验证阶段拟合 28K，最终阶段拟合 35K，评价集只执行变换。

MLP 沿用课程顺序：先标准化训练输入，再由模型在其中划出 10% 内部早停集。28K 输入对应 25,200/2,800，35K 输入对应 31,500/3,500。7K 外层验证用于选参，15K 测试用于最终评价。

## 权重计算

设训练样本总数 N、类别数 K、类别 c 的样本数 n_c。balanced 权重为：

```text
b_c = N / (K * n_c)
```

温和权重先取平方根，再归一化为训练样本上的平均权重 1：

```text
u_c = sqrt(b_c)
w_c = u_c / (sum_c(n_c * u_c) / N)
```

每次从当前训练标签重新计算；28K 验证与 35K 最终训练使用各自频数。权重改变训练误差的相对代价，样本数量和评价口径保持相同。

## 评价

- Accuracy：正确预测篇数 / 总篇数。
- Macro-F1：40 类 F1 等权平均，零分母项取 0。
- Weighted-F1：按真实支持数加权的每类 F1。
- 少数类诊断：按当前训练频数确定最少 10 类，再对完整预测计算的每类 Recall/F1 求平均。
- 回归：R² 和 MAE；预测保留连续年份。
- 社区发现：社区数、模块度、连通分量和图规模。

对重复结果报告算术均值与样本标准差（ddof=1）。加速比为对照平均 `fit_seconds` / 候选平均 `fit_seconds`；配对结果按相同种子或轮次匹配。参数验证中的速度筛选条件为 Accuracy 与 Macro-F1 各下降不超过 0.005，再比较时间。

## 如何解读主要改良

RF 通过更细的叶节点提高拟合能力，通过较少树数节省训练量；两者组合取得小幅质量增益。MLP 的正则作用于参数，早停耐心作用于停止时机，需分别比较。SVC 替换明显缩短训练时间，同时改变类别表现；温和权重主要补偿小类识别。

报告中的原始最终结果并非每个方向都在所有指标上胜出。SVC_SQRT 相对 LR 的 Accuracy 低约 0.927 个百分点，训练较快；相对未加权 SVC，Macro-F1 提高约 5.860 个百分点，正确篇数仅相差 1 篇。这两个比较回答不同问题。

## 参考

- [ogbn-arxiv 数据说明](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv)
- [scikit-learn 1.6 MLPClassifier](https://scikit-learn.org/1.6/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [scikit-learn 1.6 LinearSVC](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html)
- [scikit-learn 1.6 RandomForestClassifier](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [NetworkX Louvain](https://networkx.org/documentation/networkx-3.2.1/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html)
