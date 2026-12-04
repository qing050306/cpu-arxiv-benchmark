# cpu-arxiv-benchmark

这个项目用普通 CPU 检验三个问题：能否根据论文的 128 维特征判断学科、估计发表年份，以及怎样从引用关系中找出社区？每个任务都比较参数调优、模型替换和依据数据特征做的调整。读者可以从 OGB 数据重新训练，也可以直接用汇总表重绘结果。

| 任务 | 参数调优 | 模型替换 | 根据数据特征调优 |
|---|---|---|---|
| 论文分类（40 类） | 随机森林树数及叶节点限制，MLP 正则、早停和单层/双层结构 | 逻辑回归与 LinearSVC，独立决策树与 150 棵树的随机森林 | 比较不加权、平方根加权和逆频加权，比较原始 128 维与训练集拟合的 PCA 64 维 |
| 发表年份回归 | 直方图梯度提升分别用平方损失和绝对损失训练 | 对齐测试论文及四线程档，比较随机森林回归与直方图梯度提升 | 按训练年代组频数温和加权，同时比较逐篇 MAE 与四年代等权 MAE |
| 引用图社区发现 | 扫描四档 Louvain 分辨率，再用统一口径计算模块度 | 在同一张图和相同三个种子上比较 Louvain 与异步标签传播 | 利用三角闭合调整边权，再在原无权图上评估模块度、结构与稳定性 |

在固定的 15,000 篇分类测试论文上，平方根加权使总体正确数从 7,921 变为 7,920，训练样本最少十类的平均召回率从 3.47% 升至 18.03%。回归将平方训练损失换成绝对损失后，测试 MAE 从 2.3533 年降到 2.2616 年，RMSE 从 3.2098 年升到 3.3141 年。在同一引用图的三个种子上，普通 Louvain 与异步标签传播的平均无权模块度分别为 0.7954 和 0.6148。监督任务采用固定随机划分，OGB 官方排行榜采用时间划分。[分类基准](results/reference) · [回归损失](results/year_community/year/test_means.csv) · [社区算法](results/three_directions/graph_methods/summary.csv)

## 本地运行

Windows x86-64 可用 Conda 的精确锁文件建立 Python 3.9 环境。在仓库根目录执行以下命令。其他系统可使用跨平台环境文件。[环境与版本](docs/ENVIRONMENT.md)

```powershell
conda create -n cpu_arxiv --file environments/win-64.lock.txt -y
conda activate cpu_arxiv
python -X utf8 -m pip install . --no-deps --no-build-isolation
python -X utf8 -m cpu_arxiv doctor --threads 4
```

先用合成数据检查训练、评估与任务恢复。单元测试使用人工构造的输入。

```powershell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m cpu_arxiv demo --output-dir runs/smoke
python -X utf8 -m cpu_arxiv verify --run-dir runs/smoke
python -X utf8 -m cpu_arxiv demo --output-dir runs/smoke --resume
```

取得官方数据后可以重跑基础实验。已有官方压缩包时，可在下载命令中加上 `--archive data/arxiv.zip`。下载器核验六张原始压缩表。完整基础实验包含 101 次监督拟合与 1 次 Louvain 运行，扩展对照另行执行。

```powershell
python -X utf8 -m cpu_arxiv download --data-dir data/arxiv
python -X utf8 -m cpu_arxiv run --data-dir data/arxiv --output-dir runs/full --profile full
python -X utf8 -m cpu_arxiv verify --run-dir runs/full
```

| 复现内容 | 命令与资料 |
|---|---|
| 基线、固定划分、单因素比较和中断恢复 | [复现指南](docs/REPRODUCIBILITY.md) · [代码结构](docs/ARCHITECTURE.md) · [基础配置](configs/course.json) |
| 分类的网络深度、独立树与森林、PCA 全流程成本 | [分别训练、验证与绘图](docs/CLASSIFICATION_ABC.md) |
| 年份损失及 Louvain 分辨率 | [实验命令与分年代绘图](docs/YEAR_COMMUNITY.md) |
| 回归模型核对、年代权重、社区算法与三角边权 | [扩展对照与绘图](docs/THREE_TASKS.md) |
| 复算和解释历史差异 | [历史验证记录](docs/VALIDATION.md) · [固定参考](results/reference) |

## 天研建议如何检验

- **分类**。在同一分类器的决策得分上加类别先验偏移，扫描偏移强度，再对比无权重和平方根加权模型。逐类统计新增纠错与新增错误。[方法、命令与图表](docs/PRIOR_OFFSET.md)
- **回归**。用 28,000 篇训练论文的五折折外预测拟合线性重标定，在 7,000 篇固定验证论文上评价 MAE、RMSE 与年代偏差。该验证划分先前已用于调优。[运行方法](docs/THREE_TASKS.md) · [配对比较](results/three_directions/year_oof/paired_metrics.csv)
- **社区**。在同一固定图的 20 个形成种子上，依据分区之间的调整兰德指数（ARI）选择代表划分，再在另 5 个预留种子上和固定基线比较。[运行方法](docs/THREE_TASKS.md) · [预留种子结果](results/three_directions/graph_medoid/heldout_ari.csv)

## 数据、计时与许可

完整 ogbn-arxiv 图包含 169,343 篇论文、40 个学科和 1,166,243 条原始引用。主要监督实验抽取 50,000 篇并使用 35,000/15,000 的训练/测试划分，调参时从训练集留出 7,000 篇验证。引用图实验先抽 30,000 个节点，保留抽样节点间的边及其端点后，得到 19,650 个节点与 34,406 条无向边。CPU 计时需结合线程配置、机器和其他运行负载解读。[方法与计时](docs/METHODOLOGY.md)

仓库中的实测结果为汇总表和图。原始图、论文特征、逐篇预测及社区成员文件由使用者在本地生成。数据使用 ODC-BY，软件使用 MIT。引用时请分别标明实验软件和 OGB 数据来源。[代码许可](LICENSE) · [第三方与数据归属](THIRD_PARTY.md) · [软件引文](CITATION.cff)

