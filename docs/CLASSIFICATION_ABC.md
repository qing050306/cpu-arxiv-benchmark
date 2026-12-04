# 论文分类的三项补充实验

在项目根目录运行，先按 [复现指南](REPRODUCIBILITY.md) 激活并安装课程锁定环境。六种配置使用同一批 35,000 篇训练论文和 15,000 篇测试论文。这个测试划分在原课程中已使用过。比较方案在拟合前确定，模型设置取自 `configs/course.json` 第 20、21、22 步。

下列示例供 PowerShell 使用。已有课程运行目录时，让 `$preparedRun` 指向其中包含 `prepared` 的那一级，并跳过数据准备命令。每次复跑使用新的结果目录。脚本直接读取本机数据。

```powershell
$abcData = 'data/arxiv'
$preparedRun = 'runs/abc_inputs'
$abcResults = 'runs/additional_classification_01'
```

首次复现时，可以单独从六张原始压缩表生成课程索引和数组，无需先训练课堂的其他模型。

```powershell
python -X utf8 -c "import sys; from pathlib import Path; from cpu_arxiv.config import load_config; from cpu_arxiv.data import prepare; dst=Path(sys.argv[2]); dst.mkdir(parents=True,exist_ok=True); prepare(Path(sys.argv[1]),dst,load_config(Path('configs/course.json')))" "$abcData" "$preparedRun"
```

三个实验按以下顺序单独运行，避免争用 CPU。程序将逐次指标、训练限制与耗时记录在各自的目录中。

```powershell
python -X utf8 scripts/extend_mlp_depth.py --run-dir "$preparedRun" --output-dir "$abcResults/A_隐藏层"
python -X utf8 scripts/extend_single_tree.py --run-dir "$preparedRun" --output-dir "$abcResults/B_单树"
python -X utf8 scripts/extend_pca.py --data-dir "$abcData" --output-dir "$abcResults/C_主成分"
python -X utf8 scripts/verify_abc.py --run-dir "$preparedRun" --results-dir "$abcResults"
python -X utf8 scripts/plot_abc.py --results-dir "$abcResults" --output-dir "$abcResults/图表"
```

| 实验 | 怎样比较 | 查看哪些记录 |
|---|---|---|
| A，MLP 隐藏层数 | 复用优化后的 A100P10。种子 42、43、44，每个种子训练一个单层和一个双层模型。每对均按同一课程顺序分配 31,500 篇用于更新、3,500 篇用于早停。标准化沿用旧流程，在 35,000 篇上拟合，再交给 MLP 内部早停。scikit-learn 1.6.1 的原生随机数流同时负责权重初始化、早停划分和每轮洗牌。脚本先完成各架构自己的初始化，再将两者用于划分及洗牌的随机状态对齐到原单层模型。 | `trials.csv` 有参数量、训练轮数、最佳内部轮次、拟合时间、测试指标与预测时间。七次整批预测取中位数。每个配置各自保存一份学习曲线。 |
| B，单树与森林 | 单树使用全部训练行，150 棵随机森林沿用课程 B0 的有放回自助抽样。分裂准则、每叶最少样本数、候选特征数等保持一致。森林采用课程设置并行拟合子树，单棵树按自身实现运行。种子与 A 相同。 | `runs.csv` 有每个种子的效果和耗时，预测取五次整批调用中位数。`trees.csv` 逐棵记录树深、叶节点数、根节点的不同训练行数及加权样本数。`paired.csv` 可查哪个模型单独判对了多少篇。 |
| C，128 维与 PCA 64 维 | 两组从同一训练标签计算温和平方根权重。训练集拟合标准化，64 维组另在训练集上拟合 PCA，全 SVD、不白化。固定模型种子 42，三轮交换先后顺序，记录时间波动。 | `condition_summary.csv` 区分训练预处理、分类器拟合、测试预处理、分类器预测、整条流程及累计解释方差。`trials.csv` 可查逐次耗时。`cold_classes.csv` 列出训练频数最少十类的训练与测试篇数、两种结果及差异。 |

两种计时口径服务于不同问题。A、B 分别计一次拟合和多次整批预测。C 计量每轮从内存中的原始 128 维特征开始，到拟合及完成一次整批预测为止的连续墙钟时间。C 的整套流程含标准化、权重计算、PCA（如使用）、模型拟合、测试变换及打分。共用的原始文件读取、解压与校验单列。性能指标可以从本地逐篇预测复算，耗时随机器与负载变化。

包内 [本机实测汇总表](../results/classification_abc) 保留逐次指标、计时和绘图所需的按类统计。如果只需重画三幅结果图，可直接运行以下命令。完整逐篇预测由上面的拟合命令在本机生成。

```powershell
python -X utf8 scripts/plot_abc.py --results-dir results/classification_abc --output-dir runs/abc_figures
```
