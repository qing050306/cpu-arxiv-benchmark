# 年份回归与引用图社区发现的补充实验

在项目根目录按 [复现说明](REPRODUCIBILITY.md) 安装并激活锁定环境。下面的 PowerShell 命令在本地运行。已有课堂数据时，将 `$taskData` 设置为含 `raw` 子目录的 arxiv 数据目录。已有课堂运行时，让 `$taskPrepared` 指向其中含 `prepared` 子目录的那一级。

```powershell
$taskData = 'data/arxiv'
$taskPrepared = 'runs/year_inputs'
$taskOut = 'runs/year_community_01'
```

首次运行可从原始数据单独准备固定划分。已有准备结果时跳过这行。

```powershell
python -X utf8 -c "import sys; from pathlib import Path; from cpu_arxiv.config import load_config; from cpu_arxiv.data import prepare; target=Path(sys.argv[2]); target.mkdir(parents=True,exist_ok=True); prepare(Path(sys.argv[1]),target,load_config(Path('configs/course.json')))" "$taskData" "$taskPrepared"
```

使用新的输出目录，依次运行，避免两项实验争用 CPU。

```powershell
python -X utf8 scripts/tune_year_loss.py --run-dir "$taskPrepared" --output-dir "$taskOut/year"
python -X utf8 scripts/tune_louvain_resolution.py --data-dir "$taskData" --output-dir "$taskOut/community"
python -X utf8 scripts/plot_year_community.py --year-table "$taskOut/year/by_year.csv" --community-table "$taskOut/community/runs.csv" --output-dir "$taskOut/figures"
```

年份回归脚本核验课堂特征、年份、划分指纹和旧模型的汇总指标。如持有课程 Step 10 的四线程 `test_predictions_threads4.csv`，可在第一条命令末尾增加 `--historical-predictions "<该文件路径>"` 逐篇对齐验证。社区脚本核验原始边表、固定图及旧分区指纹。每次运行各自保留 `protocol.json`、`run.log`、汇总指标与逐篇预测或逐节点分组。两种子的分区编号没有直接对应关系，程序用 ARI 比较其配对关系。

| 实验 | 选择与评价 | 包内结果 |
|---|---|---|
| 年份回归 | 同一梯度提升回归器更换训练损失，28K/7K 内层以 MAE 选择，再用 35K/15K 的历史外层比较。种子固定，外层重复三次计时。另算 RMSE、R²、实际轮数与分年份误差 | [8 次运行](../results/year_community/year/runs.csv)、[外层均值](../results/year_community/year/test_means.csv)、[分年代误差](../results/year_community/year/by_era.csv) |
| 引用图社区 | 固定图、权重和收敛设置。4 档分辨率各用种子 42、43、44。每种划分用评价分辨率 1 重算经典模块度，记录全图与最大分量结构、内部边比例、跨种子 ARI 与单次算法耗时 | [固定配置](../configs/louvain_resolution.json)、[12 次运行](../results/year_community/community/runs.csv)、[各档均值](../results/year_community/community/summary.csv)、[种子对照](../results/year_community/community/seed_pairs.csv) |

仅用包内的聚合表重绘报告配图：

```powershell
python -X utf8 scripts/plot_year_community.py --year-table results/year_community/year/by_era.csv --community-table results/year_community/community/runs.csv --output-dir runs/year_community_figures
```

公开表将年份合并为四个年代。每一年代的 MAE 和有符号偏差按论文数加权，四组共覆盖 15,000 篇论文。本地运行产生的逐年表也可送入同一绘图程序。

绘图程序输出 PNG 和 SVG，使用本机安装的微软雅黑、思源黑体、黑体或苹方。论文级和节点级记录留在运行机器。
