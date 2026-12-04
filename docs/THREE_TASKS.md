# 三项任务、三个方向与天研扩展的本地复现

以下命令均在项目根目录 `cpu-arxiv-benchmark` 内运行。先按顶层 README 安装项目及锁定环境，以 `data/arxiv` 指向本机解压后的 ogbn-arxiv 数据（含 `raw` 目录），用 `runs/` 保存新输出。数据、逐篇预测与图成员均仅由本机生成。已归档的汇总表位于 `results/three_directions`。

### 输入准备（只需一次）

```powershell
python -X utf8 -m cpu_arxiv run --data-dir data/arxiv --output-dir runs/full --profile full
python -X utf8 scripts/rebuild_supplement_inputs.py --run-dir runs/full --output-dir runs/course_inputs
```

若完整课程的102次任务已经跑过，直接令第二行的 `--run-dir` 指向该目录即可。适配器核验6个基线试验输出的记录、训练和测试规模及预测文件指纹，再为旧实验接口构建相对目录。新目录名中的归档时间是接口约定，里面拟合和预测秒数来自此次本机运行。运行结果中的正式课堂秒数另见包内 `legacy_model_comparison.csv`。同一适配器还从本机边表重建原引用子图，逐字节核对课程图快照指纹。运行选择新或空目录。

### 年份回归

```powershell
$rf = 'runs/course_inputs/outputs/step09_rf_regression_baseline/20261102T164252071873Z'
$hg = 'runs/course_inputs/outputs/step10_hgbr_baseline/20261102T165714195789Z'
python -X utf8 scripts/verify_regression_replacement.py --experiment-root runs/course_inputs --output-dir runs/year_swap
python -X utf8 scripts/era_year/run_year_era_weight.py --prepared runs/full/prepared --rf-dir $rf --hgb-dir $hg --output-dir runs/year_era
python -X utf8 scripts/era_year/review_year_results.py runs/year_era
python -X utf8 scripts/tune_year_loss.py --run-dir runs/full --output-dir runs/year_loss
python -X utf8 scripts/oof_year/run_oof_calibration.py --run-dir runs/full --history-dir runs/year_loss --output runs/year_oof
python -X utf8 scripts/oof_year/verify_oof_calibration.py --run-dir runs/full --history-dir runs/year_loss --output runs/year_oof
python -X utf8 scripts/oof_year/plot_oof_diagnostics.py --results runs/year_oof --output runs/figures/year_oof.png
```

平方与绝对损失的对照和旧随机森林、梯度提升模型替换共用课程固定划分。年代权重只用内部生长树的训练样本计数。天研折外重标定需要 `runs/year_loss/validation_predictions.npz` 与同一目录的 `protocol.json`，由损失实验命令在本机生成并核验。折外程序自身评估既有7,000篇验证论文，不读取15,000篇测试论文；为恢复课程的既有对照运行损失实验时，仍会使用该历史测试集。

### 引用图社区

```powershell
python -X utf8 scripts/tune_louvain_resolution.py --data-dir data/arxiv --output-dir runs/graph_resolution
python -X utf8 scripts/tune_graph_directions.py --benchmark-dir . --data-dir data/arxiv --output-dir runs/graph_methods
python -X utf8 scripts/verify_graph_directions.py --snapshot runs/course_inputs/graph_input.npz --results-dir runs/graph_methods
python -X utf8 scripts/plot_graph_directions.py --runs runs/graph_methods/runs.csv --output runs/figures/graph_methods
python -X utf8 scripts/evaluate_graph_medoid.py --benchmark-dir . --data-dir data/arxiv --output-dir runs/graph_medoid
python -X utf8 scripts/check_graph_medoid.py --snapshot runs/course_inputs/graph_input.npz --results-dir runs/graph_medoid
python -X utf8 scripts/plot_graph_medoid.py --results-dir runs/graph_medoid --output runs/figures/graph_medoid
```

分辨率调优的旧基线规则在 `configs/louvain_resolution.json` 中。模型替换与三角闭合边权的冻结条件见 `results/three_directions/graph_methods/protocol.json` 与运行脚本开头的 `DESIGN`。Louvain 代表性划分按原图做20个形成种子与5个留出种子，规则与汇总在 `results/three_directions/graph_medoid/`。此处“留出”是固定图上留出随机种子。

### 仅从随包汇总重绘

```powershell
python -X utf8 scripts/era_year/review_year_results.py results/three_directions/year_era --plot-only --plot-output runs/figures/year_era.png
python -X utf8 scripts/plot_graph_directions.py --runs results/three_directions/graph_methods/runs.csv --output runs/figures/graph_methods
python -X utf8 scripts/oof_year/plot_oof_diagnostics.py --results results/three_directions/year_oof --output runs/figures/year_oof.png
python -X utf8 scripts/plot_graph_medoid.py --results-dir results/three_directions/graph_medoid --output runs/figures/graph_medoid
```

### 随机森林并列诊断与包内容核验

历史复跑出现过两种整体分类预测指纹。并列诊断在本机重新训练固定森林，寻找概率间隔接近零的记录，并用所有树的整数叶节点计数求出精确有理数概率。只有两种完整预测向量均能由同一处精确最大概率并列解释，诊断才接受该差异。详见 `scripts/restore_private_tie.py`。

```powershell
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m cpu_arxiv demo --output-dir runs/synthetic
python -X utf8 -m cpu_arxiv verify --run-dir runs/synthetic
```

每个文件的大小和SHA-256列在顶层 `RELEASE_MANIFEST.json`，清单本身不递归计入。程序版本、运行规模、固定种子和指标以各项协议、运行记录为准。CPU 时间会随机器和负载变化。历史记录中的协议与脚本散列保留了当时运行的版本。公开协议去除对话来源标识，实验公式、划分与判据沿用原设置。

