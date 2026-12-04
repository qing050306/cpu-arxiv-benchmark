# 完整复现指南

## 输入与执行顺序

只需要本仓库、对应环境和六个 ogbn-arxiv 原始压缩 CSV。`run` 命令会重新读取数据、生成索引、训练模型并保存全部结果。`results/reference` 是最后核验时可选读取的历史测量，不作为模型输入。

在仓库根目录按以下顺序执行：

```powershell
conda create -n cpu_arxiv --file environments/win-64.lock.txt -y
conda activate cpu_arxiv
python -X utf8 -m pip install . --no-deps --no-build-isolation
python -X utf8 -m cpu_arxiv doctor --threads 4
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m cpu_arxiv demo --output-dir runs/smoke
python -X utf8 -m cpu_arxiv verify --run-dir runs/smoke
python -X utf8 -m cpu_arxiv download --data-dir data/arxiv
python -X utf8 -m cpu_arxiv run --data-dir data/arxiv --output-dir runs/full --profile full
python -X utf8 -m cpu_arxiv verify --run-dir runs/full
python -X utf8 scripts/compare_reference.py --run-dir runs/full
python -X utf8 scripts/plot_results.py --summary-dir runs/full/summary --output-dir runs/full/figures
```

已有数据时省略下载步骤，并把 `--data-dir` 换成实际的 `arxiv` 路径。路径中有空格或中文时使用引号。输出目录应为新的目录；继续上一次任务时加 `--resume`。

## 运行规模

| 阶段 | 内容 | 监督学习 fit 次数 | 图任务 |
|---|---|---:|---:|
| 06—12 | RF/MLP/LR 分类、RF/HGBR 回归、全量 RF、Louvain | 12 | 1 |
| 13—14 | RF 单因素、组合和三个种子 | 23 | 0 |
| 15—16 | MLP 单因素、组合和三个种子 | 17 | 0 |
| 17—19 | SVC 替换、类别权重和重复对照 | 16 | 0 |
| 20 | RF 最终比较 | 12 | 0 |
| 21 | MLP 最终比较 | 12 | 0 |
| 22 | 线性模型最终比较 | 9 | 0 |
| 合计 | | **101** | **1** |

每次任务在独立子进程中创建模型，执行顺序写入 `run_plan.json`。同一时间只运行一个模型。`stdout.log` 保存模型的原生训练输出，`result.json` 保存结构化结果。

`--profile final` 单独执行已确定的 33 次最终训练；`tuning` 执行 56 次验证训练。完整报告对应 `full` 的所有阶段。

## 数据与随机性

- 数据版本：六个压缩文件的 SHA256 见 `configs/course.json`。
- 抽样：`np.random.RandomState(42).choice(169343, 50000, replace=False)`。
- 外层：50K 样本按类别分层，35K 训练、15K 测试。
- 调参：35K 训练再分为 28K 训练、7K 验证。
- 全量 RF：169,343 篇论文单独按 80/20 分层，得到 135,474/33,869。
- RF/MLP 重复：固定外层划分，模型种子为 42、43、44。
- 线性模型重复：固定 seed=42，三轮轮换运行顺序，主要观察计时。

50K 索引的 SHA256 应为：

```text
50258b54e8a34bc05513923682d3f8d074a68bfbdbd58d688ffbd71f6ee86821
```

图任务先消耗同一次 50K 抽样，再抽 30K 节点；按原引用边顺序建无向图。没有保留边的抽样节点不加入该课程图。实际图为 19,650 个节点、34,406 条边，图输入指纹见配置。

## 判定运行是否完成

完整运行后检查：

1. `manifest.json` 的 `status` 为 `complete`。
2. `summary/summary.json` 为 102 次完成、101 次监督训练和 1 次图任务。
3. `verify` 正常退出且返回码为 0。
4. `verification.json` 中全部检查通过。
5. `compare_reference.py` 返回码为 0，`reference_comparison.json` 中 102 项历史对照通过。

`verify` 检查配置和文件指纹，从每篇预测重算评价指标。`compare_reference.py` 随后核对历史参考：分类比较按论文编号排序的预测指纹，回归和模块度使用数值容差。训练时间保留实测值，不与历史秒数要求相等。

随机森林的精确并列证据由本机数据恢复，流程见[完整版复现说明](THREE_TASKS.md)。

需要查看完全严格的历史比较时运行：

```powershell
python -X utf8 -m cpu_arxiv verify --run-dir runs/full --reference results/reference/metrics.json
```

该命令不接受并列等价情况；出现上述另一个并列标签时会返回非零，并列出三个指标与一个预测指纹差异。发布记录同时保存这个严格结果和逐篇并列核验结果。

## 中断与恢复

```powershell
python -X utf8 -m cpu_arxiv run --data-dir data/arxiv --output-dir runs/full --profile full --resume
```

恢复时使用同一代码、配置和 profile。完成的任务只有在其配置与输出文件哈希均一致时才跳过；尚未完成的任务重新训练。若需要调整参数或安装修改后的代码，使用新的输出目录。不要手动更改原结果再继续运行。

## 阅读计时结果

`fit_seconds` 是 `fit` 调用的墙钟时间，包含模型在调用内的输出；`predict_seconds` 单独测量评价集预测。数据准备、标准化、训练集诊断和文件写入分别记录或包含在阶段总墙钟中。新项目使用独立进程执行各任务，进程启动计入执行总时间，不计入 `fit_seconds`。

保持供电与电源模式一致，关闭其他训练任务。比较均值时同时查看标准差、同轮/同种子的配对变化和更快次数。重复种子共用同一外层划分，描述的是该划分上的模型与计时变化。

## 本次发布的实际检查

`results/verification/` 保存本项目在新建环境中实际执行的核验摘要。它与 `results/reference/` 的原课程记录分开；前者证明当前实现和运行流程，后者对应课程报告中的正式测量。
