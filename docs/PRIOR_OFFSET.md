# 天研建议的预测偏移实验

在项目根目录打开已激活课程 Conda 环境的 PowerShell。安装步骤见 [README](../README.md)。本实验采用 Python 3.9.23 和 scikit-learn 1.6.1，程序固定并检查 OpenBLAS 和 OpenMP 各 4 线程。`$arxivData` 指向本机已有的 `arxiv` 目录，其中 `raw` 子目录保存 `node-feat.csv.gz` 与 `node-label.csv.gz`。下面的示例假设 `data/arxiv` 在项目根目录下。数据在别处时，只需替换第一行。

```powershell
$arxivData = 'data/arxiv'
$offsetRun = 'runs/prior_offset_01'
```

每次完整复跑请选新的 `$offsetRun`。按下列顺序运行三条命令。主验证先在 28,000 篇上训练，并在 7,000 篇上按协议选取偏移。外层对照读取主验证的选择，在 35,000 篇上重新训练后评价固定的 15,000 篇。主验证没有候选达标时，保留零偏移，并在外层对照中记录预先指定的失败对照 τ=0.1。第三条仅在验证侧探索主网格最小非零值附近的表现。

```powershell
python -X utf8 scripts/evaluate_prior_offset.py --stage validation --protocol configs/prior_offset.json --data-dir "$arxivData" --output-dir "$offsetRun/validation"
python -X utf8 scripts/evaluate_prior_offset.py --stage final --protocol configs/prior_offset.json --data-dir "$arxivData" --validation-dir "$offsetRun/validation" --output-dir "$offsetRun/final"
python -X utf8 scripts/evaluate_prior_offset.py --stage validation --protocol configs/prior_offset_fine.json --data-dir "$arxivData" --output-dir "$offsetRun/validation_fine"
```

每个阶段各训练一次平方根加权模型，并用同一批决策分数比较偏移值。零偏移预测的指纹必须与课程原记录吻合。训练耗时见 `summary.json`，每轮预测计时见 `timing.csv`，`sweep.csv` 报告每个偏移值的预测中位耗时、正确篇数、准确率、Macro-F1 和训练频数最少十类的平均召回。`per_class.csv` 提供各学科的样本数、召回率和纠错、错判变化。

```powershell
python -X utf8 scripts/summarize_prior_offset.py --validation-dir "$offsetRun/validation" --final-dir "$offsetRun/final" --protocol configs/prior_offset.json --fine-validation-dir "$offsetRun/validation_fine" --fine-protocol configs/prior_offset_fine.json --output-dir "$offsetRun/analysis"
python -X utf8 scripts/plot_prior_offset_classes.py --final-dir "$offsetRun/final" --output "$offsetRun/analysis/final_class_recall.png"
```

打开 `analysis` 目录中的三张图和 `paired_summary.json` 可核对主网格、补充细网格和逐类结果。课程实测后，训练脚本调整了结果临时目录的创建方式，使 Windows 其他应用能按文件夹继承权限读取结果。新发布版与实测版使用相同的训练、打分、选参和评估代码。主验证与外层复跑须使用同一版本，运行记录会写入本次源码与协议的 SHA-256。

## 第二轮：训练加权和预测偏移各改变了什么

四组条件将两种训练规则（无权重、平方根权重）分别与两个预测偏移（0、0.02）组合。复用课程完整运行或验证运行产生的 `prepared` 和 `trials` 目录，评估相同的 7,000 篇验证论文。已有完整运行的读者可以把 `$tuningRun` 指向该目录；首次生成时，请按前文 README 配好环境，并提供课程数据的六个原始压缩表：

```powershell
$tuningRun = 'runs/course_tuning'
python -X utf8 -m cpu_arxiv run --data-dir "$arxivData" --output-dir "$tuningRun" --profile tuning
python -X utf8 scripts/diagnose_prior_offset.py --tuning-run "$tuningRun" --output-dir "$offsetRun/diagnostics"
```

诊断读取两份步骤 18 模型的系数、类别顺序和原训练集标准化参数，以及验证数据、训练频数和样本索引。两份不加偏移的预测均须逐篇匹配原课程指纹。`four_conditions.csv` 给出四种条件的总体指标和冷门十类指标，`per_class_changes.csv` 包含每类纠正和新增错误数，`changed_prediction_directions.csv` 按真实分组及预测流向汇总改变标签的论文。`summary.json` 记录同一批预测的 5,000 次分层配对重采样区间和判别方向变化。

在保有原课堂步骤 18 的电脑上，也可直接运行 `python -X utf8 scripts/diagnose_prior_offset.py --step18 "旧步骤18目录" --data-dir "$arxivData" --output-dir "$offsetRun/diagnostics_historical"`。`--step18` 指向包含 `tuning_indices.npz`、`scaler_parameters.npz`、`class_counts.csv` 以及 `W0`、`W_SQRT` 子目录的那次课程运行；`--data-dir` 内包含原始特征表。上方的 `--tuning-run` 命令可独立从代码包重建同一分析。

## 第二轮：检验分数尺度和切分稳定性

```powershell
python -X utf8 scripts/check_offset_stability.py --data-dir "$arxivData" --protocol configs/prior_offset_stability.json --output-dir "$offsetRun/stability"
```

此命令读取原始特征与标签压缩表、课程配置、历史验证预测指纹和随包提供的冻结协议。它从旧版 35,000 篇训练数据中分别按切分种子 42、43、44 划出 28,000 篇训练及 7,000 篇验证，模型种子始终为 42。每次训练所得的样本分数前两名之差，以训练集中位数作为尺度。原切分以 0.02 除以该中位数得到固定的相对系数，再应用到其余切分。输出 `metrics.csv` 记录零偏移、固定 0.02 和相对尺度三种规则，`summary.json` 中可查每次拟合时间、验证样本的重叠篇数、源码与协议指纹。三种切分都只在原外层训练池内比较。

## 第三轮：改变同样多的预测，达到同一召回门槛

本轮沿用第二轮的 `$tuningRun`、两份已训练模型和原切分的 7,000 篇验证论文。A 为不加权模型，B 为平方根加权模型。下面两条命令可以分别运行。

```powershell
python -X utf8 scripts/audit_offset_dose.py --tuning-run "$tuningRun" --output-dir "$offsetRun/dose"
python -X utf8 scripts/compare_offset_at_recall.py --tuning-run "$tuningRun" --output-dir "$offsetRun/recall_comparison"
```

第一条命令先算 B 在 τ=0.02 时有多少篇改变了预测，再只用 A 的决策分数和训练频数寻找能让 A 改变同样多篇的 τ。`dose/models.csv` 将两份零偏移模型、两份固定偏移模型和改变篇数匹配后的 A 放在一起，列出纠正数、新增错误数、两次都判错但预测类别改变的篇数及冷门类指标。`dose/summary.json` 保存分数前两名差值的分位数、实际训练权重、五组预测指纹，以及在相同验证论文上重采样得到的配对区间。

第二条命令把 B 在零偏移时的冷门十类宏平均召回率作为最低门槛。程序在 0 ≤ τ ≤ 1 的范围内，逐一计算 A 的预测发生改变的临界点和相邻临界点之间的开区间。恰好并列时选类别编号最小者。`recall_comparison/validation_path.csv` 记录每一个点或开区间的召回率、总体正确篇数及 Macro-F1。`summary.json` 给出达到门槛时 A 最多判对多少篇、能否恰好等于门槛，以及对应区间的一个代表 τ。`rare_counts_at_witness.csv` 列出本次代表区间内十个冷门类各自的验证篇数与两模型正确篇数。`召回与正确数.png` 显示完整结果和门槛附近的局部放大图。绘图使用微软雅黑或 Noto Sans CJK SC 等中文字体。

冷门十类宏平均召回率先按每一类的篇数算召回率，再对十类等权平均，因此需要将它与冷门类正确篇数并排解读。第二条命令用这批验证论文的真实标签寻找 A 在给定范围内的最好结果，适用于分析两种思路的取舍。两条命令均无需重新训练或运行外层测试。
