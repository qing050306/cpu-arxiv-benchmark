# 数据、算法与课程来源

## ogbn-arxiv

本项目读取 Open Graph Benchmark 的 ogbn-arxiv 数据，包含论文特征、学科标签、年份和引用边。

- 数据说明：https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv
- 原始下载：https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip
- OGB 页面列出的数据许可：Open Data Commons Attribution License (ODC-BY)
- 许可文本：https://opendatacommons.org/licenses/by/1-0/
- 数据集论文：Hu W, Fey M, Zitnik M, et al. *Open Graph Benchmark: Datasets for Machine Learning on Graphs*. 2020. https://arxiv.org/abs/2005.00687

发布包不包含数据文件。使用下载命令单独获取数据，继续保留上述来源与归属。`results/reference` 中的小型指标文件由本次课程实验生成。

## 开源库

模型、指标、数据处理与绘图调用 NumPy、SciPy、pandas、scikit-learn、NetworkX、Matplotlib、joblib 和 threadpoolctl。它们各自的许可随安装包提供；本项目的 MIT 许可只覆盖本仓库代码和文档，不替代这些依赖或数据集的许可。

## 实验设计来源

基础任务和参数继承自数据挖掘课程的 CPU 训练与调优实验。基准执行器、补充实验、验证程序和可视化见本仓库。教学材料由原权利人保留。
