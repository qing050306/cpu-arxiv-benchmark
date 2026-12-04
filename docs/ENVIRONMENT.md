# 环境配置

## Windows 精确环境

`environments/win-64.lock.txt` 是包含完整包 URL 与 MD5 的 Conda 显式锁文件。它固定 Python 包及 OpenBLAS、OpenMP 等原生依赖，适用于 Windows x86-64。

```powershell
conda create -n cpu_arxiv --file environments/win-64.lock.txt -y
conda activate cpu_arxiv
python -X utf8 -m pip install . --no-deps --no-build-isolation
python -X utf8 -m cpu_arxiv doctor --threads 1
python -X utf8 -m cpu_arxiv doctor --threads 4
```

Conda 首次创建环境会从锁文件记录的地址下载包；已有完整包缓存时可以加 `--offline`。安装命令采用普通 wheel 安装，项目可以移动或解压到新的目录，已安装模块不会依赖工作区的绝对路径。

## 跨平台环境

```bash
conda env create -f environments/environment.yml
conda activate cpu_arxiv
python -m pip install . --no-deps --no-build-isolation
```

YAML 固定主要版本并选择 OpenBLAS，但不同系统的原生包构建号由 Conda 解析。Windows 精确比对优先使用显式锁文件。仓库的 GitHub Actions 工作流定义了 Linux 合成数据测试。

也可以在 Python 3.9 虚拟环境中运行 `python -m pip install .`。pip 安装会采用各平台 wheel 自带的原生库，`doctor` 将查询实际线程状态。

## 主要版本

| 组件 | 版本 |
|---|---|
| Python | 3.9.23 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| NetworkX | 3.2.1 |
| Matplotlib | 3.9.4 |
| threadpoolctl | 3.6.0 |
| joblib | 1.5.1 |
| 原课程 Windows OpenBLAS | 0.3.34 |

## 线程设置

线程环境变量在 NumPy/scikit-learn 导入前设置。RF 使用 `n_jobs` 控制树间任务，原生 BLAS/OpenMP 为 1；MLP 和线性模型原生线程上限为 4；HGBR 固定 BLAS=1 并改变 OpenMP=1/2/4；Louvain 使用 NetworkX 默认 CPU 实现。

Windows 上部分 OpenBLAS 构建未被 threadpoolctl 列出，因此程序也查询已加载的 `openblas.dll`。每次训练前后都检查实际 OpenBLAS 和有效 OpenMP 线程数。

## 常见问题

- **Conda 命令不可用**：使用 Anaconda Prompt，或先初始化当前 PowerShell。
- **Missing data/arxiv/raw files**：`--data-dir` 应指向 `arxiv`，而不是它的 `raw` 子目录。
- **版本不匹配**：先确认已激活 `cpu_arxiv`，再执行 `python -m pip show scikit-learn`。
- **输出目录已存在**：原任务续跑用 `--resume`；新任务换输出目录。
- **源代码修改后运行仍是旧行为**：重新安装 `python -X utf8 -m pip install . --no-deps --no-build-isolation`。
- **中文路径或日志乱码**：Windows 示例统一使用 `python -X utf8`。
- **线程核验失败**：运行 `doctor` 查看实际加载的库，优先在锁文件创建的环境中重试。
