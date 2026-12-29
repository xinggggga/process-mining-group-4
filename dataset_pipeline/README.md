# Dataset construction reproducibility package

这个文件夹是项目中“数据集来源、文章构建方法和当前候选实验”的数据构建模块。它已经合并到仓库根目录的统一 Python 环境中；仓库根目录的 `pyproject.toml` 是唯一的环境配置。

## 文件来源

`config/`、项目 Python modules 和已有 `scripts/` 均从当前大仓库逐字复制，已逐文件核对；它们不是独立重写版本。`docs/DATASETS.md`、本 README、`scripts/run_article_dataset_pipeline.sh`、`scripts/run_subset_only_discovery_local.sh` 和 `scripts/merge_subset_only_local.py` 是为本归档新增的说明/编排/本地去重文件。总控脚本默认使用 package 自身代码；只有显式设置 `REPO_ROOT` 时才改用外部大仓库。

## 包含内容

- `docs/DATASETS.md`：整理后的数据集构建流程、九个日志的下载来源、版权策略，以及文章实验与当前 repo 实验的边界。
- `sources/`：数据来源 URL、引用信息和 checksum 记录。
- `config/`：算法配置和数据集路径配置。
- `scripts/`：subset-only 候选实验、历史 full-log 合并、评分输入准备、合成扰动和 WABO synthetic timestamp 处理脚本。
- `scripts/run_article_dataset_pipeline.sh`：文章数据集的总控脚本，串联 subset discovery、subset-only 结构去重、5,691 个 base pairs、3,000 个随机扰动候选、评分以及最终 518 条 low-low augmentation 的筛选。
- `AGENTS.md`：当前实验的固定设计和安全约束。
- `README.repository.md`：原仓库的运行说明，作为背景参考。

## 刻意不包含

这个归档不包含原始 `.xes`/`.xes.gz`、trace-level CSV、PNML 大批量模型、评分结果或其他可能受第三方条款限制的数据文件。数据需要在目标位置按照 `docs/DATASETS.md` 和 `sources/` 中的说明由使用者自行下载，并核对 checksum。

## 当前仓库中的使用方式

1. 在仓库根目录运行 `uv sync --locked`。
2. 阅读 `docs/DATASETS.md`，逐个确认官方数据页的 licence/access 条款。
3. 在本文件夹下准备 `datasets/`，使 XES 路径与 `scripts/run_subset_only_candidates.sh` 中的固定路径一致。
4. 运行当前候选实验前，保持九个数据集、采样比例、seed、5 秒 discovery timeout 和 5 秒历史 full-log cap 不变。

## 文章数据集总控脚本

在完整仓库 checkout 中运行：

```bash
bash dataset_pipeline/scripts/run_article_dataset_pipeline.sh
```

这个 package 包含运行所需的 Python modules；依赖由仓库根目录的 `pyproject.toml` 统一管理。把 XES 放入约定的 `datasets/` 路径后，从仓库根目录安装依赖：

```bash
cd /path/to/process-mining-group-4
uv sync --locked
```

运行根目录的完整总控脚本：

```bash
bash scripts/run_full_pipeline.sh
```

如果不希望在 package 中安装环境，也可以把完整仓库位置传入：

```bash
REPO_ROOT=/path/to/Process-Mining-Topic-4 \
bash /path/to/dataset_pipeline/scripts/run_article_dataset_pipeline.sh
```

脚本会在 base scoring 未达到 5,691 个完整四指标模型时停止，不会静默生成一个“看起来像论文数据集”的不完整结果。它需要 `.venv`、PM4Py 和九个本地 XES；它使用 package 内的 subset-only 去重，不依赖大 repo 的历史 full-log artifacts。本 package 仍不携带原始数据和生成后的大体积结果。

最终输出目录会包含复制的 event-log traces。该输出只适合作为本地构建产物；未经逐个数据集确认 licence 和再分发权限，不要将它公开上传到 Hugging Face。

当前包是“创作过程和复现材料归档”，不是已经携带数据的可直接运行镜像；这样可以避免把第三方数据误提交或重新分发。
