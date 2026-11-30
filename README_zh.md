# 电池 SOH 基础模型

[English](README.md) · 简体中文

本仓库收录论文 [《Generalized foundation model for lithium-ion battery state-of-health prediction with distribution metric learning》](https://doi.org/10.1016/j.est.2026.120566) 对应的研究代码。

这项研究面向目标域标注数据较少时的锂离子电池健康状态（SOH）估计，利用多个源域的数据学习可迁移的退化特征，并用最大均值差异（MMD）对齐特征分布。本仓库提供实现代码及数据说明，供学术查阅。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`test_version/functions/`](test_version/functions/) | 模型、损失函数、数据加载和训练实现 |
| [`test_version/`](test_version/) | 历史实验和绘图 Notebook |
| [`test_version/data_process/`](test_version/data_process/) | 各原始数据源的预处理 Notebook |
| [`scripts/`](scripts/) | 数据转换、下载、校验和发布工具 |
| [`docs/`](docs/) | 数据说明，以及按电芯划分的训练和测试清单 |

## 运行环境与数据访问

建议创建独立的 Python 环境，再安装依赖：

```bash
python -m pip install -r requirements.txt
```

请根据本机的 CPU 或 CUDA 环境选择兼容的 PyTorch 版本。

处理后的数据和模型检查点分别存放在 **Hugging Face 私有仓库**。能访问此 GitHub 仓库不代表已获得这些文件的权限。

| 内容 | 仓库 | 版本 |
| --- | --- | --- |
| 处理后的基准数据 | `coinlearner/battery-soh-benchmark` | `data-v1.0.0` |
| 模型检查点 | `coinlearner/battery-soh-foundation-model` | `model-v1.0.0` |

各项内容的版本见[发布清单](metadata/release-manifest.yaml)。已获得数据仓库权限的用户可登录 Hugging Face，下载指定版本并校验：

```bash
hf auth login
python scripts/download_data.py --revision data-v1.0.0
python scripts/verify_data.py data/battery-soh-benchmark
```

非交互运行可通过环境变量提供 `HF_TOKEN`，不要将令牌提交到仓库。

## 复现说明

此研究快照已清除 Notebook 输出。部分 Notebook 沿用历史目录结构，可能需要额外配置本地路径和环境，或使用已获授权的数据与检查点。数据格式、预处理、按电芯划分的清单和数据来源请查阅发布数据的清单和[数据指南](docs/Battery_SOH_Data_README_CN.md)。

此源码快照不分发第三方原始数据或论文配图。实验结果与配图请查阅[正式发表的论文](https://doi.org/10.1016/j.est.2026.120566)。

## 论文引用

Zihan Gong, Xiang Li, Wei Zhang, and Shaojie Yang. “Generalized foundation model for lithium-ion battery state-of-health prediction with distribution metric learning.” *Journal of Energy Storage*, 150 (2026), 120566. [DOI: 10.1016/j.est.2026.120566](https://doi.org/10.1016/j.est.2026.120566)。

机器可读的引用信息见 [`CITATION.cff`](CITATION.cff)。如果使用了基准数据，还请引用实际用到的每个原始数据集，具体见[数据指南](docs/Battery_SOH_Data_README_CN.md)。

## 许可

源码供学术查阅和研究参考，保留所有权利。数据、检查点及正式发表的材料仍适用各自的访问及权利条款。详见 [`LICENSE`](LICENSE)。
