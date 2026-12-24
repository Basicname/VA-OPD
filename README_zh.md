# Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs

Ningyuan Liu · Jusheng Zhang · Qinglin Zeng · Jin Jiang · Wenhao Wang · Keze Wang  
AAAI 2027 · [arXiv:2612.08163](https://arxiv.org/abs/2612.08163)

**[模型](https://huggingface.co/VA-OPD)**

**[实验记录](evidence/README.md) · [复现指南](docs/REPRODUCING.md) · [评测说明](docs/evaluation/README.md) · [English](README.md)**

VA-OPD 用增强视觉依赖的 EMA 教师分布训练全图学生。教师在同一条学生生成序列上分别读取区域裁剪图和视觉损坏视图，两次预测的 token 级差异用于调整蒸馏目标，可信度门控抑制不合理候选。训练后的学生保持原有的单次前向推理流程。

## 蒸馏目标

在**学生选出的 top-100 候选**上，使用 `(1 + lambda) * log_p_positive - lambda * log_p_negative` 形成目标 logits，不通过门控的候选置为有限值 `-10000`，随后归一化。默认 `lambda=1`、`gamma=0.1`，负视图为纯高斯噪声，EMA 更新率为 `0.05`，JSD 混合权重为 `0.5`。学生读取完整图像，信息视图教师读取数据集提供的框裁剪图。[核心实现](verl/trainer/ppo/visual_advantage.py) · [配置](configs/train.yaml)

只设置 `lambda=0` 而保留门控，得到的是 gate-only 消融；同时关闭视觉倾斜和门控才能恢复信息视图分布。

## 从这里开始

使用 Python 标准库在 CPU 上核对原始训练指标和 Table 1 数值：

```bash
python3 evidence/verify.py
```

| 任务 | 入口 |
| --- | --- |
| 安装环境、准备数据并训练 | [复现指南](docs/REPRODUCING.md) |
| 检查和调整方法参数 | [Hydra 配置](configs/train.yaml) |
| 合并 checkpoint 并评测 | [评测指南](docs/evaluation/README.md) |
| 查看论文报告值及代码检查记录 | [实验记录](evidence/README.md) |

在已有 Linux/CUDA 训练环境、且已下载基础模型的情况下：

```bash
python scripts/prepare_data.py --data-dir ./data
MODEL_PATH=/path/to/base-model GPUS=0,1,2,3,4,5 NGPU=6 \
  bash scripts/train_vaopd.sh
```

## 引用与许可

引用见 [BibTeX](README.md#citation) 或 [CITATION.cff](CITATION.cff)，许可证和上游署名见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
