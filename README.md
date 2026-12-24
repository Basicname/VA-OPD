# Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs

Ningyuan Liu · Jusheng Zhang · Qinglin Zeng · Jin Jiang · Wenhao Wang · Keze Wang  
AAAI 2027 · [arXiv:2612.08163](https://arxiv.org/abs/2612.08163)

**[Checkpoints](https://huggingface.co/VA-OPD)**

**[Experiment records](evidence/README.md) · [Reproduction guide](docs/REPRODUCING.md) · [Evaluation](docs/evaluation/README.md) · [中文](README_zh.md)**

VA-OPD trains a full-image student with a visually amplified EMA-teacher target. The teacher scores the student's rollout under a privileged region crop and a vision-corrupted view. Their token-level gap strengthens visually dependent candidates, while a plausibility gate suppresses unlikely ones. The trained student retains its standard single-pass inference path.

## How the target is formed

On the **student's top-100 indices**, the target is `log_softmax((1 + lambda) * log_p_positive - lambda * log_p_negative)`, with implausible candidates set to a finite logit floor of `-10000` before normalization. Defaults are `lambda=1`, `gamma=0.1`, pure Gaussian corruption, EMA rate `0.05`, and generalized JSD mixture `0.5`. The student sees the full image; the informative teacher sees the released bounding-box crop. [Target code](verl/trainer/ppo/visual_advantage.py) · [Configuration](configs/train.yaml)

Setting `lambda=0` with the gate still enabled is a gate-only ablation. Disable both tilt and gate to recover the informative-view distribution.

## Start here

Check the original training metrics and Table 1 records on CPU using the Python standard library:

```bash
python3 evidence/verify.py
```

| To | Open |
| --- | --- |
| Install dependencies, prepare data and train | [Reproduction guide](docs/REPRODUCING.md) |
| Inspect or change the VA target settings | [Hydra configuration](configs/train.yaml) |
| Merge a checkpoint and evaluate it | [Evaluation guide](docs/evaluation/README.md) |
| Inspect reported results and completed checks | [Experiment records](evidence/README.md) |

For an existing Linux/CUDA training environment and a downloaded base checkpoint:

```bash
python scripts/prepare_data.py --data-dir ./data
MODEL_PATH=/path/to/base-model GPUS=0,1,2,3,4,5 NGPU=6 \
  bash scripts/train_vaopd.sh
```

## Citation

```bibtex
@misc{liu2026learninglookatvisualadvantage,
  title = {Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs},
  author = {Ningyuan Liu and Jusheng Zhang and Qinglin Zeng and Jin Jiang and Wenhao Wang and Keze Wang},
  year = {2026},
  eprint = {2612.08163},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.08163}
}
```

[Citation file](CITATION.cff) · [Apache 2.0](LICENSE) · [Attribution](NOTICE)
