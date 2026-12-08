# Reproduce VA-OPD

**Learning What to Look At: Visual-Advantage On-Policy Distillation for MLLMs**  
Accepted at **AAAI 2027**

Ningyuan Liu, Jusheng Zhang, Qinglin Zeng, Jin Jiang, Wenhao Wang, and Keze Wang


VA-OPD distills a visually amplified teacher distribution into a full-image student. An EMA teacher evaluates the same student-generated sequence under a privileged region crop and a vision-corrupted view. Their token-level log-probability gap reshapes the distillation target, while a plausibility gate suppresses unlikely tokens. The trained student uses its ordinary single-pass inference path.

## Method

On the **student's top-K indices**, let `p+` and `p-` be teacher probabilities for the informative and corrupted views. The target is formed from

```text
advantage = log(p+) - log(p-)
tilted_logit = log(p+) + lambda * advantage
keep = p+ >= gamma * max(p+)
target_logp = log_softmax(where(keep, tilted_logit, -10000))
```

The finite suppression floor matches the implementation described in the appendix. Defaults: `lambda=1`, `gamma=0.1`, `K=100`, Gaussian corruption with `alpha_bar=0`, EMA rate `0.05`, and generalized JSD mixture `0.5`. The top-K target is renormalized without a tail bucket. Setting `lambda=0` while retaining the gate gives a **gate-only ablation**; disable both tilt and gate to recover the informative-view distribution.

## Repository

```text
verl/trainer/ppo/visual_advantage.py  # target construction and corruption
verl/workers/actor/dp_actor.py       # paired teacher forwards and loss integration
scripts/train_vaopd.sh              # VA-OPD launch configuration
scripts/train_vision_opd.sh         # privileged-view baseline
scripts/train_{grpo,dapo,opsd}.sh    # historical baseline launch configurations
scripts/prepare_data.py             # Vision-OPD-6K preprocessing
scripts/prepare_opsd_data.py         # full-image teacher column for OPSD
scripts/merge_checkpoint.sh         # FSDP -> Hugging Face checkpoint
eval/                              # benchmark preparation, inference, judging, scoring
docs/REPRODUCIBILITY.md              # provenance and validation limits
```

## Installation

Training requires Linux, NVIDIA GPUs, and a CUDA-compatible PyTorch/vLLM environment. The historical environment used Python 3.12, PyTorch 2.10.0, transformers 5.5.0, vLLM 0.18.0, and Ray 2.53.0. `requirements.txt` is the recovered environment snapshot, rather than a minimal portable lockfile; choose CUDA builds compatible with your machine.

```bash
conda create -n vaopd python=3.12
conda activate vaopd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip install flash-attn --no-build-isolation
python -m pip install causal-conv1d==1.6.1 --no-build-isolation
```

## Data

```bash
python scripts/prepare_data.py --data-dir ./data
```

This retrieves [Vision-OPD-6K](https://huggingface.co/datasets/yuanqianhao/Vision-OPD-6K) and creates `data/train.parquet`. The student receives full images; the informative teacher receives `bbox_images`. The privileged crops come from the released dataset. Model weights and benchmark images are distributed by their respective owners and are not included here.

## Training

Download a compatible 4B or 9B base checkpoint, then pass its local path:

```bash
MODEL_PATH=/path/to/base-model GPUS=0,1,2,3,4,5 NGPU=6 \
  bash scripts/train_vaopd.sh
```

The launch script uses a batch of 96 prompts, 8 rollouts per prompt, learning rate `2e-6`, prompt/response limits `8192/1024`, and one epoch. It enables gradient checkpointing and optimizer offload. Adjust tensor parallelism to your hardware with `ROLLOUT_TP` (default 2). Override Hydra settings at the end of the command; avoid reducing the effective training batch just to fit memory, since that changes the optimization schedule.

```bash
# Parameter ablation; use a distinct experiment name for every run.
MODEL_PATH=/path/to/base-model EXPERIMENT_NAME=VA-OPD-lam05 VA_LAMBDA=0.5 \
  bash scripts/train_vaopd.sh

# Privileged-view Vision-OPD baseline, with the same top-K renormalization.
MODEL_PATH=/path/to/base-model bash scripts/train_vision_opd.sh \
  actor_rollout_ref.actor.self_distillation.distillation_add_tail=False

# Optional full-image self-teacher baseline.
python scripts/prepare_opsd_data.py --data-dir ./data
MODEL_PATH=/path/to/base-model bash scripts/train_opsd.sh
```

## Merge and inference

```bash
bash scripts/merge_checkpoint.sh checkpoints/VA-OPD/global_step_65 merged/VA-OPD
vllm serve merged/VA-OPD --served-model-name VA-OPD --port 8000
```

Select an existing checkpoint directory; `global_step_65` is an example, not a checkpoint bundled with this repository. The merge destination is separate from the original training shards.

## Evaluation

Run the evaluation commands from `eval/`, since judging resolves relative answer directories there. Example for V*:

```bash
cd eval
python prepare_data.py --benchmark vstar
python infer.py --benchmark vstar --benchmark_json vstar.json \
  --out_dir model_answer --model_name VA-OPD --model_id VA-OPD \
  --api_base http://localhost:8000/v1 --max_tokens 32768 --seed 42
python judge_qwenlm.py --benchmark vstar --model VA-OPD \
  --api_base http://localhost:8200/v1 --judge_model YOUR_JUDGE_MODEL
python cal_acc.py --benchmark vstar --judge_json judge/vstar/VA-OPD_answer.jsonl
```

Serve the judge separately. Historical records identify `gpt-oss-120b` for the core-eight evaluation; keep the judge revision and decoding settings fixed when comparing methods. The paper uses greedy generation, seed 42, and up to 32,768 generated tokens. Preparation also supports HR-Bench 4K/8K, ZoomBench, MMStar, CV-Bench, MMVP, POPE and MME-RealWorld variants. Additional benchmark adapters used outside these scripts have not been recovered; this release does not claim complete automated reproduction of every supplementary table.

## Validation and release scope

This repository was reconstructed from the author's training source and archived release-module code. It contains no model weights, benchmark images, private conversations. See [the reproducibility notes](REPRODUCIBILITY.md) for completed checks and limitations. The full multi-GPU training and benchmark suite have not been rerun as part of repository preparation.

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

## Acknowledgments and license

Built on [Vision-OPD](https://arxiv.org/abs/2605.18740) and [verl](https://github.com/volcengine/verl), with visual corruption and contrastive target construction inspired by [VCD](https://arxiv.org/abs/2311.16922). The bundled code uses **Apache-2.0**; see [LICENSE](../LICENSE) and [NOTICE](../NOTICE). Dataset and model licenses apply separately.

## Method configuration

The VA launcher reads `configs/train.yaml` through Hydra. The baseline launcher provides hardware and data paths. Use `MODEL_PATH`, `DATA_DIR`, `GPUS`, `NGPU`, and `ROLLOUT_TP` for local resources; method overrides can be appended as Hydra arguments. Check the resolved configuration without training:

```bash
MODEL_PATH=/path/to/base-model bash scripts/train_vaopd.sh --cfg job
```

[Environment snapshot](../environment/README.md) · [Paper-reported records](../evidence/README.md)
