#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-VA-OPD}"
export CONFIG_NAME=train
export HYDRA_CONFIG_DIR="$ROOT/configs"
bash "$ROOT/scripts/train_vision_opd.sh" \
  actor_rollout_ref.actor.self_distillation.visual_advantage.lam="${VA_LAMBDA:-1.0}" \
  actor_rollout_ref.actor.self_distillation.visual_advantage.gamma="${VA_GAMMA:-0.1}" \
  actor_rollout_ref.actor.self_distillation.visual_advantage.noise_alpha_bar="${VA_NOISE_ALPHA_BAR:-0.0}" \
  "$@"
