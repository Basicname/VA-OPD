#!/usr/bin/env bash
set -euo pipefail
CHECKPOINT="${1:?usage: merge_checkpoint.sh CHECKPOINT OUTPUT}"
OUTPUT="${2:?provide a separate output directory}"
python3 -m verl.model_merger merge --backend fsdp --local_dir "${CHECKPOINT%/}/actor" --target_dir "$OUTPUT"
