# Export and evaluation

From the repository root, merge an existing checkpoint into a separate output directory:

```bash
bash scripts/merge_checkpoint.sh checkpoints/VA-OPD/global_step_65 merged/VA-OPD
vllm serve merged/VA-OPD --served-model-name VA-OPD --port 8000
```

The example checkpoint is not bundled. Preparation and evaluation run from `eval/`, because judging resolves its answer directories there.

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

Serve the judge separately and replace `YOUR_JUDGE_MODEL` with its served model ID. Historical core-eight records identify `gpt-oss-120b`; hold revisions, prompts and judging fixed. Generation sends temperature 0, the selected seed and the token budget explicitly. The original script parsed the seed without forwarding it; this release repairs that behavior but does not retroactively verify historical server settings.

Core-eight preparation names: `vstar`, `hrbench-4k`, `hrbench-8k`, `zoombench`, `mmstar`, `cv-bench`, `mmvp`, `pope`. MME-RealWorld variants are also supported. Some supplementary adapters were not recovered.

The CSV contains manuscript aggregates. No paired prediction file or new scoring run is claimed. [Records](../../evidence/README.md) · [Reproduction](../REPRODUCING.md)
