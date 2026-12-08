# Experiment records

Run `python3 evidence/verify.py` from the repository root to check these numeric records using the Python standard library.

## Paper-reported Table 1

[core_benchmarks.csv](results/core_benchmarks.csv) transcribes all 14 rows and eight benchmark columns of the manuscript's Table 1. [table1.tex](results/table1.tex) is the source used for the transcription. These are **paper-reported aggregates**, not a fresh evaluation or per-question outcomes. The CPU audit checks the transcription and recomputes the eight-column averages to rounding tolerance.

| Scale | Vision-OPD average | VA-OPD average | Difference of displayed averages |
| --- | --- | --- | --- |
| 4B | 80.44 | 81.57 | +1.13 |
| 9B | 82.52 | 83.97 | +1.45 |

These comparisons use eight rollouts per prompt. Historical four-rollout results are not substituted for these rows.

## Original training metrics

[training/observations.csv](training/observations.csv) contains the loss and gradient norm from the original 4B and 9B training console logs. [training/per_step.csv](training/per_step.csv) selects the last occurrence of each step, covering steps 1–65 at both scales. The 4B log contains repeated observations at steps 51 and 52; all 132 observations are retained alongside the 130 selected rows.

The exporter reads the step and both metrics from the same log line. [Exporter](../scripts/export_training_metrics.py) · [Source hashes and selection rule](training/provenance.json)

## Release checks

[checks/release-check.json](checks/release-check.json) records syntax checks, numerical target tests and Hydra configuration resolution. These checks do not constitute a full training or benchmark rerun. [Recovery notes](../docs/REPRODUCIBILITY.md)

No checkpoints, benchmark images, raw conversations or per-question prediction records are included. [Evaluation protocol](../docs/evaluation/README.md)
