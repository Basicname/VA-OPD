# Recovery and validation

Prepared on 2026-12-02 for the authors' AAAI 2027 release.

## Provenance

The bundled training framework and launch configurations were recovered from the actual research source. The paper-aligned `visual_advantage.py` module was recovered verbatim from the archived July 28 release preparation. The actor integration was adapted to the recovered framework revision using the same student top-K support, paired EMA-teacher forwards, Gaussian corruption, finite floor and target normalization. The unpublished dual-grain branch was removed. Timing-only experimental instrumentation around that branch was removed with it.

The research directory did not retain Git metadata, and the historical prepared tarball was no longer at its recorded temporary path. No exact upstream commit or bit-identical original release archive can therefore be asserted. This repository is a reconstruction, not a recovered immutable release tag.

## Checks completed

- All recovered and edited Python source files parse.
- Every distributed training/merge Shell script passes `bash -n`.
- Four CPU numerical tests pass: explicit target probabilities and suppression floor; gate-only versus no-gate zero-tilt behavior; shift invariance and finite JSD gradients; exact Gaussian corruption endpoints.
- The actual training wrapper resolves successfully with Hydra `--cfg job`. The resolved actor configuration contains `visual_advantage.enable=true`, `lam=1.0`, `gamma=0.1`, `noise_alpha_bar=0.0`, and `distillation_add_tail=false`.
- A targeted scan found no recovered private research-server IPs, author home directories, or common API-token patterns in the distributed source.

Run the numerical tests with:

```bash
python -m unittest discover -s tests -v
```

## Limits

Full distributed training, checkpoint equivalence, a clean dependency installation and all benchmark evaluations were not rerun during packaging. The requirements file is the historical environment snapshot. No weights or benchmark images are included. The generic evaluator covers the core-eight benchmarks; additional benchmark adapters from the supplementary experiments were not found in the recovered source.

The paper reports six A100 80 GB GPUs. Historical notes also describe 64 GB devices and intermediate memory configurations. Hardware descriptions and the exact final run provenance should be reconciled by the authors before making stronger reproducibility claims. No manuscript measurements have been changed during formatting.

The source includes upstream experimental framework utilities beyond the VA-OPD path; their presence does not imply that they were used for the paper. Historical baselines retain their own method-specific settings. OPSD requires the duplicated `full_images` parquet column, supplied by `scripts/prepare_opsd_data.py`.

The supplementary text's claim that lambda=0 reduces exactly to the ungated privileged-view objective requires the gate to be disabled too; the implementation and README make this distinction explicit. This scientific wording issue is recorded for author review, rather than silently changing the accepted paper.

The recovered inference script parsed `--seed` but did not forward it to the API. This release forwards it explicitly. Historical seed claims cannot be established from that script alone; this repair does not change any reported paper result.

## Public repository organization (2026-12-04)

The release now includes bilingual homepages, `CITATION.cff`, a separate environment snapshot, a method-level Hydra configuration, and an audit of paper-reported Table 1 values. The launcher reads `configs/train.yaml`; both the default and lambda=0.5 configurations resolve. The privileged-view baseline still resolves with the VA target disabled. The target implementation and experimental values are unchanged. See [release checks](../evidence/checks/release-check.json).

## Original training logs recovered (2026-12-04)

The original 4B and 9B full-rollout logs were recovered. Numeric metrics are in `evidence/training/`, with all repeated observations retained. Their accompanying original training-figure PDF is byte-identical to the submitted figure. Source logs are archived privately; the public package contains numeric fields and hashes. The README no longer displays the figure. No training was rerun.
