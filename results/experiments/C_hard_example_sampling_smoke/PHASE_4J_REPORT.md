# Phase 4J report

PHASE 4J: PASS

Experiment C sampler implementation, dry run, and two-epoch GPU smoke are complete. Full C training was not executed. A_baseline remains the reference model. Smoke metrics are not model-selection evidence and do not establish that C is better than A.

## Frozen plan and human review

- Source: `results/hard_example_mining/A_baseline_train/sampling_plan.json`.
- Source SHA-256: `a153ca90b204a6769b1bf47e957a4a60549310190cbeb1c07aba2e763d5e8324`.
- The byte-identical [snapshot](sampling_plan_snapshot.json) preserves the Phase 4I plan. No mining, inference by A, tier recomputation, weight tuning, or plan modification occurred.
- Post-human-review gate PASS: 30 reviewed, 0 pending, 0 REVIEW_MORE; 29 VALID_HARD_CASE and 1 ANNOTATION_SUSPICIOUS.
- 156 eligible hard images. The suspicious image keeps weight 1 and remains physically in TRAIN with its original annotation. NOT_ACTUALLY_HARD receives the same exclusion policy (current count 0).
- The targeted review covered 30 cases; unreviewed images retain their approved frozen automatic tiers, as specified by the canonical post-review plan.
- Pre-review plan and all A/B/mining artifacts were preserved.

## Implementation and controls

`src/smart_helmet/training/hard_example_sampler.py` loads and verifies the frozen mapping. `experiment_c_trainer.py` inherits B's sampler-attachment, batch-order, finite-loss, optimizer-step, baseline argument, and TEST-lock checks; only the TRAIN sampler construction is replaced. No installed Ultralytics files or B implementation were changed.

`experiment_c.py` orchestrates preflight, artifact provenance, output protection, smoke verification, and readiness using the existing baseline lifecycle. Entry points are `scripts/train_experiment_c.py` and `scripts/check_experiment_c_readiness.py`; configuration is `configs/experiments/C_hard_example_sampling.yaml`.

Fixed settings: YOLO11n, original pretrained yolo11n.pt initialization, imgsz 416, batch 4, workers 0, seed 42, patience 20, full configuration 100 epochs, smoke 2 epochs, CUDA:0 on NVIDIA GeForce GTX 1650. Optimizer, warmup, augmentation, architecture, loss, labels, TRAIN and VALID are inherited unchanged from A's verified runtime arguments.

The canonical plan serializes Tier 2 as 1.6666666666666665; this exact frozen floating-point value is retained rather than replacing it with the brief's rounded 1.6666666666666667.

## Actual sampler use and first-epoch exposure

Sampler: `HardExampleSampler`; replacement true; 1,158 samples per epoch; seed 42 + zero-based epoch. All 1,158 physical TRAIN images have exactly one resolved weight. No physical oversampling or dataset-YAML rewrite occurred.

| Tier | TRAIN images | Frozen weight | Expected draws | Actual first-epoch draws |
|---|---:|---:|---:|---:|
| TIER_0_EASY | 1001 | 1.0 | 948.316 | 969 |
| TIER_1_MODERATE | 120 | 1.3333333333333333 | 151.579 | 131 |
| TIER_2_HARD | 35 | 1.6666666666666665 | 55.263 | 56 |
| TIER_3_CRITICAL | 2 | 2.0 | 2.842 | 2 |

Unique images: **744** (expected 728.348); maximum repetitions: **5**; eligible hard-image draws: **189**; easy-tier draws: **969**.

| Object exposure | Expected | Actual primary-image GT occurrences |
|---|---:|---:|
| With Helmet | 2114.211 | 2018 |
| Without Helmet | 1131.158 | 1165 |

Exposure counts describe primary TRAIN draws; unchanged mosaic auxiliary draws are excluded. Object counts are GT occurrences, not unique objects or a claim about visible augmented objects.

First-epoch sampled-index SHA-256: `60d49a0ba4115d9a394c92d2e4f2346bf47e417642788465ed5e4c822f33a0c5`.

The actual first-epoch sequence reproduces the frozen seed-42 simulation. Every optimizer-batch primary image was mapped back to the attached sampler, and observed indices equaled both generated and yielded indices. The readiness check independently replays both epochs and rejects mismatched indices, hashes, exposure, attachment, or optimizer evidence. Expected tier counts need not equal random draws; all passed the recorded max(5, six binomial standard deviations) plausibility guard.

| Epoch | Observed TRAIN draws | Completed batches (cumulative) | Optimizer steps (cumulative) | Actual sampler use |
|---|---:|---:|---:|---|
| 1 | 1158 | 290 | 55 | PASS |
| 2 | 1158 | 580 | 73 | PASS |

Full indices, dataset ordering, hashes, tier counts and replay checks: [sampler diagnostics](sampler_diagnostics.json).

## Baseline compatibility and GPU result

Runtime argument comparison: PASS; unexpected drift: none. The comparison uses A's framework_resolved_args.yaml and matching experiment metadata, not stale pre-optimizer args. Actual optimizer class, initial parameter groups, and parameter count match A. Expected differences are output/data-wrapper paths, smoke epoch count, and the documented TRAIN sampling strategy.

[Baseline argument comparison](baseline_argument_comparison.json). GPU forward/backward, finite losses, optimizer updates, two completed epochs, all 127 VALID images, and nonempty best.pt/last.pt: PASS.

The initial smoke process stopped during epoch 2 across a tool-session continuation. The process was confirmed absent before restarting. That attempt was preserved in the sibling C_hard_example_sampling_smoke_archive_* directory, and the unchanged two-epoch smoke was rerun with the authorized --overwrite flag. The canonical smoke run completed successfully; the interrupted archive is not readiness evidence.

## Verification

| Required check | Result | Evidence |
|---|---|---|
| compileall src scripts tests | PASS | results/phase4j_compile.log |
| python -m pytest -q | PASS, 379 tests | results/phase4j_pytest.log |
| Current C-specific tests | PASS, 40 tests | results/phase4j_c_tests.log |
| check_train_hard_examples.py | PASS | results/phase4j_mining_check.log |
| check_experiment_c_sampling_plan.py | PASS | results/phase4j_plan_check.log |
| train_experiment_c.py --dry-run | PASS | results/phase4j_dry_run.log |
| Two-epoch GPU smoke | PASS | results/phase4j_smoke_retry.console.log |
| check_experiment_c_readiness.py | PASS | results/phase4j_readiness.log |

Four readiness tests were added after the full-suite collection; the final focused run passed all 40 C tests, including those four. Together these runs cover all 383 current tests. Unit tests use CPU loaders and mocks, never GPU model training.

## Integrity, TEST lock, and artifacts

- RAW integrity: PASS before and after smoke.
- CURATED integrity: PASS before and after smoke, including the complete file inventory; no new dataset files, modified images, or label changes.
- Curated fingerprint: `21aaddca0ce81e712810f849a838d54593bdc6d54b8f92d271454047495f745a`.
- RAW fingerprint: `dc1045516a8fe3049166717c4cefa1468d1676f0a5f2ff645b2ba924349746ff`.
- A/B/mining artifact immutability: PASS.
- TRAIN-only sampler: PASS; VALID leakage 0; TEST leakage 0.
- TEST remains locked and unused for training, validation, prediction, tuning, mining, or selection. Integrity hashing is not model evaluation.
- Runtime data YAML excludes TEST/download directives. Label caches are redirected into the experiment output.

| Required smoke artifact | SHA-256 |
|---|---|
| [sampler_diagnostics.json](sampler_diagnostics.json) | `432275c154d2ea86d3b9cbe53deecc017e72d4e67f82e7b294d6ce624a975e22` |
| [sampling_plan_snapshot.json](sampling_plan_snapshot.json) | `a153ca90b204a6769b1bf47e957a4a60549310190cbeb1c07aba2e763d5e8324` |
| [baseline_argument_comparison.json](baseline_argument_comparison.json) | `f59f05a2e3a6ec52118ee40eb87185fa90879308a278154c7be499157b9c1726` |
| [resolved_config.yaml](resolved_config.yaml) | `73cea79847631dfa152f7d3b0bfc75ca261b452e5c8e201e9304df871e51204e` |
| [environment.json](environment.json) | `3d1a1684bc2dc38619c0d1f25b16f288639c363a0ac5cd80ce10573bb0d1567f` |
| [dataset_fingerprint.json](dataset_fingerprint.json) | `ae5b6d31a0438a529dde913b93063f67ec1261ec3e02919a2ab52688d83ad985` |
| [weights/best.pt](weights/best.pt) | `9c9db80a3c7463650e777fd9c418da8f7e169dda9598c0583580dea7da74796e` |
| [weights/last.pt](weights/last.pt) | `00382c8d3f39dc14691104d68978decab56eeed63348f5c7769bc345fb2e6e69` |
| [experiment.json](experiment.json) | `026f26aeaba148980fec3bfe9a3453ff28fd12d66b458373e77d777ec796f39d` |

## Completion gate

READY FOR FULL EXPERIMENT C: **YES**.

FULL EXPERIMENT C EXECUTED: **NO**. The full C output directory does not exist. Its sampler diagnostics will be written by the future full-training invocation; no full-run evidence is fabricated during Phase 4J.

Command for the user, not executed:

```powershell
python scripts/train_experiment_c.py
```

Full execution requires a matching passing GPU smoke. Existing output is refused unless --overwrite is explicitly supplied; overwrite archives the owned C directory. A, B and mining outputs cannot be selected as C destinations.

Stop after Phase 4J.
