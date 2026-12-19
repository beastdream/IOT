# Baseline validation evaluation

Model: `D:\IOT\results\experiments\A_baseline\weights\best.pt` (SHA-256 `e8cd4e4446c4e80633befb287ed4b0e573462e8fead7b35da93cc68a7edf6669`).

Dataset: curated_v1; fingerprint `21aaddca0ce81e712810f849a838d54593bdc6d54b8f92d271454047495f745a`; 127 VALID images.

Best epoch: **36**; checkpoint/CSV agreement: True; completed 56/100; early stopping consistent with patience 20: True.

Training-loop duration: 1.467 hours; whole pipeline including setup/final validation/fingerprints: 1.483 hours.

## Validation metrics

Overall: precision=0.7799, recall=0.6814, mAP50=0.7547, mAP50-95=0.3962.

| Class | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| With Helmet | 0.8254 | 0.8324 | 0.8683 | 0.4851 |
| Without Helmet | 0.7345 | 0.5304 | 0.6411 | 0.3072 |

Precision/recall above use the framework-selected operating point; AP integrates confidence rankings. They are not the fixed-threshold diagnostic metrics below.

Independent comparison against final training metrics: {"absolute_warning_tolerance": 0.03, "differences": {"precision": -5.498111627089131e-07, "recall": 0.0, "mAP50": 0.0, "mAP50-95": 0.0}, "warnings": [], "note": "Independent VALID evaluation; precision/recall are framework operating-point metrics, not fixed-0.25 diagnostic counts."}

FP32 on CPU/CUDA. Installed Ultralytics disables AMP training on GTX 1650 due to possible zero-mAP/NaN results; evaluation must not force FP16.

## Training curves

[Training curves](training_curves.png); complete epoch values and first/last-five loss summaries in [training_summary.json](training_summary.json).

- train/box_loss: first-five mean 1.5409, last-five mean 1.0474; best-epoch 1.1302, final 1.0311.
- train/cls_loss: first-five mean 1.7095, last-five mean 0.6637; best-epoch 0.7758, final 0.6493.
- train/dfl_loss: first-five mean 1.2885, last-five mean 1.0100; best-epoch 1.0499, final 1.0049.
- val/box_loss: first-five mean 1.6635, last-five mean 1.6020; best-epoch 1.5651, final 1.6294.
- val/cls_loss: first-five mean 1.7274, last-five mean 1.1019; best-epoch 1.0474, final 1.1073.
- val/dfl_loss: first-five mean 1.4942, last-five mean 1.3942; best-epoch 1.3673, final 1.4055.
- metrics/mAP50(B): first-five mean 0.5641, last-five mean 0.7298; best-epoch 0.7547, final 0.7238.
- metrics/mAP50-95(B): first-five mean 0.2788, last-five mean 0.3662; best-epoch 0.3960, final 0.3596.

Lower training losses alone do not establish better generalization. Compare VALID losses and AP before diagnosing overfitting.

## Strengths and weaknesses

With Helmet recall=0.832; Without Helmet recall=0.530. The class difference is observed on VALID, not a statement about TEST performance.

The gap between mAP50 (0.755) and mAP50-95 (0.396) motivates review of localization at stricter IoUs; it does not identify a semantic cause.

## Fixed-threshold failure analysis

Confidence-ordered, class-aware, one-to-one greedy IoU >=0.5; unmatched wrong-class overlaps tagged as confusion and remain FN+FP.

Diagnostic confidence >=0.25; inference floor 0.001, class-aware NMS IoU 0.7, max_det=300 per image. Tiny means bbox area/image area <0.001, reusing the dataset audit definition. Pixel bbox area and normalized area are stored separately: FP rows use the predicted box, GT-associated rows use the GT box.

Counts overlap: CLASS_CONFUSION is included in FN and FP. TINY_OBJECT_FAILURE tags missed tiny GT. MULTIPLE_OBJECT_SCENE describes context, not an error. LOW_CONFIDENCE denotes correct matches in [0.25,0.5), or one-to-one same-class candidates below 0.25 for missed GT.

{"FALSE_NEGATIVE": 84, "FALSE_POSITIVE": 81, "CLASS_CONFUSION": 20, "LOW_CONFIDENCE": 97, "TINY_OBJECT_FAILURE": 0, "MULTIPLE_OBJECT_SCENE": 73}

## Without Helmet

GT=115; TP=65; FN=50; FP=34; diagnostic precision=0.6566; recall=0.5652.

Missed-object associations (overlapping): {"tiny_bbox": 0, "low_confidence": 30, "multiple_objects": 46, "occlusion_candidate": null}. Occlusion remains unassigned; manual review required for uncertain causes.

[Without Helmet missed gallery](failures/without_helmet_missed/) | [All failure rows](failure_cases.csv) | [20 validation samples](sample_predictions/)

## Confidence distribution

{"<0.25": 2261, "0.25-0.50": 95, "0.50-0.75": 101, ">=0.75": 101}

Counts cover post-NMS predictions retained above 0.001, capped at 300 per image. They are not all raw proposals. No production threshold has been changed.

## Next experiments

OBSERVED PROBLEM: 50/115 Without Helmet GT objects missed at diagnostic confidence 0.25. PROPOSED EXPERIMENT: manually review the missed-object gallery, then test targeted TRAIN-only additions or class-aware sampling if the review confirms coverage gaps. No causal claim or guaranteed improvement.

OBSERVED PROBLEM: no Without Helmet misses meet the audited tiny-area cutoff. Higher resolution is not justified specifically by tiny-object evidence in this run; review small objects before proposing it.

OBSERVED PROBLEM: 30 misses have same-class low-confidence overlapping candidates. PROPOSED EXPERIMENT: review confidence calibration and image appearance on VALID; test one evidence-supported TRAIN augmentation at a time. Keep the production threshold unchanged.

OBSERVED PROBLEM: 20 wrong-class overlapping pairs. PROPOSED EXPERIMENT: review their GT and visible head regions for label ambiguity or missing TRAIN coverage before changing training.

Recommendations are proposals only. Evaluate one change at a time on the unchanged VALID split, recording the same metric definitions and compute cost. No Experiment B was trained.

## Framework plots

[Confusion matrix](confusion_matrix.png) | [Normalized matrix](confusion_matrix_normalized.png) | [PR](PR_curve.png) | [F1](F1_curve.png) | [Precision-confidence](P_curve.png) | [Recall-confidence](R_curve.png)

The framework confusion matrix may use its own confidence/IoU filtering, so its cells need not equal the diagnostic counts. Original Box-prefixed curve files are preserved; conventional names are byte-identical aliases.

Metric API reference: [Ultralytics validation](https://docs.ultralytics.com/modes/val/).

**TEST STATUS: LOCKED / NOT USED.** Raw/curated/training artifact immutability is recorded in `evaluation_status.json` and `failure_analysis_status.json`.
