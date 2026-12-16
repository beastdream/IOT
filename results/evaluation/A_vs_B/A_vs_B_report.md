# Controlled A vs B comparison

TEST STATUS: LOCKED / NOT USED. No training performed. Both training directories and dataset are immutable.

Independent evaluation: 127 identical VALID images; imgsz=416, batch=4, workers=0, FP32, confidence floor=0.001, NMS IoU=0.7, max_det=300, no augmentation. Both use the same environment and args in provenance.json. AP uses framework IoU thresholds 0.50:0.05:0.95.

## Metrics

| Scope | Metric | A | B | B - A |
|---|---|---:|---:|---:|
| Overall | precision | 0.779936141 | 0.662991169 | -0.116944972 |
| Overall | recall | 0.681433608 | 0.700381508 | +0.018947901 |
| Overall | mAP50 | 0.754705463 | 0.740965479 | -0.013739984 |
| Overall | mAP50-95 | 0.396175150 | 0.388902677 | -0.007272472 |
| With Helmet | precision | 0.825393316 | 0.658429468 | -0.166963848 |
| With Helmet | recall | 0.832432432 | 0.859459459 | +0.027027027 |
| With Helmet | mAP50 | 0.868300580 | 0.851037582 | -0.017262998 |
| With Helmet | mAP50-95 | 0.485135988 | 0.480163468 | -0.004972520 |
| Without Helmet | precision | 0.734478966 | 0.667552869 | -0.066926097 |
| Without Helmet | recall | 0.530434783 | 0.541303557 | +0.010868774 |
| Without Helmet | mAP50 | 0.641110346 | 0.630893377 | -0.010216969 |
| Without Helmet | mAP50-95 | 0.307214311 | 0.297641887 | -0.009572425 |

Precision and recall above use each model's framework-selected operating point. AP integrates rankings. They must not be equated with the fixed-0.25 object counts below.

## Without Helmet recovery and regressions

The independent A inference reproduced the identities of all 50 historical misses. Recovered by B: 5; still not correct: 45 (unmatched: 31; wrong class: 14). Newly changed from unmatched to class confusion: 1.

Each GT has one exclusive transition. RECOVERED_BY_B excludes A_CLASS_CONFUSION_B_CORRECT; total recovered combines both. STILL_MISSED_BY_B includes non-recovered cases except the explicitly separated A_MISSED_B_CLASS_CONFUSION. See both outcomes to distinguish persistent confusion. Confusion is one GT FN and one prediction FP, never an extra GT object.

Recovery transition counts: {"STILL_MISSED_BY_B": 44, "A_CLASS_CONFUSION_B_CORRECT": 4, "RECOVERED_BY_B": 1, "A_MISSED_B_CLASS_CONFUSION": 1}

All-GT transition counts: {"CORRECT_IN_BOTH": 182, "STILL_MISSED_BY_B": 65, "A_CLASS_CONFUSION_B_CORRECT": 5, "RECOVERED_BY_B": 13, "CORRECT_IN_A_MISSED_IN_B": 27, "CORRECT_IN_A_WRONG_IN_B": 7, "A_MISSED_B_CLASS_CONFUSION": 1}

Without Helmet transition counts: {"CORRECT_IN_BOTH": 40, "STILL_MISSED_BY_B": 44, "A_CLASS_CONFUSION_B_CORRECT": 4, "RECOVERED_BY_B": 1, "CORRECT_IN_A_MISSED_IN_B": 19, "CORRECT_IN_A_WRONG_IN_B": 6, "A_MISSED_B_CLASS_CONFUSION": 1}

Without Helmet gains 5 formerly missed objects but loses 25 formerly correct objects at confidence 0.25. Net correct-object change: -20.

Outcome confidence/class/IoU describe the assigned active prediction. Blank values mean no eligible active match, not zero confidence or absence of every low-confidence proposal; complete low-confidence predictions are preserved in the A/B prediction JSON files.

[All GT transitions](object_transitions.csv) | [All 50 historical misses](without_helmet_recovery.csv)

## False-positive cost

Fixed diagnostic confidence >=0.25 and class-aware one-to-one GT matching IoU >=0.5, followed by wrong-class pairing. Unmatched active predictions include duplicates and localization errors. Cross-model FPs are associated one-to-one by same class, descending IoU >=0.5. New/removed are operational spatial categories; localization shifts may appear as one removal plus one addition.

| Class | A FP | B FP | New B FP | Removed A FP | Persistent |
|---|---:|---:|---:|---:|---:|
| With Helmet | 47 | 65 | 38 | 20 | 27 |
| Without Helmet | 34 | 15 | 7 | 26 | 8 |
| Total | 81 | 80 | 45 | 46 | 35 |

FP accounting satisfies B - A = new - removed per class. [FP transitions](false_positive_transitions.json) | [Annotated new B FP examples](new_false_positive_examples/manifest.json). Each example shows all GT and only newly unmatched B predictions, identified by their original prediction IDs in the manifest.

## Fixed-threshold diagnostic metrics

| Model | Class | TP | FN | FP | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| A | With Helmet | 151 | 34 | 47 | 0.762626 | 0.816216 |
| A | Without Helmet | 65 | 50 | 34 | 0.656566 | 0.565217 |
| B | With Helmet | 155 | 30 | 65 | 0.704545 | 0.837838 |
| B | Without Helmet | 45 | 70 | 15 | 0.750000 | 0.391304 |

These common-threshold counts need not move in the same direction as framework-selected P/R. Fewer total FPs alone is not improvement when true positives also decline. The class distribution of FP cost must be considered.

## Precision / recall trade-off and selection

Conservative descriptive non-degradation safeguards (delta >= 0); no pre-registered tolerance or significance claim. Candidate requires recall gain and all safeguards. Recall gain with both precision and overall AP loss keeps A as reference.

Without Helmet framework recall changes by +1.0869 percentage points versus precision -6.6926 points, mAP50 -1.0217 points, and mAP50-95 -0.9572 points.

Overall framework recall changes by +1.8948 percentage points versus precision -11.6945 points, mAP50 -1.3740 points, and mAP50-95 -0.7272 points.

Primary target improved: True. Precision safeguard: FAIL. Overall mAP safeguard: FAIL. Without Helmet mAP50 safeguard: FAIL.

**A_REMAINS_REFERENCE**. A recall increase alone does not establish a meaningful improvement. These are single-seed results on 127 images, without a deployment cost function or repeated-seed uncertainty estimate; no statistical or TEST generalization claim is made.

## Human review

{"ANNOTATION_OK": {"total": 49, "recovered": 5}, "OTHER": {"total": 1, "recovered": 0}}

Categories are copied only from reviewed human entries. ANNOTATION_OK confirms annotation acceptability, not a failure cause; OTHER remains unspecified. Category totals can overlap. No occlusion, crowded-scene, or side-view recovery cause is inferred when absent.

## Training comparison

| Model | Best epoch | Stopped epoch | Training hours | Pipeline hours |
|---|---:|---:|---:|---:|
| A | 36 | 56 | 1.4667 | 1.4830 |
| B | 23 | 43 | 1.1448 | 1.1619 |

| Loss | A best / final | B best / final |
|---|---:|---:|
| train/box_loss | 1.13019 / 1.03110 | 1.23669 / 1.12629 |
| train/cls_loss | 0.77579 / 0.64932 | 0.86513 / 0.72139 |
| train/dfl_loss | 1.04991 / 1.00485 | 1.11540 / 1.05763 |
| val/box_loss | 1.56505 / 1.62939 | 1.58562 / 1.58059 |
| val/cls_loss | 1.04737 / 1.10727 | 1.14054 / 1.11428 |
| val/dfl_loss | 1.36729 / 1.40550 | 1.43357 / 1.42569 |

[Training curves](training_curves.png) | [Every epoch, best/final losses and times](training_comparison.json). Best epoch is selected with installed framework fitness and confirmed against checkpoint fitness. Earlier stopping or faster convergence does not prove better generalization.

## One primary next experiment

Plan a controlled confidence/operating-point analysis using frozen A and B checkpoints on VALID: compare Without Helmet recall at a common precision floor equal to A's reference precision and compare false positives per image. Vary only the confidence operating point, keep weights, data, resolution and NMS fixed, and retain A as reference until the trade-off is justified. This will test whether extra recall reflects a confidence shift rather than improved ranking. VALID-selected thresholds would remain exploratory; do not claim independent generalization or unlock TEST. Do not train C or change production thresholds.

## Provenance

{"A": "e8cd4e4446c4e80633befb287ed4b0e573462e8fead7b35da93cc68a7edf6669", "B": "4f88087368bfd6ea9311897b342fd9d351210b01e975efc4cd0ab35617783fe3"}

[Full provenance and frozen artifact hashes](provenance.json). TEST images/labels are never inference, matching, metric or selection inputs; whole-dataset hashing is used only for immutability auditing.

READY FOR EXPERIMENT C PLANNING: YES. C EXECUTED: NO. TEST STATUS: LOCKED / NOT USED.
