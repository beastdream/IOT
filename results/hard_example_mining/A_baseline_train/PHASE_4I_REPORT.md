# Frozen A TRAIN hard-example mining

TRAIN ONLY diagnostic analysis, not generalization performance. A was trained on
these images, so TRAIN inference is optimistic. Remaining errors motivate a
training-exposure hypothesis; they do not establish that under-exposure is the cause.

## Frozen method and difficulty definitions

Only A_baseline/best.pt, verified against prior checkpoint provenance. All 1,158
curated TRAIN images use imgsz=416, FP32, augmentation=false, NMS IoU=0.7,
max_det=300, batch=4, workers=0, rect=true and proposal floor=0.001. Operational
diagnostic confidence=0.25; production defaults are unchanged.

Predictions are matched deterministically one-to-one: confidence descending,
highest same-class IoU >=0.5, ties by lowest GT index. Correct matches at any
saved confidence precede wrong-class matching. Remaining wrong-class IoU >=0.5
pairs use the existing deterministic matching routine. Remaining same-class
localization proposals are assigned one-to-one by confidence then IoU.

- EASY_CORRECT: assigned correct-class IoU >=0.5 and confidence >=0.25.
- LOW_CONFIDENCE_CORRECT: assigned correct-class IoU >=0.5 at [0.001,0.25).
- CLASS_CONFUSION: no assigned correct match at the proposal floor, but an
  assigned wrong-class IoU >=0.5 proposal exists (possibly below 0.25).
- LOCALIZATION_FAILURE: remaining correct-class proposal assigned at 0.1 <= IoU <0.5.
- MISSED_NO_CORRECT_CLASS_PROPOSAL: no assigned match and no correct-class
  proposal at meaningful overlap (IoU >=0.1) anywhere in the saved proposals.
- MATCH_COMPETITION: no assigned proposal, but a meaningful correct-class
  proposal exists and was consumed by another GT. This extra category prevents
  shared proposals from being mislabeled as absence of a proposal.
- DUPLICATE_PREDICTION_CONTEXT: an additional, overlapping active correct-class
  proposal unused by all assignment stages. Each duplicate has one best-overlap
  GT owner. This is an overlapping context flag, not a second primary category.

The meaningful-overlap boundary 0.1 is a fixed diagnostic definition, not a
tuned threshold or validated causal distinction. Full proposals and best
correct-class IoUs are retained for review. An assigned low correct match takes
precedence over wrong-class overlaps; active wrong-class context is separately
recorded. Thus categories at the proposal floor are not operational 0.25 metrics.
Every GT has exactly one primary category, and no prediction is assigned to two
GTs. Geometric existence flags are diagnostic only, never additional TPs.

No-correct-overlap-at-0.5 and no-meaningful-proposal-at-0.1 are different concepts;
both flags are saved. Misses describe the saved post-NMS proposals down to 0.001,
not an assertion about all pre-NMS or sub-floor model outputs.

## Image tiers

Tier 3: any no-meaningful-proposal miss. Otherwise Tier 2: any class confusion or
match competition. Otherwise Tier 1: any low-confidence correct, localization
failure or duplicate context. Otherwise Tier 0: no hard GT. Crowded means >=3 GTs;
multi-class means both classes appear. Empty-GT images are Tier 0; unmatched
background predictions do not define GT difficulty. Without Helmet failures are
prioritized within each tier in the review queue; a separate flag supports audit.
No sampling weights are used in difficulty classification.

## TRAIN distribution

```json
{
  "train_images": 1158,
  "gt_objects": 3047,
  "class_counts": {
    "With Helmet": 2009,
    "Without Helmet": 1038
  },
  "tier_counts": {
    "TIER_0_EASY": 1001,
    "TIER_1_MODERATE": 120,
    "TIER_2_HARD": 35,
    "TIER_3_CRITICAL": 2
  },
  "without_helmet_difficulty": {
    "EASY_CORRECT": 963,
    "LOW_CONFIDENCE_CORRECT": 60,
    "CLASS_CONFUSION": 11,
    "MISSED_NO_CORRECT_CLASS_PROPOSAL": 1,
    "LOCALIZATION_FAILURE": 3,
    "MATCH_COMPETITION": 0
  },
  "all_object_difficulty": {
    "EASY_CORRECT": 2859,
    "LOW_CONFIDENCE_CORRECT": 141,
    "CLASS_CONFUSION": 37,
    "MISSED_NO_CORRECT_CLASS_PROPOSAL": 2,
    "LOCALIZATION_FAILURE": 8,
    "MATCH_COMPETITION": 0
  },
  "without_helmet_hard_images": 71,
  "critical_no_proposal_images": 2,
  "valid_images_used": 0,
  "test_images_used": 0,
  "mining_source": "TRAIN ONLY",
  "manual_review_required": true,
  "manual_review_queue_size": 30,
  "status": "REVIEW_REQUIRED",
  "checkpoint_provenance": "PASS",
  "raw_integrity": "PASS",
  "curated_integrity": "PASS"
}
```

## Targeted manual sanity review

[Gallery](hard_example_gallery/index.html) shows original GT and frozen predictions,
class, confidence and IoU. Assigned low-confidence/localization proposals are shown
alongside all active predictions. Source images are never modified or copied as
an oversampled dataset; gallery panels are derived annotations only.

[Review queue](manual_review_queue.csv): up to 30 Tier 3, 15 Tier 2 and 8 Tier 1
images, prioritizing Without Helmet within tiers. Add up to two examples for each
observed primary hard category and three crowded hard scenes for coverage.
Categories with zero observations have no fabricated examples. Every item starts
PENDING; no automatic approval. Review verifies annotations, prediction semantics,
and automatic category logic before weights are finalized for implementation.
Not every TRAIN image requires review. REVIEW_REQUIRED is an acceptable completed
automatic-mining result, not a failed/incomplete inference run.

## Leakage and immutability

Every inference and sampled image resolves directly under curated v1 TRAIN/images;
symlinks/redirects outside that directory, VALID and TEST are rejected. GT labels
are checked under TRAIN/labels. No VALID identity, miss list or confidence is used
to define difficulty or weights. Prior VALID findings motivate the concept only.
Raw and curated split fingerprints are audited by byte hashing; this integrity
audit may read TEST bytes but never decodes them for inference/mining or produces
TEST predictions, metrics, sampling, threshold tuning or model selection.

A and dataset hashes are preserved. TEST STATUS: LOCKED / NOT USED. No C training
or smoke training, no trainer integration, and no production threshold change.

VALIDATION OVERUSE WARNING: the same 127-image VALID set has already supported
multiple exploratory analyses. Do not search C variants or tune weights on VALID.
Select at most one primary C configuration before training, unless a technical bug
invalidates it. A remains reference and B is not promoted.

## Experiment C plan only

**C_hard_example_sampling**: A small set of persistently hard TRAIN images may be under-exposed relative to easy images. Increasing their runtime exposure may improve robustness more efficiently than weighting every Without Helmet image. Hypothesis, not proven.

Only change: TRAIN sampling exposure based solely on frozen-A TRAIN difficulty. Start C from the same original yolo11n.pt pretrained initialization as A; mining best.pt is NOT the C initialization.

### Proposed weights and exposure

w_t=1+t*min(0.10*N/sum(eligible_n_t*t),1/3); excluded images have weight 1; N includes all TRAIN images

One fixed TRAIN-count-driven proposal: additional unnormalized mass <=10% of uniform mass and maximum relative per-image weight <=2. Severity ranks preserve tier order; no VALID tuning. These safety budgets are design assumptions, not empirically optimal weights.

```json
{
  "tier_counts": {
    "TIER_0_EASY": 1001,
    "TIER_1_MODERATE": 120,
    "TIER_2_HARD": 35,
    "TIER_3_CRITICAL": 2
  },
  "proposed_tier_weights": {
    "TIER_0_EASY": 1.0,
    "TIER_1_MODERATE": 1.3333333333333333,
    "TIER_2_HARD": 1.6666666666666665,
    "TIER_3_CRITICAL": 2.0
  },
  "effective_epoch_samples": 1158,
  "expected_tier_fraction": {
    "TIER_0_EASY": 0.8189255522225116,
    "TIER_1_MODERATE": 0.13089719116443949,
    "TIER_2_HARD": 0.04772293427870194,
    "TIER_3_CRITICAL": 0.002454322334333243
  },
  "expected_tier_draws": {
    "TIER_0_EASY": 948.3157894736685,
    "TIER_1_MODERATE": 151.57894736842093,
    "TIER_2_HARD": 55.26315789473684,
    "TIER_3_CRITICAL": 2.8421052631578956
  },
  "baseline_class_exposure": {
    "With Helmet": 2009,
    "Without Helmet": 1038
  },
  "expected_class_exposure": {
    "With Helmet": 2114.210526315805,
    "Without Helmet": 1131.157894736844
  },
  "expected_unique_images_per_epoch": 728.3481446576067,
  "baseline_without_replacement_unique": 1158,
  "uniform_replacement_expected_unique": 732.1796130570792,
  "effective_sample_size": 1134.8543336990413,
  "maximum_expected_draws_per_image": 1.8947368421052637,
  "maximum_expected_additional_repeats": 0.8947368421052637,
  "simulated_epoch_zero_maximum_sample_count": 5,
  "simulated_epoch_zero_unique_images": 744,
  "theoretical_maximum_sample_count_one_image": 1158,
  "top_10_most_frequently_expected_images": [
    {
      "image": "data/curated/v1/train/images/BikesHelmets640_png_jpg.rf.2f18f68d53ba710b6cc1d23577397aa7.jpg",
      "tier": "TIER_3_CRITICAL",
      "expected_draws": 1.8947368421052637,
      "probability": 0.0016362148895554954,
      "simulated_epoch_zero_count": 2
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets109_png_jpg.rf.6dca663f1d05434c2fe2511a3391af51.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 1
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets143_png_jpg.rf.029adf2058fa20395be098041444de45.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 3
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets143_png_jpg.rf.44cd7808572096e2956247b17af144dd.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 1
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets143_png_jpg.rf.8290ee8e8ac3bc7082d41914b7997cb3.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 1
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets154_png_jpg.rf.38aa08f3b7559b50261fbe478d23b405.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 3
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets154_png_jpg.rf.6b9b3451d102f2f91ffdf50c4ebb9400.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 1
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets171_png_jpg.rf.1ea27d2a20371a928c24cfba29da3dc3.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 0
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets182_png_jpg.rf.b77ba5e1b926ef16e5c6c8f2ecbf13ee.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 1
    },
    {
      "image": "data/curated/v1/train/images/BikesHelmets188_png_jpg.rf.aabfe8884b718a421a49102eda843bcb.jpg",
      "tier": "TIER_2_HARD",
      "expected_draws": 1.5789473684210529,
      "probability": 0.0013635124079629127,
      "simulated_epoch_zero_count": 1
    }
  ],
  "dominance_risk": "PASS"
}
```

FAIL if maximum expected draws >3 or a <=5% tier exceeds 20% epoch mass; WARNING if maximum expected draws >2 or expected unique <60% of N; otherwise PASS. Heuristic safety guard, not a generalization guarantee.

Replacement sampling reduces per-epoch unique images versus A without replacement; probabilities bound expected concentration, not realized repeat counts. No hard repeat cap is claimed.

Primary image draws only; unchanged mosaic auxiliary draws are not included. Expected object exposure counts GT occurrences, not unique objects.

Frozen tier weights apply except human ANNOTATION_SUSPICIOUS / NOT_ACTUALLY_HARD images, which have weight 1. Unreviewed images retain frozen automatic tiers; the targeted review queue is not the entire hard-image inventory.

### Controlled design and safeguards

```json
{
  "model": "YOLO11n",
  "imgsz": 416,
  "batch": 4,
  "workers": 0,
  "seed": 42,
  "epochs": 100,
  "patience": 20,
  "pretrained": true
}
```

Preserve actual A AdamW behavior and initial parameter groups, not just optimizer=auto text; future integration must verify resolved arguments before any training. Full resolved A arguments and actual optimizer groups are in the plan; all augmentation, pretrained behavior and VALID split are inherited unchanged.

Primary target: Without Helmet Recall >0.530435. Safeguards: Without Helmet Precision 0.734479, Without Helmet mAP50 0.641110, Overall Precision 0.779936, Overall mAP50 0.754705.

Use the same A framework validation procedure first; require target recall improvement and report all precision/AP deltas. Conservative descriptive non-degradation checks (delta >=0) for listed safeguards define a candidate, not significance. Any decrease prevents automatic usefulness/promotion and requires explicit trade-off review; no post-hoc tolerance tuning. Also require improved recovery of prior VALID hard cases at unchanged diagnostic settings without hiding regressions. Do not train from VALID identities.

No confidence tuning alongside C. Same framework evaluation as A, same VALID split. TEST locked. At most one primary C configuration, except technical invalidation.

[Sampling diagnostics](sampling_plan.json). Plan config: `configs/experiments/C_hard_example_sampling_plan.yaml`.

READY FOR EXPERIMENT C IMPLEMENTATION: YES. Manual review: COMPLETE. READY FOR EXPERIMENT C TRAINING: NO.

Human review complete; suspicious and NOT_ACTUALLY_HARD cases excluded from hard upweighting without changing annotations. Verify sampler/trainer integration in the next phase; no training authorized. TEST STATUS: LOCKED. Stop after Phase 4I.

## Post-human-review provenance

Automatic mining status is historical; the human review gate is PASS.

```json
{
  "plan_stage": "post_human_review",
  "human_review_total": 30,
  "human_review_reviewed": 30,
  "human_review_pending": 0,
  "valid_hard_case": 29,
  "annotation_suspicious": 1,
  "not_actually_hard": 0,
  "review_more": 0,
  "suspicious_excluded_from_upweighting": 1,
  "suspicious_excluded_images": [
    "data/curated/v1/train/images/BikesHelmets733_png_jpg.rf.dbecb6d1bba5027627173a3d50ddc7f8.jpg"
  ],
  "not_actually_hard_excluded_images": [],
  "human_review_sha256": "8e9027b3201403109e80784b3ee851aa5988b9a5ce48e671487c0e9b811416f2",
  "human_review_gate": "PASS",
  "pre_review_plan_archive": "results/hard_example_mining/A_baseline_train/sampling_plan.pre_human_review.json",
  "pre_review_archive_sha256": {
    "results/hard_example_mining/A_baseline_train/sampling_plan.pre_human_review.json": "4eb45cc00722c8f28dc70d0f275f4cb863f5494aefeb6c9dd6f01d7a47014d0e",
    "configs/experiments/C_hard_example_sampling_plan.pre_human_review.yaml": "2927de7da8545e77e8af6195b45a3ed44282db761e0c856181c8b064349bb7b7",
    "results/hard_example_mining/A_baseline_train/PHASE_4I_REPORT.pre_human_review.md": "87609e0c41da69280834b659c5ae66af5e14c4764c8e54db10bac3de3ec8a5cb"
  },
  "eligible_hard_image_count": 156
}
```
No image or label is fixed, removed, or duplicated. Exclusions retain baseline unnormalized weight 1 (normalized expected draws may be below 1).
