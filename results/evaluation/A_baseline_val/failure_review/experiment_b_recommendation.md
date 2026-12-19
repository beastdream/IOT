# Experiment B recommendation

B. Class-aware TRAIN image sampling

30/50 misses have one-to-one low-confidence same-class candidates; 18/50 have wrong-class matches. TRAIN objects: With Helmet 2009, Without Helmet 1038. Image-presence weight 1.5733333333333333 balances the two strata; this tests exposure, not a proven cause.

## Decision table (50 missed objects; categories overlap)

| Category | Count | Percentage |

|---|---:|---:|

| LOW_CONFIDENCE | 30 | 60.0% |

| CLASS_CONFUSION | 18 | 36.0% |

| OCCLUSION_CANDIDATE | 0 | 0.0% |

| BLUR_CANDIDATE | 0 | 0.0% |

| LOW_LIGHT_CANDIDATE | 0 | 0.0% |

| SIDE_OR_BACK_VIEW_CANDIDATE | 0 | 0.0% |

| SMALL_OBJECT | 30 | 60.0% |

| CROWDED_SCENE | 34 | 68.0% |

| BACKGROUND_COMPLEXITY | 0 | 0.0% |

| ANNOTATION_REVIEW | 0 | 0.0% |

| UNKNOWN | 2 | 4.0% |

Visual category zeros mean UNASSIGNED, not absent. All 50 objects require human confirmation. Crowded means >=3 GT; multiple-object means >=2. Small includes tiny below 0.001 and small below 0.01 normalized area.

## TRAIN versus VALID failures

Counts below are object-weighted size/scene distributions; image composition is image-weighted. Failure-only fractions cannot establish a coverage gap; full VALID denominators are included to assess selection effects.

```json

{
  "train_distribution": {
    "images": 1158,
    "image_composition": {
      "with_helmet_only": 708,
      "without_helmet_only": 295,
      "both": 155
    },
    "objects": {
      "With Helmet": 2009,
      "Without Helmet": 1038
    },
    "without_helmet_sizes": {
      "tiny": 11,
      "small": 612,
      "medium": 415,
      "large": 0
    },
    "without_helmet_scene_objects": {
      "single": 115,
      "two": 239,
      "three_or_more": 684
    }
  },
  "validation_distribution": {
    "images": 127,
    "image_composition": {
      "with_helmet_only": 74,
      "without_helmet_only": 38,
      "both": 15
    },
    "objects": {
      "With Helmet": 185,
      "Without Helmet": 115
    },
    "without_helmet_sizes": {
      "tiny": 0,
      "small": 64,
      "medium": 51,
      "large": 0
    },
    "without_helmet_scene_objects": {
      "single": 20,
      "two": 20,
      "three_or_more": 75
    }
  },
  "sizes": {
    "medium": 20,
    "small": 30
  },
  "scene_objects": {
    "single": 4,
    "two": 12,
    "three_or_more": 34
  },
  "distribution_comparison": {
    "size": {
      "tiny": {
        "train_objects": 11,
        "train_percentage": 1.0597302504816957,
        "validation_objects": 0,
        "missed_objects": 0,
        "failure_percentage": 0.0,
        "validation_miss_rate": null
      },
      "small": {
        "train_objects": 612,
        "train_percentage": 58.959537572254334,
        "validation_objects": 64,
        "missed_objects": 30,
        "failure_percentage": 60.0,
        "validation_miss_rate": 0.46875
      },
      "medium": {
        "train_objects": 415,
        "train_percentage": 39.98073217726397,
        "validation_objects": 51,
        "missed_objects": 20,
        "failure_percentage": 40.0,
        "validation_miss_rate": 0.39215686274509803
      },
      "large": {
        "train_objects": 0,
        "train_percentage": 0.0,
        "validation_objects": 0,
        "missed_objects": 0,
        "failure_percentage": 0.0,
        "validation_miss_rate": null
      }
    },
    "scene": {
      "single": {
        "train_objects": 115,
        "train_percentage": 11.078998073217726,
        "validation_objects": 20,
        "missed_objects": 4,
        "failure_percentage": 8.0,
        "validation_miss_rate": 0.2
      },
      "two": {
        "train_objects": 239,
        "train_percentage": 23.02504816955684,
        "validation_objects": 20,
        "missed_objects": 12,
        "failure_percentage": 24.0,
        "validation_miss_rate": 0.6
      },
      "three_or_more": {
        "train_objects": 684,
        "train_percentage": 65.89595375722543,
        "validation_objects": 75,
        "missed_objects": 34,
        "failure_percentage": 68.0,
        "validation_miss_rate": 0.4533333333333333
      }
    }
  }
}

```

The distributions measure geometric and count coverage only. They cannot establish missing lighting, blur, occlusion or viewpoint coverage. Review the HTML before selecting appearance-specific augmentation.

Small (not tiny) objects are 59.0% of TRAIN Without Helmet objects and 60.0% of misses. Scenes with >=3 GT account for 65.9% of TRAIN Without Helmet objects and 68.0% of misses. These forms are already common in TRAIN; their presence among failures does not establish missing coverage. Small-object VALID miss rate is 46.9%; crowded-scene VALID miss rate is 45.3%. No new evidence isolates resolution as the bottleneck.

## Candidate experiments

### A. Targeted TRAIN augmentation

**evidence_for:** 30/50 misses have one-to-one low-confidence same-class candidates; 18/50 have wrong-class matches. TRAIN objects: With Helmet 2009, Without Helmet 1038.

**evidence_against:** No human-confirmed blur, lighting, occlusion or view-angle coverage gap. Generic extra augmentation may obscure useful cues.

**cost:** One controlled retraining plus augmentation audit

**expected_target_metric:** Without Helmet recall and mAP50

### B. Class-aware TRAIN image sampling

**evidence_for:** 450/1158 TRAIN images contain Without Helmet. 30/50 misses have one-to-one low-confidence same-class candidates; 18/50 have wrong-class matches. TRAIN objects: With Helmet 2009, Without Helmet 1038.

**evidence_against:** Object imbalance alone is not proof of causation. Mixed-class images also increase With Helmet exposure; repeated images can overfit.

**cost:** Sampler implementation, exposure audit and one baseline-sized training run

**expected_target_metric:** Without Helmet recall with precision and overall mAP50 safeguards

### C. More real Without Helmet TRAIN data

**evidence_for:** Additional independent examples could broaden coverage. 30/50 misses have one-to-one low-confidence same-class candidates; 18/50 have wrong-class matches. TRAIN objects: With Helmet 2009, Without Helmet 1038.

**evidence_against:** Specific semantic coverage deficits are unconfirmed; requires new data version and leakage/annotation checks.

**cost:** Collection, annotation, audit and retraining; highest data cost

**expected_target_metric:** Without Helmet recall and mAP50

### D. Higher resolution

**evidence_for:** Small/tiny missed boxes: {'medium': 20, 'small': 30}.

**evidence_against:** No tiny failures. Area association alone does not demonstrate insufficient pixel detail; no resolution ablation supports 640.

**cost:** Higher memory, training and inference latency

**expected_target_metric:** Small-object recall and localization AP

### E. Threshold adjustment

**evidence_for:** 30/50 misses have one-to-one low-confidence same-class candidates; 18/50 have wrong-class matches. TRAIN objects: With Helmet 2009, Without Helmet 1038.

**evidence_against:** Low-confidence candidates overlap categories and need rematching; lowering confidence may increase FP. It does not improve AP or demonstrate better training.

**cost:** Offline VALID precision/recall sweep; deployment threshold requires separate selection

**expected_target_metric:** Fixed-operating-point recall subject to precision constraint

### F. Larger model

**evidence_for:** Recall and localization leave room for improvement.

**evidence_against:** No evidence isolates capacity as the limiting factor; changes compute/latency substantially.

**cost:** Higher memory, training time and inference latency

**expected_target_metric:** Without Helmet mAP50 and recall

## Controlled plan

```yaml

plan_only: true
training_authorized: false
baseline_reference: A_baseline
primary_problem: Without Helmet under-detection with low-confidence and class-confusion
  evidence; semantic causes unresolved
primary_metric: Without Helmet Recall
baseline_recall: 0.5304347826086957
proposed_change:
  factor_group: TRAIN image sampling
  strategy: Balance probability mass of images containing Without Helmet and images
    without it
  positive_image_weight: 1.5733333333333333
  other_image_weight: 1.0
  epoch_draws: 1158
  replacement: true
  seed: 42
  dataset_edits: false
constants_from_baseline:
  model: D:\IOT\results\model_cache\yolo11n.pt
  imgsz: 416
  batch: 4
  workers: 0
  seed: 42
  epochs: 100
  patience: 20
additional_constants: Preserve exact baseline args, optimizer resolution, pretrained
  initialization, augmentations, split, epoch length, evaluator and thresholds; only
  sampler changes.
experiment_rationale: '30/50 misses have one-to-one low-confidence same-class candidates;
  18/50 have wrong-class matches. TRAIN objects: With Helmet 2009, Without Helmet
  1038. Image-presence weight 1.5733333333333333 balances the two strata; this tests
  exposure, not a proven cause.'
expected_observation: Fewer Without Helmet misses at the unchanged operating point,
  improved framework recall and mAP50; improvement is not guaranteed.
success_criteria:
- Compare framework Without Helmet recall against 0.5304 using identical evaluation
  settings; also report fixed-confidence 0.25 metrics separately.
- Require recall improvement with a positive lower bound of a paired 95% image-bootstrap
  difference interval; resample whole images to preserve object dependence. This conventional
  uncertainty criterion avoids a fabricated effect-size cutoff.
- 'Conservative precision safeguard: Without Helmet precision must not fall below
  baseline 0.7344789657; overall mAP50 must not fall below 0.7547054629. Report paired
  uncertainty; inconclusive evidence is not a PASS.'
- Report Without Helmet mAP50, overall recall, FP/FN counts, per-size and per-scene
  results; do not select a threshold to manufacture training gains.
- Treat one-seed results as provisional; training-run variability remains unmeasured.
  TEST stays locked through model selection.
higher_resolution_justified: false
test_status: LOCKED / NOT USED
ready_to_train: false
prerequisites:
- Human review of all pending cases; flag suspicious annotations without editing VALID.
- Implement and verify sampler, positive/negative exposure and unchanged epoch length
  in a future authorized training phase.
- Verify future training preserves the recorded AdamW parameter groups and all baseline
  settings except sampling.
recommendation: B. Class-aware TRAIN image sampling
resolved_optimizer_from_baseline:
  optimizer_class: AdamW
  optimizer_initial_parameter_groups:
  - lr: 0.001667
    betas:
    - 0.9
    - 0.999
    weight_decay: 0.0005
    param_group: weight
    eps: 1.0e-08
    amsgrad: false
    maximize: false
    foreach: null
    capturable: false
    differentiable: false
    fused: null
    decoupled_weight_decay: true
    initial_lr: 0.001667
  - lr: 0.001667
    betas:
    - 0.9
    - 0.999
    weight_decay: 0.0
    param_group: bn
    eps: 1.0e-08
    amsgrad: false
    maximize: false
    foreach: null
    capturable: false
    differentiable: false
    fused: null
    decoupled_weight_decay: true
    initial_lr: 0.001667
  - lr: 0.001667
    betas:
    - 0.9
    - 0.999
    weight_decay: 0.0
    param_group: bias
    eps: 1.0e-08
    amsgrad: false
    maximize: false
    foreach: null
    capturable: false
    differentiable: false
    fused: null
    decoupled_weight_decay: true
    initial_lr: 0.001667


```

Framework recall 0.5304 uses the framework-selected operating point. The 50 misses use confidence 0.25 and IoU 0.5; they are not interchangeable metrics.

TEST USED: NO. TEST STATUS: LOCKED. READY TO TRAIN: NO; plan and human review prerequisites remain. No training was performed.