# Phase 4H predefined operating-budget analysis

**OPERATING BUDGET ANALYSIS: PASS. VALIDATION / EXPLORATORY.**

127 VALID images. TEST USED: NO. TEST STATUS: LOCKED / NOT USED. A remains reference; B is not promoted. No inference, training, weight edits, dataset edits, calibration transformations, or production confidence changes.

## Policy definition before evaluation

**EXPLORATORY VALIDATION BUDGETS**. No external deployment limits were supplied. The three round-number scenarios and decision/tie rules were saved before Phase 4H result evaluation. Earlier Phase 4G findings were known, so this is not an independent preregistration or held-out assessment. Limits were not adjusted after observing outcomes.

| policy | minimum_without_helmet_precision | maximum_without_helmet_fp_per_image | maximum_overall_fp_per_image |
| --- | --- | --- | --- |
| STRICT | 0.900000 | 0.050000 | 0.200000 |
| BALANCED | 0.750000 | 0.150000 | 0.400000 |
| RECALL_ORIENTED | 0.600000 | 0.350000 | 0.750000 |

**STRICT:** High precision and low target and total alert burden.

**BALANCED:** Intermediate precision and alert burden for a descriptive middle scenario.

**RECALL_ORIENTED:** Allow more false alerts and lower precision while retaining explicit cost caps.

The canonical config is `configs/evaluation/operating_policy.yaml`; an identical copy is [operating_policy.yaml](operating_policy.yaml). Its SHA256 and freeze timestamp are recorded in [reproducibility.json](reproducibility.json). No mode is a production policy.

All three constraints are inclusive and must hold simultaneously. Maximize Without Helmet recall among feasible saved thresholds. Ties choose higher target precision, lower overall FP, lower target FP, then higher confidence. An empty feasible set is NO_FEASIBLE_OPERATING_POINT; limits are never weakened. Zero target detections are excluded because target precision is undefined (the saved sweep represents it as zero).

Decision rule fixed in advance: compare independently optimized points only if both realized target FP and overall FP differ by at most one detection (1/127 = 0.007874 FP/image). Prefer strictly higher target recall only without lower target precision. Otherwise NO_CLEAR_ADVANTAGE. One feasible model wins on feasibility; neither yields NO_FEASIBLE_POINT. Shared upper limits alone do not establish equal realized cost.

## Policy optima and decisions

### STRICT

| model | status | threshold | wh_TP | wh_FP | wh_FN | wh_precision | wh_recall | wh_F1 | wh_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | FEASIBLE | 0.636885 | 24 | 2 | 91 | 0.923077 | 0.208696 | 0.340426 | 0.015748 |
| B | FEASIBLE | 0.589507 | 20 | 2 | 95 | 0.909091 | 0.173913 | 0.291971 | 0.015748 |

| model | with_precision | with_recall | with_F1 | overall_TP | overall_FP | overall_FN | overall_precision | overall_recall | overall_F1 | overall_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.879433 | 0.670270 | 0.760736 | 148 | 19 | 152 | 0.886228 | 0.493333 | 0.633833 | 0.149606 |
| B | 0.860759 | 0.735135 | 0.793003 | 156 | 24 | 144 | 0.866667 | 0.520000 | 0.650000 | 0.188976 |

| model | historical_recovered | historical_wrong_class | historical_still_missed | class_confusion_count | without_helmet_class_confusion_count |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 11 | 39 | 13 | 11 |
| B | 0 | 9 | 41 | 13 | 12 |

Decision: **NO_CLEAR_ADVANTAGE**. Independent optima satisfy same-cost tolerance: **False**. Feasible threshold counts: {'A': 271, 'B': 135}.

Matched-cost comparison: **MATCHED_PAIR**; decision for the illustrative pair: **A_PREFERRED**.

| model | threshold | wh_precision | wh_recall | wh_FP | wh_fp_per_image | overall_FP | overall_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.659007 | 0.909091 | 0.173913 | 2 | 0.015748 | 17 | 0.133858 |
| B | 0.649722 | 0.909091 | 0.086957 | 1 | 0.007874 | 16 | 0.125984 |

Matched pairs use only points satisfying that policy and within one FP on BOTH costs. Selection maximizes the smaller recall, then larger recall, then minimizes combined overall/target FPs; final ties use higher A/B thresholds. It illustrates matched realized costs and does not replace each model's independent policy optimum.

Across distinct feasible detection-count states, all comparable-pair decision counts: {'A_PREFERRED': 806, 'B_PREFERRED_UNDER_THIS_BUDGET': 0, 'NO_CLEAR_ADVANTAGE': 40}. These counts are not statistical votes; pairs are correlated and may include dominated points. Complete pair summary: [same_cost_comparisons.json](same_cost_comparisons.json).

### BALANCED

| model | status | threshold | wh_TP | wh_FP | wh_FN | wh_precision | wh_recall | wh_F1 | wh_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | FEASIBLE | 0.376049 | 51 | 17 | 64 | 0.750000 | 0.443478 | 0.557377 | 0.133858 |
| B | FEASIBLE | 0.406864 | 39 | 7 | 76 | 0.847826 | 0.339130 | 0.484472 | 0.055118 |

| model | with_precision | with_recall | with_F1 | overall_TP | overall_FP | overall_FN | overall_precision | overall_recall | overall_F1 | overall_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.824859 | 0.789189 | 0.806630 | 197 | 48 | 103 | 0.804082 | 0.656667 | 0.722936 | 0.377953 |
| B | 0.789474 | 0.810811 | 0.800000 | 189 | 47 | 111 | 0.800847 | 0.630000 | 0.705224 | 0.370079 |

| model | historical_recovered | historical_wrong_class | historical_still_missed | class_confusion_count | without_helmet_class_confusion_count |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 16 | 34 | 19 | 16 |
| B | 5 | 14 | 31 | 22 | 20 |

Decision: **NO_CLEAR_ADVANTAGE**. Independent optima satisfy same-cost tolerance: **False**. Feasible threshold counts: {'A': 450, 'B': 307}.

Matched-cost comparison: **MATCHED_PAIR**; decision for the illustrative pair: **A_PREFERRED**.

| model | threshold | wh_precision | wh_recall | wh_FP | wh_fp_per_image | overall_FP | overall_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.465545 | 0.869565 | 0.347826 | 6 | 0.047244 | 33 | 0.259843 |
| B | 0.493949 | 0.864865 | 0.278261 | 5 | 0.039370 | 34 | 0.267717 |

Matched pairs use only points satisfying that policy and within one FP on BOTH costs. Selection maximizes the smaller recall, then larger recall, then minimizes combined overall/target FPs; final ties use higher A/B thresholds. It illustrates matched realized costs and does not replace each model's independent policy optimum.

Across distinct feasible detection-count states, all comparable-pair decision counts: {'A_PREFERRED': 951, 'B_PREFERRED_UNDER_THIS_BUDGET': 0, 'NO_CLEAR_ADVANTAGE': 44}. These counts are not statistical votes; pairs are correlated and may include dominated points. Complete pair summary: [same_cost_comparisons.json](same_cost_comparisons.json).

### RECALL_ORIENTED

| model | status | threshold | wh_TP | wh_FP | wh_FN | wh_precision | wh_recall | wh_F1 | wh_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | FEASIBLE | 0.214873 | 67 | 39 | 48 | 0.632075 | 0.582609 | 0.606335 | 0.307087 |
| B | FEASIBLE | 0.220761 | 48 | 16 | 67 | 0.750000 | 0.417391 | 0.536313 | 0.125984 |

| model | with_precision | with_recall | with_F1 | overall_TP | overall_FP | overall_FN | overall_precision | overall_recall | overall_F1 | overall_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.740385 | 0.832432 | 0.783715 | 221 | 93 | 79 | 0.703822 | 0.736667 | 0.719870 | 0.732283 |
| B | 0.688889 | 0.837838 | 0.756098 | 203 | 86 | 97 | 0.702422 | 0.676667 | 0.689304 | 0.677165 |

| model | historical_recovered | historical_wrong_class | historical_still_missed | class_confusion_count | without_helmet_class_confusion_count |
| --- | --- | --- | --- | --- | --- |
| A | 2 | 18 | 30 | 21 | 18 |
| B | 7 | 14 | 29 | 22 | 20 |

Decision: **NO_CLEAR_ADVANTAGE**. Independent optima satisfy same-cost tolerance: **False**. Feasible threshold counts: {'A': 591, 'B': 468}.

Matched-cost comparison: **MATCHED_PAIR**; decision for the illustrative pair: **A_PREFERRED**.

| model | threshold | wh_precision | wh_recall | wh_FP | wh_fp_per_image | overall_FP | overall_fp_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.465545 | 0.869565 | 0.347826 | 6 | 0.047244 | 33 | 0.259843 |
| B | 0.493949 | 0.864865 | 0.278261 | 5 | 0.039370 | 34 | 0.267717 |

Matched pairs use only points satisfying that policy and within one FP on BOTH costs. Selection maximizes the smaller recall, then larger recall, then minimizes combined overall/target FPs; final ties use higher A/B thresholds. It illustrates matched realized costs and does not replace each model's independent policy optimum.

Across distinct feasible detection-count states, all comparable-pair decision counts: {'A_PREFERRED': 951, 'B_PREFERRED_UNDER_THIS_BUDGET': 0, 'NO_CLEAR_ADVANTAGE': 44}. These counts are not statistical votes; pairs are correlated and may include dominated points. Complete pair summary: [same_cost_comparisons.json](same_cost_comparisons.json).

Historical counts refer exclusively to the original 50 GT identities; recovered + wrong class + still missed = 50. Class-confusion count covers all GT at the selected point; Without Helmet confusion covers all target GT, not just the historical misses. A confusion contributes one GT-class FN and one predicted-class FP. Full exact thresholds and metrics: [policy_results.csv](policy_results.csv) / [policy_results.json](policy_results.json). Rounded thresholds above are display only.

## Constrained Pareto analysis

A point dominates another only if its target recall and precision are both at least as high and its overall FP/image at most as high, with at least one strict improvement. No weighted/scalar score is used. Filter separately for each model after applying each policy. ALL_TESTED is an additional unconstrained reference within the saved sweep, not a fourth policy.

Identical objective vectors count once; the highest tested threshold represents that vector. `equivalent_threshold_count` records the number of feasible thresholds represented. Counts therefore measure distinct objective vectors, not confidence-grid density.

| policy | A | B |
| --- | --- | --- |
| STRICT | 11 | 9 |
| BALANCED | 29 | 23 |
| RECALL_ORIENTED | 41 | 32 |
| ALL_TESTED | 52 | 48 |

[All non-dominated points](pareto_operating_points.csv). These within-model frontiers do not by themselves establish cross-model superiority.

## Calibration observation and ranking

A best target F1 confidence is 0.262514174 (approximately 0.263); B is 0.065855876 (approximately 0.066). B exhibits a different score distribution / confidence-calibration behavior. Raw confidence values across models must not be treated as directly calibrated probabilities. No formal calibration metric was evaluated, so no claim about calibration quality is made. No temperature scaling or other calibration change was performed.

| scope | metric | A | B | delta |
| --- | --- | --- | --- | --- |
| Overall | mAP50 | 0.754705 | 0.740965 | -0.013740 |
| Overall | mAP50-95 | 0.396175 | 0.388903 | -0.007272 |
| With Helmet | mAP50 | 0.868301 | 0.851038 | -0.017263 |
| With Helmet | mAP50-95 | 0.485136 | 0.480163 | -0.004973 |
| Without Helmet | mAP50 | 0.641110 | 0.630893 | -0.010217 |
| Without Helmet | mAP50-95 | 0.307214 | 0.297642 | -0.009572 |

AP is inherited from Phase 4F. B's lower overall and Without Helmet AP remains a ranking concern; isolated recall gains or lower thresholds do not justify replacing A.

## Remaining failure mechanism and Experiment C gate

| model | no_correct_class_proposal | wrong_class_overlap |
| --- | --- | --- |
| A | 20 | 13 |
| B | 30 | 22 |

For each target GT, inspect every saved post-NMS prediction down to the original 0.001 floor. The first column counts objects with no correct-class box at IoU >=0.5; the second is the subset having at least one wrong-class overlap. Each GT is counted once. These are proposal-level failure indicators, not the one-to-one confusion counts in the policy tables. [Object-level evidence](remaining_failure_evidence.json) preserves identities.

Changing confidence within the saved detections cannot recover objects lacking any overlapping correct-class proposal. This is stronger than failure at one selected threshold, but it does not prove TRAIN coverage insufficiency or the cause of error. Predictions below 0.001, pre-NMS proposals, and different inference settings are outside the evidence.

**RECOMMENDED NEXT ACTION: EXPERIMENT_C_DESIGN. READY FOR EXPERIMENT C DESIGN: YES.**

**Primary remaining problem:** persistent target misses, including wrong-class overlaps, that cannot be recovered by choosing a confidence threshold in the frozen inference output.

**Exactly one proposed intervention: hard-example TRAIN sampling.** Define difficulty from A's errors on TRAIN only using out-of-fold or another leakage-aware TRAIN-only procedure, then change only the sampling distribution from A's uniform sampling to error-weighted sampling. Keep architecture, resolution (416), augmentation, optimizer, epochs/early-stopping policy and other settings fixed. This is an error-driven intervention, not another generic class multiplier. Establish TRAIN evidence and freeze the rule before executing at most one controlled C experiment; no TRAIN analysis or training was performed in this phase.

The observed VALID failures justify designing a targeted experiment; they do not prove this sampling intervention will work. Never add VALID images to TRAIN or derive sampling weights from VALID object identities. No resolution increase or second intervention is proposed.

## Validation overuse warning

**VALIDATION OVERUSE WARNING: YES.** The same 127-image validation set has been used for multiple exploratory analyses. Further hyperparameter search risks validation overfitting. After this phase either freeze a candidate configuration or run at most one clearly motivated Experiment C before final TEST evaluation. Do not keep searching budgets or training variants to obtain a favorable validation result. This phase does not authorize unlocking TEST; final TEST evaluation remains a separate later action.

## Reproducibility and completion

Reuses all 1,005 saved Phase 4G thresholds and corresponding class/overall metrics. Saved metric arithmetic, full paired coverage and denominators are verified. Selected-point counts are recomputed from saved predictions using the unchanged matching policy to verify them; this is not model inference. Frozen checkpoint hashes, training artifacts, VALID image/label hashes and historical miss identities are verified by the existing preflight. Every protected input is hashed before and after this phase. TEST files are never enumerated, opened or hashed.

Run `.venv/Scripts/python.exe scripts/analyze_operating_budgets.py` into a new/empty output directory; existing results are protected from overwrite. Tests: `.venv/Scripts/python.exe -m pytest tests/test_operating_budget.py -q`. Reproducibility metadata includes hashes for the policy, input artifacts and analysis code.

B CONSISTENTLY BETTER UNDER CONTROLLED COST: NO. A REMAINS REFERENCE: YES. TEST STATUS: LOCKED. Experiment C trained: NO.
