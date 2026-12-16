# Cleaning policy — suggestions only

A. Raw dataset is immutable: original images, labels, data.yaml and Roboflow README files stay unchanged.
B. Never automatically change semantic labels or class IDs: 0 = With Helmet; 1 = Without Helmet.
C. Never automatically delete a box because it is tiny.
D. Never remove an image merely because its resolution differs from 416x416; no resize is proposed here.
E. Future exact-byte duplicates may be handled by an explicitly approved deterministic policy. The current audit found zero. Nothing is applied in Phase 3A.
F. Near duplicates always need human review before exclusion. pHash distance zero is not pixel identity.
G. Confirmed genuine cross-split leakage must be resolved before final baseline training.
H. If genuine leakage is confirmed, prefer KEEP VALID / EXCLUDE TRAIN for train-valid, KEEP TEST / EXCLUDE TRAIN for train-test, KEEP TEST / EXCLUDE VALID for valid-test. These are conditional suggestions only.
I. Do not rebalance by duplicating Without Helmet in cleaning.
J. Never change the test set based on model performance.
K. Same-source variants within train are not automatically leakage.
L. Validation/test diversity matters more than preserving near-identical variants.
M. Every future dataset change must have a manifest linking raw source, reviewed decision, action and resulting version.

## Human judgement

Confirm genuine leakage when evidence shows the same source/event, scene, near frame, person and composition, with only minor resize/brightness/crop/augmentation differences. Visual resemblance or similar people alone is not enough. For different scenes/people or independent frames/events choose KEEP_BOTH; if uncertain choose REVIEW_MORE.

## Workload and priorities

P0 BLOCKING: all cross-split candidate pairs. P1 HIGH: each tiny box. P2 MEDIUM: each unusual-resolution image. P3 INFORMATIONAL: a seed-42 sample of same-split source groups. P3 does not block baseline by itself. Evidence is merged by image and bounded review unit, not copied from all manual-evidence rows. P0 stays pair-based and P1 stays bbox-based to preserve distinct decisions.

P3 sample target is 40 groups (or all when fewer), selected round-robin across largest groups, lowest pHash distances, annotation differences and class-count differences. Empty strata are reported rather than invented. Numeric annotation signatures include class and box coordinates; a difference is not proof of an error.

## Decisions and future actions

Edit only review_decisions.csv: review_id, decision, notes. review_queue.csv decisions start PENDING and are template fields; the decision CSV is the authority. Stable IDs include image identity and annotation signatures. Rerunning preparation preserves existing decision values and notes; unknown/duplicate/invalid IDs cause failure rather than deleting human input.

P0: PENDING, KEEP_BOTH, KEEP_A_EXCLUDE_B, KEEP_B_EXCLUDE_A, REVIEW_MORE.
P1: PENDING, KEEP, CHECK_BBOX, REVIEW_MORE.
P2: PENDING, KEEP, REVIEW_MORE.
P3: PENDING, KEEP_ALL, REVIEW_MORE.

P1 suggestions are KEEP / CHECK_BBOX / CHECK_MISSING_CONTEXT; default CHECK_BBOX. P2 suggestion KEEP_IF_ANNOTATION_CORRECT. P3 suggestion KEEP_ALL.

The validator reports REVIEW_MORE separately; it remains unresolved for P0 and blocks readiness just like PENDING. Other priorities may remain pending, and their counts must stay visible. READY TO APPLY CLEANING is a review-completeness gate only, not an instruction or authorization to execute changes. No apply function is provided. Proposed actions always remain requires_human_approval=true, approved=false, applied=false in this phase, even after a decision is entered.

Group-valued CSV fields (members, images, distances, counts, classes) contain JSON. A P3 proposed-action target may contain pipe-separated member paths; it is informational, not an executable filesystem argument. HTML is read-only; click comparisons for full size. Rebuild it with prepare after queue changes, and use the validator for current decision state.
