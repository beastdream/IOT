# Experiment B readiness

CLASS-AWARE SAMPLING STILL JUSTIFIED: REVIEW_REQUIRED

Human review: 50/50; pending: 0.

## evidence_for_sampling

Automatic LOW_CONFIDENCE: 30/50; CLASS_CONFUSION: 18/50 (overlap). TRAIN: {"images": 1158, "image_composition": {"with_helmet_only": 708, "without_helmet_only": 295, "both": 155}, "objects": {"With Helmet": 2009, "Without Helmet": 1038}, "without_helmet_sizes": {"tiny": 11, "small": 612, "medium": 415, "large": 0}, "without_helmet_scene_objects": {"single": 115, "two": 239, "three_or_more": 684}}.

These observations support testing exposure as a hypothesis; they do not establish its cause.

## evidence_against_sampling

Repeated images may overfit; mixed-class images increase both classes. Geometry and scene-count evidence cannot establish semantic causes. Sampling cannot restore occluded or blurred information.

Human evidence (counts overlap): {"OCCLUSION": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "BLUR": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "LOW_LIGHT": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "SIDE_VIEW": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "BACK_VIEW": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "CROWDED": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "BACKGROUND_COMPLEX": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "ANNOTATION_OK": {"count": 49, "percentage_of_reviewed": 98.0, "percentage_of_total": 98.0}, "ANNOTATION_SUSPICIOUS": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}, "OTHER": {"count": 1, "percentage_of_reviewed": 2.0, "percentage_of_total": 2.0}, "UNKNOWN": {"count": 0, "percentage_of_reviewed": 0.0, "percentage_of_total": 0.0}}

Human occlusion, blur, lighting and viewpoint findings should guide a separate augmentation or data-coverage proposal. UNKNOWN entries complete review but leave the causal decision unresolved.

Conservative decision rule: any occlusion, blur, low-light or OTHER finding requires a human comparison of sampling versus targeted alternatives; automatic evidence and class imbalance alone cannot settle that tradeoff.

## annotation_quality_concerns

0 suspicious annotations. Any suspicious annotation blocks endorsement pending adjudication; labels remain frozen.

## alternative_experiments

Targeted TRAIN augmentation after visual confirmation; more independent TRAIN examples; a separate VALID threshold analysis with precision safeguards. No higher-resolution B: tiny failures=0; imgsz=416.

## success_metrics

Primary: Without Helmet recall > baseline 0.5304 with positive lower bound of a paired 95% image-bootstrap improvement interval. Conservative safeguards: Without Helmet precision >=0.7345 and overall mAP50 >=0.7547. Report Without Helmet mAP50 (baseline 0.6411) and overall recall (0.6814). Inconclusive evidence is not success. Keep evaluation settings fixed; never derive criteria from TEST.

READY TO TRAIN EXPERIMENT B: NO. This phase authorizes planning only. Custom loader integration and baseline optimizer-group equivalence must be verified before a future authorized training phase.

TEST USED: NO. TEST remains locked.
