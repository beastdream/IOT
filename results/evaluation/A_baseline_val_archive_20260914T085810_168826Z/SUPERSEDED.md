This run is superseded and must not be used for baseline conclusions.

It forced FP16 evaluation on the NVIDIA GTX 1650 and returned zero metrics.
The installed Ultralytics 8.4.128 checks explicitly disable AMP training on this
GPU family because reduced precision can produce zero-mAP or NaN results.
The Phase 4B wrapper was corrected to FP32 for both evaluation and inference.
Use the canonical ../A_baseline_val/ outputs from the subsequent FP32 run.
The original measurements and arguments here are retained for traceability;
no training artifacts or dataset files were changed.
