# SHSMS architecture

Windows-first, local FastAPI service with React/TypeScript dashboard. Only one monitoring or benchmark engine owns an inference backend at a time. Existing model files are preserved.

## Verified repository evidence

- Initially only `models/best_o2m.onnx` and `models/best_o2o.onnx` existed. No dataset, checkpoint or application code.
- Both are YOLO26s exports from Ultralytics 8.4.223. Installed Ultralytics: 8.4.153, Python 3.13.11.
- O2M: `[1,13,8400]`, end2end=False. O2O: `[1,300,6]`, end2end=True.
- Both contain numeric class names 0–8. Semantic class mapping MUST be provided explicitly; no guessed mapping is shipped.
- The user subsequently confirmed the mapping now recorded in `models/classes.json`, and requested HEAD_REGION with per-class scope configuration. `correct` and color scopes remain provisional.
- NVIDIA RTX 4060 laptop, 8 GB VRAM. Provider availability does not establish successful CUDA execution.

## Data flow

Capture thread → bounded scheduler → inference thread → person-only ByteTrack → spatial association → time-window voting → violation FSM → bounded persistence worker → SQLite events/outbox → independent delivery workers.

The capture worker timestamps reception with a monotonic clock and records media timestamps separately. Playback is paced by media time; full analysis uses backpressure without intentional frame loss. Real-time uses latest frames. MJPEG encoding and event snapshot encoding execute outside inference. API/WebSocket readers consume bounded state snapshots.

## Boundaries and safety

`core`: validated settings and runtime paths. `inference`: interchangeable ONNX/PyTorch engines. `capture` and `scheduler`: source lifecycle and bounded queues. `tracking`, `association`, `temporal`, `violations`: isolated decision logic. `database`: transactional local persistence and recoverable delivery state. `services`: optional outbound adapters. `workers`: orchestration. `api`: control, queries, streaming.

Track keys are camera/session/track. Missing helmet evidence is UNKNOWN. A single detection cannot confirm an event. Invalid or missing frames break pending confirmation. File sessions default to SIMULATION; outbound delivery is suppressed unless explicitly enabled. Benchmark results never enter live event statistics. Secrets remain backend environment variables. Control and evidence routes require the configured API token. Loopback binding is the default.

## Evidence and limitations

Application latency starts at local frame reception, not at camera exposure. Telegram response is API acceptance, not human receipt. MQTT execution requires correlated device ACK. Unavailable measurements are null. Accuracy and tracking quality require labeled ground truth. Association box convention is an explicit required configuration because dataset annotations are absent.

## References

- https://docs.ultralytics.com/guides/end2end-detection/
- https://docs.ultralytics.com/integrations/onnx/
- Installed BYTETracker constructor/update inspected directly before integration.
