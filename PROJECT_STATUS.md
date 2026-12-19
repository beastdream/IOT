# SHSMS project status

Updated: 2026-11-30, Asia/Saigon.

## Video view controls

Replaced the one-way fullscreen button with a player component that toggles enter/exit fullscreen, tracks Escape via fullscreenchange, fills the available fullscreen height and preserves source aspect ratio. Added 50–400% zoom, fit/reset, bounded drag-to-pan, double-click fullscreen and keyboard shortcuts. Resizing/fullscreen updates the fit/pan bounds without replacing the MJPEG image or restarting monitoring. Fullscreen API rejection is shown in the player instead of becoming an unhandled promise. Nine frontend tests and the production build passed; native fullscreen interaction has not been browser-automated in this environment.

## Head overlay, playback throughput and live model selection

- Live Monitoring now selects O2M/O2O and Auto/CUDA/CPU directly. Controls are locked during monitoring; the previous backend closes before a different model loads. Running model and active provider are shown.
- Auto defaults to CUDA when available; actual node execution/fallback diagnostics remain visible. Explicit CPU remains supported.
- Head/status/color bounding boxes use real current-frame detections, including unmatched detections before person tracking/voting stabilizes. Linked head boxes are retained for evidence. No head box is fabricated when detection is absent.
- File playback defaults to bounded lossless FIFO, follows source PTS and ignores the live sampling cap. Slow inference slows playback instead of dropping frames. Real-time/latest and an explicit playback-drop setting retain latency-first behavior. A fractional scheduling bug that turned 30→20 FPS sampling into 15 FPS has been fixed, along with Windows timer oversleep accumulating playback drift.
- Preview downscales to a configurable 1280-pixel width, preserving full-resolution evidence. Sharpness scoring is rate-limited per track and bounded in resolution. Percentile aggregation no longer holds the inference metrics lock. Per-session metrics reset and separate AI drops, sampling skips and preview drops are exposed.
- Corrupted Vietnamese demo labels were replaced with UTF-8 React components.

Latest validation: **64 backend tests**, **4 frontend tests**, TypeScript/Vite production build and running-server HTTP/WebSocket/MJPEG/two-model verification passed. Graceful shutdown on the latest HTTP run: **0.42 s**.

Measured using the first **120 frames** of the user's `30sec` video (640×360, 29.970 FPS), in isolated playback sessions with network delivery disabled:

| Model / provider | Measured wall throughput | AI processed | Capture drops / sampling skips | Preview encoded / dropped |
|---|---:|---:|---:|---:|
| O2M / CPU | 8.85 FPS | 120/120 | 0 / 0 | 120 / 0 |
| O2M / Auto → CUDA | 29.71 FPS | 120/120 | 0 / 0 | 120 / 0 |
| O2O / Auto → CUDA | 29.68 FPS | 120/120 | 0 / 0 | 120 / 0 |

These are short real-video throughput checks, not accuracy evaluation or a guarantee for all videos/resolutions. Report: `benchmarks/demo-performance.json`; reproduce with `python scripts/verify_demo_performance.py --camera-name 30sec --frames 120`. Original operational records/outbox were not used for benchmark persistence. The local preview image is excluded from the source ZIP.

## Authentication polling correction

The dashboard now probes `GET /api/auth/session` without producing a 401 when signed out. Protected polling starts only after a valid session, stops on expiry/401, and uses serial requests rather than overlapping intervals. Signed-out status is SIGN IN REQUIRED rather than OFFLINE. Network failure retries the public probe; a missing backend token has a separate configuration message and manual recheck. Backend restart and browser reload are required to load this update.

Verified for this correction: 4 frontend polling regression tests, 10 API tests, and TypeScript/Vite production build passed. Existing `.env` and token were preserved.

## Local video demo picker

Added a reusable native file picker in Overview, Camera Management and Live Monitoring. Selecting a video uploads through the existing validated endpoint, selects the returned source, switches to Live Monitoring and defaults to source-paced playback. Start remains an explicit action. Current sessions must be stopped before choosing another file. MP4/AVI/MKV/MOV and the 1 GiB size limit are shown in the UI. TypeScript/Vite build and two existing upload validation/limit tests passed. Native file-dialog interaction has not been browser-automated.

Local vertical slice is implemented and verified using real ONNX artifacts plus explicitly synthetic test inputs. This is not an assertion of field accuracy or complete hardware/cloud acceptance.

## Phase results

| Phase | Files / modules | Implemented behavior | Verification / remaining boundary |
|---|---|---|---|
| 1 | ARCHITECTURE.md, IMPLEMENTATION_PLAN.md, core/config.py, models/classes.json | Artifact/dependency/hardware inspection; user-confirmed IDs; per-class scope configuration | Both ONNX metadata/shapes inspected. `correct` and color scopes remain unverified as requested. No original dataset or best.pt. |
| 2 | capture/manager.py, scheduler/buffer.py | Webcam/stream/file capture, reconnect, suspected-freeze detection, playback pacing, FIFO analysis, latest buffer, adaptive sampling, pause/stop | Deterministic capture, reconnect, high/low processing capacity, lossless, pacing and bounded-buffer tests pass. Real generated video works; physical camera not exercised. |
| 3 | inference/engine.py, scripts/inspect_models.py, export_models.py | ONNX O2M/O2O, letterbox, actual tensor validation, confidence floor, class-aware NMS, coordinate restoration; PyTorch strategy | Both real ONNX files run on CPU and CUDA. CUDA diagnostic profiles actual executed nodes. PyTorch/export pathway awaits absent trusted .pt. |
| 4 | tracking/manager.py, association/matching.py | Person-only ByteTrack, short occlusion recovery, FPS-based buffer, one-to-one Hungarian status matching, independent color matching, configurable head scope | ID continuity/reset, multiple people, single-box uniqueness, bent-head and UNKNOWN tests pass. IDF1/HOTA require ground truth. |
| 5 | temporal/voting.py, violations/fsm.py | Time-window confidence voting, per-status thresholds, pending/confirmed/active/resolved/lost, single event per episode, optional cooldown reminders | Correct/NONE/WRONG/UNKNOWN, gaps, reoffence, type changes, last-seen expiry and UUID reuse tested. Initial thresholds are not calibrated. |
| 6 | snapshots/manager.py, database/store.py, workers/runtime.py | Best candidate scoring, bounded image memory, original/annotated/crop/external files, durable SQLite/outbox, restart recovery, per-destination retry/dead-letter, revision-aware Supabase updates | Synthetic video creates one event, actual evidence files and no implicit simulation deliveries. Recovery, duplicate protection, privacy transforms, retention and concurrent-update tests pass. |
| 7 | metrics/monitor.py, workers/benchmark*.py | Real latency/resource statistics, EMA, percentiles, CSV, SHA256 reproducibility, warm-up, FIFO/latest/adaptive/tracking/voting ablations | Real O2M/O2O API benchmark runs. Unsupported accuracy/duplicate-alert metrics remain null. Benchmark does not send network alerts. |
| 8 | services/delivery.py, migrations/001_initial.sql | Supabase private evidence/upserts/signed URLs/retention, RLS migration, Telegram sendPhoto/sendMessage/rate-limit/retry/test, independent workers | Offline workers and secret redaction tested. No Supabase/Telegram credentials: actual delivery and SQL execution are unverified. Telegram command polling is optional future work, not enabled. |
| 9 | app/main.py | Validated authenticated REST, cookies, CORS/origin checks, upload bounds, WebSocket metrics/events/status, cancellable MJPEG | TestClient and running-server verification pass, including real model/video, built frontend HTTP, authenticated WebSocket and MJPEG. |
| 10 | frontend/src, package-lock.json | Eight connected dashboard views, source controls, evidence review, filters/pagination, real charts/CSV, benchmark ablations, settings, light/dark responsive UI | TypeScript and Vite production build pass. Browser visual/interaction automation unavailable, so visual QA is not claimed. |
| 11 | services/delivery.py, firmware/ | Optional MQTT, status/metrics topics, execution correlation ACK, heartbeat/offline, stale-event suppression, renewable TTL commands; ESP32 sample | ACK correlation, stale event, pending-event suppression and offline safety tests pass. No broker/ESP32 hardware run; firmware not compiled/flashed. |
| 12 | scripts/setup.ps1, run.ps1, test.ps1, package.py; README.md, docs/OPERATIONS.md | Windows setup/run/test, generated backend token, source/runtime separation, packaging and operating documentation | Installed-environment tests/build/HTTP/model checks pass. Fresh venv installer and firmware toolchain have not been run end-to-end. |

## Actual checks

- `python -m unittest discover -s backend/tests -q`: **57 tests passed**, latest run 7.279 seconds.
- `npm.cmd run build`: **passed**, TypeScript plus Vite 7.3.8, React 19, chart bundle split. No mock operating data.
- `python scripts/verify_models.py`: **passed**, both existing ONNX files on CPU/CUDA; 3 warm-up frames, 30 measured black frames per case. Also full-analysis processing of a generated 12-frame MJPG clip with the real ONNX backend.
- `python scripts/verify_application.py`: **passed**, production dashboard HTTP, token/cookie authorization, video upload, real ONNX session, MJPEG, authenticated WebSocket, two-model CUDA pipeline benchmark. Graceful server/worker shutdown measured **0.21 seconds** on that run.
- `python -m pip check`: reports one pre-existing unrelated environment issue: `roboflow 1.7.3` requires missing `opencv-python-headless`. SHSMS does not import Roboflow. No global packages were changed to resolve this unrelated project dependency.
- Installed FastAPI/Starlette TestClient warns that its httpx compatibility adapter is deprecated; tests still execute successfully. Invalid-video rejection intentionally produces the native decoder diagnostic `moov atom not found` in the isolated test process.

## Measured artifact smoke timings

Full `predict()` interval on 640×480 synthetic black images, fixed 640×640 model input. These are **not** field benchmarks, accuracy results or sustained performance guarantees.

| Model | Provider | P95 predict ms | Actual profiled CUDA node executions |
|---|---|---:|---:|
| best_o2m.onnx | CPU | 94.31 | N/A |
| best_o2o.onnx | CPU | 94.51 | N/A |
| best_o2m.onnx | CUDA | 12.95 | 274 |
| best_o2o.onnx | CUDA | 12.82 | 290 |

Detailed local artifacts: `benchmarks/model-verification.json` and `benchmarks/http-verification.json`. The HTTP pipeline smoke run uses 12 generated frames/model; its small sample is only an integration check. Ground-truth accuracy metrics remain N/A. Camera-to-application latency, external network latency and physical device latency are not fabricated.

## Remaining acceptance work

1. Inspect original annotations to verify `correct` and color bounding box scopes; tune matching for site poses and occlusion.
2. Evaluate a representative labeled video with real people, event intervals and track identities; measure NONE/WRONG recall and ID switches.
3. Configure Supabase/Telegram/MQTT secrets locally, execute the migration, and verify real failure/retry/retention behavior against those services.
4. Compile/flash ESP32 firmware and measure execution ACK, heartbeat and TTL behavior on the actual network.
5. Perform browser visual QA and camera-driver soak tests. Shared-user RBAC, organization policies and centralized Internet deployment are outside this local single-operator implementation.

Default port is **8001** because port 8000 was already occupied by another application. That existing process was left untouched. Verification servers are stopped after checks. Start with `powershell -ExecutionPolicy Bypass -File scripts/run.ps1` and open http://127.0.0.1:8001. `.env` has been generated locally with a random API token; it is not packaged or printed in logs.
