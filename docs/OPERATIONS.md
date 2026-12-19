# Operation and recovery

## Lifecycle

Only one source or benchmark owns the inference backend. Stop closes the bounded queue, wakes paused workers, joins capture/inference, and releases the model. The event encoder/persistence worker drains pending work during shutdown. Delivery workers have bounded HTTP/MQTT timeouts. Never force-delete SQLite WAL files while running.

A network source read failure transitions to DISCONNECTED and reconnects with delay. Repeated identical reduced-resolution frame hashes produce SUSPECTED_FROZEN, not proof of disconnection. Such frames do not confirm violations. A perfectly static scene can trigger this heuristic; evaluate it for the intended camera.

Full analysis uses media timestamps and a bounded FIFO. File playback now also defaults to FIFO but is paced by source PTS; slow inference creates backpressure and slows playback without dropping frames. Its source cadence is not capped by the live target_fps setting. `playback_drop_frames=true` explicitly enables the previous latest/sampling playback policy. Latest real-time mode drops backlog, and file input in that mode is still source-paced. Intentional target-FPS sampling increments skipped_frames; queue replacement increments dropped_frames. Capture and inference counters are distinct. Pause preserves playback pacing and breaks temporal continuity when the receive gap is too long.

The live model/provider controls persist validated settings before Start. Auto prefers CUDA when registered, with actual execution diagnostics and CPU fallback warnings. Only one inference backend is loaded. Current-frame head/color/status detections render independently of track confirmation; body track labels show stabilized status. Preview encoding is capped at preview_max_width and has independent encoded/drop counters; this cap does not resize the stored original evidence. Displaying a head box never creates an independent person Track ID.

## Alert semantics

UNKNOWN never means safe. One confirmed NONE/WRONG episode creates one event UUID. Switching violation type ends the old event and starts confirmation for the new type. CORRECT resolves it. A significant evidence gap ends the old episode at its last observation, without inventing violation duration during camera downtime. Lost/ended sessions close at the last observed media/live timestamp. Optional reminders reuse the original UUID.

Snapshots are selected from bounded per-track candidates; sharpness, size, association and detector confidence affect ranking. Candidate memory is capped at 128 MiB and 32 tracks. There is no deliberate wait after confirmation. Original, annotated and optional person crops remain local; only the external version is sent to cloud/Telegram.

## Outbox

SQLite event/outbox insertion is transactional and deduplicated by event UUID. Each destination is claimed independently. Interrupted PROCESSING rows recover as RETRYING. Retry backoff doubles up to one hour and terminates at eight attempts. Manual retry applies only to failed/retrying/dead-letter destinations. Telegram delivery is at-least-once with possible duplicates after ambiguous failures. Supabase uses primary-key upsert. Revision checks requeue Supabase updates if an event changes while an upload is in progress.

Simulation is checked both when enqueuing delivery and when sending. Changing a flag does not retroactively enqueue old simulation events. Explicit Telegram test notification is independent of simulation; its button is labeled accordingly.

## Retention

A separate retention worker runs once per minute. Pending/failed/dead-letter deliveries prevent evidence deletion. If an event was sent to Supabase, private Storage objects are deleted through the Storage API and violation metadata is deleted before local evidence. If Supabase is disabled/unavailable, the evidence is retained and deletion is retried later. Session/camera/model configuration records are retained. Local retention never recursively deletes a computed path; evidence paths are checked under data/evidence.

Disk usage warnings are recorded above 95%. A local write failure stops monitoring with LOCAL_PERSISTENCE_FAILED; do not continue operation without restoring storage. Already confirmed evidence cannot be guaranteed after physical disk failure.

## MQTT

Historical queued events are published as telemetry, not physical commands. Commands expire after five seconds and are not retained. Heartbeats become offline after 15 seconds. Broker publish acknowledgement is measured separately from execution acknowledgement. Periodic monitor status renews current commands; green requires connected live monitoring with observed CORRECT people. Empty/unknown/offline views do not turn green.

ESP32 must synchronize NTP time; otherwise it rejects commands. Configure a local NTP server in isolated networks. Firmware GPIO writes are acknowledged after application. This does not measure actual lamp/buzzer electrical response; additional sensor feedback would be needed.

## Benchmark and interpretation

Each model initializes once, runs warm-up, then each configured variant begins from the same source video. FIFO processes all frames in the selected prefix without playback pacing. Latest uses source PTS pacing and bounded backlog. These policies intentionally trade coverage for latency. Reports retain file hashes and configuration. Wall-clock throughput includes orchestration/resource sampling; compute FPS is based on measured processing intervals. Application latency also includes queue age. Network calls, evidence encoding and external alert latencies are excluded from benchmark because no outbound alerts are sent.

Per-frame model latency is not event recall. Suitable detection annotations, track identities and violation time intervals are required to measure precision/recall/mAP, IDF1/HOTA, event recall and duplicate alert rate. These remain null without ground truth. Initial thresholds are tunable hypotheses, not calibrated safety guarantees.

## Deployment boundary

This is a single-machine operator application. API token authorization grants local admin capability. It is not a tenant-aware authentication system. For centralized deployment, add TLS, per-user authorization, organization RLS policies, stream URL encryption and broker ACLs. Secrets remain in backend .env; restrict filesystem access to .env, data and uploads.

The browser UI is built and served by FastAPI. No hosted Sites deployment is created because camera/ONNX/SQLite execution is explicitly local. Browser rendering has not been visually verified in this environment; HTTP bundle delivery, typed production build, REST/WebSocket and MJPEG are verified separately.
