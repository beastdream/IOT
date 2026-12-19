# Implementation plan

1. Inspect artifacts, metadata, dependencies and hardware; record unresolved mapping.
2. Build validated configuration, capture and bounded scheduling with deterministic tests.
3. Implement metadata-aware ONNX/PyTorch strategies, NMS and coordinate restoration; run both real ONNX files.
4. Integrate person-only ByteTrack, configurable spatial matching, temporal voting and FSM; test temporal and overlap cases.
5. Persist evidence/events and per-destination outbox with restart recovery, bounded retries and independent network workers.
6. Expose real metrics, source management, benchmark, REST, WebSocket and MJPEG.
7. Build connected React dashboard and Windows scripts; verify build and API integration.
8. Add Supabase migration, optional MQTT/ESP32 support, operating documentation and honest verification status.

Semantic live monitoring requires an explicit verified class mapping and dataset box convention. External integration verification requires credentials and hardware. These do not prevent implementation or synthetic tests.
