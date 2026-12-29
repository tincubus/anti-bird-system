# Tapo Smart Plug Behind a Deterrence Pulse Interface

The core detection and policy pipeline emits high-level **Deterrence Pulse** commands to an abstract actuator interface rather than talking directly to device protocols. Phase 1 implements a local-LAN TP-Link Tapo P100/P110 adapter via `python-kasa` that enforces mechanical-relay-safe minimum ON and OFF segment durations (≥ 3 seconds) and layered software fail-safes (startup `OFF`, hard max-ON timeout, and `finally` / `SIGINT` / `SIGTERM` `OFF`), keeping the boundary ready for a Phase 2 ESP32 actuator over local HTTP/MQTT and a dry-run recording actuator.

## Considered Options

- **Direct `python-kasa` calls inside the pipeline**: Rejected because it couples policy logic to smart-plug specifics, blocks Phase 2 ESP32 migration, and makes dry-run execution and deterministic testing harder.
- **Sub-second rapid relay pulsing**: Rejected because fast switching accelerates mechanical relay wear on Tapo smart plugs.
- **High-level Deterrence Pulse port with Tapo adapter in Phase 1**: Chosen for clean hardware substitution, safe relay longevity, and testable fail-safes.

## Consequences

- Every actuator implementation (Tapo, dry-run, future ESP32) conforms to the same **Deterrence Pulse** boundary (`startup_safe_off`, `fire`, `shutdown_off`).
- Tapo local-auth credentials are loaded exclusively from environment variables (with local `.env` support) and never stored in YAML configuration or logged in plain text.
