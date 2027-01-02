# Embedded Zero-CDN Local Web UI

Embed the optional local web dashboard directly inside the main detection process using `aiohttp` (already a transitive runtime dependency via `python-kasa`) alongside a standalone offline UI mode, serving a self-contained zero-CDN HTML/CSS/vanilla-JS frontend with polling JPEG previews, Tailscale/reverse-proxy-compatible auth and relative routes, and writable **Zone Override** persistence.

## Considered Options

- **Separate live web daemon**: Rejected because opening a second RTSP connection hits Tapo C200 concurrent stream limits, and decoupling it from the pipeline prevents sharing live frame state and safe runtime controls.
- **FastAPI + Uvicorn or React/Vite SPA**: Rejected because they add extra runtime Python dependencies or a Node build toolchain when the dashboard only needs lightweight REST endpoints and a single canvas editor.
- **Continuous MJPEG streaming**: Rejected because continuous video increases idle CPU and Wi-Fi overhead on edge hosts (and roaming bandwidth over Tailscale), whereas on-demand and ~1 FPS JPEG polling is sufficient for zone alignment and monitoring.
- **Writing directly to base configuration**: Rejected because Docker and `systemd` deployments mount the base configuration read-only to prevent runtime corruption.

## Consequences

- Zero new runtime Python or Node dependencies are introduced, and zero external browser egress occurs (no external CDNs or web fonts).
- The server binds loopback-only by default with `.env`-backed Basic Auth required automatically on non-loopback binds (and configurable `auto | required | disabled` modes for `tailscale serve` or reverse proxies).
- Relative API paths and CSRF origin checks support safe access over loopback, local LAN, Tailscale Serve (including subpaths), and future TLS reverse proxies.
- **Zone Override** edits persist atomically in writable runtime storage and hot-reload live without mutating the read-only base configuration.
