# anti-bird-system

Local, privacy-first computer vision service that watches a fixed outdoor RTSP camera (e.g., TP-Link Tapo C200 `stream2`) and drives a local-LAN TP-Link Tapo smart plug (P100/P110) behind strict safety rules.

## Overview & Architecture

- **Local LAN only, zero cloud egress**: All frame ingest, inference, logging, and deterrence stay on your home network.
- **ONNX-only CPU runtime** ([ADR-0001](docs/adr/0001-onnx-only-edge-runtime.md)): Uses CPU-only `onnxruntime` with zero `torch` or `ultralytics` runtime dependencies; supports `linux/amd64` and `linux/arm64`.
- **Motion gate + periodic heartbeat**: Pixel-difference gating runs inside the **Protected Zone** polygon and falls back to a periodic heartbeat (default `10s`) so motionless perched or nesting birds are still detected.
- **Policy & Safety Veto**: Enforces **Active Window** quiet hours, sliding-window **Confirmed Presence**, cooldowns, hourly activation caps, and full-frame **Safety Veto** (`person`, `cat`, `dog` anywhere in frame).
- **Relay-safe Tapo actuator** ([ADR-0002](docs/adr/0002-tapo-plug-behind-pulse-interface.md)): Emits randomized **Deterrence Pulse** segments (`>= 3.0s` ON/OFF) with startup `OFF`, hard max-ON timeout, and `SIGINT`/`SIGTERM` `OFF` fail-safes.
- **Local observability**: Rotating JSONL event logs plus opt-in annotated JPEG snapshots automatically pruned by age and disk budget.
- **Secrets outside YAML**: RTSP and Tapo credentials are read strictly from environment variables / `.env`.

## Quickstart

1. **Install dependencies** (requires Python 3.12+ and `uv`):
   ```bash
   uv sync --locked --no-dev
   ```
2. **Create config and secrets** (never commit `.env`):
   ```bash
   cp config.example.yaml config.yaml
   cp .env.example .env
   chmod 600 .env
   ```
   Edit `config.yaml` with your camera/plug RFC 1918 LAN IPs, paths, and model path (`yolo11n.onnx`), and edit `.env` with your RTSP and Tapo credentials.
3. **Verify the Protected Zone polygon** on a live frame:
   ```bash
   uv run anti-bird snapshot --config config.yaml --env-file .env --output zone_check.png
   ```
4. **Verify Tapo smart plug connectivity** with a single relay-safe pulse:
   ```bash
   uv run anti-bird test-deterrent --config config.yaml --env-file .env
   ```
5. **Observe safely without activating the plug**:
   ```bash
   uv run anti-bird run --config config.yaml --env-file .env --dry-run
   ```
6. **Replay recorded media offline** (video file, image, or image directory):
   ```bash
   uv run anti-bird replay ./samples --config config.yaml
   ```
   Add `--no-veto` to `run` or `replay` when temporarily testing without full-frame **Safety Veto** suppression.
7. **Run live**:
   ```bash
   uv run anti-bird run --config config.yaml --env-file .env
   ```

## Docker Deployment (CPU-Only Linux: `amd64` / `arm64`)

1. **Build the image**:
   ```bash
   docker build -t anti-bird-system:latest .
   ```
2. **Prepare host directories** (container runs as non-root `uid:gid 1000:1000`):
   ```bash
   mkdir -p ./config ./models ./data/logs ./data/snapshots
   cp config.example.yaml ./config/config.yaml
   cp .env.example ./config/.env
   chmod 600 ./config/.env
   chown -R 1000:1000 ./data
   ```
3. **Run the live service**:
   ```bash
   docker run -d --name anti-bird --restart unless-stopped \
     --network host \
     --env-file ./config/.env \
     -v "$(pwd)/config:/config:ro" \
     -v "$(pwd)/models:/models:ro" \
     -v "$(pwd)/data/logs:/data/logs" \
     -v "$(pwd)/data/snapshots:/data/snapshots" \
     anti-bird-system:latest
   ```
   `--network host` is recommended on Linux so local-LAN Tapo smart plug discovery (`python-kasa`) works directly on your LAN subnet. Pass `run --config /config/config.yaml --dry-run` to validate safely first, or `replay /media --config /config/config.yaml` with `-v /path/to/media:/media:ro` for offline replay.

## `systemd` Deployment

A hardened unit template is provided at [`deploy/systemd/anti-bird.service`](deploy/systemd/anti-bird.service).

```bash
sudo useradd --system --home-dir /var/lib/anti-bird --create-home --shell /usr/sbin/nologin anti-bird
sudo mkdir -p /etc/anti-bird /opt/anti-bird/models /var/lib/anti-bird/logs /var/lib/anti-bird/snapshots
# Install the package into /opt/anti-bird/.venv (e.g., clone repo there and run `uv sync --locked --no-dev`)
sudo cp config.example.yaml /etc/anti-bird/config.yaml
sudo cp .env.example /etc/anti-bird/.env
sudo chown root:anti-bird /etc/anti-bird/config.yaml
sudo chmod 640 /etc/anti-bird/config.yaml
sudo chown root:root /etc/anti-bird/.env
sudo chmod 600 /etc/anti-bird/.env
sudo chown -R anti-bird:anti-bird /var/lib/anti-bird
sudo cp deploy/systemd/anti-bird.service /etc/systemd/system/anti-bird.service
sudo systemctl daemon-reload
sudo systemctl enable --now anti-bird.service
```

Update `detector.model_path`, `observability.log_path`, and `observability.snapshots.directory` in `/etc/anti-bird/config.yaml` to `/opt/anti-bird/models/...` and `/var/lib/anti-bird/...`. Stopping or restarting the service sends `SIGTERM`, which triggers the Tapo `OFF` fail-safe before exit (`TimeoutStopSec=15`). Follow logs with `journalctl -u anti-bird -f`.

## Model Swapping (COCO YOLOv11n & Custom DGX Spark Models)

Default mappings in [`config.example.yaml`](config.example.yaml) match pretrained COCO YOLOv11n (`14: bird`, `0: person`, `15: cat`, `16: dog`). To swap in a custom YOLO-format `.onnx` model exported from a separate GPU host (such as a DGX Spark), place the `.onnx` file in `/models` (or `/opt/anti-bird/models`) and update `detector.model_path`, `detector.bird_class_ids`, and `detector.veto_class_ids` in `config.yaml` — no code changes required. Keep veto classes (`person`, `cat`, `dog`) in any custom model to retain **Safety Veto** protection.

## Agent Configuration & Installed Skills

Configured with a lean **Core + Spec Flow** subset of [mattpocock/skills](https://github.com/mattpocock/skills) (pinned in [`skills-lock.json`](skills-lock.json)) under `.agents/skills/`:

- **User-invoked (7):** `setup-matt-pocock-skills`, `grill-with-docs`, `to-spec`, `to-tickets`, `implement`, `handoff`, `retro`
- **Model-invoked (7):** `grilling`, `domain-modeling`, `codebase-design`, `writing-for-agents`, `tdd`, `diagnosing-bugs`, `code-review`
- **Steering docs:** [`AGENTS.md`](AGENTS.md) (lean entry point), [`GLOSSARY.md`](GLOSSARY.md), [`docs/adr/`](docs/adr/), [`docs/agents/issue-tracker.md`](docs/agents/issue-tracker.md), [`docs/agents/domain.md`](docs/agents/domain.md)
