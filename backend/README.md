# TIGRIS CAM Backend (`$0/month` Tier)

FastAPI service providing:
1. **OTA Filter Vault** (`/v1/filters`, `/v1/filters/catalog`, `/v1/filters/{pack_id}/...`, `/v1/filters/{pack_id}/pack`) serving SHA-256 verified Hald8 3D-LUT packs (`5` seed packs + `saigon_dusk_400` OTA-only pack).
2. **Cloud VLM Director Gateway** (`POST /v1/director/analyze`) with:
   - Perceptual `64-bit dHash` bucketed LRU+TTL cache (`< 5 ms` near-duplicate hits),
   - Per-device/IP token bucket rate limiter (`HTTP 429` + `Retry-After`),
   - 3-state circuit breakers (`gemini-2.5-flash` -> `gemini-2.5-flash-lite` -> deterministic `on_device_fallback`).

---

## 1. Local Development (`Python 3.12` + `uv`)

```bash
cd backend
export PATH="/opt/homebrew/bin:$PATH"
uv sync --dev

# Run FastAPI server locally (no API key required; uses on_device_fallback)
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000

# Optional: enable live Gemini 2.5 Flash / Flash-Lite (Google AI Studio Free Key)
export GEMINI_API_KEY="your-free-ai-studio-key"
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Quality Gates & Automated Evals

```bash
cd backend
export PATH="/opt/homebrew/bin:$PATH"
uv run ruff check .
uv run pytest -q
uv run python -m evals.run_evals
```

### Android Device / Emulator Testing (`$0` Local Loopback)

- **Physical Android device via USB:**
  ```bash
  adb reverse tcp:8000 tcp:8000
  ```
  The `sbx` flavor points `FILTER_VAULT_BASE_URL` to `http://127.0.0.1:8000/v1`.
- **Android Emulator (`Pixel_10`):**
  Run `adb -s emulator-5554 reverse tcp:8000 tcp:8000` so `127.0.0.1:8000` inside the emulator routes straight to your Mac backend.

---

## 2. `$0/month` Zero-Credit-Card Deployments

### Option A: Hugging Face Spaces (Docker, `2 vCPU / 16 GB RAM` Free, No Card)

1. Create a new Space on Hugging Face with **SDK = Docker** (Public or Private).
2. Add a root `README.md` metadata header in the Space repo (or link repo) with `app_port: 7860` and `sdk: docker`.
3. Push the repo root (`shared-spec/` + `backend/`) and build with `backend/Dockerfile` (repo-root Docker build context).
4. Optional: Set `GEMINI_API_KEY` in Space **Variables & Secrets** using a Google AI Studio Free key (no billing card attached = hard `$0` ceiling; `429` automatically trips the circuit breaker to `on_device_fallback`).
5. Health check URL: `https://<your-space>.hf.space/health`.

### Option B: Render Free Tier / Google Cloud Run

Build from the **repository root** so both `shared-spec/` and `backend/` are included:

```bash
docker build -f backend/Dockerfile -t tigriscam-backend .
docker run --rm -p 7860:7860 -e PORT=7860 tigriscam-backend
```

- **Render Free Web Service:** Connect repository, set **Docker Build Context Directory** = `.` and **Dockerfile Path** = `backend/Dockerfile`. Render injects `PORT` automatically.
- **Cloud Run (Free Tier):** Deploy container listening on `${PORT:-7860}` with `--min-instances=0`.

---

## 3. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TIGRIS_SPEC_DIR` | `../shared-spec` | Path to `shared-spec/` (`poses/`, `seed-filters/`, `ota-filters/`) |
| `GEMINI_API_KEY` | *(unset)* | Google AI Studio free key; when unset, gateway uses `on_device_fallback` |
| `TIGRIS_PRIMARY_MODEL` | `gemini-2.5-flash` | Primary VLM model ID |
| `TIGRIS_SECONDARY_MODEL` | `gemini-2.5-flash-lite` | Secondary VLM model ID on primary failure/circuit open |
| `TIGRIS_RATE_LIMIT_BURST` | `10.0` | Token bucket burst per `device_id` / IP |
| `TIGRIS_RATE_LIMIT_REFILL_PER_SEC` | `0.5` | Token refill rate per second |
| `TIGRIS_CACHE_TTL_S` | `300.0` | Perceptual `dHash` cache TTL in seconds |
| `TIGRIS_CB_FAILURE_THRESHOLD` | `3` | Consecutive `429`/5xx/timeout errors before `OPEN` |
| `TIGRIS_CB_COOLDOWN_S` | `30.0` | Cooldown seconds before `HALF_OPEN` probe |
| `PORT` | `7860` | Listening HTTP port in Docker |
