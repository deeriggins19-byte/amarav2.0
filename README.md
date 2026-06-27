# Amara Live v2

This consolidated project combines the runnable Amara Live application with the
modular Amara OS v2 upgrade. Both APIs use the same provider configuration and
SQLite database while keeping their own conversation tables.

Amara Live provides:

- CLI chat
- Web chat UI
- FastAPI API server
- Persistent SQLite memory
- Installable PWA shell for supported desktop/mobile browsers
- Dialogue mode for owner/customer/shared replies
- Customer system setup intake with owner or purchase-based approval
- Emotional state endpoint
- Health endpoint
- Docker support
- Tests
- FieldOps integration notes

Amara keeps the uploaded emotional core:
- `EmotionType`
- `EmotionalState`
- `EmotionProcessor`
- `EmpathyEngine`
- `IntelligenceCore`
- `PersonalityCore`

## What's New

Recent release highlights:

- Added an original Amara studio portrait derived from the supplied reference, with no watermark or embedded branding.
- Added emotion-aware portrait motion for joy, calm, sadness, anger, curiosity, confusion, confidence, thinking, blinking, breathing, and voice-synced speaking.
- Added accessible emotion labels, intensity feedback, reduced-motion behavior, and automatic updates from the chat emotional context.
- Multi-domain expert mode in `main_enhanced.py` with routing/playbooks for electrical field ops, HVAC/mechanical, IT incidents, project operations, customer communications, and general problem solving.
- Stronger local fallback responses when model backends are unavailable, including expert area, recommended sequence, clarifying questions, and confidence.
- Updated provider/startup behavior for reliability (`LLM_PROVIDER` handling, OpenAI/Ollama wrapper improvements, and optional `RELOAD=true` hot reload mode).
- Full web UI redesign in `app.py` with a modern responsive layout, design-intelligence panel, and cleaner interaction flow.
- Added a human avatar for Amara with idle motion (breathing, blink, halo pulse) and speaking-state animations during response generation.
- Added a `Recent Conversation` panel backed by SQLite history (`/history/web`) and auto-refresh on send/state/reset actions.

## Changelog

### v1.1.0 (2026-06-25)

- Added multi-domain expert routing and playbooks in backend responses.
- Improved local fallback structure with expert area, steps, clarifying questions, and confidence.
- Updated provider/runtime behavior for more reliable startup and model selection.
- Redesigned web UI with modern responsive layout and stronger visual hierarchy.
- Added Amara human avatar, idle animations, and speaking-state animations.
- Added Recent Conversation panel sourced from SQLite-backed history endpoint.
- Added installable-device support via PWA manifest, service worker, and square app icons.
- Added customer-safe dialogue routing so Amara can answer you, the customer, or both audiences.
- Added customer system setup intake where customer/basic users only enter data, while purchase verification or owner approval controls customization.

### v1.0.0 (Initial)

- Initial Amara Live release with CLI chat, web chat UI, FastAPI server, health/state APIs, and persistent memory.
- Integrated emotional intelligence core (`EmotionType`, `EmotionalState`, `EmotionProcessor`, `EmpathyEngine`, `IntelligenceCore`, `PersonalityCore`).

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Then open:

```txt
http://localhost:8000
```

If you want auto-reload during development, set `RELOAD=true` before starting the app.

## CLI Mode

```bash
python main_enhanced.py
```

## API

Health:

```bash
curl http://localhost:8000/health
```

Chat:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Amara, help me troubleshoot a panelboard issue."}'
```

State:

```bash
curl http://localhost:8000/state
```

## Amara OS v2

The v2 expert router is mounted directly in the same FastAPI server:

- Widget: `http://localhost:8000/amara-os/widget`
- Health: `GET /amara-os/health`
- Expert modes: `GET /amara-os/modes`
- Chat: `POST /amara-os/chat`
- Save a user fact: `POST /amara-os/memory/fact`
- Read user facts: `GET /amara-os/memory/facts/{user_id}`

Example:

```bash
curl -X POST http://localhost:8000/amara-os/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Troubleshoot a breaker that keeps tripping.","user_id":"web","mode":"auto"}'
```

Amara OS v2 supports the existing `ollama`, `openai`, and `auto` provider
settings. If no provider is available, its expert router returns a safe local
fallback response and still records the conversation.

## Verification

Run the test suite from the project root:

```bash
python -m pytest -q
```

## Environment

Default local mode uses Ollama:

```env
LLM_PROVIDER=ollama
OLLAMA_URL=http://localhost:11434
LLM_MODEL=mistral
OLLAMA_NUM_PREDICT=48
OLLAMA_NUM_PREDICT_CAP=48
OLLAMA_NUM_CTX=768
```

For OpenAI:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

For a local Ollama backend, start the Ollama server separately before using chat.
Owner-only features use `AMARA_OWNER_PIN`. Set it in `.env` or the host
environment before launch. In production, prefer host environment variables over
committed `.env` values.

## Launch

Run the release checks:

```powershell
python -m py_compile app.py main_enhanced.py ollama.py
python -m pytest -q
```

Start production locally:

```powershell
./scripts/start_env.ps1 -Environment prod
```

Docker:

```powershell
docker compose up --build
```

The app exposes:

- App: `http://localhost:8000/`
- Health: `http://localhost:8000/health`
- PWA manifest: `http://localhost:8000/manifest.webmanifest`
- Service worker: `http://localhost:8000/service-worker.js`

To install Amara on phones/tablets outside this computer, serve the app from an
address the device can reach. For normal production install prompts, use HTTPS.
Localhost install is only for the machine running the server.

More launch notes: `docs/LAUNCH.md`.

## Environment Profiles

This repository includes three ready-to-use profile files:

- .env.dev
- .env.staging
- .env.prod

Use the startup scripts to select a profile and launch Amara consistently.

PowerShell (Windows):

```powershell
./scripts/start_env.ps1 -Environment dev
./scripts/start_env.ps1 -Environment staging
./scripts/start_env.ps1 -Environment prod
```

Bash (Linux/macOS):

```bash
./scripts/start_env.sh dev
./scripts/start_env.sh staging
./scripts/start_env.sh prod
```

Each script will:

- Ensure a virtual environment exists
- Install Python requirements
- Copy the selected profile to .env
- Run backend preflight checks:
  - If `LLM_PROVIDER=openai`, require a non-empty `OPENAI_API_KEY`
  - If `LLM_PROVIDER=ollama`, verify `OLLAMA_URL` is reachable (`/api/tags`)
- Start app.py with that profile

## FieldOps Role

Amara can become the FieldOps AI layer for:

- Technician troubleshooting
- Help desk support
- Customer update drafting
- Executive summaries
- Sales/support assistant
- Guided field workflow support
