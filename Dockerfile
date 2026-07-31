# Concierge AI voice agent  -  Fly.io image.
# One image, two Fly process groups (see fly.toml):
#   web    -> agent-worker/web_server.py   static caller UI + /token, public :8080
#   worker -> agent-worker/agent_worker.py start   streaming agent, dials LiveKit Cloud
FROM python:3.12-slim

# System libs the wheels need at runtime:
#   libgomp1      - onnxruntime (Silero VAD) and ctranslate2 (faster-whisper)
#   libportaudio2 - sounddevice, imported at load by livekit-agents
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libportaudio2 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, for layer caching. The worker's requirements are the
# superset  -  livekit-agents plus the SDK plugins.
COPY agent-worker/requirements.txt ./agent-worker/requirements.txt
RUN pip install --no-cache-dir -r agent-worker/requirements.txt

# httpx is imported by the weather tool (always) and the live hotel-search path
# (SEARCH_BACKEND=serpapi), so it belongs in the image regardless of config.
RUN pip install --no-cache-dir httpx

# Application code. pipeline/ is the shared brain: prompt, tools, router,
# retrieval, and hotel search  -  imported by the worker, never duplicated.
COPY pipeline/ ./pipeline/
COPY knowledge/ ./knowledge/
COPY agent-worker/ ./agent-worker/

WORKDIR /app/agent-worker

# Pre-fetch the Silero VAD and turn-detector model files so the first real call
# is not slowed by a cold download. Non-fatal: they fetch lazily if this fails.
RUN python agent_worker.py download-files || true

ENV PORT=8080 \
    PYTHONUNBUFFERED=1 \
    SEARCH_BACKEND=mock

EXPOSE 8080

# fly.toml [processes] overrides this per group.
CMD ["python", "web_server.py"]
