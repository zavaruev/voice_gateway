FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libopus0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY silero_vad.onnx .
# Glob, not a hand-kept module list (13.12.2026 wave 3.4): the explicit
# list drifted twice in this project's history (vosk_wake.py missing on
# 05.10.2026, voice_mcp.py missing from the CI staging list on 18.11).
# The services' Dockerfiles already use COPY *.py for the same reason.
COPY *.py ./
# Whole config/ instead of individual files: the runtime caches
# (config/chat_id_cache.json) are gitignored, so a fresh clone has no such
# files and a per-file COPY fails the build. Both loaders tolerate a missing
# file (load_speaker_names/load_chat_id_cache swallow the error), and this
# also ships the default wake head computer_20260706_130638.onnx, which used
# to be available only through the compose bind mount. .dockerignore keeps
# the vosk models and the .bak_* wake backups out of the context.
COPY config/ ./config/
COPY templates/ ./templates/
EXPOSE 18792

CMD ["python", "-u", "main.py"]
