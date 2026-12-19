#!/bin/sh
# Daily embeddings-model update check (scheduled 05:00 Europe/Moscow by the
# OpenCode automation "embeddings-model-update").
#
# Compares the Qwen3-Embedding-0.6B Q8_0 GGUF lfs hash upstream (HuggingFace
# tree API) with the blob cached in the embeddings container's named volume.
# Equal -> print "up-to-date" and exit 0 without touching anything.
# Different -> stop embeddings, drop the cached repo snapshot, recreate the
# container (it re-downloads into the same volume), wait for health.
#
# Usage: sh scripts/update_embeddings_model.sh [--check]
set -eu

export PATH=/home/node/rootfs/usr/bin:$PATH
AI_PROD=/mnt/media/docker-compose/ai-prod
REPO_ID="Qwen/Qwen3-Embedding-0.6B-GGUF"
FILE="Qwen3-Embedding-0.6B-Q8_0.gguf"
CACHE_DIR="/cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B-GGUF"
IMAGE="ghcr.io/ggml-org/llama.cpp:server-cuda"
VOLUME="ai-prod_embeddings-cache"

remote_oid=$(docker exec voice_gateway python3 -c '
import json
import urllib.request
url = "https://huggingface.co/api/models/Qwen/Qwen3-Embedding-0.6B-GGUF/tree/main"
for f in json.load(urllib.request.urlopen(url, timeout=30)):
    if f.get("path") == "Qwen3-Embedding-0.6B-Q8_0.gguf":
        print(f.get("lfs", {}).get("oid", ""))
')
local_oid=$(docker exec embeddings sh -c "readlink $CACHE_DIR/snapshots/*/$FILE" | sed 's|.*/||')

echo "embeddings update check: remote=$remote_oid local=$local_oid"
if [ -z "$remote_oid" ] || [ -z "$local_oid" ]; then
    echo "ERROR: could not determine remote or local hash" >&2
    exit 1
fi
if [ "$remote_oid" = "$local_oid" ]; then
    echo "up-to-date"
    exit 0
fi
if [ "${1:-}" = "--check" ]; then
    echo "update available (check-only, nothing done)"
    exit 0
fi

echo "updating embeddings model..."
cd "$AI_PROD"
docker compose stop embeddings
docker run --rm -v "$VOLUME:/cache" "$IMAGE" sh -c "rm -rf $CACHE_DIR"
docker compose up -d --force-recreate embeddings

i=0
while [ $i -lt 72 ]; do
    if docker exec voice_gateway python3 -c '
import urllib.request
import sys
try:
    r = urllib.request.urlopen("http://127.0.0.1:8093/health", timeout=5)
    sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
' 2>/dev/null; then
        echo "embeddings updated and healthy (oid $remote_oid)"
        exit 0
    fi
    i=$((i + 1))
    sleep 5
done
echo "ERROR: embeddings did not become healthy after update" >&2
exit 1
