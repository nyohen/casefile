# syntax=docker/dockerfile:1
# Built and run on Rancher Desktop (arm64) 2026-10-02: health endpoint and UI respond.

FROM node:20-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
# Behind a TLS-inspecting corporate proxy, pass its CA bundle as an optional secret (verification stays ON):
#   docker build --secret id=ca,src=/path/to/ca-bundle.pem -t casefile .
RUN --mount=type=secret,id=ca,required=false \
    sh -c 'if [ -f /run/secrets/ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/ca; fi; npm ci --no-audit --no-fund'
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    CASEFILE_DATA_DIR=/data CASEFILE_UI_DIR=/app/ui
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# [embeddings] = fastembed (ONNX) for real bge-small-en-v1.5; drop it for a smaller TF-IDF-only image
RUN pip install ".[embeddings]"
COPY --from=ui /ui/dist ./ui
# Optional: bake the embedding model into the image (needs network at build time).
ARG PREFETCH_MODEL=1
RUN if [ "$PREFETCH_MODEL" = "1" ]; then \
      python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/data/models')" \
      || echo "model prefetch failed; it will download at first use or fall back to TF-IDF"; \
    fi
RUN useradd -m casefile && mkdir -p /data && chown -R casefile /data
USER casefile
VOLUME /data
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')" || exit 1
# builds the synthetic ledger + risk model on first start (about 10 s), then serves API + UI
CMD ["python", "-m", "casefile.cli", "serve", "--host", "0.0.0.0", "--port", "8000", "--build-if-missing"]
