# python:3.12-slim
FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/app/src
WORKDIR /app

# /models held the downloaded model before it was part of the image; the compose files still
# mount a volume there, for a rollback to such an image.
RUN useradd --create-home --uid 10001 app && mkdir -p /models && chown app:app /models

# Every dependency, CPU-only torch included, pinned with its hash (deploy/lock.sh). The
# project itself is not installed: it runs from /app/src, so no unpinned build backend runs.
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock

# The embedding model, at the revision search/embeddings.py pins, so that the image digest
# describes what runs. The last command loads it as the containers will, without the network.
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-small
ARG EMBEDDING_REVISION=614241f622f53c4eeff9890bdc4f31cfecc418b3
ENV HF_HOME=/opt/models
RUN python -c "import sys; from sentence_transformers import SentenceTransformer as S; \
      S(sys.argv[1], revision=sys.argv[2])" "$EMBEDDING_MODEL" "$EMBEDDING_REVISION" \
    && rm -rf /opt/models/xet && chmod -R a+rX /opt/models
ENV HF_HUB_OFFLINE=1
RUN python -c "import sys; from sentence_transformers import SentenceTransformer as S; \
      S(sys.argv[1], revision=sys.argv[2])" "$EMBEDDING_MODEL" "$EMBEDDING_REVISION"

COPY src ./src
COPY config ./config
COPY alembic.ini ./
COPY alembic ./alembic

USER app

CMD ["uvicorn", "jobmatcher.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--limit-concurrency", "100", "--no-access-log", "--timeout-graceful-shutdown", "50"]
