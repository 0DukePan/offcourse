# syntax=docker/dockerfile:1

# ---------- Stage 1: build the React/Vite SPA ----------
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---------- Stage 2: Python runtime serving API + built SPA ----------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install --upgrade pip && pip install ".[web]"

COPY artifacts/models ./artifacts/models
COPY docs/validation.json ./docs/validation.json
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN useradd --create-home --uid 10001 offcourse \
    && mkdir -p /data \
    && chown -R offcourse:offcourse /app /data

USER offcourse
ENV OFFCOURSE_STATIC_DIR=/app/frontend/dist \
    OFFCOURSE_MODEL_DIR=/app/artifacts/models \
    OFFCOURSE_VALIDATION_FILE=/app/docs/validation.json \
    OFFCOURSE_DATA_DIR=/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=4s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["python", "-m", "offcourse", "serve", "--host", "0.0.0.0", "--port", "8000"]
