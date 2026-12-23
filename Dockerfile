# Stage 1: Build Vite + Tailwind Stitch frontend
FROM node:22-slim AS ui-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI backend + built frontend bundle on Hugging Face Spaces (port 7860)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HOME=/tmp/huggingface \
    FASTEMBED_CACHE_PATH=/tmp/fastembed \
    CITE10_DATA_DIR=/tmp/cite10_data \
    PORT=7860

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY config/ ./config/
COPY scraper.py ./
COPY --from=ui-builder /frontend/dist ./frontend/dist

RUN uv pip install --no-cache .

RUN mkdir -p /tmp/huggingface /tmp/fastembed /tmp/cite10_data && chmod -R 777 /tmp/huggingface /tmp/fastembed /tmp/cite10_data

EXPOSE 7860

CMD ["uvicorn", "cite10.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
