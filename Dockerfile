# 本番デプロイ用 マルチステージ Dockerfile（単一コンテナ・単一ポート）
# フロントエンド（React/Vite）とバックエンド（FastAPI + Ghostscript + RapidOCR）を1つのイメージに統合。

FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ghostscript \
    fonts-noto-cjk \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app/backend
COPY backend/pyproject.toml ./
RUN uv sync --no-dev --no-install-project
COPY backend/app ./app

# 初回起動を高速化するため、日本語 OCR モデル（9.3MB）をビルド時に事前キャッシュ
RUN uv run python -c "from app.ocr import get_default_ocr; get_default_ocr()"

# ビルド済みフロントエンドを配置（FastAPI が / で配信）
COPY --from=frontend-build /frontend/dist /app/frontend/dist

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uv run uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
