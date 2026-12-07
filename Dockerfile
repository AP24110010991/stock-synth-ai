# ---------- 1) build the React website ----------
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- 2) Python backend + AI models ----------
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 STOCKSYNTH_ROOT=/app
WORKDIR /app
# CPU-only PyTorch (much smaller than the default GPU build)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt
COPY . .
COPY --from=web /web/dist frontend/dist
# Hugging Face Spaces runs the container as user 1000; it must be able to write data/ and outputs/
RUN useradd -m -u 1000 user && mkdir -p data outputs models && chown -R user:user /app
USER user
WORKDIR /app/backend
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
