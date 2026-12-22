# syntax=docker/dockerfile:1
# CPU image by default; --build-arg RUNTIME=gpu adds ONNX Runtime with CUDA (run with --gpus all).
FROM node:24-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
ARG RUNTIME=cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Ho_Chi_Minh SHSMS_DATA_DIR=/data YOLO_CONFIG_DIR=/tmp/ultralytics MALLOC_ARENA_MAX=2 \
    SHSMS_DEFAULT_SETTINGS='{"provider":"auto"}'
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 tzdata && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt /tmp/requirements.txt
# PyPI's Linux torch bundles several GB of CUDA. Only the tracker imports torch, so the CPU build is enough.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && if [ "$RUNTIME" = cpu ]; then sed -i 's/^onnxruntime-gpu.*/onnxruntime>=1.22,<2/; /^nvidia-ml-py/d' /tmp/requirements.txt; fi \
 && pip install -r /tmp/requirements.txt
COPY backend/ backend/
COPY models/ models/
COPY --from=frontend /src/dist frontend/dist
RUN useradd --create-home app && mkdir /data /tmp/ultralytics && chown app /data /tmp/ultralytics
USER app
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import os,urllib.request as r;r.urlopen('http://127.0.0.1:'+os.getenv('PORT','8001')+'/api/health',timeout=4)"
# Proxy headers let the app see the public https origin behind Render's proxy.
CMD ["sh","-c","exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8001} --proxy-headers --forwarded-allow-ips '*'"]
