FROM node:24-bookworm-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.14-slim-bookworm
WORKDIR /app
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv .venv && source .venv/bin/activate \
    && python -m pip --version && python -m pip install --upgrade pip setuptools wheel
RUN source .venv/bin/activate && python -m pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip \
    source .venv/bin/activate && python -m pip install .
COPY --from=frontend /app/frontend/dist ./frontend/dist
COPY testing ./testing
COPY scripts/train_dashcam.py ./scripts/train_dashcam.py
RUN useradd -u 10001 -m driveforesight \
    && mkdir -p /app/runtime /app/data/raw /app/artifacts \
    && chown driveforesight /app/runtime /app/data/raw /app/artifacts
USER driveforesight
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "driveforesight.api:app", "--host", "0.0.0.0", "--ws-max-size", "2097152"]
