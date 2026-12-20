# Docker Deployment

Ultron provides Docker images for both CPU-only and GPU-accelerated deployments, along with a Docker Compose configuration for the API server. Inference runs on any OpenAI-compatible endpoint you point the container at (vLLM, llama.cpp server, SGLang, a hosted gateway, ...).

## Quick Start

The container binds `0.0.0.0`, so an **API key is required** — the server
refuses to start on a non-loopback address without one. Set it first:

```bash
cd deploy/docker
cp .env.example .env
export OPENJARVIS_API_KEY="$(openssl rand -hex 32)"
```

Then start the API server with Docker Compose:

```bash
docker compose up -d
```

`docker compose` reads `OPENJARVIS_API_KEY` from `.env` (or your shell
environment) and fails fast if it is unset. Clients must then send
`Authorization: Bearer <key>` on `/v1/*` and `/api/*` requests.
Keep this key available in your shell, or save its value in `.env` for later
Compose invocations. The example uses OpenSSL to generate a random key.

This brings up one service:

| Service  | Port  | Description                        |
|----------|-------|------------------------------------|
| `ultron` | 8000  | Ultron API server              |

Point it at an inference endpoint with `OPENJARVIS_ENGINE_DEFAULT` /
`engine.<key>.host` in `config.toml` (see
[Custom Configuration](#custom-configuration)).

Verify the server is running:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status": "ok"}
```

## Docker Images

### CPU-Only Image (`Dockerfile`)

The default `Dockerfile` uses a multi-stage build based on `python:3.12-slim` to produce a minimal image.

**Build stages:**

1. **Builder stage** -- installs `uv` and the `openjarvis[server]` package (which includes FastAPI, uvicorn, and all server dependencies) from the project source.
2. **Runtime stage** -- copies only the installed Python packages and application code from the builder, keeping the final image small.

```dockerfile
FROM python:3.12-slim AS builder

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/

RUN pip install --no-cache-dir uv && \
    uv pip install --system ".[server]"

FROM python:3.12-slim

COPY --from=builder /usr/local /usr/local
COPY --from=builder /app /app
WORKDIR /app

EXPOSE 8000

ENTRYPOINT ["ultron"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
```

Build it manually from the repository root:

```bash
docker build -f deploy/docker/Dockerfile -t openjarvis:latest .
```

Run it standalone:

```bash
docker run -d -e OPENJARVIS_API_KEY -p 127.0.0.1:8000:8000 openjarvis:latest
```

### Running the built image with an inference server on the host

Use the `openjarvis:latest` image built above. Inference must already be
running somewhere reachable from the container — for example a llama.cpp
server or vLLM instance on the host, or a hosted OpenAI-compatible gateway.
On Linux, a server bound only to host loopback is not reachable via the
Docker host gateway; bind it to an address reachable from containers and
restrict access to trusted container traffic.

Set an API key and map each container to a different loopback host port:

```bash
export OPENJARVIS_API_KEY="$(openssl rand -hex 32)"

docker run -d --name openjarvis-8001 \
  -e OPENJARVIS_API_KEY \
  -e OPENJARVIS_ENGINE_DEFAULT=llamacpp \
  -e OPENJARVIS_LLAMACPP_HOST=http://host.docker.internal:8080 \
  -p 127.0.0.1:8001:8000 \
  --add-host host.docker.internal:host-gateway \
  openjarvis:latest serve --engine llamacpp --host 0.0.0.0 --port 8000

docker run -d --name openjarvis-8003 \
  -e OPENJARVIS_API_KEY \
  -e OPENJARVIS_ENGINE_DEFAULT=llamacpp \
  -e OPENJARVIS_LLAMACPP_HOST=http://host.docker.internal:8080 \
  -p 127.0.0.1:8003:8000 \
  --add-host host.docker.internal:host-gateway \
  openjarvis:latest serve --engine llamacpp --host 0.0.0.0 --port 8000
```

The API is available at `http://localhost:8001` and
`http://localhost:8003`. Keep the API key out of source control; the commands
read it from the shell environment.

### GPU Image (`Dockerfile.gpu`)

The GPU image is built on `nvidia/cuda:12.4.0-runtime-ubuntu22.04` and includes the CUDA 12.4 runtime libraries, enabling GPU-accelerated inference when paired with a GPU-capable engine like vLLM or SGLang.

```dockerfile
FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04 AS builder

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip python3-venv && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/

RUN pip install --no-cache-dir uv && \
    uv pip install --system ".[server]"

FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local /usr/local
COPY --from=builder /app /app
WORKDIR /app

EXPOSE 8000

ENTRYPOINT ["ultron"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
```

Build the GPU image:

```bash
docker build -f Dockerfile.gpu -t openjarvis:gpu .
```

Run with GPU access (requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
docker run -d --gpus all -p 8000:8000 openjarvis:gpu
```

!!! note "NVIDIA Container Toolkit required"
    The host machine must have the NVIDIA Container Toolkit installed for `--gpus` to work. See the [NVIDIA installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for setup instructions.

## Docker Compose Configuration

The `docker-compose.yml` defines the Ultron API server and expects an
OpenAI-compatible inference endpoint to be configured:

```yaml
services:
  ultron:
    build:
      context: ../..
      dockerfile: deploy/docker/Dockerfile
    ports:
      - "8000:8000"
    environment:
      - OPENJARVIS_ENGINE_DEFAULT=${OPENJARVIS_ENGINE_DEFAULT:-}
      - OPENJARVIS_API_KEY=${OPENJARVIS_API_KEY:?OPENJARVIS_API_KEY must be set (see deploy/docker/.env.example)}
    restart: unless-stopped
```

### Environment Variables

The `ultron` service is configured through environment variables:

| Variable                      | Description                                             | Default                    |
|-------------------------------|---------------------------------------------------------|----------------------------|
| `OPENJARVIS_API_KEY`          | Required API key (the container binds `0.0.0.0`)        | (required)                 |
| `OPENJARVIS_ENGINE_DEFAULT`   | Inference engine backend key to use                     | from `config.toml`         |

Per-engine host overrides live in `config.toml` under `[engine.<key>] host = "..."`.
The `docker-compose.gpu.nvidia.yml` override switches the build to
`Dockerfile.gpu` and reserves all NVIDIA GPUs for the container.

## Custom Configuration

### Mounting a Configuration File

To use a custom `config.toml`, mount it into the container at the expected path (`~/.openjarvis/config.toml`, which is `/root/.openjarvis/config.toml` in the container):

```yaml
services:
  ultron:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    volumes:
      - ./my-config.toml:/root/.openjarvis/config.toml:ro
    environment:
      - OPENJARVIS_ENGINE_DEFAULT=llamacpp
      - OPENJARVIS_API_KEY=${OPENJARVIS_API_KEY:?OPENJARVIS_API_KEY must be set}
    restart: unless-stopped
```

### Persisting Data

To persist telemetry data, memory databases, and trace records across container restarts, mount the entire Ultron data directory:

```yaml
services:
  ultron:
    # ... other config ...
    volumes:
      - openjarvis-data:/root/.openjarvis

volumes:
  openjarvis-data:
```

This preserves:

- `telemetry.db` -- inference call telemetry records
- `memory.db` -- the default SQLite memory backend
- `traces.db` -- interaction trace records
- `config.toml` -- user configuration

### Using the GPU Image with Compose

To use the GPU Dockerfile in your Compose setup, change the `dockerfile` field and add GPU resource reservations:

```yaml
services:
  ultron:
    build:
      context: .
      dockerfile: Dockerfile.gpu
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    environment:
      - OPENJARVIS_ENGINE_DEFAULT=llamacpp
      - OPENJARVIS_API_KEY=${OPENJARVIS_API_KEY:?OPENJARVIS_API_KEY must be set}
    restart: unless-stopped
```

## Health Check

The API server exposes a `GET /health` endpoint that checks whether the underlying inference engine is responsive:

```bash
curl http://localhost:8000/health
```

A healthy response returns HTTP 200:

```json
{"status": "ok"}
```

An unhealthy engine returns HTTP 503:

```json
{"detail": "Engine unhealthy"}
```

You can integrate this into your Docker Compose healthcheck:

```yaml
services:
  ultron:
    # ... other config ...
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 15s
```

## Building Custom Images

### Adding Extra Dependencies

To include additional engine backends (such as vLLM or ColBERT memory), modify the install command in the Dockerfile:

```dockerfile
RUN pip install --no-cache-dir uv && \
    uv pip install --system ".[server,inference-vllm,memory-colbert]"
```

### Overriding the Default Command

The entrypoint is `ultron` and the default command is `serve --host 0.0.0.0 --port 8000`. Override the command to change server options:

```bash
docker run -d -p 9000:9000 openjarvis:latest \
  serve --host 0.0.0.0 --port 9000 --engine llamacpp --model qwen3:8b
```

Or in Docker Compose:

```yaml
services:
  ultron:
    build: .
    command: ["serve", "--host", "0.0.0.0", "--port", "9000", "--model", "qwen3:8b"]
    ports:
      - "9000:9000"
```

### Available CLI Options for `ultron serve`

| Option               | Description                                         |
|----------------------|-----------------------------------------------------|
| `--host`             | Bind address (default: from config, typically `0.0.0.0`) |
| `--port`             | Port number (default: from config, typically `8000`)     |
| `-e` / `--engine`    | Engine backend (`llamacpp`, `vllm`, `sglang`, `mlx`, `lmstudio`) |
| `-m` / `--model`     | Default model name                                       |
| `-a` / `--agent`     | Agent for non-streaming requests (`simple`, `orchestrator`, `react`, `openhands`) |

## Serving Models

Ultron does not download or manage model weights. Start an OpenAI-compatible
inference server (for example `llama-server -m model.gguf --port 8080` or a
vLLM deployment) with at least one model loaded, point Ultron at it, then
verify the models are visible through the API:

```bash
curl -H "Authorization: Bearer $OPENJARVIS_API_KEY" http://localhost:8000/v1/models
```
