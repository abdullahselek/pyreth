# Pyreth Model Serving (HTTP, SSE & WebSockets)

Pyreth embeds a non-blocking **Drogon** reactor server (`PyrethServer`) decoupled from inference execution via Pyreth's lock-free `ThreadPool`, 64-byte aligned `MemoryPool` arenas, and `DynamicBatcher`.

## Quick Start: Standalone CLI (`pyreth-server`)

Build and launch the standalone server binary:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pyreth-server --parallel

./build/bin/pyreth-server \
  --model /path/to/model.onnx \
  --name my_model \
  --host 0.0.0.0 \
  --port 8080 \
  --batch-size 16 \
  --batch-delay-ms 5
```

### CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--model <path>` | *(required)* | Path to the `.onnx` model file |
| `--name <name>` | filename stem | Model identifier in `/v1/models/{name}/...` |
| `--host <addr>` | `0.0.0.0` | Bind address |
| `--port <port>` | `8080` | Listen port (`1..65535`) |
| `--io-threads <n>` | `hardware_concurrency / 2` | Drogon I/O event-loop threads |
| `--request-timeout-ms <ms>` | `30000` | Request execution timeout |
| `--batch-size <n>` | `1` | Enables `DynamicBatcher` when `> 1` |
| `--batch-delay-ms <ms>` | `5` | Max dynamic batching coalescing delay |
| `--cors` | `false` | Enable permissive CORS headers |

---

## Python API (`pyreth.server`)

```python
import pyreth
from pyreth.server import HttpServer, ServerConfig

session = pyreth.InferenceSession(
    "model.onnx", pyreth.SessionConfig(intra_op_num_threads=1)
)
config = ServerConfig(host="127.0.0.1", port=8080, io_threads=2, enable_cors=True)

with HttpServer(config) as server:
    server.register_model("my_model", session)
    server.start_async()
    print(f"Serving on port {server.port}")
```

`start_async()`, `start()`, and `stop()` release the Python GIL so Drogon event loops and `ThreadPool` / `DynamicBatcher` workers run concurrently with Python threads.

---

## Supported Endpoints

### Health & Discovery
- `GET /healthz` — Liveness & version JSON (`{"status":"ok","version":"..."}`)
- `GET /livez` — Readiness probe (`{"status":"alive"}`)
- `GET /v1/models` — List registered models
- `GET /v1/models/{model_name}` — Model input/output tensor metadata
- `GET /v1/models/{model_name}/metrics` — `DynamicBatcher` throughput & latency telemetry

### Inference
- `POST /v1/models/{model_name}/infer` (and `/v1/models/{model_name}/versions/{version}/infer`)
  - **KServe v2 JSON** (`Content-Type: application/json`)
  - **Zero-copy Raw Binary** (`Content-Type: application/octet-stream`, 64-byte `PYRT` header + aligned tensor bytes)
  - Optional header `X-Pyreth-Execution-Mode: sync | async | batch`

### Streaming
- **Server-Sent Events**: `GET` or `POST /v1/models/{model_name}/stream` (`text/event-stream`)
- **Full-Duplex WebSocket**: `ws://{host}:{port}/v1/models/{model_name}/ws` (accepts both KServe JSON text frames and 64-byte `PYRT` binary frames)

---

## C++ Custom Endpoints

See [01_webserver_custom_endpoint.cpp](../samples/cpp/01_webserver_custom_endpoint.cpp) for registering custom domain routes with `server.route("/api/v1/sentiment").method(...).preprocess(...).postprocess(...)`.
