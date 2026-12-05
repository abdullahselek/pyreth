# Using Pyreth with the Model Server

Pyreth includes an embedded, non-blocking **Drogon** HTTP, Server-Sent Events (SSE), and WebSocket server (`pyreth.server` in Python, `PyrethServer` in C++). Network I/O runs on Drogon event loops while inference executes on Pyreth's lock-free `ThreadPool`, 64-byte aligned `MemoryPool` arenas, and `DynamicBatcher`.

For a concise endpoint overview, see also [webserver.md](webserver.md).

---

## 1. Python Server API (`pyreth.server`)

### Basic Serving

You can configure `HttpServer` either with a `ServerConfig` object or directly via keyword arguments, and use it as a context manager so `stop()` is called automatically on exit:

```python
import pyreth
from pyreth.server import HttpServer, ServerConfig

session = pyreth.InferenceSession(
    "model.onnx",
    pyreth.SessionConfig(intra_op_num_threads=1),
)

config = ServerConfig(
    host="127.0.0.1",
    port=8080,  # Use 0 for an OS-assigned ephemeral port
    io_threads=2,
    request_timeout_ms=30000,
    max_payload_size=64 * 1024 * 1024,
    enable_cors=True,
)

with HttpServer(config) as server:
    server.register_model("my_model", session, version="1")
    server.start_async()
    print(f"Serving on http://{server.host}:{server.port}")
    # Keep your application alive while serving...
```

Or pass configuration directly to `HttpServer`:

```python
with HttpServer(host="0.0.0.0", port=8080, io_threads=2, enable_cors=True) as server:
    server.register_model("my_model", session)
    server.start()  # Blocks until server.stop() is called
```

> **GIL Behavior:** `start()`, `start_async()`, and `stop()` release the Python GIL so Drogon's event loops and Pyreth's C++ inference workers run concurrently without blocking Python threads.

---

### Pairing with `DynamicBatcher`

To coalesce concurrent requests into dynamic batches, create a `DynamicBatcher` for your `InferenceSession` and register both under the same model name:

```python
from pyreth import DynamicBatcher, DynamicBatcherConfig, InferenceSession, SessionConfig
from pyreth.server import HttpServer, ServerConfig

session = InferenceSession("model.onnx", SessionConfig(intra_op_num_threads=1))
batcher = DynamicBatcher(
    session,
    DynamicBatcherConfig(max_batch_size=16, max_batch_delay_ms=5),
)

with HttpServer(ServerConfig(host="127.0.0.1", port=8080)) as server:
    server.register_model("my_model", session)
    server.register_batcher("my_model", batcher)
    server.start_async()
```

See [samples/06_webserver_serving.py](../samples/06_webserver_serving.py) for a complete runnable example.

---

### `ServerConfig` Reference

| Field | Type | Default | Description |
|---|---|---|---|
| `host` | `str` | `"0.0.0.0"` | Bind IP address |
| `port` | `int` | `8080` | Listen port (`0..65535`; `0` picks an ephemeral port) |
| `io_threads` | `int \| None` | `max(1, cpu_count // 2)` | Number of Drogon I/O event-loop threads (`> 0`) |
| `request_timeout_ms` | `int` | `30000` | Request timeout in milliseconds (`>= 0`) |
| `max_payload_size` | `int` | `64 * 1024 * 1024` | Maximum request body size in bytes (`> 0`) |
| `enable_cors` | `bool` | `False` | Enable permissive CORS headers |

`ServerConfig` also exposes `is_valid` (`bool`) and `validate()`.

---

### `HttpServer` & `ModelRegistry` Reference

`HttpServer` methods and properties:
- `register_model(name: str, session: InferenceSession, version: str = "1") -> None`
- `register_batcher(name: str, batcher: DynamicBatcher) -> None`
- `unregister_model(name: str) -> None`
- `unregister_batcher(name: str) -> None`
- `has_model(name: str) -> bool`
- `start_async(port: int | None = None) -> None` — starts background Drogon event loops (optionally overriding `port` before starting)
- `start() -> None` — starts the server and blocks until `stop()` is called
- `stop() -> None` — stops the server and joins I/O and worker threads
- Properties: `is_running`, `port`, `host`, `config`, `model_registry`

`server.model_registry` returns a `ModelRegistry` with `has_model(name)`, `list_models()` (returning `ModelEntry` objects with `name`, `version`, `state`), `model_count()`, and `clear()`.

---

## 2. Standalone CLI (`pyreth-server`)

When building from source with CMake (`SKBUILD` off), Pyreth builds the standalone `pyreth-server` binary:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pyreth-server --parallel

./build/bin/pyreth-server \
  --model /path/to/model.onnx \
  --name my_model \
  --host 0.0.0.0 \
  --port 8080 \
  --batch-size 16 \
  --batch-delay-ms 5 \
  --cors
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

## 3. Endpoints & Protocols

### Health, Discovery & Metrics

- `GET /healthz` — Liveness and version JSON (`{"status":"ok","version":"..."}`)
- `GET /livez` — Readiness probe (`{"status":"alive"}`)
- `GET /v1/models` — List registered models
- `GET /v1/models/{model_name}` — Model input/output tensor metadata
- `GET /v1/models/{model_name}/metrics` — `DynamicBatcher` throughput and latency telemetry

### Inference (`POST`)

- `POST /v1/models/{model_name}/infer`
- `POST /v1/models/{model_name}/versions/{version}/infer`

Optional execution mode header:
- `X-Pyreth-Execution-Mode`: `sync`, `async`, or `batch` (also accepts `dynamic_batching`).

#### KServe v2 JSON (`Content-Type: application/json`)

```python
import json
import urllib.request
import numpy as np

sample = np.array([[1.0, -0.5, 0.25, 2.0]], dtype=np.float32)
payload = {
    "inputs": [
        {
            "name": "input",
            "shape": list(sample.shape),
            "datatype": "FP32",
            "data": sample.flatten().tolist(),
        }
    ]
}

req = urllib.request.Request(
    "http://127.0.0.1:8080/v1/models/my_model/infer",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=5) as resp:
    result = json.loads(resp.read().decode("utf-8"))
```

#### Zero-Copy Raw Binary (`Content-Type: application/octet-stream`)

For low-latency binary payloads, send a 64-byte `PYRT` header followed by contiguous tensor bytes:

| Offset | Size | Type | Field | Description |
|---|---|---|---|---|
| `0..3` | 4 | `uint32` | `magic` | `0x50595254` (`"PYRT"`) |
| `4` | 1 | `uint8` | `dtype` | `DataType` enum value (`Float32 = 0`, `Float16 = 1`, etc.) |
| `5` | 1 | `uint8` | `ndim` | Number of dimensions (`1 <= ndim <= 4`) |
| `6..7` | 2 | `uint16` | `reserved` | Zero-padded |
| `8..39` | 32 | `int64[4]` | `dims` | Tensor shape dimensions |
| `40..63` | 24 | `uint8[24]` | `padding` | Zero-padded to 64 bytes |
| `64..` | — | bytes | `data` | Contiguous raw tensor buffer |

### Streaming (SSE & WebSockets)

- **Server-Sent Events**: `GET` or `POST /v1/models/{model_name}/stream` (`text/event-stream`)
- **Full-Duplex WebSocket**: `ws://{host}:{port}/v1/models/{model_name}/ws` (accepts KServe v2 JSON text frames and 64-byte `PYRT` binary frames)

---

## 4. C++ Server & Custom Endpoints

In C++, link against `PyrethServer` and `EngineCore` to embed `pyreth::server::HttpServer` directly or register custom domain routes with preprocessing and postprocessing hooks:

```cpp
server.route("/api/v1/custom")
    .method(drogon::Post)
    .preprocess(...)
    .postprocess(...);
```

See [samples/cpp/01_webserver_custom_endpoint.cpp](../samples/cpp/01_webserver_custom_endpoint.cpp) for a full C++ example.
