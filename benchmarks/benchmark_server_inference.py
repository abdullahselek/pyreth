"""End-to-End Server + AI Inference Benchmark Suite for Pyreth.

Combines `pyreth.server.HttpServer` (Drogon HTTP/WebSocket) with Pyreth's AI
inference engine (`InferenceSession` + `DynamicBatcher`) to measure end-to-end
serving throughput (req/s, samples/s) and latency (P50, P90, P99 in ms) across:
  1. HTTP KServe v2 JSON (`application/json`) in `sync`, `async`, and `batch` modes
  2. HTTP Binary `PYRT` Zero-Copy (`application/octet-stream`) in `sync`, `async`, and `batch` modes
  3. Full-Duplex WebSocket (`ws://.../v1/models/{name}/ws`) with JSON & Binary `PYRT` frames

Supports both a self-contained 2-Layer MLP model (default, zero network downloads)
and HuggingFace ONNX models (`image_classification`, `regression`, `small_llm`).

Usage:
    uv run python benchmarks/benchmark_server_inference.py
    uv run python benchmarks/benchmark_server_inference.py --model-type mlp --concurrency 1,4,8 --requests 200
"""

import argparse
import base64
import http.client
import json
import platform
import socket
import struct
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyreth
from pyreth import (
    DynamicBatcher,
    DynamicBatcherConfig,
    InferenceSession,
    SessionConfig,
)
from pyreth.server import HttpServer, ServerConfig

_BENCHMARKS_DIR = str(Path(__file__).resolve().parent)
if _BENCHMARKS_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARKS_DIR)

from benchmark_serving import build_serving_mlp_onnx_bytes
from common import (
    compute_percentiles_us,
    compute_recommended_arena_block_size,
    create_default_session,
)

PYRT_MAGIC = 0x50595254  # "PYRT"
PYRT_HEADER_SIZE = 64
_DTYPE_TO_PYRT_CODE: dict[np.dtype, int] = {
    np.dtype(np.float32): 0,
    np.dtype(np.float16): 1,
    np.dtype(np.float64): 2,
    np.dtype(np.int32): 3,
    np.dtype(np.int64): 4,
    np.dtype(np.int8): 5,
    np.dtype(np.uint8): 6,
}
_PYRT_CODE_TO_DTYPE: dict[int, np.dtype] = {
    v: k for k, v in _DTYPE_TO_PYRT_CODE.items()
}


def encode_pyrt_tensor(arr: np.ndarray) -> bytes:
    """Serialize a contiguous NumPy array into Pyreth's 64-byte `PYRT` binary wire format."""
    contiguous = np.ascontiguousarray(arr)
    if contiguous.ndim < 1 or contiguous.ndim > 4:
        raise ValueError(
            f"PYRT binary protocol supports 1D..4D tensors, got {contiguous.ndim}D"
        )
    dtype_code = _DTYPE_TO_PYRT_CODE.get(contiguous.dtype)
    if dtype_code is None:
        raise ValueError(
            f"Unsupported NumPy dtype for PYRT binary protocol: {contiguous.dtype}"
        )

    dims = list(contiguous.shape) + [0] * (4 - contiguous.ndim)
    header = struct.pack(
        "<IBBH4q24x",
        PYRT_MAGIC,
        dtype_code,
        contiguous.ndim,
        0,
        dims[0],
        dims[1],
        dims[2],
        dims[3],
    )
    return header + contiguous.tobytes()


def decode_pyrt_tensor(payload: bytes) -> np.ndarray:
    """Deserialize Pyreth's 64-byte `PYRT` binary wire payload into a NumPy array."""
    if len(payload) < PYRT_HEADER_SIZE:
        raise ValueError(f"PYRT payload too short: {len(payload)} bytes")
    magic, dtype_code, ndim, _reserved, d0, d1, d2, d3 = struct.unpack(
        "<IBBH4q24x", payload[:PYRT_HEADER_SIZE]
    )
    if magic != PYRT_MAGIC:
        raise ValueError(f"Invalid PYRT magic: 0x{magic:08x}")
    dtype = _PYRT_CODE_TO_DTYPE.get(dtype_code)
    if dtype is None:
        raise ValueError(f"Unsupported PYRT dtype code: {dtype_code}")
    shape = tuple([d0, d1, d2, d3][:ndim])
    return np.frombuffer(payload[PYRT_HEADER_SIZE:], dtype=dtype).reshape(shape)


def _make_ws_client_frame(payload: bytes, opcode: int = 0x01) -> bytes:
    frame = bytearray([0x80 | (opcode & 0x0F)])
    mask_bit = 0x80
    n = len(payload)
    if n <= 125:
        frame.append(mask_bit | n)
    elif n <= 65535:
        frame.append(mask_bit | 126)
        frame.extend(struct.pack("!H", n))
    else:
        frame.append(mask_bit | 127)
        frame.extend(struct.pack("!Q", n))
    mask = b"\x12\x34\x56\x78"
    frame.extend(mask)
    frame.extend(bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
    return bytes(frame)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Unexpected EOF reading WebSocket frame")
        buf.extend(chunk)
    return bytes(buf)


def _read_ws_server_frame(sock: socket.socket) -> tuple[int, bytes]:
    while True:
        hdr = _recv_exact(sock, 2)
        opcode = hdr[0] & 0x0F
        masked = (hdr[1] & 0x80) != 0
        length = hdr[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", _recv_exact(sock, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
        mask_key = _recv_exact(sock, 4) if masked else b""
        payload = _recv_exact(sock, length)
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        if opcode == 0x09:  # Ping -> reply Pong
            sock.sendall(_make_ws_client_frame(payload, opcode=0x0A))
            continue
        return opcode, payload


@dataclass
class ServerInferenceBenchmarkEntry:
    """Single benchmark measurement for a server protocol, execution mode, and concurrency."""

    model_type: str
    protocol: str
    mode: str
    concurrency: int
    total_requests: int
    total_time_s: float
    requests_per_sec: float
    p50_ms: float
    p90_ms: float
    p99_ms: float
    avg_coalesced_batch: float = 1.0


@dataclass
class ModelWorkload:
    """Loaded ONNX inference workload with pre-built KServe JSON and optional Binary PYRT payloads."""

    model_type: str
    model_name: str
    session: InferenceSession
    json_payload: bytes
    binary_payload: bytes | None
    arena_block_size: int


def load_model_workload(model_type: str) -> ModelWorkload:
    """Load an AI model workload and prepare KServe JSON & Binary PYRT request payloads."""
    if model_type == "mlp":
        onnx_bytes = build_serving_mlp_onnx_bytes(
            in_features=64, hidden_features=128, out_features=16
        )
        session = InferenceSession(
            onnx_bytes,
            SessionConfig(intra_op_num_threads=1, inter_op_num_threads=1),
        )
        arr = np.random.default_rng(42).standard_normal((1, 64), dtype=np.float32)
        json_payload = json.dumps(
            {
                "inputs": [
                    {
                        "name": "x",
                        "shape": [1, 64],
                        "datatype": "FP32",
                        "data": arr.flatten().tolist(),
                    }
                ]
            }
        ).encode("utf-8")
        binary_payload = encode_pyrt_tensor(arr)
        block_size = compute_recommended_arena_block_size(session, max_batch_size=32)
        return ModelWorkload(
            model_type="mlp",
            model_name="bench_mlp",
            session=session,
            json_payload=json_payload,
            binary_payload=binary_payload,
            arena_block_size=block_size,
        )

    if model_type == "image_classification":
        from benchmark_image_classification import export_image_classification_to_onnx

        onnx_path, image_size, _ = export_image_classification_to_onnx(
            verify_numerics=False
        )
        session = create_default_session(onnx_path)
        arr = np.random.default_rng(42).standard_normal(
            (1, 3, image_size, image_size), dtype=np.float32
        )
        json_payload = json.dumps(
            {
                "inputs": [
                    {
                        "name": "pixel_values",
                        "shape": list(arr.shape),
                        "datatype": "FP32",
                        "data": arr.flatten().tolist(),
                    }
                ]
            }
        ).encode("utf-8")
        binary_payload = encode_pyrt_tensor(arr)
        block_size = compute_recommended_arena_block_size(session, max_batch_size=32)
        return ModelWorkload(
            model_type="image_classification",
            model_name="bench_mobilenet",
            session=session,
            json_payload=json_payload,
            binary_payload=binary_payload,
            arena_block_size=block_size,
        )

    if model_type in ("regression", "small_llm"):
        if model_type == "regression":
            from benchmark_regression import export_regression_to_onnx

            onnx_path, seq_len = export_regression_to_onnx(verify_numerics=False)
            model_name = "bench_bert_regression"
        else:
            from benchmark_small_llm import export_small_llm_to_onnx

            onnx_path, seq_len, _ = export_small_llm_to_onnx(verify_numerics=False)
            model_name = "bench_small_llm"

        session = create_default_session(onnx_path)
        rng = np.random.default_rng(42)
        input_ids = rng.integers(0, 1000, size=(1, seq_len), dtype=np.int64)
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        json_payload = json.dumps(
            {
                "inputs": [
                    {
                        "name": "input_ids",
                        "shape": [1, seq_len],
                        "datatype": "INT64",
                        "data": input_ids.flatten().tolist(),
                    },
                    {
                        "name": "attention_mask",
                        "shape": [1, seq_len],
                        "datatype": "INT64",
                        "data": attention_mask.flatten().tolist(),
                    },
                ]
            }
        ).encode("utf-8")
        block_size = compute_recommended_arena_block_size(session, max_batch_size=16)
        return ModelWorkload(
            model_type=model_type,
            model_name=model_name,
            session=session,
            json_payload=json_payload,
            binary_payload=None,
            arena_block_size=block_size,
        )

    raise ValueError(f"Unsupported model_type: {model_type}")


def _fetch_batcher_metrics(port: int, model_name: str) -> dict[str, object]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", f"/v1/models/{model_name}/metrics")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        if resp.status != 200:
            return {}
        return json.loads(body)
    finally:
        conn.close()


def _run_http_keepalive_worker(
    port: int,
    model_name: str,
    mode: str,
    content_type: str,
    payload: bytes,
    num_requests: int,
) -> list[float]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {
        "Content-Type": content_type,
        "X-Pyreth-Execution-Mode": mode,
        "Connection": "keep-alive",
    }
    path = f"/v1/models/{model_name}/infer"
    latencies_ms: list[float] = []
    try:
        for _ in range(num_requests):
            t0 = time.perf_counter()
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            _ = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"Unexpected HTTP {resp.status} for mode={mode}")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        conn.close()
    return latencies_ms


def _run_websocket_worker(
    port: int,
    model_name: str,
    payload: bytes,
    opcode: int,
    num_requests: int,
) -> list[float]:
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    latencies_ms: list[float] = []
    try:
        key = base64.b64encode(b"pyreth-ws-bench0").decode("ascii")
        handshake = (
            f"GET /v1/models/{model_name}/ws HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(handshake.encode("ascii"))
        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = sock.recv(512)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed unexpectedly")
            resp_buf.extend(chunk)
        if b"101 Switching Protocols" not in resp_buf:
            raise RuntimeError("WebSocket handshake failed")

        frame = _make_ws_client_frame(payload, opcode=opcode)
        for _ in range(num_requests):
            t0 = time.perf_counter()
            sock.sendall(frame)
            _resp_opcode, _resp_payload = _read_ws_server_frame(sock)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        sock.sendall(_make_ws_client_frame(b"", opcode=0x08))
    finally:
        sock.close()
    return latencies_ms


def _benchmark_concurrent_workers(
    worker_fn: Callable[[int], list[float]],
    concurrency: int,
    total_requests: int,
) -> tuple[float, list[float]]:
    base_per_thread = total_requests // concurrency
    remainder = total_requests % concurrency
    counts = [base_per_thread + (1 if i < remainder else 0) for i in range(concurrency)]
    counts = [c for c in counts if c > 0]

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(counts)) as pool:
        per_thread_latencies = list(pool.map(worker_fn, counts))
    total_time_s = time.perf_counter() - t_start

    all_latencies: list[float] = []
    for lats in per_thread_latencies:
        all_latencies.extend(lats)
    return total_time_s, all_latencies


def run_server_inference_benchmarks(
    *,
    model_type: str = "mlp",
    concurrency_levels: tuple[int, ...] = (1, 4, 8),
    requests_per_run: int = 120,
    max_batch_size: int = 16,
    max_batch_delay_ms: int = 2,
    include_websocket: bool = True,
    check_regressions: bool = False,
    output_json: Path | None = None,
) -> dict[str, object]:
    """Run end-to-end Server + AI Inference benchmarks across HTTP JSON, Binary PYRT, and WebSocket."""
    workload = load_model_workload(model_type)
    batcher = DynamicBatcher(
        workload.session,
        DynamicBatcherConfig(
            max_batch_size=max_batch_size,
            max_batch_delay_ms=max_batch_delay_ms,
            max_queue_capacity=2048,
            num_workers=4,
            arena_block_size=workload.arena_block_size,
        ),
    )

    cfg = ServerConfig(host="127.0.0.1", port=0, io_threads=4)
    results: list[dict[str, object]] = []

    with HttpServer(cfg) as server:
        server.register_model(workload.model_name, workload.session)
        server.register_batcher(workload.model_name, batcher)
        server.start_async()

        # Warmup HTTP path
        _run_http_keepalive_worker(
            server.port,
            workload.model_name,
            "sync",
            "application/json",
            workload.json_payload,
            4,
        )
        if workload.binary_payload is not None:
            _run_http_keepalive_worker(
                server.port,
                workload.model_name,
                "sync",
                "application/octet-stream",
                workload.binary_payload,
                4,
            )

        protocols: list[tuple[str, str, bytes]] = [
            ("http_json", "application/json", workload.json_payload),
        ]
        if workload.binary_payload is not None:
            protocols.append(
                ("http_binary", "application/octet-stream", workload.binary_payload)
            )

        for concurrency in concurrency_levels:
            for proto_name, content_type, payload in protocols:
                for mode in ("sync", "async", "batch"):
                    if mode == "batch":
                        batcher.reset_metrics()

                    total_time_s, latencies_ms = _benchmark_concurrent_workers(
                        lambda count, m=mode, ct=content_type, p=payload: (
                            _run_http_keepalive_worker(
                                server.port, workload.model_name, m, ct, p, count
                            )
                        ),
                        concurrency=concurrency,
                        total_requests=requests_per_run,
                    )

                    avg_batch = 1.0
                    if mode == "batch":
                        metrics = _fetch_batcher_metrics(
                            server.port, workload.model_name
                        )
                        avg_batch = float(metrics.get("avg_batch_size", 1.0))

                    p50_us, p90_us, p99_us = compute_percentiles_us(
                        [x * 1000.0 for x in latencies_ms]
                    )
                    rps = len(latencies_ms) / max(total_time_s, 1e-9)
                    results.append(
                        asdict(
                            ServerInferenceBenchmarkEntry(
                                model_type=workload.model_type,
                                protocol=proto_name,
                                mode=mode,
                                concurrency=concurrency,
                                total_requests=len(latencies_ms),
                                total_time_s=round(total_time_s, 4),
                                requests_per_sec=round(rps, 1),
                                p50_ms=round(p50_us / 1000.0, 4),
                                p90_ms=round(p90_us / 1000.0, 4),
                                p99_ms=round(p99_us / 1000.0, 4),
                                avg_coalesced_batch=round(avg_batch, 2),
                            )
                        )
                    )

            if include_websocket:
                ws_variants: list[tuple[str, bytes, int]] = [
                    ("ws_json", workload.json_payload, 0x01),
                ]
                if workload.binary_payload is not None:
                    ws_variants.append(("ws_binary", workload.binary_payload, 0x02))

                for ws_name, payload, opcode in ws_variants:
                    total_time_s, latencies_ms = _benchmark_concurrent_workers(
                        lambda count, p=payload, op=opcode: _run_websocket_worker(
                            server.port, workload.model_name, p, op, count
                        ),
                        concurrency=concurrency,
                        total_requests=requests_per_run,
                    )
                    p50_us, p90_us, p99_us = compute_percentiles_us(
                        [x * 1000.0 for x in latencies_ms]
                    )
                    rps = len(latencies_ms) / max(total_time_s, 1e-9)
                    results.append(
                        asdict(
                            ServerInferenceBenchmarkEntry(
                                model_type=workload.model_type,
                                protocol=ws_name,
                                mode="duplex",
                                concurrency=concurrency,
                                total_requests=len(latencies_ms),
                                total_time_s=round(total_time_s, 4),
                                requests_per_sec=round(rps, 1),
                                p50_ms=round(p50_us / 1000.0, 4),
                                p90_ms=round(p90_us / 1000.0, 4),
                                p99_ms=round(p99_us / 1000.0, 4),
                                avg_coalesced_batch=1.0,
                            )
                        )
                    )

    regression_checks: list[str] = []
    if check_regressions:
        for entry in results:
            if not (
                0.0
                < float(entry["p50_ms"])
                <= float(entry["p90_ms"])
                <= float(entry["p99_ms"])
            ):
                raise AssertionError(f"Non-monotonic percentiles in {entry}")
            if float(entry["requests_per_sec"]) <= 0.0:
                raise AssertionError(f"Non-positive throughput in {entry}")
        regression_checks.append(
            "PASS: Monotonic percentiles (0 < P50 <= P90 <= P99) across all modes"
        )

        batch_entries = [
            e for e in results if e["mode"] == "batch" and int(e["concurrency"]) >= 4
        ]
        if batch_entries:
            max_avg_batch = max(float(e["avg_coalesced_batch"]) for e in batch_entries)
            if max_avg_batch <= 1.0:
                raise AssertionError(
                    f"Expected DynamicBatcher coalescing under concurrent HTTP load, got {max_avg_batch}"
                )
            regression_checks.append(
                f"PASS: Server DynamicBatcher coalescing active (max avg_batch_size={max_avg_batch:.2f})"
            )

    report: dict[str, object] = {
        "model_type": workload.model_type,
        "model_name": workload.model_name,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pyreth_version": pyreth.__version__,
        "concurrency_levels": list(concurrency_levels),
        "requests_per_run": requests_per_run,
        "max_batch_size": max_batch_size,
        "results": results,
        "regression_checks": regression_checks,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def print_server_benchmark_report(report: dict[str, object]) -> None:
    """Print formatted markdown-style summary tables for server + AI inference benchmarks."""
    print("=" * 96)
    print(
        f"Pyreth Server + AI Inference Benchmark | model={report['model_type']} "
        f"({report['model_name']}) | requests={report['requests_per_run']}"
    )
    print("=" * 96)
    print(
        f"{'Protocol':<13} | {'Mode':<7} | {'Conc':>4} | {'P50 (ms)':>9} | "
        f"{'P90 (ms)':>9} | {'P99 (ms)':>9} | {'Req/sec':>10} | {'AvgBatch':>8}"
    )
    print("-" * 96)
    for e in report["results"]:
        print(
            f"{e['protocol']:<13} | {e['mode']:<7} | {e['concurrency']:>4} | "
            f"{e['p50_ms']:>9.4f} | {e['p90_ms']:>9.4f} | {e['p99_ms']:>9.4f} | "
            f"{e['requests_per_sec']:>10.1f} | {e['avg_coalesced_batch']:>8.2f}"
        )
    if report.get("regression_checks"):
        print("-" * 96)
        for chk in report["regression_checks"]:
            print(chk)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pyreth End-to-End Server + AI Inference Benchmark Suite"
    )
    parser.add_argument(
        "--model-type",
        choices=("mlp", "image_classification", "regression", "small_llm"),
        default="mlp",
    )
    parser.add_argument("--concurrency", type=str, default="1,4,8")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-batch-delay-ms", type=int, default=2)
    parser.add_argument("--no-websocket", action="store_true")
    parser.add_argument("--check-regressions", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    levels = tuple(int(x.strip()) for x in args.concurrency.split(",") if x.strip())
    report = run_server_inference_benchmarks(
        model_type=args.model_type,
        concurrency_levels=levels,
        requests_per_run=args.requests,
        max_batch_size=args.max_batch_size,
        max_batch_delay_ms=args.max_batch_delay_ms,
        include_websocket=not args.no_websocket,
        check_regressions=args.check_regressions,
        output_json=args.output_json,
    )
    print_server_benchmark_report(report)


if __name__ == "__main__":
    main()
