"""HTTP Server concurrency & latency benchmark harness for Pyreth.

Measures P50, P90, and P99 latency (in ms) and request throughput (requests/sec)
across Sync, Async, and Dynamic Batching execution modes using `pyreth.server.HttpServer`.

Usage:
    uv run python benchmarks/benchmark_http_server.py
"""

from __future__ import annotations

import argparse
import http.client
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyreth
from pyreth.server import HttpServer, ServerConfig


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while val >= 0x80:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val)
    return bytes(out)


def _encode_tag(field_num: int, wire_type: int) -> bytes:
    return _encode_varint((field_num << 3) | wire_type)


def _encode_int64(field_num: int, val: int) -> bytes:
    return _encode_tag(field_num, 0) + _encode_varint(val)


def _encode_string(field_num: int, text: str) -> bytes:
    raw = text.encode("utf-8")
    return _encode_tag(field_num, 2) + _encode_varint(len(raw)) + raw


def _encode_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_tag(field_num, 2) + _encode_varint(len(payload)) + payload


def _encode_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    shape_bytes = bytearray()
    for d in dims:
        dim_msg = _encode_string(2, d) if isinstance(d, str) else _encode_int64(1, d)
        shape_bytes.extend(_encode_bytes(1, dim_msg))
    tensor_type = _encode_int64(1, elem_type) + _encode_bytes(2, bytes(shape_bytes))
    return _encode_string(1, name) + _encode_bytes(2, _encode_bytes(1, tensor_type))


def build_benchmark_identity_onnx(features: int = 16) -> bytes:
    """Build a minimal dynamic-batch Identity ONNX model for HTTP serving benchmarks."""
    node = (
        _encode_string(1, "input")
        + _encode_string(2, "output")
        + _encode_string(3, "Identity")
        + _encode_string(4, "Identity")
    )
    graph = (
        _encode_bytes(1, node)
        + _encode_string(2, "bench_identity_graph")
        + _encode_bytes(11, _encode_value_info("input", 1, ["batch", features]))
        + _encode_bytes(12, _encode_value_info("output", 1, ["batch", features]))
    )
    opset = _encode_string(1, "") + _encode_int64(2, 17)
    return (
        _encode_int64(1, 9)
        + _encode_string(2, "pyreth_http_bench")
        + _encode_bytes(7, graph)
        + _encode_bytes(8, opset)
    )


@dataclass
class ModeBenchmarkResult:
    mode: str
    concurrency: int
    total_requests: int
    total_time_s: float
    requests_per_sec: float
    p50_ms: float
    p90_ms: float
    p99_ms: float


def compute_latency_percentiles(
    latencies_ms: list[float],
) -> tuple[float, float, float]:
    """Compute P50, P90, and P99 latencies in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50, p90, p99 = np.percentile(arr, [50.0, 90.0, 99.0])
    return float(p50), float(p90), float(p99)


def _send_infer_request(port: int, model_name: str, mode: str, body: bytes) -> float:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request(
            "POST",
            f"/v1/models/{model_name}/infer",
            body=body,
            headers={
                "Content-Type": "application/json",
                "X-Pyreth-Execution-Mode": mode,
            },
        )
        resp = conn.getresponse()
        _ = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Unexpected HTTP {resp.status} in mode={mode}")
    finally:
        conn.close()
    return (time.perf_counter() - t0) * 1000.0


def benchmark_mode(
    port: int,
    model_name: str,
    mode: str,
    concurrency: int,
    total_requests: int,
    features: int = 16,
) -> ModeBenchmarkResult:
    """Run concurrent HTTP inference requests for a single execution mode."""
    payload = json.dumps(
        {
            "inputs": [
                {
                    "name": "input",
                    "shape": [1, features],
                    "datatype": "FP32",
                    "data": [float(i) for i in range(features)],
                }
            ]
        }
    ).encode("utf-8")

    # Warmup
    for _ in range(min(4, total_requests)):
        _send_infer_request(port, model_name, mode, payload)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        latencies_ms = list(
            pool.map(
                lambda _: _send_infer_request(port, model_name, mode, payload),
                range(total_requests),
            )
        )
    total_time_s = time.perf_counter() - t_start
    p50_ms, p90_ms, p99_ms = compute_latency_percentiles(latencies_ms)
    rps = total_requests / total_time_s if total_time_s > 0 else 0.0

    return ModeBenchmarkResult(
        mode=mode,
        concurrency=concurrency,
        total_requests=total_requests,
        total_time_s=total_time_s,
        requests_per_sec=rps,
        p50_ms=p50_ms,
        p90_ms=p90_ms,
        p99_ms=p99_ms,
    )


def run_http_server_benchmarks(
    *,
    concurrency_levels: tuple[int, ...] = (1, 4, 8),
    requests_per_run: int = 100,
    features: int = 16,
    output_json: Path | None = None,
) -> dict[str, object]:
    """Execute HTTP server benchmarks across sync, async, and batch modes."""
    session = pyreth.InferenceSession(
        build_benchmark_identity_onnx(features=features),
        pyreth.SessionConfig(intra_op_num_threads=1),
    )
    batcher = pyreth.DynamicBatcher(
        session,
        pyreth.DynamicBatcherConfig(max_batch_size=16, max_batch_delay_ms=2),
    )

    cfg = ServerConfig(host="127.0.0.1", port=0, io_threads=2)
    results: list[dict[str, object]] = []
    with HttpServer(cfg) as server:
        server.register_model("bench_model", session)
        server.register_batcher("bench_model", batcher)
        server.start_async()

        for concurrency in concurrency_levels:
            for mode in ("sync", "async", "batch"):
                res = benchmark_mode(
                    port=server.port,
                    model_name="bench_model",
                    mode=mode,
                    concurrency=concurrency,
                    total_requests=requests_per_run,
                    features=features,
                )
                results.append(asdict(res))

    report: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "concurrency_levels": list(concurrency_levels),
        "requests_per_run": requests_per_run,
        "results": results,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pyreth HTTP Server Benchmark Suite")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=str, default="1,4,8")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    levels = tuple(int(x.strip()) for x in args.concurrency.split(",") if x.strip())
    report = run_http_server_benchmarks(
        concurrency_levels=levels,
        requests_per_run=args.requests,
        output_json=args.output_json,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
