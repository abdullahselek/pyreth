"""Benchmark comparing Pyreth and vLLM on HuggingFaceTB/SmolLM2-135M.

Supports two comparison modes:
1. `autoregressive`: In-process greedy decode loop on Pyreth vs `vllm.LLM`
   (invoked via an isolated Python environment such as `.venv-vllm/bin/python`).
2. `http`: Concurrent HTTP requests against `pyreth.server.HttpServer` vs
   `vllm serve`.

Usage:
    .venv/bin/python benchmarks/benchmark_vllm_comparison.py --mode autoregressive
    .venv/bin/python benchmarks/benchmark_vllm_comparison.py --mode http
"""

import argparse
import http.client
import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from benchmark_small_llm import (
    DEFAULT_MODEL_ID,
    DEFAULT_SEQ_LEN,
    export_small_llm_to_onnx,
)
from common import DEFAULT_CACHE_DIR, create_default_session
from pyreth import Tensor
from pyreth.server import HttpServer, ServerConfig

DEFAULT_VLLM_PYTHON = ".venv-vllm/bin/python"
DEFAULT_PROMPT = "The future of efficient on-device AI inference is"


@dataclass
class EngineResult:
    """Structured benchmark metrics for a single engine and mode."""

    engine: str
    mode: str
    concurrency: int
    requests: int
    max_new_tokens: int
    total_time_s: float
    req_per_sec: float
    tokens_per_sec: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _compute_stats(
    engine: str,
    mode: str,
    concurrency: int,
    latencies_ms: list[float],
    total_time_s: float,
    max_new_tokens: int,
) -> EngineResult:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    n_req = len(latencies_ms)
    req_per_sec = n_req / total_time_s if total_time_s > 0 else 0.0
    tokens_per_sec = (
        (n_req * max_new_tokens) / total_time_s if total_time_s > 0 else 0.0
    )
    return EngineResult(
        engine=engine,
        mode=mode,
        concurrency=concurrency,
        requests=n_req,
        max_new_tokens=max_new_tokens,
        total_time_s=round(total_time_s, 4),
        req_per_sec=round(req_per_sec, 2),
        tokens_per_sec=round(tokens_per_sec, 2),
        mean_ms=round(float(np.mean(arr)), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        p99_ms=round(float(np.percentile(arr, 99)), 2),
    )


def _make_dummy_inputs(seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    input_ids = np.ones((1, seq_len), dtype=np.int64)
    attention_mask = np.ones((1, seq_len), dtype=np.int64)
    return input_ids, attention_mask


def run_pyreth_autoregressive(
    model_id: str,
    seq_len: int,
    max_new_tokens: int,
    warmup: int,
    iterations: int,
) -> EngineResult:
    """Run greedy autoregressive decode loop using Pyreth InferenceSession."""
    onnx_path, actual_seq_len, _ = export_small_llm_to_onnx(
        model_id=model_id,
        cache_dir=DEFAULT_CACHE_DIR,
        seq_len=seq_len,
        verify_numerics=False,
    )
    session = create_default_session(onnx_path)
    base_ids, base_mask = _make_dummy_inputs(actual_seq_len)

    def _decode_one() -> None:
        cur_ids = base_ids.copy()
        cur_mask = base_mask.copy()
        for _ in range(max_new_tokens):
            outputs = session.run(
                {
                    "input_ids": Tensor.from_numpy(cur_ids),
                    "attention_mask": Tensor.from_numpy(cur_mask),
                }
            )
            logits = outputs[0].to_numpy()
            next_token = int(np.argmax(logits[0, -1, :]))
            cur_ids = np.roll(cur_ids, -1, axis=1)
            cur_ids[0, -1] = next_token

    for _ in range(warmup):
        _decode_one()

    latencies_ms: list[float] = []
    t_start = time.perf_counter()
    for _ in range(iterations):
        t0 = time.perf_counter()
        _decode_one()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_time_s = time.perf_counter() - t_start

    return _compute_stats(
        engine="pyreth",
        mode="autoregressive",
        concurrency=1,
        latencies_ms=latencies_ms,
        total_time_s=total_time_s,
        max_new_tokens=max_new_tokens,
    )


def run_vllm_autoregressive(
    vllm_python: str,
    model_id: str,
    max_new_tokens: int,
    warmup: int,
    iterations: int,
) -> EngineResult:
    """Run vLLM offline autoregressive generation in an isolated Python subprocess."""
    script = f"""
import json, time, numpy as np
from vllm import LLM, SamplingParams

llm = LLM(model={model_id!r}, max_model_len=2048)
params = SamplingParams(max_tokens={max_new_tokens}, temperature=0.0)
prompt = {DEFAULT_PROMPT!r}

for _ in range({warmup}):
    llm.generate([prompt], params, use_tqdm=False)

latencies_ms = []
t_start = time.perf_counter()
for _ in range({iterations}):
    t0 = time.perf_counter()
    llm.generate([prompt], params, use_tqdm=False)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
total_time_s = time.perf_counter() - t_start

print("BENCH_JSON:" + json.dumps({{"latencies_ms": latencies_ms, "total_time_s": total_time_s}}))
"""
    proc = subprocess.run(
        [vllm_python, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    json_line = next(
        line.removeprefix("BENCH_JSON:")
        for line in reversed(proc.stdout.splitlines())
        if line.startswith("BENCH_JSON:")
    )
    payload = json.loads(json_line)
    return _compute_stats(
        engine="vllm",
        mode="autoregressive",
        concurrency=1,
        latencies_ms=payload["latencies_ms"],
        total_time_s=float(payload["total_time_s"]),
        max_new_tokens=max_new_tokens,
    )


def run_pyreth_http(
    model_id: str,
    seq_len: int,
    concurrency: int,
    requests: int,
    warmup: int,
) -> EngineResult:
    """Benchmark Pyreth HttpServer /predict endpoint under concurrent load."""
    onnx_path, actual_seq_len, _ = export_small_llm_to_onnx(
        model_id=model_id,
        cache_dir=DEFAULT_CACHE_DIR,
        seq_len=seq_len,
        verify_numerics=False,
    )
    session = create_default_session(onnx_path)
    port = _find_free_port()
    config = ServerConfig(host="127.0.0.1", port=port)
    server = HttpServer(config)
    model_name = "smollm2"
    server.register_model(model_name, session)
    server.start()

    input_ids, attention_mask = _make_dummy_inputs(actual_seq_len)
    body = json.dumps(
        {
            "inputs": [
                {
                    "name": "input_ids",
                    "shape": [1, actual_seq_len],
                    "datatype": "INT64",
                    "data": input_ids[0].tolist(),
                },
                {
                    "name": "attention_mask",
                    "shape": [1, actual_seq_len],
                    "datatype": "INT64",
                    "data": attention_mask[0].tolist(),
                },
            ]
        }
    )
    headers = {"Content-Type": "application/json"}

    def _send_one() -> float:
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request(
            "POST", f"/v1/models/{model_name}/infer", body=body, headers=headers
        )
        resp = conn.getresponse()
        resp.read()
        conn.close()
        if resp.status != 200:
            raise RuntimeError(f"Pyreth HTTP {resp.status}")
        return (time.perf_counter() - t0) * 1000.0

    try:
        for _ in range(warmup):
            _send_one()

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            latencies_ms = list(pool.map(lambda _: _send_one(), range(requests)))
        total_time_s = time.perf_counter() - t_start
    finally:
        server.stop()

    return _compute_stats(
        engine="pyreth",
        mode="http",
        concurrency=concurrency,
        latencies_ms=latencies_ms,
        total_time_s=total_time_s,
        max_new_tokens=1,
    )


def _wait_for_http_health(host: str, port: int, timeout_s: float = 120.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(
        f"Server on {host}:{port} did not become healthy within {timeout_s}s"
    )


def run_vllm_http(
    vllm_python: str,
    model_id: str,
    max_new_tokens: int,
    concurrency: int,
    requests: int,
    warmup: int,
) -> EngineResult:
    """Start `vllm serve` and benchmark `/v1/completions` under concurrent load."""
    vllm_bin = str(Path(vllm_python).parent / "vllm")
    port = _find_free_port()
    proc = subprocess.Popen(
        [
            vllm_bin,
            "serve",
            model_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-model-len",
            "2048",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    body = json.dumps(
        {
            "model": model_id,
            "prompt": DEFAULT_PROMPT,
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
        }
    )
    headers = {"Content-Type": "application/json"}

    def _send_one() -> float:
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/completions", body=body, headers=headers)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        if resp.status != 200:
            raise RuntimeError(f"vLLM HTTP {resp.status}")
        return (time.perf_counter() - t0) * 1000.0

    try:
        _wait_for_http_health("127.0.0.1", port)
        for _ in range(warmup):
            _send_one()

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            latencies_ms = list(pool.map(lambda _: _send_one(), range(requests)))
        total_time_s = time.perf_counter() - t_start
    finally:
        proc.terminate()
        proc.wait(timeout=15)

    return _compute_stats(
        engine="vllm",
        mode="http",
        concurrency=concurrency,
        latencies_ms=latencies_ms,
        total_time_s=total_time_s,
        max_new_tokens=max_new_tokens,
    )


def print_comparison_table(results: list[EngineResult]) -> None:
    """Print a formatted side-by-side comparison table."""
    header = (
        f"{'Engine':<10} {'Mode':<15} {'Conc':>4} {'Reqs':>5} "
        f"{'Mean(ms)':>9} {'P50(ms)':>8} {'P95(ms)':>8} {'P99(ms)':>8} "
        f"{'Req/s':>8} {'Tok/s':>8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.engine:<10} {r.mode:<15} {r.concurrency:>4} {r.requests:>5} "
            f"{r.mean_ms:>9.2f} {r.p50_ms:>8.2f} {r.p95_ms:>8.2f} {r.p99_ms:>8.2f} "
            f"{r.req_per_sec:>8.2f} {r.tokens_per_sec:>8.2f}"
        )
    print("=" * len(header) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Pyreth vs vLLM on SmolLM2-135M."
    )
    parser.add_argument("--mode", choices=["autoregressive", "http"], required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--vllm-python", default=DEFAULT_VLLM_PYTHON)
    parser.add_argument("--pyreth-only", action="store_true")
    parser.add_argument("--vllm-only", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results: list[EngineResult] = []

    if args.mode == "autoregressive":
        if not args.vllm_only:
            results.append(
                run_pyreth_autoregressive(
                    model_id=args.model_id,
                    seq_len=args.seq_len,
                    max_new_tokens=args.max_new_tokens,
                    warmup=args.warmup,
                    iterations=args.requests,
                )
            )
        if not args.pyreth_only:
            results.append(
                run_vllm_autoregressive(
                    vllm_python=args.vllm_python,
                    model_id=args.model_id,
                    max_new_tokens=args.max_new_tokens,
                    warmup=args.warmup,
                    iterations=args.requests,
                )
            )
    else:
        if not args.vllm_only:
            results.append(
                run_pyreth_http(
                    model_id=args.model_id,
                    seq_len=args.seq_len,
                    concurrency=args.concurrency,
                    requests=args.requests,
                    warmup=args.warmup,
                )
            )
        if not args.pyreth_only:
            results.append(
                run_vllm_http(
                    vllm_python=args.vllm_python,
                    model_id=args.model_id,
                    max_new_tokens=args.max_new_tokens,
                    concurrency=args.concurrency,
                    requests=args.requests,
                    warmup=args.warmup,
                )
            )

    print_comparison_table(results)

    if args.output_json is not None:
        payload: dict[str, Any] = {
            "model_id": args.model_id,
            "mode": args.mode,
            "results": [asdict(r) for r in results],
        }
        args.output_json.write_text(json.dumps(payload, indent=2))
        print(f"Wrote JSON report to {args.output_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
