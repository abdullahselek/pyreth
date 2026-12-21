"""Shared fixtures, process helpers, and reporting for Pyreth vs. vLLM benchmarks.

Provides:
  - Deterministic token-ID fixture generation matching previous benchmarks (`seed=42`, `seq_len=32`)
  - Unified `ComparisonEntry` metrics schema and percentile summarizer
  - Lifecycle manager for the native C++ `pyreth-server` executable
  - Subprocess runner for the native C++ `pyreth_vllm_comparison` benchmark binary
  - Side-by-side ASCII, Markdown, and JSON comparison report formatters
"""

import http.client
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
from vllm_docker.docker_manager import DockerHostInfo, get_free_port

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUILD_BIN_DIR = REPO_ROOT / "build" / "bin"
DEFAULT_HF_CACHE_DIR = Path(__file__).resolve().parent / ".hf_cache"
DEFAULT_FIXTURE_DIR = Path(__file__).resolve().parent / ".vllm_fixtures"


@dataclass
class ComparisonEntry:
    """Single normalized benchmark measurement across engines and workloads."""

    engine: str  # "pyreth_cpp" | "pyreth_python" | "vllm_docker"
    workload: str  # e.g. "smollm2_135m" | "bert_tiny_regression"
    task: str  # e.g. "offline_prefill" | "offline_decode" | "http_prefill" | "http_decode" | "offline_regression" | "http_regression"
    mode: str  # e.g. "sync_heap", "sync_arena", "async_thread_pool", "dynamic_batcher", "greedy_decode", "http_batch", "vllm_offline_prefill", "vllm_http"
    batch_or_concurrency: int
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    requests_per_sec: float
    samples_per_sec: float
    tokens_per_sec: float
    avg_coalesced_batch: float = 1.0


def summarize_latencies(
    *,
    engine: str,
    workload: str,
    task: str,
    mode: str,
    batch_or_concurrency: int,
    latencies_ms: list[float],
    total_wall_s: float,
    total_requests: int,
    total_samples: int,
    total_tokens: int,
    avg_coalesced_batch: float = 1.0,
) -> ComparisonEntry:
    """Compute latency percentiles and throughput metrics from per-request timings."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(arr, [50.0, 90.0, 95.0, 99.0])
    denom = max(total_wall_s, 1e-9)
    return ComparisonEntry(
        engine=engine,
        workload=workload,
        task=task,
        mode=mode,
        batch_or_concurrency=int(batch_or_concurrency),
        p50_ms=round(float(p50), 4),
        p90_ms=round(float(p90), 4),
        p95_ms=round(float(p95), 4),
        p99_ms=round(float(p99), 4),
        mean_ms=round(float(np.mean(arr)), 4),
        requests_per_sec=round(float(total_requests) / denom, 2),
        samples_per_sec=round(float(total_samples) / denom, 2),
        tokens_per_sec=round(float(total_tokens) / denom, 2),
        avg_coalesced_batch=round(float(avg_coalesced_batch), 2),
    )


def generate_token_fixture(
    *,
    name: str,
    seq_len: int = 32,
    num_prompts: int = 64,
    vocab_low: int = 10,
    vocab_high: int = 1000,
    seed: int = 42,
    fixture_dir: Path = DEFAULT_FIXTURE_DIR,
) -> tuple[Path, Path, list[list[int]]]:
    """Generate deterministic token-ID prompts saved as both JSON and C++ text files.

    Using the same `seed=42` and `seq_len=32` as `benchmark_small_llm.py` and
    `benchmark_regression.py` ensures identical inputs across Pyreth C++, Pyreth
    Python, and vLLM Docker.
    """
    fixture_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(
        vocab_low, vocab_high, size=(num_prompts, seq_len), dtype=np.int64
    )
    prompts: list[list[int]] = arr.tolist()

    json_path = fixture_dir / f"{name}_seq{seq_len}.json"
    txt_path = fixture_dir / f"{name}_seq{seq_len}.txt"

    payload = {
        "name": name,
        "seed": seed,
        "seq_len": seq_len,
        "num_prompts": num_prompts,
        "vocab_low": vocab_low,
        "vocab_high": vocab_high,
        "prompts": prompts,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    txt_lines = [" ".join(str(tok) for tok in row) for row in prompts]
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    return json_path, txt_path, prompts


def collect_host_metadata(docker_info: DockerHostInfo | None = None) -> dict[str, Any]:
    """Collect host macOS/CPU/Python and optional Docker/Colima VM environment metadata."""
    meta: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count() or 0,
        "python_version": platform.python_version(),
    }
    try:
        import pyreth

        meta["pyreth_version"] = getattr(pyreth, "__version__", "unknown")
        meta["onnxruntime_version"] = pyreth.Backend.get_runtime_version()
    except ImportError:
        meta["pyreth_version"] = "unavailable"

    if docker_info is not None:
        meta["docker"] = asdict(docker_info)
    return meta


def resolve_cpp_binary(name: str, bin_dir: Path = DEFAULT_BUILD_BIN_DIR) -> Path:
    """Locate a compiled Pyreth C++ binary in `build/bin`."""
    candidate = bin_dir / name
    if not candidate.exists():
        raise FileNotFoundError(
            f"Compiled C++ binary '{candidate}' not found. "
            f"Build it first with: cmake -B build && cmake --build build --parallel --target {name}"
        )
    return candidate


def run_pyreth_cpp_offline(
    *,
    model_path: Path,
    task: str,
    inputs_txt: Path,
    json_out: Path,
    batch_sizes: list[int],
    modes: list[str] | None = None,
    warmup: int = 1,
    iterations: int = 4,
    dynamic_requests: int = 64,
    client_threads: int = 8,
    num_workers: int = 4,
    intra_op_threads: int = 1,
    max_new_tokens: int = 32,
    bin_dir: Path = DEFAULT_BUILD_BIN_DIR,
) -> dict[str, Any]:
    """Invoke the native C++ `pyreth_vllm_comparison` binary and return its parsed JSON."""
    binary = resolve_cpp_binary("pyreth_vllm_comparison", bin_dir=bin_dir)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "--model",
        str(model_path),
        "--task",
        task,
        "--inputs-file",
        str(inputs_txt),
        "--json-out",
        str(json_out),
        "--batch-sizes",
        ",".join(str(b) for b in batch_sizes),
        "--warmup",
        str(warmup),
        "--iterations",
        str(iterations),
        "--dynamic-requests",
        str(dynamic_requests),
        "--client-threads",
        str(client_threads),
        "--num-workers",
        str(num_workers),
        "--intra-op-threads",
        str(intra_op_threads),
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if modes:
        cmd.extend(["--modes", ",".join(modes)])
    subprocess.run(cmd, check=True)
    return json.loads(json_out.read_text(encoding="utf-8"))


class PyrethCppServerProcess:
    """Context manager for the compiled C++ `pyreth-server` executable."""

    def __init__(
        self,
        *,
        model_path: Path,
        model_name: str,
        port: int | None = None,
        io_threads: int = 4,
        batch_size: int = 16,
        batch_delay_ms: int = 2,
        intra_op_threads: int = 1,
        arena_block_size: int = 0,
        startup_timeout_s: float = 30.0,
        bin_dir: Path = DEFAULT_BUILD_BIN_DIR,
    ) -> None:
        self.binary = resolve_cpp_binary("pyreth-server", bin_dir=bin_dir)
        self.model_path = model_path
        self.model_name = model_name
        self.port = port or get_free_port()
        self.io_threads = io_threads
        self.batch_size = batch_size
        self.batch_delay_ms = batch_delay_ms
        self.intra_op_threads = intra_op_threads
        self.arena_block_size = arena_block_size
        self.startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen[str] | None = None

    def build_command(self) -> list[str]:
        cmd = [
            str(self.binary),
            "--model",
            str(self.model_path),
            "--name",
            self.model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--io-threads",
            str(self.io_threads),
            "--batch-size",
            str(self.batch_size),
            "--batch-delay-ms",
            str(self.batch_delay_ms),
            "--intra-op-threads",
            str(self.intra_op_threads),
        ]
        if self.arena_block_size > 0:
            cmd.extend(["--arena-block-size", str(self.arena_block_size)])
        return cmd

    def start(self) -> None:
        self._proc = subprocess.Popen(
            self.build_command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + self.startup_timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                out, err = self._proc.communicate(timeout=2)
                raise RuntimeError(
                    f"pyreth-server exited early (code={self._proc.returncode}).\n"
                    f"stdout: {out}\nstderr: {err}"
                )
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1.0)
                conn.request("GET", "/healthz")
                resp = conn.getresponse()
                _ = resp.read()
                conn.close()
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            time.sleep(0.1)

        self.stop()
        raise TimeoutError(
            f"Timed out waiting for pyreth-server /healthz on port {self.port} ({last_err})"
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()


class PyrethPythonServerProcess:
    """Context manager running `pyreth.server.HttpServer` in an isolated Python subprocess.

    Isolating each `HttpServer` run in its own subprocess avoids Drogon's process-global
    singleton restart issues when running multiple workloads sequentially and provides
    exact process-level symmetry with `PyrethCppServerProcess` and `VllmDockerServer`.
    """

    def __init__(
        self,
        *,
        model_path: Path,
        model_name: str,
        port: int | None = None,
        io_threads: int = 4,
        batch_size: int = 16,
        batch_delay_ms: int = 2,
        intra_op_threads: int = 1,
        num_workers: int = 4,
        arena_block_size: int = 0,
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.model_path = model_path
        self.model_name = model_name
        self.port = port or get_free_port()
        self.io_threads = io_threads
        self.batch_size = batch_size
        self.batch_delay_ms = batch_delay_ms
        self.intra_op_threads = intra_op_threads
        self.num_workers = num_workers
        self.arena_block_size = arena_block_size
        self.startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> None:
        import sys

        runner_code = """\
import signal, sys, time
from pyreth import (
    DynamicBatcher, DynamicBatcherConfig, ExecutionProvider,
    InferenceSession, OptimizationLevel, SessionConfig, SessionExecutionMode,
)
from pyreth.server import HttpServer, ServerConfig
model_path, model_name = sys.argv[1], sys.argv[2]
port, io_threads, batch_size, batch_delay_ms, intra_op, num_workers, arena_blk = (
    int(x) for x in sys.argv[3:10]
)
cfg = SessionConfig(
    intra_op_num_threads=intra_op,
    inter_op_num_threads=1,
    graph_optimization_level=OptimizationLevel.All,
    execution_mode=SessionExecutionMode.Sequential,
    providers=[ExecutionProvider.CPU],
)
sess = InferenceSession(model_path, cfg)
srv = HttpServer(ServerConfig(host='127.0.0.1', port=port, io_threads=io_threads))
srv.register_model(model_name, sess)
batcher = None
if batch_size > 1:
    kw = {'arena_block_size': arena_blk} if arena_blk > 0 else {}
    bcfg = DynamicBatcherConfig(
        max_batch_size=batch_size,
        max_batch_delay_ms=batch_delay_ms,
        num_workers=num_workers,
        **kw,
    )
    batcher = DynamicBatcher(sess, bcfg)
    srv.register_batcher(model_name, batcher)
stop = False
def _handle(_s, _f):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _handle)
signal.signal(signal.SIGINT, _handle)
srv.start_async()
while not stop:
    time.sleep(0.05)
srv.stop()
"""
        cmd = [
            sys.executable,
            "-c",
            runner_code,
            str(self.model_path),
            self.model_name,
            str(self.port),
            str(self.io_threads),
            str(self.batch_size),
            str(self.batch_delay_ms),
            str(self.intra_op_threads),
            str(self.num_workers),
            str(self.arena_block_size),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + self.startup_timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                out, err = self._proc.communicate(timeout=2)
                raise RuntimeError(
                    f"Pyreth Python HttpServer exited early (code={self._proc.returncode}).\n"
                    f"stdout: {out}\nstderr: {err}"
                )
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1.0)
                conn.request("GET", "/healthz")
                resp = conn.getresponse()
                _ = resp.read()
                conn.close()
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            time.sleep(0.1)

        self.stop()
        raise TimeoutError(
            f"Timed out waiting for Pyreth Python HttpServer /healthz on port {self.port} ({last_err})"
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()


def print_comparison_table(title: str, entries: list[ComparisonEntry]) -> None:
    """Print a formatted ASCII side-by-side comparison table."""
    print(f"\n=== {title} ===")
    if not entries:
        print("  (no entries)")
        return
    header = (
        f"{'Engine':<14} | {'Mode':<22} | {'B/C':>4} | {'P50(ms)':>9} | {'P95(ms)':>9} | "
        f"{'P99(ms)':>9} | {'Req/s':>9} | {'Samples/s':>10} | {'Tok/s':>10}"
    )
    print(header)
    print("-" * len(header))
    for e in entries:
        print(
            f"{e.engine:<14} | {e.mode:<22} | {e.batch_or_concurrency:>4d} | "
            f"{e.p50_ms:>9.2f} | {e.p95_ms:>9.2f} | {e.p99_ms:>9.2f} | "
            f"{e.requests_per_sec:>9.2f} | {e.samples_per_sec:>10.2f} | "
            f"{e.tokens_per_sec:>10.1f}"
        )


def format_markdown_report(
    *,
    title: str,
    environment: dict[str, Any],
    sections: list[tuple[str, list[ComparisonEntry]]],
) -> str:
    """Format a Markdown comparison report matching `benchmarks/README.md` conventions."""
    lines: list[str] = [f"# {title}", "", "## Environment", ""]
    lines.append("| Property | Value |")
    lines.append("| :--- | :--- |")
    for key in (
        "platform",
        "machine",
        "cpu_count",
        "python_version",
        "pyreth_version",
        "onnxruntime_version",
    ):
        if key in environment and environment[key] != "":
            lines.append(f"| **{key}** | `{environment[key]}` |")
    docker_meta = environment.get("docker")
    if isinstance(docker_meta, dict) and docker_meta.get("available"):
        mem_gib = float(docker_meta.get("mem_total_bytes", 0)) / (1024**3)
        lines.append(
            f"| **Docker / Colima VM** | `{docker_meta.get('architecture')}`, "
            f"`{docker_meta.get('ncpu')}` vCPU, `{mem_gib:.1f}` GiB RAM "
            f"(Docker `{docker_meta.get('docker_version')}`) |"
        )
    lines.append("")

    for sec_title, entries in sections:
        lines.append(f"## {sec_title}")
        lines.append("")
        if not entries:
            lines.append("_No benchmark entries recorded._")
            lines.append("")
            continue
        lines.append(
            "| Engine | Mode | Batch/Conc | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | "
            "Mean (ms) | Req/s | Samples/s | Tokens/s | Avg Batch |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for e in entries:
            lines.append(
                f"| `{e.engine}` | `{e.mode}` | {e.batch_or_concurrency} | "
                f"{e.p50_ms:.2f} | {e.p90_ms:.2f} | {e.p95_ms:.2f} | {e.p99_ms:.2f} | "
                f"{e.mean_ms:.2f} | {e.requests_per_sec:.2f} | {e.samples_per_sec:.2f} | "
                f"{e.tokens_per_sec:.1f} | {e.avg_coalesced_batch:.2f} |"
            )
        lines.append("")

    return "\n".join(lines)
