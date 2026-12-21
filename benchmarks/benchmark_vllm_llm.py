"""3-Way Comparison Benchmark: Pyreth (C++ & Python) vs. vLLM (Docker) on SmolLM2-135M.

Compares `HuggingFaceTB/SmolLM2-135M` using the same prompt sequence length (`seq_len=32`)
and deterministic inputs (`seed=42`) as `benchmarks/benchmark_small_llm.py` across:
  1. `offline_prefill`: Single forward pass / `max_tokens=1` over batch sizes
  2. `offline_decode`: Greedy autoregressive decode (`max_new_tokens=32`) over batch sizes
  3. `http_prefill`: Online HTTP server serving (`pyreth-server` vs `pyreth.server.HttpServer`
     vs `vllm serve` in Docker) at concurrency levels
  4. `http_decode`: Online HTTP server autoregressive decode (`max_new_tokens=32`, greedy)
"""

import argparse
import http.client
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

_BENCHMARKS_DIR = str(Path(__file__).resolve().parent)
if _BENCHMARKS_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARKS_DIR)

from benchmark_small_llm import (
    DEFAULT_MODEL_ID,
    DEFAULT_SEQ_LEN,
    CausalLMPrefillWrapper,
    export_small_llm_to_onnx,
)
from common import (
    DEFAULT_CACHE_DIR,
    benchmark_async_thread_pool,
    benchmark_dynamic_batcher_serving,
    benchmark_sync_session,
    compute_recommended_arena_block_size,
    create_default_session,
)
from pyreth import Tensor
from vllm_comparison_common import (
    DEFAULT_FIXTURE_DIR,
    ComparisonEntry,
    PyrethCppServerProcess,
    PyrethPythonServerProcess,
    collect_host_metadata,
    generate_token_fixture,
    print_comparison_table,
    run_pyreth_cpp_offline,
    summarize_latencies,
)
from vllm_docker.docker_manager import (
    DEFAULT_VLLM_CPU_IMAGE,
    VllmDockerServer,
    ensure_vllm_image,
    inspect_docker_host,
    run_vllm_offline_in_docker,
)

WORKLOAD_NAME = "smollm2_135m"


def export_small_llm_dynamic_seq_to_onnx(
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    seq_len: int = DEFAULT_SEQ_LEN,
    force_export: bool = False,
) -> tuple[Path, int]:
    """Export SmolLM2 with dynamic `[batch_size, seq_len]` axes for true autoregressive decode."""
    import onnx
    import torch
    from transformers import AutoModelForCausalLM

    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_id.replace("/", "__").replace("-", "_")
    onnx_path = cache_dir / f"small_llm__{safe_name}__dynseq.onnx"

    if onnx_path.exists() and not force_export:
        session = create_default_session(onnx_path)
        out_info = session.get_output_info("logits")
        return onnx_path, int(out_info.shape[2])

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    hf_model.eval()
    vocab_size = int(getattr(hf_model.config, "vocab_size", 49152))
    wrapper = CausalLMPrefillWrapper(hf_model).eval()

    dummy_ids = torch.randint(10, vocab_size - 10, (2, seq_len), dtype=torch.int64)
    dummy_mask = torch.ones((2, seq_len), dtype=torch.int64)
    tmp_path = onnx_path.with_suffix(".tmp.onnx")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(tmp_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size", 1: "seq_len"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx_proto = onnx.load(str(tmp_path), load_external_data=True)
    onnx.save_model(onnx_proto, str(onnx_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    Path(f"{tmp_path}.data").unlink(missing_ok=True)
    return onnx_path, vocab_size


def _make_pyreth_input_builder(
    prompts: list[list[int]],
) -> Any:
    prompts_np = np.asarray(prompts, dtype=np.int64)
    seq_len = prompts_np.shape[1]
    cache: dict[int, dict[str, Tensor]] = {}

    def _build(batch_size: int) -> dict[str, Tensor]:
        if batch_size not in cache:
            idxs = [i % len(prompts) for i in range(batch_size)]
            ids_arr = np.ascontiguousarray(prompts_np[idxs], dtype=np.int64)
            mask_arr = np.ones((batch_size, seq_len), dtype=np.int64)
            cache[batch_size] = {
                "input_ids": Tensor.from_numpy(ids_arr),
                "attention_mask": Tensor.from_numpy(mask_arr),
            }
        return cache[batch_size]

    return _build


def _run_pyreth_python_offline_prefill(
    *,
    onnx_path: Path,
    prompts: list[list[int]],
    batch_sizes: list[int],
    warmup: int,
    iterations: int,
    dynamic_requests: int,
    intra_op_threads: int,
    num_workers: int,
) -> list[ComparisonEntry]:
    session = create_default_session(onnx_path, intra_op_threads=intra_op_threads)
    input_builder = _make_pyreth_input_builder(prompts)
    seq_len = len(prompts[0])
    arena_block = compute_recommended_arena_block_size(
        session, input_builder=input_builder, max_batch_size=max(batch_sizes)
    )
    bs_tuple = tuple(batch_sizes)

    all_raw = [
        *benchmark_sync_session(
            session,
            input_builder=input_builder,
            batch_sizes=bs_tuple,
            warmup=warmup,
            iterations=iterations,
            use_arena=False,
            arena_block_size=arena_block,
        ),
        *benchmark_sync_session(
            session,
            input_builder=input_builder,
            batch_sizes=bs_tuple,
            warmup=warmup,
            iterations=iterations,
            use_arena=True,
            arena_block_size=arena_block,
        ),
        *benchmark_async_thread_pool(
            session,
            input_builder=input_builder,
            batch_sizes=bs_tuple,
            warmup=warmup,
            iterations=iterations,
            num_workers=num_workers,
            arena_block_size=arena_block,
        ),
        *benchmark_dynamic_batcher_serving(
            session,
            input_builder=input_builder,
            batch_sizes=bs_tuple,
            total_requests=dynamic_requests,
            num_workers=num_workers,
            arena_block_size=arena_block,
        ),
    ]

    entries: list[ComparisonEntry] = []
    for raw in all_raw:
        entries.append(
            ComparisonEntry(
                engine="pyreth_python",
                workload=WORKLOAD_NAME,
                task="offline_prefill",
                mode=raw.mode,
                batch_or_concurrency=raw.batch_size,
                p50_ms=raw.p50_ms,
                p90_ms=raw.p90_ms,
                p95_ms=raw.p99_ms,
                p99_ms=raw.p99_ms,
                mean_ms=raw.p50_ms,
                requests_per_sec=raw.requests_per_sec,
                samples_per_sec=raw.samples_per_sec,
                tokens_per_sec=round(raw.samples_per_sec * seq_len, 1),
                avg_coalesced_batch=raw.avg_coalesced_batch,
            )
        )
    return entries


def _run_pyreth_python_offline_decode(
    *,
    dyn_onnx_path: Path,
    prompts: list[list[int]],
    batch_sizes: list[int],
    warmup: int,
    iterations: int,
    max_new_tokens: int,
    intra_op_threads: int,
) -> list[ComparisonEntry]:
    session = create_default_session(dyn_onnx_path, intra_op_threads=intra_op_threads)
    prompts_np = np.asarray(prompts, dtype=np.int64)
    entries: list[ComparisonEntry] = []

    def _decode_batch(batch_size: int) -> None:
        idxs = [i % len(prompts) for i in range(batch_size)]
        seq = np.ascontiguousarray(prompts_np[idxs], dtype=np.int64)
        for _ in range(max_new_tokens):
            mask = np.ones_like(seq, dtype=np.int64)
            logits = session.run_numpy(
                {
                    "input_ids": Tensor.from_numpy(seq),
                    "attention_mask": Tensor.from_numpy(mask),
                }
            )[0]
            next_tok = np.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(
                np.int64
            )
            seq = np.ascontiguousarray(np.concatenate([seq, next_tok], axis=1))

    for b in batch_sizes:
        for _ in range(warmup):
            _decode_batch(b)
        latencies_ms: list[float] = []
        wall_start = time.perf_counter()
        for _ in range(iterations):
            t0 = time.perf_counter()
            _decode_batch(b)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_wall_s = time.perf_counter() - wall_start
        entries.append(
            summarize_latencies(
                engine="pyreth_python",
                workload=WORKLOAD_NAME,
                task="offline_decode",
                mode="greedy_decode",
                batch_or_concurrency=b,
                latencies_ms=latencies_ms,
                total_wall_s=total_wall_s,
                total_requests=iterations,
                total_samples=iterations * b,
                total_tokens=iterations * b * max_new_tokens,
                avg_coalesced_batch=float(b),
            )
        )
    return entries


def _kserve_llm_payload(token_ids: list[int]) -> bytes:
    seq_len = len(token_ids)
    return json.dumps(
        {
            "inputs": [
                {
                    "name": "input_ids",
                    "shape": [1, seq_len],
                    "datatype": "INT64",
                    "data": token_ids,
                },
                {
                    "name": "attention_mask",
                    "shape": [1, seq_len],
                    "datatype": "INT64",
                    "data": [1] * seq_len,
                },
            ]
        }
    ).encode("utf-8")


def _pyreth_http_prefill_worker(
    port: int,
    model_name: str,
    mode: str,
    payload: bytes,
    num_requests: int,
) -> list[float]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {
        "Content-Type": "application/json",
        "X-Pyreth-Execution-Mode": mode,
        "Connection": "keep-alive",
    }
    path = f"/v1/models/{model_name}/infer"
    latencies: list[float] = []
    try:
        for _ in range(num_requests):
            t0 = time.perf_counter()
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            _ = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"Pyreth HTTP {resp.status} in mode={mode}")
            latencies.append((time.perf_counter() - t0) * 1000.0)
    finally:
        conn.close()
    return latencies


def _pyreth_http_decode_worker(
    port: int,
    model_name: str,
    mode: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    num_requests: int,
) -> list[float]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    headers = {
        "Content-Type": "application/json",
        "X-Pyreth-Execution-Mode": mode,
        "Connection": "keep-alive",
    }
    path = f"/v1/models/{model_name}/infer"
    latencies: list[float] = []
    try:
        for _ in range(num_requests):
            seq = list(prompt_ids)
            t0 = time.perf_counter()
            for _ in range(max_new_tokens):
                body = _kserve_llm_payload(seq)
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"Pyreth HTTP decode {resp.status}")
                parsed = json.loads(raw)
                out = parsed["outputs"][0]
                shape = out["shape"]
                vocab_size = int(shape[-1])
                last_offset = (int(shape[1]) - 1) * vocab_size
                last_logits = out["data"][last_offset : last_offset + vocab_size]
                next_tok = int(np.argmax(np.asarray(last_logits, dtype=np.float32)))
                seq.append(next_tok)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    finally:
        conn.close()
    return latencies


def _vllm_http_worker(
    port: int,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
    num_requests: int,
) -> list[float]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "min_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
        }
    ).encode("utf-8")
    latencies: list[float] = []
    try:
        for _ in range(num_requests):
            t0 = time.perf_counter()
            conn.request("POST", "/v1/completions", body=payload, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError(
                    f"vLLM HTTP {resp.status}: {body.decode('utf-8', errors='replace')[:300]}"
                )
            latencies.append((time.perf_counter() - t0) * 1000.0)
    finally:
        conn.close()
    return latencies


def _run_concurrent_http(
    worker_fn: Any,
    concurrency: int,
    total_requests: int,
) -> tuple[float, list[float]]:
    base = total_requests // concurrency
    rem = total_requests % concurrency
    counts = [base + (1 if i < rem else 0) for i in range(concurrency)]
    counts = [c for c in counts if c > 0]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(counts)) as pool:
        futs = [pool.submit(worker_fn, c) for c in counts]
        latencies: list[float] = []
        for f in futs:
            latencies.extend(f.result())
    return time.perf_counter() - t0, latencies


def _convert_entries(
    raw_entries: list[dict[str, Any]],
    *,
    engine: str,
    task: str,
) -> list[ComparisonEntry]:
    return [
        ComparisonEntry(
            engine=engine,
            workload=WORKLOAD_NAME,
            task=task,
            mode=str(e["mode"]),
            batch_or_concurrency=int(e["batch_size"]),
            p50_ms=float(e["p50_ms"]),
            p90_ms=float(e["p90_ms"]),
            p95_ms=float(e["p95_ms"]),
            p99_ms=float(e["p99_ms"]),
            mean_ms=float(e["mean_ms"]),
            requests_per_sec=float(e["requests_per_sec"]),
            samples_per_sec=float(e["samples_per_sec"]),
            tokens_per_sec=float(e["tokens_per_sec"]),
            avg_coalesced_batch=float(e.get("avg_coalesced_batch", 1.0)),
        )
        for e in raw_entries
    ]


def run_llm_comparison(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    seq_len: int = DEFAULT_SEQ_LEN,
    engines: tuple[str, ...] = ("pyreth_cpp", "pyreth_python", "vllm_docker"),
    modes: tuple[str, ...] = (
        "offline_prefill",
        "offline_decode",
        "http_prefill",
        "http_decode",
    ),
    prefill_batch_sizes: list[int] | None = None,
    decode_batch_sizes: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    warmup: int = 1,
    iterations: int = 4,
    dynamic_requests: int = 32,
    http_requests: int = 16,
    max_new_tokens: int = 32,
    cpu_threads: int = 1,
    num_workers: int = 4,
    vllm_image: str = DEFAULT_VLLM_CPU_IMAGE,
    build_vllm_image: bool = False,
    vllm_cpus: int | None = None,
    vllm_dtype: str = "float32",
) -> dict[str, Any]:
    """Run all selected SmolLM2-135M comparison benchmarks across selected engines."""
    prefill_bs = prefill_batch_sizes or [1, 2, 4, 8, 16]
    decode_bs = decode_batch_sizes or [1, 2, 4]
    concurrencies = concurrency_levels or [1, 4, 8]

    prefill_onnx, resolved_seq, vocab_size = export_small_llm_to_onnx(
        model_id=model_id,
        seq_len=seq_len,
        verify_numerics=False,
    )
    dyn_onnx: Path | None = None
    if "offline_decode" in modes or "http_decode" in modes:
        dyn_onnx, _ = export_small_llm_dynamic_seq_to_onnx(
            model_id=model_id,
            seq_len=resolved_seq,
        )

    fixture_json, fixture_txt, prompts = generate_token_fixture(
        name="smollm2_135m",
        seq_len=resolved_seq,
        num_prompts=max(max(prefill_bs), max(decode_bs), 64),
        vocab_low=10,
        vocab_high=max(100, vocab_size - 10),
        seed=42,
    )

    docker_info = inspect_docker_host() if "vllm_docker" in engines else None
    if "vllm_docker" in engines:
        if docker_info is None or not docker_info.available:
            raise RuntimeError(
                f"Docker/Colima is not available for vllm_docker: {getattr(docker_info, 'error', '')}"
            )
        ensure_vllm_image(vllm_image, build_if_missing=build_vllm_image)

    results_by_task: dict[str, list[ComparisonEntry]] = {m: [] for m in modes}

    with tempfile.TemporaryDirectory(
        prefix="pyreth_vllm_llm_", dir=DEFAULT_FIXTURE_DIR
    ) as tmp_dir:
        tmp = Path(tmp_dir)

        # 1. Offline Prefill
        if "offline_prefill" in modes:
            if "pyreth_cpp" in engines:
                cpp_raw = run_pyreth_cpp_offline(
                    model_path=prefill_onnx,
                    task="llm_prefill",
                    inputs_txt=fixture_txt,
                    json_out=tmp / "cpp_prefill.json",
                    batch_sizes=prefill_bs,
                    warmup=warmup,
                    iterations=iterations,
                    dynamic_requests=dynamic_requests,
                    num_workers=num_workers,
                    intra_op_threads=cpu_threads,
                )
                results_by_task["offline_prefill"].extend(
                    _convert_entries(
                        cpp_raw["entries"], engine="pyreth_cpp", task="offline_prefill"
                    )
                )

            if "pyreth_python" in engines:
                results_by_task["offline_prefill"].extend(
                    _run_pyreth_python_offline_prefill(
                        onnx_path=prefill_onnx,
                        prompts=prompts,
                        batch_sizes=prefill_bs,
                        warmup=warmup,
                        iterations=iterations,
                        dynamic_requests=dynamic_requests,
                        intra_op_threads=cpu_threads,
                        num_workers=num_workers,
                    )
                )

            if "vllm_docker" in engines:
                vllm_raw = run_vllm_offline_in_docker(
                    image=vllm_image,
                    model=model_id,
                    task="llm_prefill",
                    inputs_json=fixture_json,
                    json_out=tmp / "vllm_prefill.json",
                    batch_sizes=prefill_bs,
                    warmup=warmup,
                    iterations=iterations,
                    dtype=vllm_dtype,
                    cpus=vllm_cpus,
                    omp_threads=cpu_threads if cpu_threads > 1 else None,
                )
                results_by_task["offline_prefill"].extend(
                    _convert_entries(
                        vllm_raw["entries"],
                        engine="vllm_docker",
                        task="offline_prefill",
                    )
                )

        # 2. Offline Autoregressive Decode
        if "offline_decode" in modes and dyn_onnx is not None:
            if "pyreth_cpp" in engines:
                cpp_raw = run_pyreth_cpp_offline(
                    model_path=dyn_onnx,
                    task="llm_decode",
                    inputs_txt=fixture_txt,
                    json_out=tmp / "cpp_decode.json",
                    batch_sizes=decode_bs,
                    warmup=warmup,
                    iterations=iterations,
                    max_new_tokens=max_new_tokens,
                    intra_op_threads=cpu_threads,
                )
                results_by_task["offline_decode"].extend(
                    _convert_entries(
                        cpp_raw["entries"], engine="pyreth_cpp", task="offline_decode"
                    )
                )

            if "pyreth_python" in engines:
                results_by_task["offline_decode"].extend(
                    _run_pyreth_python_offline_decode(
                        dyn_onnx_path=dyn_onnx,
                        prompts=prompts,
                        batch_sizes=decode_bs,
                        warmup=warmup,
                        iterations=iterations,
                        max_new_tokens=max_new_tokens,
                        intra_op_threads=cpu_threads,
                    )
                )

            if "vllm_docker" in engines:
                vllm_raw = run_vllm_offline_in_docker(
                    image=vllm_image,
                    model=model_id,
                    task="llm_decode",
                    inputs_json=fixture_json,
                    json_out=tmp / "vllm_decode.json",
                    batch_sizes=decode_bs,
                    warmup=warmup,
                    iterations=iterations,
                    max_new_tokens=max_new_tokens,
                    dtype=vllm_dtype,
                    cpus=vllm_cpus,
                    omp_threads=cpu_threads if cpu_threads > 1 else None,
                )
                results_by_task["offline_decode"].extend(
                    _convert_entries(
                        vllm_raw["entries"], engine="vllm_docker", task="offline_decode"
                    )
                )

        # 3 & 4. Online HTTP Serving (Prefill + Decode)
        prompt0 = prompts[0]
        prefill_payload = _kserve_llm_payload(prompt0)
        session_probe = create_default_session(prefill_onnx, intra_op_threads=1)
        prefill_arena = compute_recommended_arena_block_size(
            session_probe, max_batch_size=16
        )
        del session_probe

        if "http_prefill" in modes:
            if "pyreth_cpp" in engines:
                with PyrethCppServerProcess(
                    model_path=prefill_onnx,
                    model_name="smollm2",
                    batch_size=16,
                    batch_delay_ms=2,
                    intra_op_threads=cpu_threads,
                    arena_block_size=prefill_arena,
                ) as srv:
                    _pyreth_http_prefill_worker(
                        srv.port, "smollm2", "batch", prefill_payload, 1
                    )
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=srv.port: _pyreth_http_prefill_worker(
                                p, "smollm2", "batch", prefill_payload, n
                            ),
                            conc,
                            http_requests,
                        )
                        results_by_task["http_prefill"].append(
                            summarize_latencies(
                                engine="pyreth_cpp",
                                workload=WORKLOAD_NAME,
                                task="http_prefill",
                                mode="http_json_batch",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=http_requests,
                                total_samples=http_requests,
                                total_tokens=http_requests * resolved_seq,
                            )
                        )

            if "pyreth_python" in engines:
                with PyrethPythonServerProcess(
                    model_path=prefill_onnx,
                    model_name="smollm2",
                    batch_size=16,
                    batch_delay_ms=2,
                    intra_op_threads=cpu_threads,
                    num_workers=num_workers,
                    arena_block_size=prefill_arena,
                ) as srv:
                    _pyreth_http_prefill_worker(
                        srv.port, "smollm2", "batch", prefill_payload, 1
                    )
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=srv.port: _pyreth_http_prefill_worker(
                                p, "smollm2", "batch", prefill_payload, n
                            ),
                            conc,
                            http_requests,
                        )
                        results_by_task["http_prefill"].append(
                            summarize_latencies(
                                engine="pyreth_python",
                                workload=WORKLOAD_NAME,
                                task="http_prefill",
                                mode="http_json_batch",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=http_requests,
                                total_samples=http_requests,
                                total_tokens=http_requests * resolved_seq,
                            )
                        )

        if "http_decode" in modes and dyn_onnx is not None:
            decode_reqs = max(4, http_requests // 2)
            if "pyreth_cpp" in engines:
                with PyrethCppServerProcess(
                    model_path=dyn_onnx,
                    model_name="smollm2_dyn",
                    batch_size=1,
                    intra_op_threads=cpu_threads,
                ) as srv:
                    _pyreth_http_decode_worker(
                        srv.port, "smollm2_dyn", "async", prompt0, 2, 1
                    )
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=srv.port: _pyreth_http_decode_worker(
                                p, "smollm2_dyn", "async", prompt0, max_new_tokens, n
                            ),
                            conc,
                            decode_reqs,
                        )
                        results_by_task["http_decode"].append(
                            summarize_latencies(
                                engine="pyreth_cpp",
                                workload=WORKLOAD_NAME,
                                task="http_decode",
                                mode="http_json_decode",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=decode_reqs,
                                total_samples=decode_reqs,
                                total_tokens=decode_reqs * max_new_tokens,
                            )
                        )

            if "pyreth_python" in engines:
                with PyrethPythonServerProcess(
                    model_path=dyn_onnx,
                    model_name="smollm2_dyn",
                    batch_size=1,
                    intra_op_threads=cpu_threads,
                ) as srv:
                    _pyreth_http_decode_worker(
                        srv.port, "smollm2_dyn", "async", prompt0, 2, 1
                    )
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=srv.port: _pyreth_http_decode_worker(
                                p, "smollm2_dyn", "async", prompt0, max_new_tokens, n
                            ),
                            conc,
                            decode_reqs,
                        )
                        results_by_task["http_decode"].append(
                            summarize_latencies(
                                engine="pyreth_python",
                                workload=WORKLOAD_NAME,
                                task="http_decode",
                                mode="http_json_decode",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=decode_reqs,
                                total_samples=decode_reqs,
                                total_tokens=decode_reqs * max_new_tokens,
                            )
                        )

        # Single vLLM Docker server instance serves both http_prefill and http_decode
        if "vllm_docker" in engines and (
            "http_prefill" in modes or "http_decode" in modes
        ):
            with VllmDockerServer(
                image=vllm_image,
                model=model_id,
                cpus=vllm_cpus,
                omp_threads=cpu_threads if cpu_threads > 1 else None,
                dtype=vllm_dtype,
                max_model_len=max(128, resolved_seq + max_new_tokens + 16),
            ) as vllm_srv:
                _vllm_http_worker(vllm_srv.port, model_id, prompt0, 1, 1)
                if "http_prefill" in modes:
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=vllm_srv.port: _vllm_http_worker(
                                p, model_id, prompt0, 1, n
                            ),
                            conc,
                            http_requests,
                        )
                        results_by_task["http_prefill"].append(
                            summarize_latencies(
                                engine="vllm_docker",
                                workload=WORKLOAD_NAME,
                                task="http_prefill",
                                mode="vllm_http_prefill",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=http_requests,
                                total_samples=http_requests,
                                total_tokens=http_requests * resolved_seq,
                            )
                        )

                if "http_decode" in modes:
                    decode_reqs = max(4, http_requests // 2)
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=vllm_srv.port: _vllm_http_worker(
                                p, model_id, prompt0, max_new_tokens, n
                            ),
                            conc,
                            decode_reqs,
                        )
                        results_by_task["http_decode"].append(
                            summarize_latencies(
                                engine="vllm_docker",
                                workload=WORKLOAD_NAME,
                                task="http_decode",
                                mode="vllm_http_decode",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=decode_reqs,
                                total_samples=decode_reqs,
                                total_tokens=decode_reqs * max_new_tokens,
                            )
                        )

    return {
        "workload": WORKLOAD_NAME,
        "model_id": model_id,
        "seq_len": resolved_seq,
        "max_new_tokens": max_new_tokens,
        "environment": collect_host_metadata(docker_info),
        "results": {k: [asdict(e) for e in v] for k, v in results_by_task.items()},
        "_entries": results_by_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pyreth (C++ & Python) vs. vLLM (Docker) SmolLM2-135M Benchmark"
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument(
        "--engines", type=str, default="pyreth_cpp,pyreth_python,vllm_docker"
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="offline_prefill,offline_decode,http_prefill,http_decode",
    )
    parser.add_argument("--batch-sizes", type=str, default="1,2,4,8,16")
    parser.add_argument("--decode-batch-sizes", type=str, default="1,2,4")
    parser.add_argument("--concurrency", type=str, default="1,4,8")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--dynamic-requests", type=int, default=32)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--vllm-image", type=str, default=DEFAULT_VLLM_CPU_IMAGE)
    parser.add_argument("--build-vllm-image", action="store_true")
    parser.add_argument("--vllm-cpus", type=int, default=None)
    parser.add_argument("--vllm-dtype", type=str, default="float32")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_llm_comparison(
        model_id=args.model_id,
        seq_len=args.seq_len,
        engines=tuple(x.strip() for x in args.engines.split(",") if x.strip()),
        modes=tuple(x.strip() for x in args.modes.split(",") if x.strip()),
        prefill_batch_sizes=[int(x) for x in args.batch_sizes.split(",") if x.strip()],
        decode_batch_sizes=[
            int(x) for x in args.decode_batch_sizes.split(",") if x.strip()
        ],
        concurrency_levels=[int(x) for x in args.concurrency.split(",") if x.strip()],
        warmup=args.warmup,
        iterations=args.iterations,
        dynamic_requests=args.dynamic_requests,
        http_requests=args.requests,
        max_new_tokens=args.max_new_tokens,
        cpu_threads=args.cpu_threads,
        vllm_image=args.vllm_image,
        build_vllm_image=args.build_vllm_image,
        vllm_cpus=args.vllm_cpus,
        vllm_dtype=args.vllm_dtype,
    )
    entries_by_task: dict[str, list[ComparisonEntry]] = report.pop("_entries")
    for task_name, entries in entries_by_task.items():
        print_comparison_table(f"SmolLM2-135M — {task_name}", entries)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
