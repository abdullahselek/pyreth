"""3-Way Comparison Benchmark: Pyreth (C++ & Python) vs. vLLM (Docker) on bert-tiny.

Compares `prajjwal1/bert-tiny` configured for continuous regression (`num_labels=1`,
`problem_type="regression"`, `seq_len=32`) using the same deterministic inputs (`seed=42`)
as `benchmarks/benchmark_regression.py` across:
  1. `offline_regression`: Batch inference across batch sizes (1, 2, 4, 8, 16, 32, 64)
  2. `http_regression`: Online HTTP server serving (`pyreth-server` vs `pyreth.server.HttpServer`
     vs `vllm serve --runner pooling` in Docker) at concurrency levels (1, 4, 8)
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

from benchmark_regression import (
    DEFAULT_MODEL_ID,
    DEFAULT_SEQ_LEN,
    _load_regression_model,
    export_regression_to_onnx,
)
from common import (
    benchmark_async_thread_pool,
    benchmark_dynamic_batcher_serving,
    benchmark_sync_session,
    compute_recommended_arena_block_size,
    create_default_session,
)
from pyreth import Tensor
from vllm_comparison_common import (
    DEFAULT_FIXTURE_DIR,
    DEFAULT_HF_CACHE_DIR,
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

WORKLOAD_NAME = "bert_tiny_regression"


def prepare_local_bert_regression_hf_dir(
    model_id: str = DEFAULT_MODEL_ID,
    hf_cache_dir: Path = DEFAULT_HF_CACHE_DIR,
    force: bool = False,
) -> Path:
    """Materialize a vLLM-compatible HuggingFace directory for `prajjwal1/bert-tiny` regression.

    Upstream `prajjwal1/bert-tiny` omits `model_type` and `architectures` in `config.json`.
    Saving `_load_regression_model()` + its tokenizer produces a clean `BertForSequenceClassification`
    directory that vLLM's pooling runner loads directly.
    """
    target_dir = hf_cache_dir / "bert_tiny_regression"
    config_file = target_dir / "config.json"
    if config_file.exists() and not force:
        return target_dir

    from huggingface_hub import hf_hub_download
    from transformers import BertTokenizer

    target_dir.mkdir(parents=True, exist_ok=True)
    model = _load_regression_model(model_id)
    model.eval()
    model.save_pretrained(target_dir)
    try:
        tokenizer = BertTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(target_dir)
    except Exception:  # noqa: BLE001
        vocab_path = hf_hub_download(repo_id=model_id, filename="vocab.txt")
        tokenizer = BertTokenizer(vocab_file=vocab_path)
        tokenizer.save_pretrained(target_dir)

    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    cfg["model_type"] = "bert"
    cfg["architectures"] = ["BertForSequenceClassification"]
    cfg["num_labels"] = 1
    cfg["problem_type"] = "regression"
    config_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return target_dir


def _make_pyreth_input_builder(prompts: list[list[int]]) -> Any:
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


def _kserve_bert_payload(token_ids: list[int]) -> bytes:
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


def _pyreth_http_worker(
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


def _vllm_classify_http_worker(
    port: int,
    model: str,
    prompt_ids: list[int],
    num_requests: int,
) -> list[float]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    payload = json.dumps({"model": model, "input": prompt_ids}).encode("utf-8")
    latencies: list[float] = []
    try:
        for _ in range(num_requests):
            t0 = time.perf_counter()
            conn.request("POST", "/classify", body=payload, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError(
                    f"vLLM /classify HTTP {resp.status}: "
                    f"{body.decode('utf-8', errors='replace')[:300]}"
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


def run_regression_comparison(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    seq_len: int = DEFAULT_SEQ_LEN,
    engines: tuple[str, ...] = ("pyreth_cpp", "pyreth_python", "vllm_docker"),
    modes: tuple[str, ...] = ("offline_regression", "http_regression"),
    batch_sizes: list[int] | None = None,
    concurrency_levels: list[int] | None = None,
    warmup: int = 3,
    iterations: int = 10,
    dynamic_requests: int = 64,
    http_requests: int = 64,
    cpu_threads: int = 1,
    num_workers: int = 4,
    vllm_image: str = DEFAULT_VLLM_CPU_IMAGE,
    build_vllm_image: bool = False,
    vllm_cpus: int | None = None,
    vllm_dtype: str = "float32",
) -> dict[str, Any]:
    """Run all selected `prajjwal1/bert-tiny` regression benchmarks across selected engines."""
    bs_list = batch_sizes or [1, 2, 4, 8, 16, 32, 64]
    concurrencies = concurrency_levels or [1, 4, 8]

    onnx_path, resolved_seq = export_regression_to_onnx(
        model_id=model_id,
        seq_len=seq_len,
        verify_numerics=False,
    )
    fixture_json, fixture_txt, prompts = generate_token_fixture(
        name="bert_tiny_regression",
        seq_len=resolved_seq,
        num_prompts=max(max(bs_list), 64),
        vocab_low=10,
        vocab_high=1000,
        seed=42,
    )

    docker_info = inspect_docker_host() if "vllm_docker" in engines else None
    hf_local_dir: Path | None = None
    if "vllm_docker" in engines:
        if docker_info is None or not docker_info.available:
            raise RuntimeError(
                f"Docker/Colima is not available for vllm_docker: {getattr(docker_info, 'error', '')}"
            )
        ensure_vllm_image(vllm_image, build_if_missing=build_vllm_image)
        hf_local_dir = prepare_local_bert_regression_hf_dir(model_id=model_id)

    results_by_task: dict[str, list[ComparisonEntry]] = {m: [] for m in modes}

    with tempfile.TemporaryDirectory(
        prefix="pyreth_vllm_bert_", dir=DEFAULT_FIXTURE_DIR
    ) as tmp_dir:
        tmp = Path(tmp_dir)

        # 1. Offline Regression
        if "offline_regression" in modes:
            if "pyreth_cpp" in engines:
                cpp_raw = run_pyreth_cpp_offline(
                    model_path=onnx_path,
                    task="regression",
                    inputs_txt=fixture_txt,
                    json_out=tmp / "cpp_reg.json",
                    batch_sizes=bs_list,
                    warmup=warmup,
                    iterations=iterations,
                    dynamic_requests=dynamic_requests,
                    num_workers=num_workers,
                    intra_op_threads=cpu_threads,
                )
                results_by_task["offline_regression"].extend(
                    _convert_entries(
                        cpp_raw["entries"],
                        engine="pyreth_cpp",
                        task="offline_regression",
                    )
                )

            if "pyreth_python" in engines:
                sess = create_default_session(onnx_path, intra_op_threads=cpu_threads)
                input_builder = _make_pyreth_input_builder(prompts)
                arena_block = compute_recommended_arena_block_size(
                    sess, input_builder=input_builder, max_batch_size=max(bs_list)
                )
                bs_tuple = tuple(bs_list)
                raw_py = [
                    *benchmark_sync_session(
                        sess,
                        input_builder=input_builder,
                        batch_sizes=bs_tuple,
                        warmup=warmup,
                        iterations=iterations,
                        use_arena=False,
                        arena_block_size=arena_block,
                    ),
                    *benchmark_sync_session(
                        sess,
                        input_builder=input_builder,
                        batch_sizes=bs_tuple,
                        warmup=warmup,
                        iterations=iterations,
                        use_arena=True,
                        arena_block_size=arena_block,
                    ),
                    *benchmark_async_thread_pool(
                        sess,
                        input_builder=input_builder,
                        batch_sizes=bs_tuple,
                        warmup=warmup,
                        iterations=iterations,
                        num_workers=num_workers,
                        arena_block_size=arena_block,
                    ),
                    *benchmark_dynamic_batcher_serving(
                        sess,
                        input_builder=input_builder,
                        batch_sizes=bs_tuple,
                        total_requests=dynamic_requests,
                        num_workers=num_workers,
                        arena_block_size=arena_block,
                    ),
                ]
                for r in raw_py:
                    results_by_task["offline_regression"].append(
                        ComparisonEntry(
                            engine="pyreth_python",
                            workload=WORKLOAD_NAME,
                            task="offline_regression",
                            mode=r.mode,
                            batch_or_concurrency=r.batch_size,
                            p50_ms=r.p50_ms,
                            p90_ms=r.p90_ms,
                            p95_ms=r.p99_ms,
                            p99_ms=r.p99_ms,
                            mean_ms=r.p50_ms,
                            requests_per_sec=r.requests_per_sec,
                            samples_per_sec=r.samples_per_sec,
                            tokens_per_sec=round(r.samples_per_sec * resolved_seq, 1),
                            avg_coalesced_batch=r.avg_coalesced_batch,
                        )
                    )

            if "vllm_docker" in engines and hf_local_dir is not None:
                vllm_raw = run_vllm_offline_in_docker(
                    image=vllm_image,
                    model="/hf_models/bert_tiny_regression",
                    task="regression",
                    inputs_json=fixture_json,
                    json_out=tmp / "vllm_reg.json",
                    batch_sizes=bs_list,
                    warmup=warmup,
                    iterations=iterations,
                    dtype=vllm_dtype,
                    cpus=vllm_cpus,
                    omp_threads=cpu_threads if cpu_threads > 1 else None,
                    extra_mounts=[(hf_local_dir.parent, "/hf_models", "ro")],
                )
                results_by_task["offline_regression"].extend(
                    _convert_entries(
                        vllm_raw["entries"],
                        engine="vllm_docker",
                        task="offline_regression",
                    )
                )

        # 2. Online HTTP Regression
        if "http_regression" in modes:
            prompt0 = prompts[0]
            payload = _kserve_bert_payload(prompt0)

            if "pyreth_cpp" in engines:
                with PyrethCppServerProcess(
                    model_path=onnx_path,
                    model_name="bert_tiny",
                    batch_size=16,
                    batch_delay_ms=2,
                    intra_op_threads=cpu_threads,
                ) as srv:
                    _pyreth_http_worker(srv.port, "bert_tiny", "batch", payload, 2)
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=srv.port: _pyreth_http_worker(
                                p, "bert_tiny", "batch", payload, n
                            ),
                            conc,
                            http_requests,
                        )
                        results_by_task["http_regression"].append(
                            summarize_latencies(
                                engine="pyreth_cpp",
                                workload=WORKLOAD_NAME,
                                task="http_regression",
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
                    model_path=onnx_path,
                    model_name="bert_tiny",
                    batch_size=16,
                    batch_delay_ms=2,
                    intra_op_threads=cpu_threads,
                    num_workers=num_workers,
                ) as srv:
                    _pyreth_http_worker(srv.port, "bert_tiny", "batch", payload, 2)
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=srv.port: _pyreth_http_worker(
                                p, "bert_tiny", "batch", payload, n
                            ),
                            conc,
                            http_requests,
                        )
                        results_by_task["http_regression"].append(
                            summarize_latencies(
                                engine="pyreth_python",
                                workload=WORKLOAD_NAME,
                                task="http_regression",
                                mode="http_json_batch",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=http_requests,
                                total_samples=http_requests,
                                total_tokens=http_requests * resolved_seq,
                            )
                        )

            if "vllm_docker" in engines and hf_local_dir is not None:
                model_in_container = "/hf_models/bert_tiny_regression"
                with VllmDockerServer(
                    image=vllm_image,
                    model=model_in_container,
                    cpus=vllm_cpus,
                    omp_threads=cpu_threads if cpu_threads > 1 else None,
                    dtype=vllm_dtype,
                    max_model_len=128,
                    extra_vllm_args=["--runner", "pooling"],
                    extra_mounts=[(hf_local_dir.parent, "/hf_models", "ro")],
                ) as vllm_srv:
                    _vllm_classify_http_worker(
                        vllm_srv.port, model_in_container, prompt0, 2
                    )
                    for conc in concurrencies:
                        wall_s, lats = _run_concurrent_http(
                            lambda n, p=vllm_srv.port: _vllm_classify_http_worker(
                                p, model_in_container, prompt0, n
                            ),
                            conc,
                            http_requests,
                        )
                        results_by_task["http_regression"].append(
                            summarize_latencies(
                                engine="vllm_docker",
                                workload=WORKLOAD_NAME,
                                task="http_regression",
                                mode="vllm_http_classify",
                                batch_or_concurrency=conc,
                                latencies_ms=lats,
                                total_wall_s=wall_s,
                                total_requests=http_requests,
                                total_samples=http_requests,
                                total_tokens=http_requests * resolved_seq,
                            )
                        )

    return {
        "workload": WORKLOAD_NAME,
        "model_id": model_id,
        "seq_len": resolved_seq,
        "environment": collect_host_metadata(docker_info),
        "results": {k: [asdict(e) for e in v] for k, v in results_by_task.items()},
        "_entries": results_by_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pyreth (C++ & Python) vs. vLLM (Docker) bert-tiny Regression Benchmark"
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument(
        "--engines", type=str, default="pyreth_cpp,pyreth_python,vllm_docker"
    )
    parser.add_argument(
        "--modes", type=str, default="offline_regression,http_regression"
    )
    parser.add_argument("--batch-sizes", type=str, default="1,2,4,8,16,32,64")
    parser.add_argument("--concurrency", type=str, default="1,4,8")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--dynamic-requests", type=int, default=64)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--vllm-image", type=str, default=DEFAULT_VLLM_CPU_IMAGE)
    parser.add_argument("--build-vllm-image", action="store_true")
    parser.add_argument("--vllm-cpus", type=int, default=None)
    parser.add_argument("--vllm-dtype", type=str, default="float32")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = run_regression_comparison(
        model_id=args.model_id,
        seq_len=args.seq_len,
        engines=tuple(x.strip() for x in args.engines.split(",") if x.strip()),
        modes=tuple(x.strip() for x in args.modes.split(",") if x.strip()),
        batch_sizes=[int(x) for x in args.batch_sizes.split(",") if x.strip()],
        concurrency_levels=[int(x) for x in args.concurrency.split(",") if x.strip()],
        warmup=args.warmup,
        iterations=args.iterations,
        dynamic_requests=args.dynamic_requests,
        http_requests=args.requests,
        cpu_threads=args.cpu_threads,
        vllm_image=args.vllm_image,
        build_vllm_image=args.build_vllm_image,
        vllm_cpus=args.vllm_cpus,
        vllm_dtype=args.vllm_dtype,
    )
    entries_by_task: dict[str, list[ComparisonEntry]] = report.pop("_entries")
    for task_name, entries in entries_by_task.items():
        print_comparison_table(f"bert-tiny Regression — {task_name}", entries)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
