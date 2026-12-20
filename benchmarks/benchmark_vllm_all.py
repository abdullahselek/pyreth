"""Unified 3-Way Comparison Benchmark Suite: Pyreth (C++ & Python) vs. vLLM (Docker).

Runs comparison benchmarks on this macOS `arm64` machine using the same models and
deterministic inputs (`seed=42`, `seq_len=32`) from previous benchmarks:
  - `llm`: `HuggingFaceTB/SmolLM2-135M` (offline prefill, offline greedy decode,
    HTTP prefill, HTTP greedy decode)
  - `regression`: `prajjwal1/bert-tiny` (offline batch regression, HTTP regression)

Usage:
    uv run python benchmarks/benchmark_vllm_all.py --vllm-image <arm64-vllm-cpu-image>
    uv run python benchmarks/benchmark_vllm_all.py --engines pyreth_cpp,pyreth_python
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_BENCHMARKS_DIR = str(Path(__file__).resolve().parent)
if _BENCHMARKS_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARKS_DIR)

from benchmark_vllm_llm import run_llm_comparison
from benchmark_vllm_regression import run_regression_comparison
from vllm_comparison_common import (
    ComparisonEntry,
    collect_host_metadata,
    format_markdown_report,
    print_comparison_table,
)
from vllm_docker.docker_manager import (
    DEFAULT_VLLM_CPU_IMAGE,
    inspect_docker_host,
)


def verify_comparison_entries(entries: list[ComparisonEntry]) -> list[str]:
    """Run automated sanity checks on collected benchmark entries."""
    checks: list[str] = []
    for e in entries:
        if not (0.0 < e.p50_ms <= e.p90_ms <= e.p95_ms <= e.p99_ms + 1e-6):
            raise AssertionError(
                f"Non-monotonic latency percentiles for {e.engine}/{e.task}/{e.mode} "
                f"(B/C={e.batch_or_concurrency}): P50={e.p50_ms}, P90={e.p90_ms}, "
                f"P95={e.p95_ms}, P99={e.p99_ms}"
            )
        if e.requests_per_sec <= 0 or e.samples_per_sec <= 0:
            raise AssertionError(
                f"Non-positive throughput for {e.engine}/{e.task}/{e.mode}"
            )
    checks.append(
        f"Monotonic percentiles (0 < P50 <= P90 <= P95 <= P99) across {len(entries)} entries"
    )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Pyreth (C++ & Python) vs. vLLM (Docker) Benchmark Runner"
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="llm,regression",
        help="Comma-separated workloads: llm,regression (default: llm,regression)",
    )
    parser.add_argument(
        "--engines",
        type=str,
        default="pyreth_cpp,pyreth_python,vllm_docker",
        help="Comma-separated engines: pyreth_cpp,pyreth_python,vllm_docker",
    )
    parser.add_argument(
        "--llm-modes",
        type=str,
        default="offline_prefill,offline_decode,http_prefill,http_decode",
    )
    parser.add_argument(
        "--regression-modes",
        type=str,
        default="offline_regression,http_regression",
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
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--skip-checks", action="store_true")
    args = parser.parse_args()

    selected_benchmarks = [x.strip() for x in args.benchmarks.split(",") if x.strip()]
    engines = tuple(x.strip() for x in args.engines.split(",") if x.strip())
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    decode_batch_sizes = [
        int(x) for x in args.decode_batch_sizes.split(",") if x.strip()
    ]
    concurrencies = [int(x) for x in args.concurrency.split(",") if x.strip()]

    docker_info = inspect_docker_host() if "vllm_docker" in engines else None
    env_meta = collect_host_metadata(docker_info)

    sections: list[tuple[str, list[ComparisonEntry]]] = []
    all_entries: list[ComparisonEntry] = []
    combined_report: dict[str, Any] = {
        "environment": env_meta,
        "engines": list(engines),
        "workloads": {},
    }

    if "llm" in selected_benchmarks:
        llm_modes = tuple(x.strip() for x in args.llm_modes.split(",") if x.strip())
        llm_report = run_llm_comparison(
            engines=engines,
            modes=llm_modes,
            prefill_batch_sizes=batch_sizes,
            decode_batch_sizes=decode_batch_sizes,
            concurrency_levels=concurrencies,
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
        llm_entries: dict[str, list[ComparisonEntry]] = llm_report.pop("_entries")
        combined_report["workloads"]["smollm2_135m"] = llm_report
        for task_name, entries in llm_entries.items():
            sections.append((f"SmolLM2-135M — {task_name}", entries))
            all_entries.extend(entries)

    if "regression" in selected_benchmarks:
        reg_modes = tuple(
            x.strip() for x in args.regression_modes.split(",") if x.strip()
        )
        reg_report = run_regression_comparison(
            engines=engines,
            modes=reg_modes,
            batch_sizes=batch_sizes,
            concurrency_levels=concurrencies,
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
        reg_entries: dict[str, list[ComparisonEntry]] = reg_report.pop("_entries")
        combined_report["workloads"]["bert_tiny_regression"] = reg_report
        for task_name, entries in reg_entries.items():
            sections.append((f"bert-tiny Regression — {task_name}", entries))
            all_entries.extend(entries)

    for sec_title, entries in sections:
        print_comparison_table(sec_title, entries)

    if not args.skip_checks and all_entries:
        checks = verify_comparison_entries(all_entries)
        combined_report["checks"] = checks
        print("\n=== Automated Sanity Checks ===")
        for chk in checks:
            print(f"  [PASS] {chk}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(combined_report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nSaved combined JSON report to {args.json_out}")

    if args.markdown_out is not None:
        md = format_markdown_report(
            title="Pyreth (C++ & Python) vs. vLLM (Docker) Comparison Benchmarks",
            environment=env_meta,
            sections=sections,
        )
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
        print(f"Saved Markdown report to {args.markdown_out}")


if __name__ == "__main__":
    main()
