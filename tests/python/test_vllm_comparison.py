"""Unit tests for the Pyreth (C++ & Python) vs. vLLM (Docker) comparison suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_BENCHMARKS_DIR = str(Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCHMARKS_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARKS_DIR)

from benchmark_vllm_all import verify_comparison_entries
from vllm_comparison_common import (
    ComparisonEntry,
    format_markdown_report,
    generate_token_fixture,
    summarize_latencies,
)
from vllm_docker.docker_manager import (
    DockerHostInfo,
    VllmDockerServer,
    build_common_docker_args,
    resolve_docker_env,
)


def test_generate_token_fixture_deterministic(tmp_path: Path) -> None:
    json1, txt1, prompts1 = generate_token_fixture(
        name="test_llm",
        seq_len=32,
        num_prompts=8,
        vocab_low=10,
        vocab_high=1000,
        seed=42,
        fixture_dir=tmp_path,
    )
    json2, txt2, prompts2 = generate_token_fixture(
        name="test_llm",
        seq_len=32,
        num_prompts=8,
        vocab_low=10,
        vocab_high=1000,
        seed=42,
        fixture_dir=tmp_path,
    )

    assert prompts1 == prompts2
    assert len(prompts1) == 8
    assert all(len(row) == 32 for row in prompts1)

    parsed = json.loads(json1.read_text(encoding="utf-8"))
    assert parsed["seed"] == 42
    assert parsed["seq_len"] == 32
    assert parsed["prompts"] == prompts1

    txt_lines = [
        line.strip()
        for line in txt1.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(txt_lines) == 8
    assert [int(x) for x in txt_lines[0].split()] == prompts1[0]
    assert json1 == json2 and txt1 == txt2


def test_summarize_latencies_and_verify() -> None:
    entry = summarize_latencies(
        engine="pyreth_cpp",
        workload="smollm2_135m",
        task="offline_prefill",
        mode="sync_arena",
        batch_or_concurrency=4,
        latencies_ms=[10.0, 12.0, 15.0, 20.0],
        total_wall_s=0.06,
        total_requests=4,
        total_samples=16,
        total_tokens=512,
        avg_coalesced_batch=4.0,
    )
    assert entry.p50_ms <= entry.p90_ms <= entry.p95_ms <= entry.p99_ms
    assert entry.requests_per_sec > 0
    assert entry.samples_per_sec > 0
    assert entry.tokens_per_sec > 0

    checks = verify_comparison_entries([entry])
    assert len(checks) == 1

    bad = ComparisonEntry(
        engine="vllm_docker",
        workload="smollm2_135m",
        task="offline_prefill",
        mode="bad",
        batch_or_concurrency=1,
        p50_ms=20.0,
        p90_ms=10.0,
        p95_ms=15.0,
        p99_ms=25.0,
        mean_ms=18.0,
        requests_per_sec=10.0,
        samples_per_sec=10.0,
        tokens_per_sec=320.0,
    )
    with pytest.raises(AssertionError, match="Non-monotonic"):
        verify_comparison_entries([bad])


def test_docker_command_builders_and_colima_env(tmp_path: Path) -> None:
    env = resolve_docker_env({"DOCKER_HOST": "unix:///custom/docker.sock"})
    assert env["DOCKER_HOST"] == "unix:///custom/docker.sock"

    common = build_common_docker_args(
        image="test/vllm-cpu:arm64",
        platform="linux/arm64",
        cpus=4,
        omp_threads=4,
        kvcache_space_gb=2,
        hf_cache_dir=tmp_path / "hf",
    )
    assert "--platform" in common
    assert "linux/arm64" in common
    assert "--cpus" in common
    assert "OMP_NUM_THREADS=4" in common
    assert "VLLM_CPU_KVCACHE_SPACE=2" in common

    srv = VllmDockerServer(
        image="test/vllm-cpu:arm64",
        model="HuggingFaceTB/SmolLM2-135M",
        port=18123,
        cpus=4,
        dtype="float32",
        max_model_len=128,
        extra_vllm_args=["--runner", "pooling"],
    )
    cmd = srv.build_start_command()
    assert "127.0.0.1:18123:8000" in cmd
    assert "serve" in cmd
    assert "HuggingFaceTB/SmolLM2-135M" in cmd
    assert "--runner" in cmd
    assert "pooling" in cmd


def test_format_markdown_report() -> None:
    entry = ComparisonEntry(
        engine="pyreth_cpp",
        workload="bert_tiny_regression",
        task="offline_regression",
        mode="sync_arena",
        batch_or_concurrency=8,
        p50_ms=1.25,
        p90_ms=1.40,
        p95_ms=1.50,
        p99_ms=1.60,
        mean_ms=1.30,
        requests_per_sec=800.0,
        samples_per_sec=6400.0,
        tokens_per_sec=204800.0,
        avg_coalesced_batch=8.0,
    )
    md = format_markdown_report(
        title="Test Report",
        environment={
            "platform": "macOS-arm64",
            "cpu_count": 18,
            "docker": DockerHostInfo(
                available=True,
                architecture="aarch64",
                ncpu=8,
                mem_total_bytes=16 * (1024**3),
                docker_version="29.9.3",
            ).__dict__,
        },
        sections=[("bert-tiny — offline_regression", [entry])],
    )
    assert "# Test Report" in md
    assert "Docker / Colima VM" in md
    assert "`pyreth_cpp`" in md
    assert "`sync_arena`" in md
