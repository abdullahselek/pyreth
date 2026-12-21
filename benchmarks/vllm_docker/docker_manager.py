"""Docker lifecycle manager for running vLLM CPU benchmarks on macOS arm64 (Colima / Docker)."""

import http.client
import json
import os
import socket
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

DEFAULT_VLLM_CPU_IMAGE = "vllm/vllm-openai-cpu:latest-arm64"
DOCKER_DIR = Path(__file__).resolve().parent
WORKER_SCRIPT_PATH = DOCKER_DIR / "vllm_offline_worker.py"
DOCKERFILE_PATH = DOCKER_DIR / "Dockerfile.vllm-cpu"


@dataclass
class DockerHostInfo:
    """Metadata describing the local Docker / Colima runtime."""

    available: bool
    architecture: str = ""
    ncpu: int = 0
    mem_total_bytes: int = 0
    docker_version: str = ""
    docker_host: str = ""
    error: str = ""


def resolve_docker_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment dict with `DOCKER_HOST` auto-configured for Colima if needed."""
    env = dict(os.environ if base_env is None else base_env)
    if env.get("DOCKER_HOST"):
        return env
    colima_sock = Path.home() / ".colima" / "default" / "docker.sock"
    if colima_sock.exists():
        env["DOCKER_HOST"] = f"unix://{colima_sock}"
    return env


def get_free_port() -> int:
    """Bind an ephemeral TCP port on 127.0.0.1 and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def inspect_docker_host(env: dict[str, str] | None = None) -> DockerHostInfo:
    """Query `docker info` and `docker version` to capture Colima/Docker VM specs."""
    resolved = resolve_docker_env(env)
    try:
        info_proc = subprocess.run(
            ["docker", "info", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=15,
            env=resolved,
            check=False,
        )
        if info_proc.returncode != 0:
            return DockerHostInfo(
                available=False,
                docker_host=resolved.get("DOCKER_HOST", ""),
                error=(info_proc.stderr or info_proc.stdout).strip(),
            )
        info = json.loads(info_proc.stdout)
        return DockerHostInfo(
            available=True,
            architecture=str(info.get("Architecture", "")),
            ncpu=int(info.get("NCPU", 0) or 0),
            mem_total_bytes=int(info.get("MemTotal", 0) or 0),
            docker_version=str(info.get("ServerVersion", "")),
            docker_host=resolved.get("DOCKER_HOST", "default"),
        )
    except Exception as exc:  # noqa: BLE001
        return DockerHostInfo(
            available=False,
            docker_host=resolved.get("DOCKER_HOST", ""),
            error=str(exc),
        )


def ensure_vllm_image(
    image: str,
    *,
    build_if_missing: bool = False,
    pull_if_missing: bool = True,
    platform: str = "linux/arm64",
    env: dict[str, str] | None = None,
) -> None:
    """Ensure the requested vLLM Docker image exists locally, pulling or building if requested."""
    resolved = resolve_docker_env(env)
    inspect_proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        env=resolved,
        check=False,
    )
    if inspect_proc.returncode == 0:
        return

    if pull_if_missing:
        pull_proc = subprocess.run(
            ["docker", "pull", "--platform", platform, image],
            env=resolved,
            check=False,
        )
        if pull_proc.returncode == 0:
            return
        if not build_if_missing:
            raise RuntimeError(
                f"Failed to pull vLLM Docker image '{image}' for {platform}. "
                f"Pass --build-vllm-image to build {DOCKERFILE_PATH.name} locally, "
                "or pass --vllm-image <your-local-image>."
            )

    if build_if_missing:
        subprocess.run(
            [
                "docker",
                "build",
                "--platform",
                platform,
                "-f",
                str(DOCKERFILE_PATH),
                "-t",
                image,
                str(DOCKER_DIR),
            ],
            env=resolved,
            check=True,
        )
        return

    raise RuntimeError(f"vLLM Docker image '{image}' not found locally.")


def build_common_docker_args(
    *,
    image: str,
    platform: str = "linux/arm64",
    cpus: int | None = None,
    omp_threads: int | None = None,
    kvcache_space_gb: int = 4,
    hf_cache_dir: Path | None = None,
    extra_mounts: list[tuple[Path, str, str]] | None = None,
) -> list[str]:
    """Build common `docker run` flags (mounts, CPU/OpenMP settings, shm size)."""
    args = [
        "docker",
        "run",
        "--platform",
        platform,
        "--shm-size=4g",
        "-e",
        f"VLLM_CPU_KVCACHE_SPACE={kvcache_space_gb}",
        "-e",
        "VLLM_LOGGING_LEVEL=WARNING",
    ]
    if cpus is not None and cpus > 0:
        args.extend(["--cpus", str(cpus)])
    if omp_threads is not None and omp_threads > 0:
        args.extend(["-e", f"OMP_NUM_THREADS={omp_threads}"])

    hf_home = hf_cache_dir or (Path.home() / ".cache" / "huggingface")
    hf_home.mkdir(parents=True, exist_ok=True)
    args.extend(["-v", f"{hf_home}:/root/.cache/huggingface"])

    for host_path, container_path, mode in extra_mounts or []:
        args.extend(["-v", f"{host_path}:{container_path}:{mode}"])

    return args


class VllmDockerServer:
    """Context manager that runs `vllm serve` inside Docker and exposes it on localhost."""

    def __init__(
        self,
        *,
        image: str,
        model: str,
        port: int | None = None,
        platform: str = "linux/arm64",
        cpus: int | None = None,
        omp_threads: int | None = None,
        kvcache_space_gb: int = 4,
        dtype: str = "float32",
        max_model_len: int = 128,
        extra_vllm_args: list[str] | None = None,
        extra_mounts: list[tuple[Path, str, str]] | None = None,
        startup_timeout_s: float = 180.0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.image = image
        self.model = model
        self.port = port or get_free_port()
        self.platform = platform
        self.cpus = cpus
        self.omp_threads = omp_threads
        self.kvcache_space_gb = kvcache_space_gb
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.extra_vllm_args = list(extra_vllm_args or [])
        self.extra_mounts = list(extra_mounts or [])
        self.startup_timeout_s = startup_timeout_s
        self.env = resolve_docker_env(env)
        self.container_name = f"pyreth-vllm-bench-{uuid.uuid4().hex[:10]}"

    def build_start_command(self) -> list[str]:
        cmd = build_common_docker_args(
            image=self.image,
            platform=self.platform,
            cpus=self.cpus,
            omp_threads=self.omp_threads,
            kvcache_space_gb=self.kvcache_space_gb,
            extra_mounts=self.extra_mounts,
        )
        cmd.extend(
            [
                "-d",
                "--rm",
                "--name",
                self.container_name,
                "-p",
                f"127.0.0.1:{self.port}:8000",
                "--entrypoint",
                "vllm",
                self.image,
                "serve",
                self.model,
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--dtype",
                self.dtype,
                "--max-model-len",
                str(self.max_model_len),
                "--enforce-eager",
            ]
        )
        cmd.extend(self.extra_vllm_args)
        return cmd

    def _wait_until_healthy(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            # Verify container is still running
            ps_proc = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", self.container_name],
                capture_output=True,
                text=True,
                env=self.env,
                check=False,
            )
            if ps_proc.returncode != 0 or ps_proc.stdout.strip() != "true":
                logs = self.get_logs()
                raise RuntimeError(
                    f"vLLM container '{self.container_name}' exited before becoming healthy.\n"
                    f"Container logs:\n{logs}"
                )

            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                _ = resp.read()
                conn.close()
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            time.sleep(1.0)

        logs = self.get_logs()
        raise TimeoutError(
            f"Timed out after {self.startup_timeout_s}s waiting for vLLM /health on port "
            f"{self.port} (last error: {last_err}).\nContainer logs:\n{logs}"
        )

    def get_logs(self) -> str:
        proc = subprocess.run(
            ["docker", "logs", "--tail", "80", self.container_name],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        return (proc.stdout + "\n" + proc.stderr).strip()

    def start(self) -> None:
        cmd = self.build_start_command()
        subprocess.run(cmd, env=self.env, check=True, capture_output=True, text=True)
        try:
            self._wait_until_healthy()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        subprocess.run(
            ["docker", "rm", "-f", self.container_name],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()


def run_vllm_offline_in_docker(
    *,
    image: str,
    model: str,
    task: str,
    inputs_json: Path,
    json_out: Path,
    batch_sizes: list[int],
    warmup: int = 1,
    iterations: int = 4,
    max_new_tokens: int = 32,
    dtype: str = "float32",
    platform: str = "linux/arm64",
    cpus: int | None = None,
    omp_threads: int | None = None,
    kvcache_space_gb: int = 4,
    extra_mounts: list[tuple[Path, str, str]] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run `vllm_offline_worker.py` inside a short-lived Docker container and return its JSON."""
    resolved_env = resolve_docker_env(env)
    work_dir = json_out.resolve().parent
    work_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = inputs_json.resolve().parent

    mounts: list[tuple[Path, str, str]] = [
        (DOCKER_DIR, "/bench", "ro"),
        (inputs_dir, "/inputs", "ro"),
        (work_dir, "/out", "rw"),
    ]
    if extra_mounts:
        mounts.extend(extra_mounts)

    cmd = build_common_docker_args(
        image=image,
        platform=platform,
        cpus=cpus,
        omp_threads=omp_threads,
        kvcache_space_gb=kvcache_space_gb,
        extra_mounts=mounts,
    )
    cmd.extend(
        [
            "--rm",
            "--entrypoint",
            "python3",
            image,
            "/bench/vllm_offline_worker.py",
            "--model",
            model,
            "--task",
            task,
            "--inputs-json",
            f"/inputs/{inputs_json.name}",
            "--json-out",
            f"/out/{json_out.name}",
            "--batch-sizes",
            ",".join(str(b) for b in batch_sizes),
            "--warmup",
            str(warmup),
            "--iterations",
            str(iterations),
            "--max-new-tokens",
            str(max_new_tokens),
            "--dtype",
            dtype,
        ]
    )
    subprocess.run(cmd, env=resolved_env, check=True)
    return json.loads(json_out.read_text(encoding="utf-8"))
