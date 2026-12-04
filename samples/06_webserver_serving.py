"""Sample 06: Serving Models over HTTP/SSE/WebSocket with pyreth.server.

Demonstrates:
  1. Loading an ONNX model into `InferenceSession` and pairing it with `DynamicBatcher`
  2. Configuring and starting `pyreth.server.HttpServer` asynchronously
  3. Querying `/healthz`, `/v1/models`, and `/v1/models/{name}/metrics`
  4. Sending KServe v2 JSON inference requests to `/v1/models/{name}/infer`

Usage:
    uv run python samples/06_webserver_serving.py
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
from models import build_mlp_onnx_bytes, expected_mlp_numpy
from pyreth import DynamicBatcher, DynamicBatcherConfig, InferenceSession, SessionConfig
from pyreth.server import HttpServer, ServerConfig


def main() -> None:
    session = InferenceSession(
        build_mlp_onnx_bytes(), SessionConfig(intra_op_num_threads=1)
    )
    batcher = DynamicBatcher(
        session,
        DynamicBatcherConfig(max_batch_size=8, max_batch_delay_ms=5),
    )

    config = ServerConfig(host="127.0.0.1", port=0, io_threads=2, enable_cors=True)
    with HttpServer(config) as server:
        server.register_model("mlp", session)
        server.register_batcher("mlp", batcher)
        server.start_async()

        base_url = f"http://127.0.0.1:{server.port}"
        print(f"Pyreth server listening on {base_url}")

        with urllib.request.urlopen(f"{base_url}/healthz", timeout=5) as resp:
            print("GET /healthz ->", resp.read().decode("utf-8"))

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
            f"{base_url}/v1/models/mlp/infer",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        output = np.array(result["outputs"][0]["data"], dtype=np.float32).reshape(1, -1)
        np.testing.assert_allclose(
            output, expected_mlp_numpy(sample), rtol=1e-5, atol=1e-5
        )
        print("Inference output verified:", output.tolist())

        with urllib.request.urlopen(
            f"{base_url}/v1/models/mlp/metrics", timeout=5
        ) as resp:
            print("GET /v1/models/mlp/metrics ->", resp.read().decode("utf-8"))


if __name__ == "__main__":
    main()
