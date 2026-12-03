"""Automated pytest integration tests for pyreth.server (REST, SSE, WebSocket, GIL)."""

from __future__ import annotations

import base64
import http.client
import json
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyreth
import pytest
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
        if isinstance(d, str):
            dim_msg = _encode_string(2, d)
        else:
            dim_msg = _encode_int64(1, d)
        shape_bytes.extend(_encode_bytes(1, dim_msg))
    tensor_type = _encode_int64(1, elem_type) + _encode_bytes(2, bytes(shape_bytes))
    type_proto = _encode_bytes(1, tensor_type)
    return _encode_string(1, name) + _encode_bytes(2, type_proto)


def _build_dynamic_identity_onnx_bytes() -> bytes:
    node = (
        _encode_string(1, "input")
        + _encode_string(2, "output")
        + _encode_string(3, "Identity")
        + _encode_string(4, "Identity")
    )
    graph = (
        _encode_bytes(1, node)
        + _encode_string(2, "identity_graph")
        + _encode_bytes(11, _encode_value_info("input", 1, ["batch", 4]))
        + _encode_bytes(12, _encode_value_info("output", 1, ["batch", 4]))
    )
    opset = _encode_string(1, "") + _encode_int64(2, 17)
    return (
        _encode_int64(1, 9)
        + _encode_string(2, "pyreth_python_server_test")
        + _encode_bytes(7, graph)
        + _encode_bytes(8, opset)
    )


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
            pong = _make_ws_client_frame(payload, opcode=0x0A)
            sock.sendall(pong)
            continue
        return opcode, payload


@pytest.fixture(scope="module")
def running_server():
    session = pyreth.InferenceSession(
        _build_dynamic_identity_onnx_bytes(),
        pyreth.SessionConfig(intra_op_num_threads=1),
    )
    cfg = ServerConfig(host="127.0.0.1", port=0, io_threads=2, enable_cors=True)
    server = HttpServer(cfg)
    server.register_model("identity", session)
    server.start_async()
    assert server.is_running
    assert server.port > 0
    try:
        yield server
    finally:
        server.stop()


def test_server_lifecycle() -> None:
    """Test ServerConfig kwargs, HttpServer, start_async(port=0), port discovery, and stop()."""
    script = """
import pyreth.server as ps
cfg = ps.ServerConfig(host="127.0.0.1", port=8080, io_threads=2, enable_cors=True)
assert cfg.is_valid
srv = ps.HttpServer(cfg)
assert not srv.is_running
srv.start_async(port=0)
assert srv.is_running
assert srv.port > 0
assert srv.host == "127.0.0.1"
srv.stop()
assert not srv.is_running
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_kserve_rest_endpoint(running_server: HttpServer) -> None:
    """Verify POST /v1/models/{name}/infer KServe v2 JSON roundtrip to NumPy."""
    url = f"http://127.0.0.1:{running_server.port}/v1/models/identity/infer"
    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": [1, 4],
                "datatype": "FP32",
                "data": [1.5, 2.5, 3.5, 4.5],
            }
        ]
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))

    assert body["model_name"] == "identity"
    out = body["outputs"][0]
    assert out["shape"] == [1, 4]
    np.testing.assert_allclose(
        np.array(out["data"], dtype=np.float32),
        np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32),
        rtol=1e-5,
    )


def test_sse_streaming(running_server: HttpServer) -> None:
    """Consume SSE stream from /v1/models/{name}/stream and verify step/done frames."""
    conn = http.client.HTTPConnection("127.0.0.1", running_server.port, timeout=10)
    try:
        conn.request("GET", "/v1/models/identity/stream")
        resp = conn.getresponse()
        assert resp.status == 200
        ctype = resp.getheader("Content-Type", "")
        assert "text/event-stream" in ctype
        body = resp.read().decode("utf-8")
    finally:
        conn.close()

    assert "event: step" in body
    assert "event: done" in body
    assert '"status":"finished"' in body


def test_websocket_duplex(running_server: HttpServer) -> None:
    """Connect via RFC 6455 WebSocket, send JSON and binary tensor frames, verify responses."""
    sock = socket.create_connection(("127.0.0.1", running_server.port), timeout=10)
    try:
        key = base64.b64encode(b"pyreth-ws-test-0").decode("ascii")
        handshake = (
            "GET /v1/models/identity/ws HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(handshake.encode("ascii"))

        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = sock.recv(512)
            assert chunk, "WebSocket handshake closed unexpectedly"
            resp_buf.extend(chunk)
        assert b"101 Switching Protocols" in resp_buf

        # 1. Text JSON frame
        req_json = json.dumps(
            {
                "inputs": [
                    {
                        "name": "input",
                        "shape": [1, 4],
                        "datatype": "FP32",
                        "data": [2.0, 4.0, 6.0, 8.0],
                    }
                ]
            }
        ).encode("utf-8")
        sock.sendall(_make_ws_client_frame(req_json, opcode=0x01))
        opcode, text_payload = _read_ws_server_frame(sock)
        assert opcode == 0x01
        parsed = json.loads(text_payload.decode("utf-8"))
        assert parsed["model_name"] == "identity"
        np.testing.assert_allclose(
            parsed["outputs"][0]["data"], [2.0, 4.0, 6.0, 8.0], rtol=1e-5
        )

        # 2. Binary 64-byte PYRT header + Float32 tensor frame
        header = struct.pack(
            "<IBBH4q24x",
            0x50595254,  # magic "PYRT"
            0,  # DataType::Float32
            2,  # ndim
            0,  # reserved
            1,
            4,
            0,
            0,
        )
        arr = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
        sock.sendall(_make_ws_client_frame(header + arr.tobytes(), opcode=0x02))
        opcode, bin_payload = _read_ws_server_frame(sock)
        assert opcode == 0x02
        assert len(bin_payload) == 64 + 16
        out_arr = np.frombuffer(bin_payload[64:], dtype=np.float32)
        np.testing.assert_allclose(out_arr, arr, rtol=1e-5)
    finally:
        sock.close()


def test_gil_release_verification(running_server: HttpServer) -> None:
    """Verify server inference releases GIL and runs concurrently with CPU-bound Python threads."""
    url = f"http://127.0.0.1:{running_server.port}/v1/models/identity/infer"
    payload = json.dumps(
        {
            "inputs": [
                {
                    "name": "input",
                    "shape": [1, 4],
                    "datatype": "FP32",
                    "data": [1.0, 2.0, 3.0, 4.0],
                }
            ]
        }
    ).encode("utf-8")

    stop_cpu = threading.Event()
    cpu_ticks = 0
    cpu_lock = threading.Lock()

    def cpu_worker() -> None:
        nonlocal cpu_ticks
        acc = 0
        while not stop_cpu.is_set():
            for i in range(500):
                acc += i * i
            with cpu_lock:
                cpu_ticks += 1
        _ = acc

    def infer_once() -> int:
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status

    cpu_thread = threading.Thread(target=cpu_worker)
    cpu_thread.start()
    try:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(lambda _: infer_once(), range(24)))
        elapsed = time.perf_counter() - start
    finally:
        stop_cpu.set()
        cpu_thread.join(timeout=5)

    assert all(s == 200 for s in statuses)
    assert cpu_ticks > 0
    assert elapsed < 10.0
