"""High-level Python interface for Pyreth's Drogon-powered HTTP/SSE/WebSocket server."""

from __future__ import annotations

from typing import Self

from ._core.server import (
    HttpServer as _CoreHttpServer,
)
from ._core.server import (
    ModelEntry,
    ModelRegistry,
    ServerConfig,
)


class HttpServer:
    """High-performance non-blocking HTTP, SSE, and WebSocket inference server."""

    def __init__(
        self,
        config: ServerConfig | None = None,
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        io_threads: int | None = None,
        request_timeout_ms: int = 30000,
        max_payload_size: int = 64 * 1024 * 1024,
        enable_cors: bool = False,
    ) -> None:
        if config is None:
            config = ServerConfig(
                host=host,
                port=port,
                io_threads=io_threads,
                request_timeout_ms=request_timeout_ms,
                max_payload_size=max_payload_size,
                enable_cors=enable_cors,
            )
        self._config = config
        self._server = _CoreHttpServer(config)
        self._registered_models: list[tuple[str, object, str]] = []
        self._registered_batchers: list[tuple[str, object]] = []

    def start_async(self, port: int | None = None) -> None:
        """Start the server asynchronously on background Drogon event loops."""
        if (
            port is not None
            and not self._server.is_running
            and port != self._config.port
        ):
            self._config.port = port
            self._server = _CoreHttpServer(self._config)
            for name, session, version in self._registered_models:
                self._server.register_model(name, session, version)
            for name, batcher in self._registered_batchers:
                self._server.register_batcher(name, batcher)
        self._server.start_async()

    def start(self) -> None:
        """Start the server and block until stop() is called."""
        self._server.start()

    def stop(self) -> None:
        """Stop the server and join all I/O and worker threads."""
        self._server.stop()

    @property
    def is_running(self) -> bool:
        return self._server.is_running

    @property
    def port(self) -> int:
        return self._server.port

    @property
    def host(self) -> str:
        return self._server.host

    @property
    def config(self) -> ServerConfig:
        return self._server.config

    @property
    def model_registry(self) -> ModelRegistry:
        return self._server.model_registry

    def register_model(self, name: str, session: object, version: str = "1") -> None:
        self._server.register_model(name, session, version)
        self._registered_models.append((name, session, version))

    def register_batcher(self, name: str, batcher: object) -> None:
        self._server.register_batcher(name, batcher)
        self._registered_batchers.append((name, batcher))

    def unregister_model(self, name: str) -> None:
        self._server.unregister_model(name)
        self._registered_models = [
            entry for entry in self._registered_models if entry[0] != name
        ]

    def unregister_batcher(self, name: str) -> None:
        self._server.unregister_batcher(name)
        self._registered_batchers = [
            entry for entry in self._registered_batchers if entry[0] != name
        ]

    def has_model(self, name: str) -> bool:
        return self._server.has_model(name)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()


__all__ = [
    "HttpServer",
    "ModelEntry",
    "ModelRegistry",
    "ServerConfig",
]
