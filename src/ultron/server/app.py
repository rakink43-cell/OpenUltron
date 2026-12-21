"""FastAPI application factory for the Ultron API server."""

from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import threading
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ultron.server.analytics_routes import (
    configure_analytics,
    stop_analytics,
)
from ultron.server.analytics_routes import (
    router as analytics_router,
)
from ultron.server.api_routes import include_all_routes
from ultron.server.comparison import comparison_router
from ultron.server.connectors_router import create_connectors_router
from ultron.server.dashboard import dashboard_router
from ultron.server.digest_routes import create_digest_router
from ultron.server.research_router import router as research_router
from ultron.server.routes import router
from ultron.server.taskflore_policy import (
    MAX_REQUEST_BYTES,
    MIN_API_KEY_CHARS,
    resolve_max_inference_seconds,
    resolve_taskflore_provider,
)
from ultron.server.upload_router import router as upload_router

logger = logging.getLogger(__name__)
_MANAGED_SHUTDOWN_GRACE_SECONDS = 0.25
_MANAGED_SHUTDOWN_DRAIN_SECONDS = 10.0


class _TaskFloreRequestGuard:
    """Outermost TaskFlore boundary: headers, rate limit, body cap, auth.

    The guard runs before every other layer so that security headers and the
    request-size/rate limits apply to authentication failures and not-found
    responses too, and so an unauthenticated caller cannot make the app parse
    a request body.
    """

    _MAX_BODY_BYTES = MAX_REQUEST_BYTES
    _MAX_REQUESTS_PER_MINUTE = 600
    _RATE_LIMITED_PATH = "/v1/chat/completions"
    _SECURITY_HEADERS = (
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
        (b"referrer-policy", b"no-referrer"),
    )

    def __init__(self, app, api_key: str) -> None:  # noqa: ANN001
        if len(api_key.strip()) < MIN_API_KEY_CHARS:
            raise ValueError("TaskFlore guard requires a configured API key")
        self.app = app
        self._api_key = api_key
        self._lock = threading.Lock()
        self._recent: dict[str, list[float]] = {}

    @classmethod
    async def _reject(cls, send, status: int, detail: bytes) -> None:  # noqa: ANN001
        headers = [(b"content-type", b"application/json"), *cls._SECURITY_HEADERS]
        if status == 429:
            headers.append((b"retry-after", b"60"))
        await send(
            {"type": "http.response.start", "status": status, "headers": headers}
        )
        await send({"type": "http.response.body", "body": detail})

    @classmethod
    def _header_writing_send(cls, send):  # noqa: ANN001, ANN202
        async def wrapped(message):  # noqa: ANN001, ANN202
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                present = {key.lower() for key, _ in headers}
                for key, value in cls._SECURITY_HEADERS:
                    if key not in present:
                        headers.append((key, value))
                message = {**message, "headers": headers}
            await send(message)

        return wrapped

    async def _read_bounded_body(self, scope, receive, send) -> bytes | None:
        """Buffer the request body up to the hard limit.

        Both ``Content-Length`` and chunked requests are bounded here so an
        oversized body is rejected with ``413`` before anything parses it, and
        the guard never buffers more than 1 MiB plus one received chunk.
        Returns ``None`` when a rejection was already sent.
        """
        content_length = next(
            (
                value
                for key, value in scope.get("headers", [])
                if key.lower() == b"content-length"
            ),
            b"",
        )
        try:
            if content_length and int(content_length) > self._MAX_BODY_BYTES:
                await self._reject(
                    send, 413, b'{"detail":"Inference request body is too large"}'
                )
                return None
        except ValueError:
            pass

        chunks: list[bytes] = []
        received = 0
        more_body = True
        while more_body:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return None
            if message.get("type") != "http.request":
                continue
            body = message.get("body", b"")
            received += len(body)
            if received > self._MAX_BODY_BYTES:
                await self._reject(
                    send, 413, b'{"detail":"Inference request body is too large"}'
                )
                return None
            if body:
                chunks.append(body)
            more_body = bool(message.get("more_body", False))
        return b"".join(chunks)

    def _authorized(self, scope) -> bool:  # noqa: ANN001
        from ultron.server.auth_middleware import is_bearer_authorized

        headers = {
            key.decode("latin-1"): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        return is_bearer_authorized(headers, self._api_key)

    def _rate_limited(self, scope) -> bool:  # noqa: ANN001
        client = scope.get("client")
        client_key = str(client[0]) if client else "unknown"
        now = time.monotonic()
        with self._lock:
            recent = [
                stamp
                for stamp in self._recent.get(client_key, [])
                if now - stamp < 60.0
            ]
            if len(recent) >= self._MAX_REQUESTS_PER_MINUTE:
                return True
            recent.append(now)
            self._recent[client_key] = recent
            if len(self._recent) > 2048:
                self._recent = {
                    key: [stamp for stamp in stamps if now - stamp < 60.0]
                    for key, stamps in self._recent.items()
                    if any(now - stamp < 60.0 for stamp in stamps)
                }
        return False

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        send = self._header_writing_send(send)
        path = scope.get("path")
        method = scope.get("method")

        if path == "/health" and method in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return

        if not self._authorized(scope):
            await self._reject(send, 401, b'{"detail":"Invalid API key"}')
            return

        if not (path == self._RATE_LIMITED_PATH and method == "POST"):
            await self.app(scope, receive, send)
            return

        if self._rate_limited(scope):
            await self._reject(send, 429, b'{"detail":"Inference rate limit exceeded"}')
            return

        buffered = await self._read_bounded_body(scope, receive, send)
        if buffered is None:
            return
        body_sent = False

        async def replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": buffered,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay_receive, send)


def _restore_sendblue_bindings(app: FastAPI) -> None:
    """Restore SendBlue channel bindings from the database on startup.

    If a SendBlue binding was created via the Messaging tab and the server
    restarts, this ensures the ChannelBridge + DeepResearchAgent are wired
    up so incoming webhooks continue to work.
    """
    try:
        mgr = getattr(app.state, "agent_manager", None)
        if mgr is None:
            return

        # Check all agents for sendblue bindings
        for agent in mgr.list_agents():
            agent_id = agent.get("id", agent.get("agent_id", ""))
            bindings = mgr.list_channel_bindings(agent_id)
            for b in bindings:
                if b.get("channel_type") != "sendblue":
                    continue
                config = b.get("config", {})
                api_key_id = config.get("api_key_id", "")
                api_secret_key = config.get("api_secret_key", "")
                from_number = config.get("from_number", "")
                if not api_key_id or not api_secret_key:
                    continue

                from ultron.channels.sendblue import SendBlueChannel

                sb = SendBlueChannel(
                    api_key_id=api_key_id,
                    api_secret_key=api_secret_key,
                    from_number=from_number,
                )
                sb.connect()
                app.state.sendblue_channel = sb

                # Create ChannelBridge if none exists
                bridge = getattr(app.state, "channel_bridge", None)
                if bridge and hasattr(bridge, "_channels"):
                    bridge._channels["sendblue"] = sb
                else:
                    from ultron.server.channel_bridge import ChannelBridge
                    from ultron.server.session_store import SessionStore

                    session_store = SessionStore()
                    engine = getattr(app.state, "engine", None)
                    dr_agent = None
                    if engine:
                        from ultron.server.agent_manager_routes import (
                            _build_deep_research_tools,
                        )

                        tools = _build_deep_research_tools(engine=engine, model="")
                        if tools:
                            from ultron.agents.deep_research import (
                                DeepResearchAgent,
                            )

                            model_name = getattr(app.state, "model", "") or getattr(
                                engine, "_model", ""
                            )
                            dr_agent = DeepResearchAgent(
                                engine=engine,
                                model=model_name,
                                tools=tools,
                                bus=getattr(app.state, "bus", None),
                                capability_policy=getattr(
                                    app.state, "capability_policy", None
                                ),
                                rate_limiter=getattr(app.state, "rate_limiter", None),
                                agent_id=agent_id,
                            )

                    bus = getattr(app.state, "bus", None)
                    if bus is None:
                        from ultron.core.events import EventBus

                        bus = EventBus()

                    app.state.channel_bridge = ChannelBridge(
                        channels={"sendblue": sb},
                        session_store=session_store,
                        bus=bus,
                        agent_manager=mgr,
                        deep_research_agent=dr_agent,
                    )

                logger.info(
                    "Restored SendBlue channel binding: %s",
                    from_number,
                )
                return  # Only need one SendBlue binding
    except Exception as exc:
        logger.debug("SendBlue binding restore skipped: %s", exc)


# No-cache headers applied to static file responses
_NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}


class _NoCacheStaticFiles(StaticFiles):
    """StaticFiles subclass that adds no-cache headers to every response."""

    async def __call__(self, scope, receive, send):
        async def _send_with_headers(message):
            if message["type"] == "http.response.start":
                extra = [(k.encode(), v.encode()) for k, v in _NO_CACHE_HEADERS.items()]
                # Remove etag and last-modified
                existing = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.lower() not in (b"etag", b"last-modified")
                ]
                message = {**message, "headers": existing + extra}
            await send(message)

        await super().__call__(scope, receive, _send_with_headers)


def create_app(
    engine,
    model: str,
    *,
    agent=None,
    bus=None,
    engine_name: str = "",
    agent_name: str = "",
    channel_bridge=None,
    config=None,
    memory_backend=None,
    own_memory_backend: bool = False,
    memory_service=None,
    speech_backend=None,
    agent_manager=None,
    agent_scheduler=None,
    mcp_tools=None,
    mcp_clients=None,
    capability_policy=None,
    rate_limiter=None,
    audit_logger=None,
    api_key: str = "",
    webhook_config: dict | None = None,
    cors_origins: list[str] | None = None,
    taskflore_mode: bool = False,
    taskflore_model: str = "",
    taskflore_max_inference_seconds: float | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Parameters
    ----------
    engine:
        The inference engine to use for completions.
    model:
        Default model name.
    agent:
        Optional agent instance for agent-mode completions.
    bus:
        Optional event bus for telemetry.
    channel_bridge:
        Optional channel bridge for multi-platform messaging.
    config:
        Optional UltronConfig for other settings.
    """
    taskflore_inference_seconds: float | None = None
    if taskflore_mode:
        if len(api_key.strip()) < MIN_API_KEY_CHARS:
            raise ValueError(
                "TaskFlore mode requires an API key of at least 32 characters"
            )
        taskflore_inference_seconds = resolve_max_inference_seconds(
            taskflore_max_inference_seconds
        )
        if not taskflore_model or taskflore_model != model or engine_name != "cloud":
            raise ValueError(
                "TaskFlore mode requires an explicit cloud model and engine"
            )
        if resolve_taskflore_provider(taskflore_model) is None:
            raise ValueError(
                "TaskFlore mode requires a model with a recognized cloud provider"
            )
        from ultron.engine.multi import MultiEngine

        current_engine = engine
        visited_engines = set()
        while current_engine is not None and id(current_engine) not in visited_engines:
            visited_engines.add(id(current_engine))
            if isinstance(current_engine, MultiEngine):
                raise ValueError("TaskFlore mode does not permit MultiEngine routing")
            if getattr(current_engine, "engine_id", None) == "cloud":
                break
            current_engine = getattr(
                current_engine, "_inner", getattr(current_engine, "_engine", None)
            )
        if (
            current_engine is None
            or getattr(current_engine, "engine_id", None) != "cloud"
        ):
            raise ValueError("TaskFlore mode requires the Cloud inference engine")
        # Never retain caller-injected execution or memory surfaces.
        agent = None
        memory_backend = None
        own_memory_backend = False
        memory_service = None
        agent_manager = None
        agent_scheduler = None
        mcp_tools = []
        mcp_clients = []
        channel_bridge = None
        speech_backend = None
    original_engine = engine
    security_enabled = (
        not taskflore_mode
        and config is not None
        and getattr(getattr(config, "security", None), "enabled", False)
    )
    if security_enabled:
        if bus is None:
            from ultron.core.events import EventBus

            bus = EventBus(record_history=False)
        if any(
            primitive is None
            for primitive in (capability_policy, rate_limiter, audit_logger)
        ):
            # Programmatic factory callers must receive the same config-driven
            # enforcement as ``ultron serve``. Explicitly injected primitives
            # remain authoritative; only missing pieces are derived.
            from ultron.security import setup_security

            derived_security = setup_security(config, engine, bus)
            engine = derived_security.engine
            if capability_policy is None:
                capability_policy = derived_security.capability_policy
            if rate_limiter is None:
                rate_limiter = derived_security.rate_limiter
            if audit_logger is None:
                audit_logger = derived_security.audit_logger

    # A pre-built tool-using agent is part of the factory's remote execution
    # surface too. Fill only missing executor fields so explicit per-agent
    # wiring remains authoritative.
    if agent is not None and getattr(agent, "_engine", None) is original_engine:
        agent._engine = engine
    from ultron.security.runtime import wire_agent_security

    wire_agent_security(
        agent,
        bus=bus,
        capability_policy=capability_policy,
        rate_limiter=rate_limiter,
        agent_id=(
            agent_name
            or getattr(agent, "_runtime_agent_id", "")
            or getattr(agent, "agent_id", "")
        ),
        overwrite=False,
        synchronize_runtime_cache=True,
    )

    app = FastAPI(
        title="Ultron API",
        description="OpenAI-compatible API server for Ultron",
        version="0.1.0",
        docs_url=None if taskflore_mode else "/docs",
        redoc_url=None if taskflore_mode else "/redoc",
        openapi_url=None if taskflore_mode else "/openapi.json",
        redirect_slashes=not taskflore_mode,
    )

    from fastapi.middleware.cors import CORSMiddleware

    # Allow deployments to pin the exact browser origins via
    # OPENJARVIS_CORS_ORIGINS (comma-separated). On an exposed server this
    # should be set to your real frontend origin(s) only — never "*", which
    # combined with allow_credentials=True would let any website call the API
    # in the user's authenticated context.
    _env_origins = os.environ.get("OPENJARVIS_CORS_ORIGINS", "").strip()
    if cors_origins is not None:
        _origins = cors_origins
    elif _env_origins:
        _origins = [o.strip() for o in _env_origins.split(",") if o.strip()]
    else:
        _origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            # Tauri 2 production webview origins:
            #   macOS / Linux / iOS  -> tauri://localhost
            #   Windows / Android    -> http://tauri.localhost (default),
            #                           https://tauri.localhost when
            #                           windows.useHttpsScheme is enabled
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ]
    # Defense in depth: a literal "*" with credentials is unsafe. Refuse it.
    _origins = [o for o in _origins if o != "*"]
    # TaskFlore is a server-to-server inference boundary; browsers never call it.
    if taskflore_mode:
        _origins = []
    # Store dependencies in app state
    app.state.engine = engine
    app.state.model = model
    app.state.agent = agent
    app.state.bus = bus
    app.state.engine_name = engine_name
    app.state.agent_name = agent_name or (
        getattr(agent, "agent_id", None) if agent else None
    )
    app.state.channel_bridge = channel_bridge
    app.state.config = config
    app.state._memory_backend_lock = threading.Lock()
    app.state.memory_backend = memory_backend
    app.state._owns_memory_backend = bool(own_memory_backend)
    app.state.memory_service = memory_service
    app.state.speech_backend = speech_backend
    app.state.agent_manager = agent_manager
    app.state.agent_scheduler = agent_scheduler
    # Security primitives for the managed-agent HTTP/SSE routes
    # (agent_manager_routes.py). Previously never passed here at all, so
    # every managed agent reached over the network ran with no RBAC gate,
    # no rate limiting, and no audit trail regardless of config.
    app.state.capability_policy = capability_policy
    app.state.rate_limiter = rate_limiter
    app.state.audit_logger = audit_logger
    app.state.mcp_tools = list(mcp_tools or [])
    app.state._mcp_discovery_lock = threading.Lock()
    app.state._mcp_clients_lock = threading.Lock()
    app.state._mcp_clients = list(mcp_clients or [])
    app.state._managed_worker_lock = threading.Lock()
    app.state._managed_workers: set[threading.Thread] = set()
    app.state._managed_runtime_stopping = False
    app.state.session_start = time.time()
    # Exposed so WebSocket handlers can authenticate the handshake (the HTTP
    # AuthMiddleware never sees WS upgrade requests). Empty = auth disabled.
    app.state.api_key = api_key
    app.state.taskflore_mode = taskflore_mode
    app.state.taskflore_model = taskflore_model
    app.state.taskflore_max_inference_seconds = taskflore_inference_seconds
    # Strong references to deadline-abandoned inference tasks so asyncio does
    # not garbage-collect a still-unwinding worker before it completes.
    app.state._taskflore_inflight: set[asyncio.Future] = set()
    # AI-employee service. TaskFlore is inference-only (no employees); the
    # desktop/server app gets one wired to the real engine and the same
    # security primitives the routes enforce, so an ``ai_task`` employee step
    # dispatches through the real engine under capability/rate-limit/audit
    # gates. It is closed on shutdown.
    app.state.employee_service = None
    if not taskflore_mode:
        from ultron.employees.employee_service import EmployeeService

        app.state.employee_service = EmployeeService(
            engine=engine,
            model=model,
            capability_policy=capability_policy,
            rate_limiter=rate_limiter,
            audit_logger=audit_logger,
        )

    @app.on_event("shutdown")
    async def _shutdown_managed_runtime() -> None:
        # Quiesce every producer before touching the shared MCP pool. Route
        # workers are registered under this lock, so none can slip in after
        # the snapshot. The scheduler has a two-phase stop because closing an
        # MCP transport may be what releases an in-flight tick.
        with app.state._managed_worker_lock:
            app.state._managed_runtime_stopping = True
            managed_workers = list(app.state._managed_workers)

        # Stop external listener threads before draining ticks or closing the
        # shared MCP pool. Channel callbacks are wired to that same pool by
        # ``serve`` and otherwise could race teardown or survive app restart.
        channel_bridge = getattr(app.state, "channel_bridge", None)
        disconnect_channels = getattr(channel_bridge, "disconnect", None)
        if callable(disconnect_channels):
            try:
                disconnect_channels()
            except Exception:
                logger.debug("Channel bridge shutdown failed", exc_info=True)

        def _join_workers(timeout: float) -> None:
            deadline = time.monotonic() + timeout
            for thread in managed_workers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                thread.join(timeout=remaining)

        scheduler = getattr(app.state, "agent_scheduler", None)
        scheduler_wait = None
        scheduler_drained = True
        if scheduler is not None:
            try:
                request_stop = getattr(scheduler, "request_stop", None)
                wait_stopped = getattr(scheduler, "wait_stopped", None)
                if callable(request_stop) and callable(wait_stopped):
                    request_stop()
                    scheduler_wait = wait_stopped
                    scheduler_drained = bool(
                        wait_stopped(timeout=_MANAGED_SHUTDOWN_GRACE_SECONDS)
                    )
                else:
                    scheduler.stop()
                    scheduler_drained = not bool(
                        getattr(scheduler, "is_running", False)
                    )
            except Exception:
                scheduler_drained = False
                logger.debug("Agent scheduler shutdown failed", exc_info=True)

        # Give normal work a brief chance to finish before cancellation.
        _join_workers(timeout=_MANAGED_SHUTDOWN_GRACE_SECONDS)
        with app.state._mcp_clients_lock:
            mcp_clients_to_close = list(app.state._mcp_clients)
        for client in mcp_clients_to_close:
            try:
                client.close()
            except Exception:
                logger.debug("MCP client shutdown failed", exc_info=True)

        # Transport closure interrupts blocked MCP reads. Drain the workers a
        # second time so shutdown does not return while they still own runtime
        # state. Any stragglers can no longer issue transport requests because
        # MCPClient marks itself closed before closing its transport.
        if scheduler_wait is not None:
            try:
                scheduler_drained = bool(
                    scheduler_wait(timeout=_MANAGED_SHUTDOWN_DRAIN_SECONDS)
                )
            except Exception:
                scheduler_drained = False
                logger.debug("Agent scheduler drain failed", exc_info=True)
        _join_workers(timeout=_MANAGED_SHUTDOWN_DRAIN_SECONDS)
        alive = [thread.name for thread in managed_workers if thread.is_alive()]
        if alive:
            logger.warning("Managed workers did not stop during shutdown: %s", alive)

        # A backend created by ``serve`` or lazily by a managed route belongs
        # to this app process. Close it only after every tracked consumer has
        # been drained; injected/borrowed backends remain the caller's concern.
        owned_memory_backend = None
        runtime_drained = scheduler_drained and not alive
        if runtime_drained:
            with app.state._memory_backend_lock:
                if app.state._owns_memory_backend:
                    owned_memory_backend = app.state.memory_backend
                    app.state.memory_backend = None
                    app.state._owns_memory_backend = False
        else:
            # A live worker may itself hold _memory_backend_lock while opening
            # the backend. Respect the bounded shutdown deadline: do not wait
            # on that lock or mutate ownership until every consumer is gone.
            logger.warning(
                "Skipping memory backend cleanup because managed runtime "
                "consumers did not stop"
            )
        close_memory = getattr(owned_memory_backend, "close", None)
        if callable(close_memory):
            try:
                close_memory()
            except Exception:
                logger.debug("Memory backend shutdown failed", exc_info=True)

    # Wire up trace store if traces are enabled.
    #
    # We deliberately do NOT subscribe the trace store to the bus. The chat
    # endpoints persist through a TraceCollector that calls store.save()
    # directly (mirroring system/orchestrator.py), and the collector ALSO
    # publishes TRACE_COMPLETE. A store subscribed to that same bus would
    # therefore save every agent trace twice — the second INSERT hitting the
    # UNIQUE constraint on trace_id (a 500 on every completion). Keeping the
    # collector the single writer is what makes the dual code path safe; only
    # the telemetry store is bus-subscribed (see system/builder.py).
    app.state.trace_store = None
    try:
        from ultron.core.config import load_config
        from ultron.traces.store import TraceStore

        cfg = config if config is not None else load_config()
        if cfg.traces.enabled and not taskflore_mode:
            app.state.trace_store = TraceStore(db_path=cfg.traces.db_path)
    except Exception:
        pass  # traces are optional; don't block server startup

    # Wire up external analytics if enabled (PostHog) — never block startup.
    # Note: we do NOT fire app_opened here. The frontend owns that event
    # because "server started" (this code path) is not the same as "user
    # opened the app" — the server can run headless via cron, daemons,
    # or test suites.
    app.state.analytics_client = None
    app.state.analytics_bridge = None
    try:
        from ultron.core.config import load_config

        _cfg = config if config is not None else load_config()
        if not taskflore_mode:
            configure_analytics(app, _cfg)
    except Exception as _exc:
        logger.debug("Analytics init skipped: %s", _exc)

    @app.on_event("shutdown")
    async def _shutdown_analytics() -> None:
        stop_analytics(app)

    @app.on_event("shutdown")
    async def _shutdown_employee_service() -> None:
        svc = getattr(app.state, "employee_service", None)
        if svc is not None:
            try:
                svc.close()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                logger.debug("Employee service shutdown failed", exc_info=True)

    # Stop the background memory service cleanly when the server shuts down.
    if memory_service is not None:

        @app.on_event("shutdown")
        async def _shutdown_memory_service() -> None:
            svc = getattr(app.state, "memory_service", None)
            if svc is not None:
                try:
                    svc.stop()
                except Exception:
                    pass

    # TaskFlore treats this process as an inference-only service. Do not
    # mount dashboard, agent, memory, tool, channel, browser, or admin routes.
    if taskflore_mode:
        from fastapi import APIRouter

        inference_router = APIRouter()
        allowed_paths = {"/v1/chat/completions", "/v1/models", "/health"}
        inference_router.routes.extend(
            route
            for route in router.routes
            if getattr(route, "path", "") in allowed_paths
        )
        app.include_router(inference_router)
    else:
        app.include_router(router)
    if not taskflore_mode:
        app.include_router(dashboard_router)
        app.include_router(comparison_router)
        app.include_router(create_connectors_router())
        app.include_router(create_digest_router())
        app.include_router(upload_router)
        app.include_router(research_router)
        app.include_router(analytics_router)
        from ultron import ultron_voice
        from ultron.server import app_tracker, assistant_tools
        from ultron.server.ultron_brain import ultron_router

        app.include_router(ultron_router)
        ultron_voice.warm()
        app_tracker.start()
        assistant_tools.start()
        include_all_routes(app)
        _restore_sendblue_bindings(app)

    if not taskflore_mode:
        # Add security headers middleware (the TaskFlore guard below supplies
        # the minimal no-store/no-sniff headers for the inference surface).
        try:
            from ultron.server.middleware import create_security_middleware

            middleware_cls = create_security_middleware()
            if middleware_cls is not None:
                app.add_middleware(middleware_cls)
        except Exception as exc:
            logger.debug("Security middleware init skipped: %s", exc)

        # Per-request user time zone for prompts (X-OpenJarvis-Timezone)
        from ultron.server.timezone_middleware import TimezoneMiddleware

        app.add_middleware(TimezoneMiddleware)
    else:
        app.add_middleware(_TaskFloreRequestGuard, api_key=api_key)

    # API key authentication middleware for the desktop server. TaskFlore
    # mode authenticates inside _TaskFloreRequestGuard instead, so rejected
    # callers get the uniform 401 response and never reach route matching.
    if not taskflore_mode and api_key:
        try:
            from ultron.server.auth_middleware import AuthMiddleware

            app.add_middleware(AuthMiddleware, api_key=api_key)
        except Exception as exc:
            logger.debug("Auth middleware init skipped: %s", exc)

    # Requests from off this PC (the paired phone via Tailscale) need the
    # phone key. Inside CORS, so preflights are answered before this runs.
    # TaskFlore mode is bound to loopback and authenticated with its own API
    # key, so the Tailscale pairing key is not part of that boundary (and a
    # non-loopback Host header already fails the loopback-only bind).
    if not taskflore_mode:
        from ultron import phone_link

        app.add_middleware(phone_link.guard_middleware)

    # Register CORS last so it is the outermost middleware. In addition to
    # handling preflights, this ensures browser clients can read 401 responses
    # produced directly by AuthMiddleware instead of seeing an opaque CORS
    # network error.
    if taskflore_mode:
        # TaskFlore is a server-to-server inference boundary served on
        # 127.0.0.1. There is no browser-facing surface, so CORS headers are
        # never advertised.
        pass
    else:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Mount webhook routes (always — SendBlue may be configured dynamically)
    if webhook_config and not taskflore_mode:
        try:
            from ultron.server.webhook_routes import (
                create_webhook_router,
            )

            webhook_router = create_webhook_router(
                bridge=channel_bridge,
                twilio_auth_token=webhook_config.get("twilio_auth_token", ""),
                bluebubbles_password=webhook_config.get("bluebubbles_password", ""),
                whatsapp_verify_token=webhook_config.get("whatsapp_verify_token", ""),
                whatsapp_app_secret=webhook_config.get("whatsapp_app_secret", ""),
            )
            app.include_router(webhook_router)
        except Exception as exc:
            logger.debug("Webhook routes init skipped: %s", exc)

    # Serve static frontend assets if the static/ directory exists
    static_dir = pathlib.Path(__file__).parent / "static"
    if static_dir.is_dir() and not taskflore_mode:
        assets_dir = static_dir / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                _NoCacheStaticFiles(directory=assets_dir),
                name="static-assets",
            )

        @app.get("/{full_path:path}")
        async def spa_catch_all(full_path: str):
            """Serve static files directly, fall back to index.html for SPA routes."""
            if full_path:
                candidate = (static_dir / full_path).resolve()
                # Path traversal prevention
                resolved_root = static_dir.resolve()
                if candidate.is_relative_to(resolved_root) and candidate.is_file():
                    return FileResponse(candidate, headers=_NO_CACHE_HEADERS)
            return FileResponse(
                static_dir / "index.html",
                headers=_NO_CACHE_HEADERS,
            )

    return app


__all__ = ["create_app"]
