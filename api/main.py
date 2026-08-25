from __future__ import annotations

import logging
import os
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from agent.runner import AgentRunner
from api.auth import APIAuthError, APIAuthenticator, Principal
from api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    MonitorAlertOperationRequest,
    MonitorFeedbackRequest,
)
from core.config import Settings, load_settings
from core.llm_client import LLMServiceUnavailable
from monitor.alert_manager import AlertManager
from monitor.alert_store import AlertStore
from monitor.performance_monitor import PerformanceMonitor
from monitor.feedback_loop import MonitorFeedbackLoop
from monitor.trace_store import TraceStore


logger = logging.getLogger(__name__)


def _resolve_chat_user_id(principal: Principal, requested_user_id: str | None) -> str:
    if principal.subject is None:
        return requested_user_id or "anonymous"
    if requested_user_id and requested_user_id != principal.subject:
        raise APIAuthError(403, "tenant_forbidden", "当前身份不能访问其他用户的数据。")
    return principal.subject


def _sanitize_chat_response(response: ChatResponse, channel: str, include_debug: bool) -> ChatResponse:
    if include_debug:
        return response
    return response.model_copy(
        update={
            "metadata": {"channel": channel},
            "tool_results": [],
            "retrieved_docs": [],
        }
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    runner = AgentRunner(settings=settings)
    authenticator = APIAuthenticator(settings)
    monitor = PerformanceMonitor(backend_info=settings.safe_backend_info)
    alert_store = AlertStore(settings.monitor_db_path)
    trace_store = TraceStore(settings.monitor_db_path)
    alert_webhook_url = os.getenv("ALERT_WEBHOOK_URL") or ""
    feedback_loop = MonitorFeedbackLoop(
        monitor=monitor,
        subgraph_registry=runner.subgraph_registry,
        business_agent_registry=runner.business_agent_registry,
        alert_manager=AlertManager(
            webhook_urls=[alert_webhook_url] if alert_webhook_url else [],
            store=alert_store,
        ),
        trace_store=trace_store,
    )
    app = FastAPI(title="intelligentServer", version="0.1.0")
    app.state.runner = runner
    app.state.monitor = monitor
    app.state.feedback_loop = feedback_loop
    app.state.alert_store = alert_store
    app.state.trace_store = trace_store
    app.state.authenticator = authenticator

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        trace_id = str(uuid.uuid4())
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error={"code": "invalid_request", "message": "请求参数不符合 /chat API 合同。", "trace_id": trace_id}
            ).model_dump(),
        )

    @app.exception_handler(APIAuthError)
    async def auth_exception_handler(request: Request, exc: APIAuthError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error={"code": exc.code, "message": exc.message, "trace_id": str(uuid.uuid4())}
            ).model_dump(),
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.on_event("startup")
    def _startup_feedback_loop() -> None:
        app.state.feedback_loop.start()

    @app.on_event("shutdown")
    def _shutdown_feedback_loop() -> None:
        app.state.feedback_loop.stop()
        app.state.feedback_loop.alert_manager.close()

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest, principal: Principal = Depends(authenticator.require("chat"))) -> ChatResponse:
        user_id = _resolve_chat_user_id(principal, request.user_id)
        try:
            response = app.state.runner.chat(
                message=request.message,
                user_id=user_id,
                session_id=request.session_id,
                locale=request.locale,
            )
            monitor_metadata = {**response.metadata, "trace_id": response.trace_id}
            app.state.trace_store.record(trace_id=response.trace_id, metadata=monitor_metadata, http_status=200)
            app.state.monitor.record_chat(monitor_metadata, success=True)
            app.state.feedback_loop.apply_penalties()
            return _sanitize_chat_response(
                response,
                channel=request.metadata.channel,
                include_debug=request.metadata.debug and "debug" in principal.roles,
            )
        except LLMServiceUnavailable as exc:
            trace_id = exc.trace_id or str(uuid.uuid4())
            metadata = dict(exc.metadata)
            metadata.setdefault("route_error_code", exc.error_code)
            metadata.setdefault("llm_unavailable", True)
            metadata.setdefault("trace_id", trace_id)
            app.state.trace_store.record(trace_id=trace_id, metadata=metadata, http_status=503)
            app.state.monitor.record_chat(metadata, success=False)
            app.state.feedback_loop.apply_penalties()
            return JSONResponse(
                status_code=503,
                content=ErrorResponse(
                    error={
                        "code": exc.error_code,
                        "message": "服务暂时不可用，请稍后再试。",
                        "trace_id": trace_id,
                    }
                ).model_dump(),
            )
        except Exception:
            trace_id = str(uuid.uuid4())
            logger.exception("chat workflow failed trace_id=%s", trace_id)
            failure_metadata = {
                "trace_id": trace_id,
                "timings": {"total_ms": 0},
                "llm_calls": 0,
                "route_source": "workflow_error",
                "route_error_code": "workflow_failed",
            }
            app.state.trace_store.record(trace_id=trace_id, metadata=failure_metadata, http_status=500)
            app.state.monitor.record_chat(failure_metadata, success=False)
            return JSONResponse(
                status_code=500,
                content=ErrorResponse(
                    error={
                        "code": "workflow_failed",
                        "message": "服务内部错误，请稍后再试。",
                        "trace_id": trace_id,
                    }
                ).model_dump(),
            )

    @app.get("/monitor")
    def monitor_endpoint(principal: Principal = Depends(authenticator.require("ops"))) -> dict:
        return app.state.monitor.snapshot()

    @app.get("/monitor/alerts")
    def monitor_alerts(
        status: str | None = None,
        limit: int = 100,
        principal: Principal = Depends(authenticator.require("ops")),
    ) -> dict:
        try:
            alerts = app.state.alert_store.list_alerts(status=status, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"alerts": alerts}

    @app.post("/monitor/alerts/{alert_id}/ack")
    def acknowledge_alert(
        alert_id: str,
        request: MonitorAlertOperationRequest,
        principal: Principal = Depends(authenticator.require("ops")),
    ) -> dict:
        try:
            alert = app.state.alert_store.acknowledge(
                alert_id,
                operator=principal.subject or "ops",
                reason=request.reason,
            )
            app.state.monitor.record_alerts([alert])
            return alert
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="alert_not_found") from exc

    @app.post("/monitor/alerts/{alert_id}/resolve")
    def resolve_alert(
        alert_id: str,
        request: MonitorAlertOperationRequest,
        principal: Principal = Depends(authenticator.require("ops")),
    ) -> dict:
        try:
            alert = app.state.alert_store.resolve(
                alert_id,
                operator=principal.subject or "ops",
                reason=request.reason,
            )
            app.state.monitor.record_alerts([alert])
            return alert
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="alert_not_found") from exc

    @app.post("/monitor/feedback")
    def monitor_feedback(
        request: MonitorFeedbackRequest,
        principal: Principal = Depends(authenticator.require("ops")),
    ) -> dict:
        try:
            if request.agent_id:
                if not app.state.runner.business_agent_registry.has_agent_instance(request.route, request.agent_id):
                    raise HTTPException(status_code=422, detail="agent_not_in_route")
                feedback = app.state.alert_store.set_agent_penalty(
                    route=request.route,
                    agent_id=request.agent_id,
                    penalty=request.penalty,
                    operator=principal.subject or "ops",
                    reason=request.reason,
                    alert_id=request.alert_id,
                    ttl_s=request.ttl_s,
                )
            else:
                feedback = app.state.alert_store.set_route_penalty(
                    route=request.route,
                    penalty=request.penalty,
                    operator=principal.subject or "ops",
                    reason=request.reason,
                    alert_id=request.alert_id,
                    ttl_s=request.ttl_s,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="alert_not_found") from exc
        app.state.feedback_loop.apply_penalties()
        return feedback

    @app.get("/monitor/traces/{trace_id}")
    def monitor_trace(
        trace_id: str,
        principal: Principal = Depends(authenticator.require("ops")),
    ) -> dict:
        trace = app.state.trace_store.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace_not_found")
        return trace

    @app.get("/skills")
    def skills(principal: Principal = Depends(authenticator.require("ops"))) -> dict:
        return app.state.runner.skills_summary()

    @app.post("/skills/reload")
    def reload_skills(principal: Principal = Depends(authenticator.require("ops"))) -> dict:
        return app.state.runner.reload_skills()

    @app.get("/metrics")
    def metrics_endpoint(principal: Principal = Depends(authenticator.require("ops"))) -> PlainTextResponse:
        return PlainTextResponse(app.state.monitor.prometheus_text(), media_type="text/plain; version=0.0.4")

    return app


app = create_app()
