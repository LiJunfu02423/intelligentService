from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from threading import RLock
from typing import Any

from api.schemas import ToolResult
from core.llm_circuit_breaker import LLMCircuitBreaker
from mcp.catalog_repository import CatalogRepository
from mcp.repositories import JSONLCommerceRepository
from monitor.span_recorder import SpanRecorder


ToolCallable = Callable[..., ToolResult]


@dataclass
class ToolStats:
    total: int = 0
    success: int = 0
    failed: int = 0
    cache_hits: int = 0
    total_latency_ms: int = 0
    consecutive_fails: int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0


@dataclass
class ToolRegistration:
    func: ToolCallable
    schema: dict[str, Any] | None = None
    cache_ttl_s: float = 0
    fallback: ToolCallable | None = None
    timeout_s: float | None = None
    stats: ToolStats = field(default_factory=ToolStats)


@dataclass
class _ToolRuntimeState:
    circuit_breaker: LLMCircuitBreaker
    executor: ThreadPoolExecutor
    tools: dict[str, ToolRegistration] = field(default_factory=dict)
    cache: dict[str, tuple[float, ToolResult]] = field(default_factory=dict)
    inflight: dict[str, Future[ToolResult]] = field(default_factory=dict)
    lock: Any = field(default_factory=RLock)


class MCPToolManager:
    def __init__(
        self,
        span_recorder: SpanRecorder | None = None,
        repository: JSONLCommerceRepository | None = None,
        catalog_repository: CatalogRepository | None = None,
        product_family_retriever: object | None = None,
        circuit_failure_threshold: int = 2,
        circuit_cooldown_s: float = 30.0,
        _runtime_state: _ToolRuntimeState | None = None,
    ):
        self.span_recorder = span_recorder
        self.repository = repository or JSONLCommerceRepository()
        self.catalog_repository = catalog_repository
        self.product_family_retriever = product_family_retriever
        self._runtime_state = _runtime_state or _ToolRuntimeState(
            circuit_breaker=LLMCircuitBreaker(
                failure_threshold=circuit_failure_threshold,
                cooldown_s=circuit_cooldown_s,
            ),
            executor=ThreadPoolExecutor(max_workers=8),
        )
        self._tools = self._runtime_state.tools
        self._cache = self._runtime_state.cache
        self._inflight = self._runtime_state.inflight
        self._circuit_breaker = self._runtime_state.circuit_breaker
        self._executor = self._runtime_state.executor
        self._lock = self._runtime_state.lock

    @classmethod
    def with_default_tools(
        cls,
        span_recorder: SpanRecorder | None = None,
        repository: JSONLCommerceRepository | None = None,
        catalog_repository: CatalogRepository | None = None,
        product_family_retriever: object | None = None,
        exchange_rate_provider: object | None = None,
        product_search_timeout_s: float = 30.0,
    ) -> "MCPToolManager":
        from mcp.tools.order_tools import lookup_logistics, lookup_order_status
        from mcp.tools.policy_tools import lookup_policy
        from mcp.tools.product_tools import lookup_inventory, lookup_price, search_products
        from mcp.tools.exchange_tools import default_exchange_rate_provider, lookup_exchange_rate

        manager = cls(
            span_recorder=span_recorder,
            repository=repository,
            catalog_repository=catalog_repository,
            product_family_retriever=product_family_retriever,
        )
        manager.register(
            "product_search",
            search_products,
            schema={
                "required": ["query"],
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": ["string", "null"]},
                    "brand": {"type": ["string", "null"]},
                    "budget": {"type": ["string", "number", "integer", "null"]},
                    "skill_level": {"type": ["string", "null"]},
                },
            },
            cache_ttl_s=30,
            fallback=_default_fallback("product_search", "product_catalog", "商品检索暂时不可用，请稍后再试。"),
            timeout_s=product_search_timeout_s,
        )
        manager.register(
            "price_lookup",
            lookup_price,
            schema={"required": ["product_id"], "properties": {"product_id": {"type": "string"}}},
            cache_ttl_s=30,
            fallback=_default_fallback("price_lookup", "pricing", "价格查询暂时不可用，具体价格请以商品页为准。"),
            timeout_s=2,
        )
        manager.register(
            "inventory_lookup",
            lookup_inventory,
            schema={"required": ["product_id"], "properties": {"product_id": {"type": "string"}}},
            cache_ttl_s=15,
            fallback=_default_fallback("inventory_lookup", "inventory", "库存查询暂时不可用，是否有货请以商品页为准。"),
            timeout_s=2,
        )
        manager.register(
            "order_status_lookup",
            lookup_order_status,
            schema={
                "required": ["order_id", "user_id"],
                "properties": {"order_id": {"type": "string"}, "user_id": {"type": "string"}},
            },
            cache_ttl_s=5,
            fallback=_default_fallback("order_status_lookup", "order_service", "订单查询暂时不可用，请稍后再试或转人工。"),
            timeout_s=2,
        )
        manager.register(
            "logistics_lookup",
            lookup_logistics,
            schema={
                "required": ["order_id", "user_id"],
                "properties": {"order_id": {"type": "string"}, "user_id": {"type": "string"}},
            },
            cache_ttl_s=5,
            fallback=_default_fallback("logistics_lookup", "logistics", "物流查询暂时不可用，请稍后再试或转人工。"),
            timeout_s=2,
        )
        manager.register(
            "policy_lookup",
            lookup_policy,
            schema={"required": ["issue_type"], "properties": {"issue_type": {"type": "string"}}},
            cache_ttl_s=300,
            fallback=_default_fallback("policy_lookup", "policy", "售后政策查询暂时不可用，需要转人工确认。"),
            timeout_s=2,
        )
        rate_provider = exchange_rate_provider or default_exchange_rate_provider()
        manager.register(
            "exchange_rate_lookup",
            lambda base_currency, quote_currency, **_: lookup_exchange_rate(
                base_currency,
                quote_currency,
                provider=rate_provider,
            ),
            schema={
                "required": ["base_currency", "quote_currency"],
                "properties": {
                    "base_currency": {"type": "string"},
                    "quote_currency": {"type": "string"},
                },
            },
            cache_ttl_s=1800,
            timeout_s=2,
        )
        return manager

    def for_request(
        self,
        span_recorder: SpanRecorder,
        *,
        llm: object | None = None,
        retrieval: object | None = None,
        timeout_s: float = 30.0,
    ) -> "MCPToolManager":
        family_retriever = self.product_family_retriever
        if family_retriever is not None and hasattr(family_retriever, "for_request"):
            family_retriever = family_retriever.for_request(
                llm=llm,
                lexical_retrieval=retrieval,
                timeout_s=timeout_s,
            )
        return MCPToolManager(
            span_recorder=span_recorder,
            repository=self.repository,
            catalog_repository=self.catalog_repository,
            product_family_retriever=family_retriever,
            _runtime_state=self._runtime_state,
        )

    def register(
        self,
        name: str,
        func: ToolCallable,
        schema: dict[str, Any] | None = None,
        cache_ttl_s: float = 0,
        fallback: ToolCallable | None = None,
        timeout_s: float | None = None,
    ) -> None:
        with self._lock:
            self._tools[name] = ToolRegistration(
                func=func,
                schema=schema,
                cache_ttl_s=cache_ttl_s,
                fallback=fallback,
                timeout_s=timeout_s,
            )

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        start = time.perf_counter()
        with self._lock:
            registration = self._tools.get(name)
            stats = registration.stats if registration else None
            if stats:
                stats.total += 1
            circuit_open = self._circuit_breaker.is_open(name) if registration else False
        if not registration:
            result = ToolResult(
                tool_name=name,
                source_system="tool_manager",
                status="error",
                safe_user_message="工具暂时不可用，请稍后再试。",
                error_code="tool_not_registered",
            )
        elif circuit_open:
            result = ToolResult(
                tool_name=name,
                source_system="tool_manager",
                status="error",
                safe_user_message="工具暂时不可用，请稍后再试。",
                error_code="tool_circuit_open",
            )
        else:
            validation_error = _validate_args(args, registration.schema)
            if validation_error:
                result = ToolResult(
                    tool_name=name,
                    source_system="tool_manager",
                    status="error",
                    safe_user_message="参数不完整或格式不正确，请补充后再试。",
                    error_code=validation_error,
                )
            else:
                cache_key = self._cache_key(name, args)
                cached, shared_call, owns_shared_call = self._cache_or_claim_inflight(
                    cache_key,
                    registration.cache_ttl_s,
                )
                if cached:
                    result = cached
                elif shared_call is not None:
                    if owns_shared_call:
                        try:
                            result = self._invoke_registered_tool(name, args, registration, cache_key)
                        except BaseException as exc:
                            self._complete_inflight_call(cache_key, shared_call, exc=exc)
                            raise
                        self._complete_inflight_call(cache_key, shared_call, result=result)
                    else:
                        result = self._wait_for_inflight_call(name, shared_call, registration)
                else:
                    result = self._invoke_registered_tool(name, args, registration, cache_key)
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        if stats:
            with self._lock:
                stats.total_latency_ms += result.latency_ms
                if result.cached:
                    stats.cache_hits += 1
                if result.status == "ok":
                    stats.success += 1
                    stats.consecutive_fails = 0
                else:
                    stats.failed += 1
                    stats.consecutive_fails += 1
        if self.span_recorder:
            fallback_reason = getattr(self.repository, "last_fallback_reason", None)
            self.span_recorder.record(
                name,
                "tool",
                result.latency_ms,
                success=result.status == "ok",
                tool_name=name,
                error_code=f"commerce_fallback:{fallback_reason}" if fallback_reason else result.error_code,
                cached=result.cached,
            )
        return result

    def get_stats(self) -> dict[str, dict[str, float | int | bool]]:
        with self._lock:
            result: dict[str, dict[str, float | int | bool]] = {}
            for name, registration in sorted(self._tools.items()):
                stats = registration.stats
                result[name] = {
                    "total": stats.total,
                    "success": stats.success,
                    "failed": stats.failed,
                    "cache_hits": stats.cache_hits,
                    "success_rate": round(stats.success_rate, 4),
                    "avg_latency_ms": round(stats.avg_latency_ms, 1),
                    "consecutive_fails": stats.consecutive_fails,
                    "circuit_open": self._circuit_breaker.is_open(name),
                }
            return result

    def contracts(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                name: {
                    "schema": registration.schema or {},
                    "cache_ttl_s": registration.cache_ttl_s,
                    "timeout_s": registration.timeout_s,
                    "fallback": registration.fallback is not None,
                }
                for name, registration in sorted(self._tools.items())
            }

    def _cached_result_locked(self, cache_key: str) -> ToolResult | None:
        cached = self._cache.get(cache_key)
        if not cached:
            return None
        expires_at, result = cached
        if expires_at < time.time():
            self._cache.pop(cache_key, None)
            return None
        copy = result.model_copy(deep=True)
        copy.cached = True
        return copy

    def _cache_or_claim_inflight(
        self,
        cache_key: str,
        cache_ttl_s: float,
    ) -> tuple[ToolResult | None, Future[ToolResult] | None, bool]:
        """Atomically return a cache hit or reserve/join a shared backend call."""
        if cache_ttl_s <= 0:
            return None, None, False
        with self._lock:
            cached = self._cached_result_locked(cache_key)
            if cached is not None:
                return cached, None, False
            inflight = self._inflight.get(cache_key)
            if inflight is not None:
                return None, inflight, False
            inflight = Future()
            self._inflight[cache_key] = inflight
            return None, inflight, True

    def _complete_inflight_call(
        self,
        cache_key: str,
        inflight: Future[ToolResult],
        *,
        result: ToolResult | None = None,
        exc: BaseException | None = None,
    ) -> None:
        with self._lock:
            self._inflight.pop(cache_key, None)
        if exc is not None:
            inflight.set_exception(exc)
        elif result is not None:
            inflight.set_result(result.model_copy(deep=True))
        else:
            inflight.set_exception(RuntimeError("inflight_tool_call_missing_result"))

    def _wait_for_inflight_call(
        self,
        name: str,
        inflight: Future[ToolResult],
        registration: ToolRegistration,
    ) -> ToolResult:
        try:
            result = inflight.result(timeout=registration.timeout_s)
        except FuturesTimeoutError:
            return ToolResult(
                tool_name=name,
                source_system="tool_manager",
                status="error",
                safe_user_message="工具调用超时，请稍后再试。",
                error_code="tool_timeout",
            )
        except Exception:
            return ToolResult(
                tool_name=name,
                source_system="tool_manager",
                status="error",
                safe_user_message="工具调用失败，请稍后再试。",
                error_code="tool_shared_call_failed",
            )
        result = result.model_copy(deep=True)
        if result.status == "ok":
            result.cached = True
        return result

    def _invoke_registered_tool(
        self,
        name: str,
        args: dict[str, Any],
        registration: ToolRegistration,
        cache_key: str,
    ) -> ToolResult:
        try:
            result = self._invoke_with_timeout(registration, args)
            with self._lock:
                self._circuit_breaker.record_success(name)
                if registration.cache_ttl_s > 0 and result.status == "ok":
                    self._cache[cache_key] = (
                        time.time() + registration.cache_ttl_s,
                        result.model_copy(deep=True),
                    )
            return result
        except FuturesTimeoutError:
            with self._lock:
                self._circuit_breaker.record_failure(name)
            return ToolResult(
                tool_name=name,
                source_system="tool_manager",
                status="error",
                safe_user_message="工具调用超时，请稍后再试。",
                error_code="tool_timeout",
            )
        except Exception as exc:
            with self._lock:
                self._circuit_breaker.record_failure(name)
            return self._fallback_result(name, args, registration, exc)

    def _fallback_result(
        self,
        name: str,
        args: dict[str, Any],
        registration: ToolRegistration,
        exc: Exception,
    ) -> ToolResult:
        if registration.fallback:
            try:
                result = self._invoke(registration.fallback, args)
                result.evidence = []
                return result
            except Exception:
                pass
        return ToolResult(
            tool_name=name,
            source_system="tool_manager",
            status="error",
            safe_user_message="工具调用失败，请稍后再试。",
            error_code=exc.__class__.__name__,
        )

    def _invoke(self, func: ToolCallable, args: dict[str, Any]) -> ToolResult:
        signature = inspect.signature(func)
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
        call_args = dict(args)
        if accepts_kwargs or "repository" in signature.parameters:
            call_args["repository"] = self.repository
        if accepts_kwargs or "catalog_repository" in signature.parameters:
            call_args["catalog_repository"] = self.catalog_repository
        if accepts_kwargs or "family_retriever" in signature.parameters:
            call_args["family_retriever"] = self.product_family_retriever
        return func(**call_args)

    def _invoke_with_timeout(self, registration: ToolRegistration, args: dict[str, Any]) -> ToolResult:
        if registration.timeout_s is None:
            return self._invoke(registration.func, args)
        future = self._executor.submit(self._invoke, registration.func, args)
        return future.result(timeout=registration.timeout_s)

    @staticmethod
    def _cache_key(name: str, args: dict[str, Any]) -> str:
        return name + ":" + json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)


def _validate_args(args: dict[str, Any], schema: dict[str, Any] | None) -> str | None:
    if not schema:
        return None
    required = schema.get("required", [])
    for field in required:
        if field not in args or args[field] is None:
            return "tool_param_invalid"
    properties = schema.get("properties", {})
    for field, rules in properties.items():
        if field not in args or args[field] is None:
            continue
        expected_type = rules.get("type")
        if expected_type and not _matches_json_type(args[field], expected_type):
            return "tool_param_invalid"
    return None


def _matches_json_type(value: Any, expected_type: str | list[str]) -> bool:
    expected = expected_type if isinstance(expected_type, list) else [expected_type]
    for item in expected:
        if item == "string" and isinstance(value, str):
            return True
        if item == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if item == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if item == "boolean" and isinstance(value, bool):
            return True
        if item == "object" and isinstance(value, dict):
            return True
        if item == "array" and isinstance(value, list):
            return True
        if item == "null" and value is None:
            return True
    return False


def _default_fallback(tool_name: str, source_system: str, message: str) -> ToolCallable:
    def fallback(**_: object) -> ToolResult:
        return ToolResult(
            tool_name=tool_name,
            source_system=source_system,
            status="error",
            safe_user_message=message,
            error_code="tool_fallback",
        )

    return fallback
