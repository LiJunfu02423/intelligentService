from __future__ import annotations

import threading
import time

import pytest

import agent.workflow.route_planner as route_planner_module
from agent.workflow.route_plan import RoutePlan
from agent.workflow.route_planner import LLMRoutePlanner
from core.llm_client import LLMClientError
from monitor.span_recorder import SpanRecorder
from tests.semantic_route_test_utils import semantic_route_arbiter_response


def _route_payload() -> dict:
    return {
        "primary_route": "product_qa",
        "candidate_routes": ["product_qa"],
        "slots": {"category": "racket", "locale": "zh"},
        "slots_by_route": {"product_qa": {"category": "racket", "locale": "zh"}},
        "confidence": 0.9,
        "urgency": "normal",
        "mixed_intent": False,
        "handoff_reason": None,
        "clarification": None,
    }


def _keyword_plan() -> RoutePlan:
    return RoutePlan.from_dict(
        {
            "primary_route": "product_recommendation",
            "candidate_routes": ["product_recommendation"],
            "slots": {"category": "racket", "locale": "zh"},
            "slots_by_route": {"product_recommendation": {"category": "racket", "locale": "zh"}},
            "confidence": 0.8,
            "urgency": "normal",
            "mixed_intent": False,
            "handoff_reason": None,
            "clarification": None,
        }
    )


class _TimedLLM:
    def __init__(self, timeline: dict[str, float]):
        self.timeline = timeline

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
        if schema_name == "route_slot_verifier_v2":
            return {"slot_completions": []}
        if schema_name == "semantic_route_arbiter_v1":
            return semantic_route_arbiter_response(user_prompt)
        self.timeline["llm_started"] = time.perf_counter()
        time.sleep(0.06)
        self.timeline["llm_finished"] = time.perf_counter()
        return _route_payload()


class _TimedExemplarIndex:
    def __init__(self, timeline: dict[str, float]):
        self.timeline = timeline

    def search(self, message: str, limit: int = 5):
        self.timeline["embedding_started"] = time.perf_counter()
        time.sleep(0.01)
        self.timeline["embedding_finished"] = time.perf_counter()
        return [
            {
                "case_id": "route-curated",
                "route": "product_qa",
                "score": 0.9,
                "content": "网球拍参数",
            }
        ]


def test_route_signals_start_before_llm_returns_and_emit_shared_batch_spans(monkeypatch):
    timeline: dict[str, float] = {}

    def timed_keyword_signal(message: str) -> dict[str, list[str]]:
        timeline["keyword_started"] = time.perf_counter()
        time.sleep(0.01)
        timeline["keyword_finished"] = time.perf_counter()
        return {"matched_spans": [message], "terms": [message]}

    monkeypatch.setattr(route_planner_module, "_lexical_keyword_signal", timed_keyword_signal)
    recorder = SpanRecorder("trace-route-signals")
    planner = LLMRoutePlanner(
        llm=_TimedLLM(timeline),
        span_recorder=recorder,
        route_exemplar_index=_TimedExemplarIndex(timeline),
    )

    plan, fallback = planner.plan("网球拍的参数是什么？")

    assert fallback is None
    assert plan.primary_route == "product_qa"
    assert timeline["keyword_started"] < timeline["llm_finished"]
    assert timeline["embedding_started"] < timeline["llm_finished"]
    signal_spans = [
        span
        for span in recorder.summary()["spans"]
        if span["name"] in {"route_signal_llm", "route_signal_keyword", "route_signal_embedding"}
    ]
    assert {span["name"] for span in signal_spans} == {
        "route_signal_llm",
        "route_signal_keyword",
        "route_signal_embedding",
    }
    assert all(span["success"] is True for span in signal_spans)
    assert len({span["signal_batch_id"] for span in signal_spans}) == 1


def test_non_llm_signal_failure_is_diagnostic_only(monkeypatch):
    def broken_keyword_signal(message: str) -> dict[str, list[str]]:
        raise RuntimeError("keyword_index_down")

    class BrokenExemplarIndex:
        def search(self, message: str, limit: int = 5):
            raise RuntimeError("embedding_index_down")

    monkeypatch.setattr(route_planner_module, "_lexical_keyword_signal", broken_keyword_signal)
    recorder = SpanRecorder("trace-route-signal-failure")
    planner = LLMRoutePlanner(
        llm=_TimedLLM({}),
        span_recorder=recorder,
        route_exemplar_index=BrokenExemplarIndex(),
    )

    plan, fallback = planner.plan("网球拍的参数是什么？")

    assert fallback is None
    assert plan.primary_route == "product_qa"
    diagnostics = plan.diagnostics["route_signal_sources"]
    assert diagnostics["keyword"]["error_code"] == "keyword_signal_failed"
    assert diagnostics["embedding"]["error_code"] == "embedding_signal_failed"
    signal_spans = {span["name"]: span for span in recorder.summary()["spans"]}
    assert signal_spans["route_signal_keyword"]["success"] is False
    assert signal_spans["route_signal_embedding"]["success"] is False


def test_llm_signal_failure_still_raises_service_unavailable(monkeypatch):
    class BrokenLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=8):
            raise LLMClientError("llm_timeout")

    monkeypatch.setattr(route_planner_module, "heuristic_route_plan", lambda message: _keyword_plan())
    recorder = SpanRecorder("trace-route-llm-failure")
    planner = LLMRoutePlanner(
        llm=BrokenLLM(),
        span_recorder=recorder,
        route_exemplar_index=_TimedExemplarIndex({}),
    )

    with pytest.raises(Exception, match="llm_timeout"):
        planner.plan("网球拍的参数是什么？")

    llm_spans = [span for span in recorder.summary()["spans"] if span["name"] == "route_signal_llm"]
    assert llm_spans and llm_spans[0]["success"] is False
