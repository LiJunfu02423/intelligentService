from __future__ import annotations

from typing import Any


def latency_budget_report(metadata: dict[str, Any], p50_budget_ms: int = 5000, p95_budget_ms: int = 8000) -> dict[str, Any]:
    total_ms = int(metadata.get("timings", {}).get("total_ms", 0))
    llm_calls = int(metadata.get("llm_calls", 0))
    llm_transport_attempts = int(metadata.get("llm_transport_attempts", 0))
    llm_transport_retry_attempts = int(metadata.get("llm_transport_retry_attempts", 0))
    llm_call_budget_exceeded = llm_calls > 3
    return {
        "total_ms": total_ms,
        "llm_calls": llm_calls,
        "llm_transport_attempts": llm_transport_attempts,
        "llm_transport_retry_attempts": llm_transport_retry_attempts,
        "over_single_turn_budget": total_ms > p95_budget_ms,
        "llm_call_budget_exceeded": llm_call_budget_exceeded,
        "candidate_merge_nodes": ["query_rewrite_v1", "retrieval_rerank", "product_candidate_rerank_v1"]
        if llm_call_budget_exceeded
        else [],
        "p50_budget_ms": p50_budget_ms,
        "p95_budget_ms": p95_budget_ms,
    }
