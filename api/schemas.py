from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


Route = Literal[
    "general_chat",
    "product_recommendation",
    "product_qa",
    "order_status",
    "after_sales",
    "human_handoff",
    "out_of_scope",
]

SpanKind = Literal[
    "llm",
    "llm_transport",
    "tool",
    "workflow",
    "retrieval",
    "quality_gate",
    "memory",
    "route_signal",
    "agent",
    "workflow_event",
]
ClaimType = Literal[
    "product_fact",
    "policy",
    "price",
    "inventory",
    "order_status",
    "logistics",
    "handoff",
    "exchange_rate",
]
AnswerClaimType = Literal[
    "product_fact",
    "policy",
    "price",
    "inventory",
    "order_status",
    "logistics",
    "after_sales_approval",
    "privacy",
]
ClaimPolarity = Literal["affirm", "deny", "conditional", "request_information"]


class ChatMetadata(BaseModel):
    channel: str = "chat"
    debug: bool = False


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    user_id: str | None = Field(default=None, min_length=1)
    session_id: str | None = None
    locale: Literal["zh", "en"] = "zh"
    metadata: ChatMetadata = Field(default_factory=ChatMetadata)


class Evidence(BaseModel):
    claim_type: ClaimType
    source_id: str
    value: dict[str, Any] = Field(default_factory=dict)
    updated_at: str | None = None


class AnswerClaim(BaseModel):
    """A typed statement from answer synthesis that can be checked against evidence."""

    claim_type: AnswerClaimType
    polarity: ClaimPolarity
    evidence_ids: list[str] = Field(default_factory=list)
    text: str = ""


class ToolResult(BaseModel):
    tool_name: str
    source_system: str
    status: Literal["ok", "not_found", "forbidden", "error"]
    data: dict[str, Any] = Field(default_factory=dict)
    safe_user_message: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    error_code: str | None = None
    latency_ms: int = 0
    cached: bool = False


class Span(BaseModel):
    name: str
    kind: SpanKind
    latency_ms: int
    success: bool = True
    model: str | None = None
    schema_name: str | None = None
    tool_name: str | None = None
    error_code: str | None = None
    structured_output: bool | None = None
    schema_validation_observed: bool | None = None
    schema_valid: bool | None = None
    structured_output_mode: str | None = None
    structured_output_fallback: bool | None = None
    transport_attempt_index: int | None = Field(default=None, ge=1)
    transport_retry: bool | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    route: Route
    confidence: float = 0.0
    clarification: str | None = None
    handoff_required: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_results: list[ToolResult] = Field(default_factory=list)
    retrieved_docs: list[dict[str, Any]] = Field(default_factory=list)
    trace_id: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    trace_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class MonitorAlertOperationRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=500)


class MonitorFeedbackRequest(BaseModel):
    route: Route
    penalty: float = Field(ge=0.0, le=0.9)
    reason: str = Field(min_length=1, max_length=500)
    alert_id: str | None = None
    agent_id: str | None = Field(default=None, min_length=1, max_length=200)
    ttl_s: float | None = Field(default=None, ge=1.0, le=604800.0)
