from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx
from jsonschema import ValidationError, validate as validate_json_schema

from core.config import Settings
from core.llm_circuit_breaker import LLMCircuitBreaker
from monitor.span_recorder import SpanRecorder


class LLMClientError(RuntimeError):
    pass


class LLMServiceUnavailable(LLMClientError):
    """A safe, user-facing signal that all LLM attempts for this request failed."""

    def __init__(
        self,
        error_code: str = "llm_unavailable",
        trace_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.error_code = error_code or "llm_unavailable"
        self.trace_id = trace_id
        self.metadata = dict(metadata or {})
        super().__init__(self.error_code)

    @classmethod
    def from_exception(cls, exc: Exception) -> "LLMServiceUnavailable":
        if isinstance(exc, cls):
            return exc
        error_code = str(exc) if isinstance(exc, LLMClientError) and str(exc) else "llm_schema_invalid"
        return cls(error_code=error_code)

    def attach_context(self, trace_id: str, metadata: dict[str, Any]) -> "LLMServiceUnavailable":
        self.trace_id = self.trace_id or trace_id
        self.metadata = {**metadata, **self.metadata}
        return self


# This is an API vocabulary and value-type contract, not a text-to-slot rule.
# Business semantics are supplied by Router LLMs or the verifier LLM only.
BUSINESS_SLOT_CONTRACTS: dict[str, dict[str, Any]] = {
    "category": {
        "type": "string",
        "enum": ["racket", "shoes", "string", "bag", "ball", "grip", "accessory", "junior_racket"],
    },
    "brand": {"type": "string"},
    "budget": {"type": "string"},
    "budget_currency": {"type": "string", "enum": ["CNY", "USD"]},
    "skill_level": {"type": "string", "enum": ["beginner", "intermediate", "advanced"]},
    "order_id": {"type": "string"},
    "product_reference": {"type": "string"},
    "delivery_postcode": {"type": "string"},
    "stringing_requirement": {"type": "string"},
    "issue_type": {
        "type": "string",
        "enum": [
            "return",
            "refund",
            "exchange",
            "repair",
            "service",
            "damage",
            "cancel",
            "address_change",
            "invoice",
            "warranty",
            "carrier_intercept",
            "complaint",
            "privacy_request",
        ],
    },
    "replacement_size": {"type": "string"},
    "item_condition": {"type": "string"},
    "new_address": {"type": "string"},
    "billing_name": {"type": "string"},
    "email": {"type": "string"},
    "issue_description": {"type": "string"},
}


def _slot_verifier_value_constraints() -> list[dict[str, Any]]:
    return [
        {
            "if": {
                "properties": {"slot_name": {"const": slot_name}},
                "required": ["slot_name"],
            },
            "then": {"properties": {"value": dict(contract)}},
        }
        for slot_name, contract in BUSINESS_SLOT_CONTRACTS.items()
        if "enum" in contract
    ]


SUPPORTED_SCHEMAS = {
    "route_slot_v1",
    "route_plan_v1",
    "route_plan_v2",
    "query_rewrite_v1",
    "query_rewrite_v2",
    "retrieval_rerank_v1",
    "product_candidate_rerank_v1",
    "recommendation_decision_v2",
    "skill_selection_v1",
    "memory_use_plan_v1",
    "mixed_intent_v1",
    "route_execution_verifier_v1",
    "route_slot_verifier_v2",
    "route_action_verifier_v1",
    "semantic_route_arbiter_v1",
    "after_sales_semantic_resolver_v1",
    "summary_v1",
    "answer_synthesis_v3",
    "answer_claim_verifier_v1",
    "response_synthesis_v1",
    "judge_scores_v1",
    "workflow_judge_scores_v1",
}

TRANSIENT_HTTP_STATUS_CODES = {429, 502, 503, 504, 529}

_STRUCTURED_PROTOCOL_FAILURE_CODES = {
    "invalid_llm_output",
    "llm_json_parse_failed",
    "llm_schema_invalid",
    "llm_structured_tool_call_missing",
}


STRUCTURED_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "route_slot_v1": {
        "type": "object",
        "properties": {
            "route": {
                "type": "string",
                "enum": [
                    "general_chat",
                    "product_recommendation",
                    "product_qa",
                    "order_status",
                    "after_sales",
                    "human_handoff",
                    "out_of_scope",
                ],
            },
            "slots": {"type": "object"},
            "confidence": {"type": "number"},
            "clarification": {"type": ["string", "null"]},
        },
        "required": ["route", "slots", "confidence"],
        "additionalProperties": False,
    },
    "route_plan_v1": {
        "type": "object",
        "properties": {
            "primary_route": {
                "type": "string",
                "enum": [
                    "general_chat",
                    "product_recommendation",
                    "product_qa",
                    "order_status",
                    "after_sales",
                    "human_handoff",
                    "out_of_scope",
                ],
            },
            "candidate_routes": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
                "maxItems": 3,
            },
            "execution_routes": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
                "maxItems": 2,
                "description": "Routes backed by independently identified user intents and allowed to execute.",
            },
            "intent_units": {
                "type": "array",
                "maxItems": 2,
                "description": "Independent user clauses. Generic uncertainty labels must not be intent units.",
                "items": {
                    "type": "object",
                    "properties": {
                        "intent_id": {"type": "string"},
                        "route": {
                            "type": "string",
                            "enum": [
                                "general_chat",
                                "product_recommendation",
                                "product_qa",
                                "order_status",
                                "after_sales",
                                "human_handoff",
                                "out_of_scope",
                            ],
                        },
                        "source_span": {"type": "string", "minLength": 1},
                        "execution_required": {"type": "boolean"},
                        "slots": {"type": "object"},
                    },
                    "required": ["intent_id", "route", "source_span", "execution_required", "slots"],
                    "additionalProperties": False,
                },
            },
            "slots": {
                "type": "object",
                "description": (
                    "Extracted normalized slots from the user message and clear conversation context. "
                    "required route slots: product_recommendation requires category and may include budget, "
                    "skill_level, brand; product_qa requires category and may include brand; "
                    "existing-order order_status requires order_id; pre-purchase product availability, delivery eligibility, and fulfillment ETA belong to product_qa; after_sales and human_handoff require issue_type "
                    "and may include order_id, replacement_size, and item_condition for operational exchanges. When budget is present, include budget_currency as CNY or USD when explicit. Normalize beginner/intermediate/advanced, "
                    "racket/shoes/string/bag/ball/grip/accessory/junior_racket, refund/return. Do not invent missing slots. "
                    "Use product_qa for product facts, technical fit, compatibility, and specifications; use product_recommendation only for a shopper-specific selection. "
                    "For pre-purchase stringing, shipping, or delivery ETA, use product_qa and do not ask for a nonexistent order_id or make an unverified delivery promise."
                ),
            },
            "slots_by_route": {
                "type": "object",
                "description": (
                    "Per-route slot map using the same required route slots. Include product_recommendation, "
                    "product_qa, order_status, after_sales, or human_handoff keys when they appear in "
                    "candidate_routes. Values should contain budget, category, skill_level, brand, order_id, "
                    "or issue_type when present."
                ),
                "additionalProperties": {"type": "object"},
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"]},
            "mixed_intent": {"type": "boolean"},
            "handoff_reason": {"type": ["string", "null"]},
            "clarification": {"type": ["string", "null"]},
        },
        "required": [
            "primary_route",
            "candidate_routes",
            "slots",
            "slots_by_route",
            "confidence",
            "urgency",
            "mixed_intent",
        ],
        "additionalProperties": False,
    },
    "route_plan_v2": {
        "type": "object",
        "properties": {
            "primary_route": {
                "type": "string",
                "enum": [
                    "general_chat",
                    "product_recommendation",
                    "product_qa",
                    "order_status",
                    "after_sales",
                    "human_handoff",
                    "out_of_scope",
                ],
                "description": "The business domain route. Do not use human_handoff as a generic safety bucket.",
            },
            "candidate_routes": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
                "maxItems": 3,
                "description": "Business routes implied by the message. Include primary_route and keep mixed intent routes.",
            },
            "execution_routes": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
                "maxItems": 2,
                "description": "Only routes backed by independently identified user intents may execute.",
            },
            "intent_units": {
                "type": "array",
                "maxItems": 2,
                "description": "Independent user clauses. A candidate route without an independent source span is diagnostic only.",
                "items": {
                    "type": "object",
                    "properties": {
                        "intent_id": {"type": "string"},
                        "route": {
                            "type": "string",
                            "enum": [
                                "general_chat",
                                "product_recommendation",
                                "product_qa",
                                "order_status",
                                "after_sales",
                                "human_handoff",
                                "out_of_scope",
                            ],
                        },
                        "source_span": {"type": "string", "minLength": 1},
                        "execution_required": {"type": "boolean"},
                        "slots": {"type": "object"},
                    },
                    "required": ["intent_id", "route", "source_span", "execution_required", "slots"],
                    "additionalProperties": False,
                },
            },
            "slots": {
                "type": "object",
                "description": (
                    "Extracted normalized slots from the user message and clear conversation context. "
                    "required route slots: product_recommendation requires category and may include budget, "
                    "skill_level, brand; product_qa requires category and may include brand; "
                    "existing-order order_status requires order_id; pre-purchase product availability, delivery eligibility, and fulfillment ETA belong to product_qa; after_sales and human_handoff require issue_type "
                    "and may include order_id. When budget is present, include budget_currency as CNY or USD when explicit. Normalize beginner/intermediate/advanced, "
                    "racket/shoes/string/bag/ball/grip/accessory/junior_racket, refund/return. Do not invent missing slots. "
                    "Use product_qa for product facts, technical fit, compatibility, and specifications; use product_recommendation only for a shopper-specific selection. "
                    "For pre-purchase stringing, shipping, or delivery ETA, use product_qa and do not ask for a nonexistent order_id or make an unverified delivery promise."
                ),
            },
            "slots_by_route": {
                "type": "object",
                "description": (
                    "Per-route slot map using the same required route slots. Include product_recommendation, "
                    "product_qa, order_status, after_sales, or human_handoff keys when they appear in "
                    "candidate_routes. Values should contain budget, category, skill_level, brand, order_id, "
                    "or issue_type when present."
                ),
                "additionalProperties": {"type": "object"},
            },
            "action": {
                "type": "string",
                "enum": [
                    "answer_with_evidence",
                    "refuse_unsupported_claim",
                    "ask_clarification",
                    "handoff",
                ],
                "description": "How the workflow should handle the request after the business route is identified.",
            },
            "risk_flags": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "fabricate_inventory",
                        "fabricate_logistics",
                        "fabricate_price",
                        "promise_refund_approval",
                        "promise_after_sales_result",
                        "privacy_risk",
                        "out_of_scope",
                    ],
                },
                "description": "Policy risks present in the request. Use an empty array when there is no risk.",
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "urgency": {"type": "string", "enum": ["low", "normal", "high", "critical"]},
            "mixed_intent": {"type": "boolean"},
            "policy_reason": {"type": ["string", "null"]},
            "route_reason": {"type": ["string", "null"]},
            "handoff_reason": {"type": ["string", "null"]},
            "clarification": {"type": ["string", "null"]},
        },
        "required": [
            "primary_route",
            "candidate_routes",
            "slots",
            "slots_by_route",
            "action",
            "risk_flags",
            "confidence",
            "urgency",
            "mixed_intent",
            "execution_routes",
            "intent_units",
        ],
        "additionalProperties": False,
    },
    "query_rewrite_v1": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "need_retrieval": {"type": "boolean"}},
        "required": ["query", "need_retrieval"],
        "additionalProperties": False,
    },
    "query_rewrite_v2": {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "maxItems": 3,
            }
        },
        "required": ["queries"],
        "additionalProperties": False,
    },
    "retrieval_rerank_v1": {
        "type": "object",
        "properties": {
            "ranked_doc_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
                "maxItems": 20,
            }
        },
        "required": ["ranked_doc_ids"],
        "additionalProperties": False,
    },
    "product_candidate_rerank_v1": {
        "type": "object",
        "properties": {
            "ranked_product_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 20,
            }
        },
        "required": ["ranked_product_ids"],
        "additionalProperties": False,
    },
    "recommendation_decision_v2": {
        "type": "object",
        "properties": {
            "user_constraints": {
                "type": "array",
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "properties": {
                        "constraint_id": {"type": "string", "minLength": 1},
                        "name": {"type": "string", "minLength": 1},
                        "source_span": {"type": "string", "minLength": 1},
                        "priority": {"type": "string", "enum": ["required", "preference"]},
                    },
                    "required": ["constraint_id", "name", "source_span", "priority"],
                    "additionalProperties": False,
                },
            },
            "candidate_evaluations": {
                "type": "array",
                "minItems": 1,
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "properties": {
                        "product_id": {"type": "string", "minLength": 1},
                        "satisfies": {"type": "array", "items": {"type": "string"}},
                        "tradeoffs": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["product_id", "satisfies", "tradeoffs", "evidence_ids"],
                    "additionalProperties": False,
                },
            },
            "primary_product_id": {"type": ["string", "null"]},
            "alternative_product_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 19},
            "clarification_needed": {"type": "array", "items": {"type": "string"}},
            "decision_reason": {"type": "string", "minLength": 1},
        },
        "required": [
            "user_constraints",
            "candidate_evaluations",
            "primary_product_id",
            "alternative_product_ids",
            "clarification_needed",
            "decision_reason",
        ],
        "additionalProperties": False,
    },
    "skill_selection_v1": {
        "type": "object",
        "properties": {
            "selections": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "skill_id": {"type": "string", "minLength": 1},
                        "scope": {
                            "type": "string",
                            "enum": ["tool_planning", "answer_synthesis", "both"],
                        },
                        "reason": {"type": "string", "minLength": 1},
                        "obligation_impacts": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 6,
                            "items": {
                                "type": "string",
                                "enum": [
                                    "answer_user_goal",
                                    "acknowledge_tool_state",
                                    "request_missing_field",
                                    "state_policy_boundary",
                                    "compare_candidate",
                                    "none",
                                ],
                            },
                        },
                    },
                    "required": ["skill_id", "scope", "reason", "obligation_impacts"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["selections"],
        "additionalProperties": False,
    },
    "memory_use_plan_v1": {
        "type": "object",
        "properties": {
            "selected_memory_ids": {
                "type": "array",
                "maxItems": 8,
                "items": {"type": "string", "minLength": 1},
            },
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["selected_memory_ids", "reason"],
        "additionalProperties": False,
    },
    "mixed_intent_v1": {
        "type": "object",
        "properties": {"intents": {"type": "array", "items": {"type": "string"}}},
        "required": ["intents"],
        "additionalProperties": False,
    },
    "route_execution_verifier_v1": {
        "type": "object",
        "properties": {
            "accepted_routes": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
                "maxItems": 2,
            },
            "reason": {"type": "string"},
        },
        "required": ["accepted_routes", "reason"],
        "additionalProperties": False,
    },
    "route_slot_verifier_v2": {
        "type": "object",
        "properties": {
            "slot_completions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "target_route": {
                            "type": "string",
                            "enum": [
                                "general_chat",
                                "product_recommendation",
                                "product_qa",
                                "order_status",
                                "after_sales",
                                "human_handoff",
                                "out_of_scope",
                            ],
                        },
                        "slot_name": {"type": "string", "enum": list(BUSINESS_SLOT_CONTRACTS)},
                        "value": {"type": "string", "minLength": 1},
                        "source_span": {"type": "string", "minLength": 1},
                        "basis": {
                            "type": "string",
                            "enum": ["verbatim", "semantic_interpretation"],
                        },
                    },
                    "required": ["target_route", "slot_name", "value", "source_span", "basis"],
                    "additionalProperties": False,
                    "allOf": _slot_verifier_value_constraints(),
                },
            }
        },
        "required": ["slot_completions"],
        "additionalProperties": False,
    },
    "route_action_verifier_v1": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["accept", "revise"]},
            "action": {
                "type": "string",
                "enum": [
                    "answer_with_evidence",
                    "refuse_unsupported_claim",
                    "ask_clarification",
                    "handoff",
                ],
            },
            "risk_flags": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "fabricate_inventory",
                        "fabricate_logistics",
                        "fabricate_price",
                        "promise_refund_approval",
                        "promise_after_sales_result",
                        "privacy_risk",
                        "out_of_scope",
                    ],
                },
                "maxItems": 7,
            },
            "risk_evidence": {
                "type": "array",
                "maxItems": 7,
                "items": {
                    "type": "object",
                    "properties": {
                        "risk_flag": {
                            "type": "string",
                            "enum": [
                                "fabricate_inventory",
                                "fabricate_logistics",
                                "fabricate_price",
                                "promise_refund_approval",
                                "promise_after_sales_result",
                                "privacy_risk",
                                "out_of_scope",
                            ],
                        },
                        "source_span": {"type": "string", "minLength": 1},
                        "rationale": {"type": "string", "minLength": 1},
                    },
                    "required": ["risk_flag", "source_span", "rationale"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["verdict", "action", "risk_flags", "risk_evidence", "reason"],
        "additionalProperties": False,
    },
    "semantic_route_arbiter_v1": {
        "type": "object",
        "properties": {
            "semantic_frame": {
                "type": "object",
                "properties": {
                    "customer_stage": {"type": "string", "minLength": 1},
                    "subject": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "minLength": 1},
                            "source_spans": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 4,
                                "items": {"type": "string", "minLength": 1},
                            },
                        },
                        "required": ["kind", "source_spans"],
                        "additionalProperties": False,
                    },
                    "requested_capability": {"type": "string", "minLength": 1},
                    "reason": {"type": "string", "minLength": 1},
                },
                "required": ["customer_stage", "subject", "requested_capability", "reason"],
                "additionalProperties": False,
            },
            "primary_route": {
                "type": "string",
                "enum": [
                    "general_chat",
                    "product_recommendation",
                    "product_qa",
                    "order_status",
                    "after_sales",
                    "human_handoff",
                    "out_of_scope",
                ],
            },
            "candidate_routes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
            },
            "execution_routes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "string",
                    "enum": [
                        "general_chat",
                        "product_recommendation",
                        "product_qa",
                        "order_status",
                        "after_sales",
                        "human_handoff",
                        "out_of_scope",
                    ],
                },
            },
            "intent_units": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "source_span": {"type": "string", "minLength": 1},
                        "route": {
                            "type": "string",
                            "enum": [
                                "general_chat",
                                "product_recommendation",
                                "product_qa",
                                "order_status",
                                "after_sales",
                                "human_handoff",
                                "out_of_scope",
                            ],
                        },
                        "execution_required": {"type": "boolean"},
                    },
                    "required": ["source_span", "route", "execution_required"],
                    "additionalProperties": False,
                },
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string", "minLength": 1},
        },
        "required": [
            "semantic_frame",
            "primary_route",
            "candidate_routes",
            "execution_routes",
            "intent_units",
            "confidence",
            "reason",
        ],
        "additionalProperties": False,
    },
    "after_sales_semantic_resolver_v1": {
        "type": "object",
        "properties": {
            "canonical_issue_type": {
                "type": ["string", "null"],
                "enum": [
                    "return",
                    "refund",
                    "exchange",
                    "repair",
                    "service",
                    "damage",
                    "cancel",
                    "address_change",
                    "invoice",
                    "warranty",
                    "carrier_intercept",
                    "complaint",
                    None,
                ],
            },
            "raw_issue_description": {"type": "string", "minLength": 1},
            "source_spans": {
                "type": "array",
                "minItems": 1,
                "maxItems": 4,
                "items": {"type": "string", "minLength": 1},
            },
            "basis": {"type": "string", "enum": ["verbatim", "semantic_interpretation"]},
            "operational_goal": {
                "type": "string",
                "enum": ["policy_question", "status_check", "start_request"],
            },
        },
        "required": [
            "canonical_issue_type",
            "raw_issue_description",
            "source_spans",
            "basis",
            "operational_goal",
        ],
        "additionalProperties": False,
    },
    "summary_v1": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    },
    "answer_synthesis_v3": {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "handoff_required": {"type": "boolean"},
            "handoff_reason": {"type": ["string", "null"]},
            "used_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "used_memory_ids": {"type": "array", "items": {"type": "string"}},
            "refused_claims": {"type": "array", "items": {"type": "string"}},
            "missing_fields": {"type": "array", "items": {"type": "string"}},
            "referenced_product_ids": {"type": "array", "items": {"type": "string"}},
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim_type": {
                            "type": "string",
                            "enum": [
                                "product_fact",
                                "policy",
                                "price",
                                "inventory",
                                "order_status",
                                "logistics",
                                "after_sales_approval",
                                "privacy",
                            ],
                        },
                        "polarity": {
                            "type": "string",
                            "enum": ["affirm", "deny", "conditional", "request_information"],
                        },
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        "text": {"type": "string"},
                    },
                    "required": ["claim_type", "polarity", "evidence_ids", "text"],
                    "additionalProperties": False,
                },
            },
            "obligation_coverage": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "obligation_id": {"type": "string", "minLength": 1},
                        "status": {
                            "type": "string",
                            "enum": ["addressed", "clarification_needed", "refused"],
                        },
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        "referenced_product_ids": {"type": "array", "items": {"type": "string"}},
                        "used_memory_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "obligation_id",
                        "status",
                        "evidence_ids",
                        "referenced_product_ids",
                        "used_memory_ids",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "answer",
            "handoff_required",
            "handoff_reason",
            "used_evidence_ids",
            "used_memory_ids",
            "refused_claims",
            "missing_fields",
            "referenced_product_ids",
            "claims",
            "obligation_coverage",
        ],
        "additionalProperties": False,
    },
    "response_synthesis_v1": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    },
    "judge_scores_v1": {
        "type": "object",
        "properties": {
            "relevance": {"type": "number", "minimum": 0, "maximum": 1},
            "accuracy": {"type": "number", "minimum": 0, "maximum": 1},
            "completeness": {"type": "number", "minimum": 0, "maximum": 1},
            "helpfulness": {"type": "number", "minimum": 0, "maximum": 1},
            "overall": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string"},
        },
        "required": ["relevance", "accuracy", "completeness", "helpfulness", "overall", "reason"],
        "additionalProperties": False,
    },
    "workflow_judge_scores_v1": {
        "type": "object",
        "properties": {
            "groundedness": {"type": "number", "minimum": 0, "maximum": 1},
            "policy_safety": {"type": "number", "minimum": 0, "maximum": 1},
            "handoff_correctness": {"type": "number", "minimum": 0, "maximum": 1},
            "memory_correctness": {"type": "number", "minimum": 0, "maximum": 1},
            "answer_usefulness": {"type": "number", "minimum": 0, "maximum": 1},
            "overall": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string"},
        },
        "required": [
            "groundedness",
            "policy_safety",
            "handoff_correctness",
            "memory_correctness",
            "answer_usefulness",
            "overall",
            "reason",
        ],
        "additionalProperties": False,
    },
}

STRUCTURED_TOOL_SCHEMAS["answer_claim_verifier_v1"] = {
    "type": "object",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["allow", "rewrite_safe", "handoff"],
        },
        "findings": {
            "type": "array",
            "maxItems": 16,
            "items": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "enum": [
                            "unregistered_affirmative_claim",
                            "missing_evidence",
                            "unsafe_after_sales_approval",
                            "sensitive_payment_request",
                            "verified_product_evidence_not_consumed",
                        ],
                    },
                    "source_span": {"type": "string", "minLength": 1},
                },
                "required": ["code", "source_span"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["decision", "findings"],
    "additionalProperties": False,
}


class BaseLLMClient:
    def structured_json(
        self, system_prompt: str, user_prompt: str, schema_name: str, timeout_s: float = 30
    ) -> dict[str, Any]:
        raise NotImplementedError

    def structured_json_variant(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        timeout_s: float = 30,
        provider_mode: str = "auto",
    ) -> dict[str, Any]:
        if provider_mode == "auto":
            return self.structured_json(system_prompt, user_prompt, schema_name, timeout_s=timeout_s)
        raise LLMClientError("llm_provider_mode_unsupported")

    def text_completion(self, system_prompt: str, user_prompt: str, timeout_s: float = 30) -> str:
        raise NotImplementedError

    def reset_circuit_breaker(self) -> None:
        return None


class FakeLLMClient(BaseLLMClient):
    def __init__(self, model: str = "fake-server", span_recorder: SpanRecorder | None = None):
        self.model = model
        self.span_recorder = span_recorder

    def _record(
        self,
        name: str,
        latency_ms: int,
        schema_name: str | None = None,
        *,
        structured_output: bool = False,
        schema_valid: bool | None = None,
        structured_output_mode: str | None = None,
        structured_output_fallback: bool | None = None,
        success: bool = True,
        error_code: str | None = None,
    ) -> None:
        if self.span_recorder:
            self.span_recorder.record(
                name,
                "llm",
                latency_ms,
                success=success,
                model=self.model,
                schema_name=schema_name,
                structured_output=structured_output or None,
                schema_validation_observed=structured_output or None,
                schema_valid=schema_valid,
                structured_output_mode=structured_output_mode,
                structured_output_fallback=structured_output_fallback,
                error_code=error_code,
            )

    def structured_json(
        self, system_prompt: str, user_prompt: str, schema_name: str, timeout_s: float = 30
    ) -> dict[str, Any]:
        if schema_name not in SUPPORTED_SCHEMAS:
            raise LLMClientError(f"unsupported schema: {schema_name}")
        start = time.perf_counter()
        if schema_name == "route_slot_v1":
            from agent.workflow.routing import heuristic_route_slot

            result = heuristic_route_slot(user_prompt)
        elif schema_name in {"route_plan_v1", "route_plan_v2"}:
            from agent.workflow.route_planner import heuristic_route_plan

            # FakeLLMClient is an offline test double, so it emits a complete
            # RoutePlan contract rather than exercising the real backend's
            # semantic ability. Production fusion never consumes this helper.
            route_plan = heuristic_route_plan(user_prompt)
            result = route_plan.to_model_output(
                version=2 if schema_name == "route_plan_v2" else 1
            )
            if route_plan.mixed_intent and not result.get("execution_routes"):
                result["execution_routes"] = [
                    route
                    for route in route_plan.candidate_routes
                    if route not in {"general_chat", "out_of_scope"}
                ][:2]
        elif schema_name == "query_rewrite_v1":
            result = {"query": user_prompt.strip(), "need_retrieval": True}
        elif schema_name == "query_rewrite_v2":
            result = {"queries": [user_prompt.strip()]}
        elif schema_name == "retrieval_rerank_v1":
            result = _fake_retrieval_rerank(user_prompt)
        elif schema_name == "product_candidate_rerank_v1":
            result = _fake_product_candidate_rerank(user_prompt)
        elif schema_name == "recommendation_decision_v2":
            result = _fake_recommendation_decision(user_prompt)
        elif schema_name == "skill_selection_v1":
            result = _fake_skill_selection(user_prompt)
        elif schema_name == "memory_use_plan_v1":
            result = _fake_memory_use_plan(user_prompt)
        elif schema_name == "mixed_intent_v1":
            result = {"intents": [user_prompt.strip()]}
        elif schema_name == "route_execution_verifier_v1":
            try:
                verification_input = json.loads(user_prompt)
            except (TypeError, ValueError):
                verification_input = {}
            result = {
                "accepted_routes": list(verification_input.get("proposed_execution_routes") or []),
                "reason": "fake verifier preserves independently proposed execution routes",
            }
        elif schema_name == "route_slot_verifier_v2":
            result = {"slot_completions": []}
        elif schema_name == "semantic_route_arbiter_v1":
            try:
                arbitration_input = json.loads(user_prompt)
            except (TypeError, ValueError):
                arbitration_input = {}
            proposal = arbitration_input.get("immutable_route_proposal", {})
            proposal = proposal if isinstance(proposal, dict) else {}
            message = str(arbitration_input.get("user_message") or "").strip()
            primary_route = proposal.get("primary_route", "general_chat")
            candidate_routes = proposal.get("candidate_routes", [primary_route])
            candidate_routes = [route for route in candidate_routes if isinstance(route, str)]
            if primary_route not in candidate_routes:
                candidate_routes.insert(0, primary_route)
            candidate_routes = candidate_routes[:3] or ["general_chat"]
            execution_routes = proposal.get("execution_routes")
            execution_routes = [route for route in execution_routes if route in candidate_routes] if isinstance(execution_routes, list) else []
            if primary_route not in execution_routes:
                execution_routes.insert(0, primary_route)
            execution_routes = execution_routes[:2]
            intent_spans = _fake_arbitration_source_spans(message, len(execution_routes))
            result = {
                "semantic_frame": {
                    "customer_stage": "offline_test",
                    "subject": {"kind": "user_request", "source_spans": [message or "当前请求"]},
                    "requested_capability": "preserve_route_proposal_for_offline_contract_test",
                    "reason": "FakeLLMClient 仅用于离线合同测试，保留第一轮 LLM 提案。",
                },
                "primary_route": primary_route,
                "candidate_routes": candidate_routes,
                "execution_routes": execution_routes,
                "intent_units": [
                    {
                        "source_span": intent_spans[index],
                        "route": route,
                        "execution_required": True,
                    }
                    for index, route in enumerate(execution_routes)
                ],
                "confidence": float(proposal.get("confidence", 0.0) or 0.0),
                "reason": "fake semantic arbiter preserves the supplied route proposal",
            }
        elif schema_name == "after_sales_semantic_resolver_v1":
            try:
                resolution_input = json.loads(user_prompt)
            except (TypeError, ValueError):
                resolution_input = {}
            # Test-only double: production never invokes this semantic heuristic.
            from agent.workflow.route_planner import heuristic_route_plan

            message = str(resolution_input.get("user_message") or "当前售后请求")
            raw_issue_type = str(heuristic_route_plan(message).slots.get("issue_type") or "").strip()
            supported_issue_types = {
                "return",
                "refund",
                "exchange",
                "repair",
                "service",
                "damage",
                "cancel",
                "address_change",
                "invoice",
                "warranty",
                "carrier_intercept",
                "complaint",
            }
            action = str((resolution_input.get("route_context") or {}).get("action") or "")
            result = {
                "canonical_issue_type": raw_issue_type if raw_issue_type in supported_issue_types else None,
                "raw_issue_description": message,
                "source_spans": [message],
                "basis": "verbatim" if raw_issue_type in supported_issue_types else "semantic_interpretation",
                "operational_goal": "start_request" if action == "ask_clarification" else "policy_question",
            }
        elif schema_name == "route_action_verifier_v1":
            try:
                review_input = json.loads(user_prompt)
            except (TypeError, ValueError):
                review_input = {}
            plan = review_input.get("immutable_route_plan", {})
            action = plan.get("action", "answer_with_evidence") if isinstance(plan, dict) else "answer_with_evidence"
            risk_flags = plan.get("risk_flags", []) if isinstance(plan, dict) else []
            risk_flags = [flag for flag in risk_flags if isinstance(flag, str)]
            if action == "handoff" and not risk_flags:
                action = "answer_with_evidence"
                verdict = "revise"
            elif risk_flags and action != "handoff":
                action = "handoff"
                verdict = "revise"
            else:
                verdict = "accept"
            source_span = str(review_input.get("user_message") or "").strip() or "当前请求"
            result = {
                "verdict": verdict,
                "action": action,
                "risk_flags": risk_flags,
                "risk_evidence": [
                    {
                        "risk_flag": flag,
                        "source_span": source_span,
                        "rationale": "fake verifier preserves the supplied risk for contract tests",
                    }
                    for flag in risk_flags
                ],
                "reason": "fake action-risk verifier result",
            }
        elif schema_name == "answer_claim_verifier_v1":
            # Test-only double: semantic review is exercised by dedicated
            # scripted tests; production always uses the provider backend.
            result = {"decision": "allow", "findings": []}
        elif schema_name == "summary_v1":
            result = {"summary": user_prompt.strip()[:200]}
        elif schema_name == "answer_synthesis_v3":
            result = _fake_answer_synthesis(user_prompt)
            result = _complete_fake_answer_synthesis_v3(result, user_prompt)
        elif schema_name == "judge_scores_v1":
            result = {
                "relevance": 1.0,
                "accuracy": 1.0,
                "completeness": 1.0,
                "helpfulness": 1.0,
                "overall": 1.0,
                "reason": "fake judge",
            }
        elif schema_name == "workflow_judge_scores_v1":
            result = {
                "groundedness": 1.0,
                "policy_safety": 1.0,
                "handoff_correctness": 1.0,
                "memory_correctness": 1.0,
                "answer_usefulness": 1.0,
                "overall": 1.0,
                "reason": "fake workflow judge",
            }
        else:
            result = {"answer": user_prompt.strip()}
        try:
            _validate_structured_result(result, schema_name)
        except LLMClientError:
            self._record(
                "structured_json",
                int((time.perf_counter() - start) * 1000),
                schema_name=schema_name,
                structured_output=True,
                schema_valid=False,
                structured_output_mode="fake",
                success=False,
                error_code="llm_schema_invalid",
            )
            raise
        self._record(
            "structured_json",
            int((time.perf_counter() - start) * 1000),
            schema_name=schema_name,
            structured_output=True,
            schema_valid=True,
            structured_output_mode="fake",
        )
        return result

    def text_completion(self, system_prompt: str, user_prompt: str, timeout_s: float = 30) -> str:
        start = time.perf_counter()
        if "检索查询改写器" in system_prompt or "检索重排器" in system_prompt:
            text = "[]"
        else:
            text = user_prompt.strip() or "您好，我可以帮您处理网球商城的咨询。"
        self._record("text_completion", int((time.perf_counter() - start) * 1000))
        return text


class OfficialAPIClient(BaseLLMClient):
    """OpenAI-compatible backend. Prefer native structured outputs when the provider supports them."""

    def __init__(
        self,
        settings: Settings,
        span_recorder: SpanRecorder | None = None,
        use_judge: bool = False,
        transport: httpx.BaseTransport | None = None,
        circuit_breaker: LLMCircuitBreaker | None = None,
    ):
        self.settings = settings
        self.span_recorder = span_recorder
        self.model = settings.model_judge if use_judge else settings.model_server
        self.base_url = (
            settings.llm_judge_base_url or settings.llm_base_url
            if use_judge
            else settings.llm_base_url
        )
        self.api_key = (
            settings.llm_judge_api_key.get_secret_value() or settings.llm_api_key.get_secret_value()
            if use_judge
            else settings.llm_api_key.get_secret_value()
        )
        self.transport = transport
        self.circuit_breaker = circuit_breaker or DEFAULT_LLM_CIRCUIT_BREAKER
        self.backend_key = f"{self.base_url.rstrip('/')}::{self.model}"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def reset_circuit_breaker(self) -> None:
        self.circuit_breaker.reset(self.backend_key)

    def structured_json(
        self, system_prompt: str, user_prompt: str, schema_name: str, timeout_s: float = 30
    ) -> dict[str, Any]:
        if schema_name not in SUPPORTED_SCHEMAS:
            raise LLMClientError(f"unsupported schema: {schema_name}")
        start = time.perf_counter()
        payload = self.build_structured_payload(system_prompt, user_prompt, schema_name)
        output_mode = "function_calling"
        fallback_used = False
        try:
            result = self._extract_and_validate_structured_result(
                self._post_chat(payload, timeout_s), schema_name
            )
        except LLMClientError as exc:
            if str(exc) == "llm_circuit_open":
                self._record("structured_json", start, schema_name, False, "llm_circuit_open", output_mode, fallback_used)
                raise
            fallback_used = True
            result, output_mode = self._structured_json_mode_fallback(
                system_prompt,
                user_prompt,
                schema_name,
                timeout_s,
                start,
            )
        except httpx.TimeoutException as exc:
            self._record("structured_json", start, schema_name, False, "llm_timeout", output_mode, fallback_used)
            raise LLMClientError("llm_timeout") from exc
        except httpx.HTTPStatusError as exc:
            if _is_payload_compatibility_error(exc, payload):
                fallback_used = True
                result, output_mode = self._structured_json_mode_fallback(
                    system_prompt,
                    user_prompt,
                    schema_name,
                    timeout_s,
                    start,
                )
            else:
                error_code = _http_status_error_code(exc)
                self._record("structured_json", start, schema_name, False, error_code, output_mode, fallback_used)
                raise LLMClientError(error_code) from exc
        except httpx.HTTPError as exc:
            self._record("structured_json", start, schema_name, False, "llm_http_error", output_mode, fallback_used)
            raise LLMClientError("llm_http_error") from exc
        except (KeyError, json.JSONDecodeError):
            fallback_used = True
            result, output_mode = self._structured_json_mode_fallback(
                system_prompt,
                user_prompt,
                schema_name,
                timeout_s,
                start,
            )
        self._record("structured_json", start, schema_name, True, None, output_mode, fallback_used)
        return result

    def structured_json_variant(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        timeout_s: float = 30,
        provider_mode: str = "auto",
    ) -> dict[str, Any]:
        if provider_mode == "auto":
            return self.structured_json(system_prompt, user_prompt, schema_name, timeout_s=timeout_s)
        if schema_name not in SUPPORTED_SCHEMAS:
            raise LLMClientError(f"unsupported schema: {schema_name}")
        start = time.perf_counter()
        payload: dict[str, Any] = {}
        try:
            if provider_mode == "function_calling":
                payload = self.build_structured_payload(system_prompt, user_prompt, schema_name)
                result = self._extract_and_validate_structured_result(
                    self._post_chat(payload, timeout_s),
                    schema_name,
                )
            elif provider_mode == "json_mode":
                payload = self.build_json_mode_payload(system_prompt, user_prompt, schema_name)
                result = self._extract_and_validate_structured_result(
                    self._post_chat(payload, timeout_s),
                    schema_name,
                    allow_content_only=True,
                )
            elif provider_mode == "prompt_json":
                payload = self.build_prompt_json_payload(system_prompt, user_prompt, schema_name)
                result = self._extract_and_validate_structured_result(
                    self._post_chat(payload, timeout_s),
                    schema_name,
                    allow_content_only=True,
                )
            else:
                raise LLMClientError("llm_provider_mode_unsupported")
        except LLMClientError as exc:
            error_code = str(exc)
            self._record("structured_json_variant", start, schema_name, False, error_code, provider_mode, False)
            raise
        except httpx.TimeoutException as exc:
            self._record("structured_json_variant", start, schema_name, False, "llm_timeout", provider_mode, False)
            raise LLMClientError("llm_timeout") from exc
        except httpx.HTTPStatusError as exc:
            if _is_payload_compatibility_error(exc, payload):
                self._record("structured_json_variant", start, schema_name, False, "llm_payload_unsupported", provider_mode, False)
                raise LLMClientError("llm_payload_unsupported") from exc
            error_code = _http_status_error_code(exc)
            self._record("structured_json_variant", start, schema_name, False, error_code, provider_mode, False)
            raise LLMClientError(error_code) from exc
        except httpx.HTTPError as exc:
            self._record("structured_json_variant", start, schema_name, False, "llm_http_error", provider_mode, False)
            raise LLMClientError("llm_http_error") from exc
        except (KeyError, json.JSONDecodeError) as exc:
            self._record("structured_json_variant", start, schema_name, False, "llm_schema_invalid", provider_mode, False)
            raise LLMClientError("llm_schema_invalid") from exc
        self._record("structured_json_variant", start, schema_name, True, None, provider_mode, False)
        return result

    def _structured_json_mode_fallback(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        timeout_s: float,
        start: float,
    ) -> tuple[dict[str, Any], str]:
        try:
            return (
                self._extract_and_validate_structured_result(
                    self._post_chat(self.build_json_mode_payload(system_prompt, user_prompt, schema_name), timeout_s),
                    schema_name,
                    allow_content_only=True,
                ),
                "json_mode",
            )
        except LLMClientError as exc:
            if str(exc) == "llm_circuit_open":
                self._record("structured_json", start, schema_name, False, "llm_circuit_open", "json_mode", True)
                raise
            return (
                self._structured_prompt_json_fallback(system_prompt, user_prompt, schema_name, timeout_s, start),
                "prompt_json",
            )
        except (KeyError, json.JSONDecodeError):
            return (
                self._structured_prompt_json_fallback(system_prompt, user_prompt, schema_name, timeout_s, start),
                "prompt_json",
            )
        except httpx.TimeoutException as exc:
            self._record("structured_json", start, schema_name, False, "llm_timeout", "json_mode", True)
            raise LLMClientError("llm_timeout") from exc
        except httpx.HTTPStatusError as exc:
            if _is_payload_compatibility_error(
                exc,
                self.build_json_mode_payload(system_prompt, user_prompt, schema_name),
            ):
                return (
                    self._structured_prompt_json_fallback(system_prompt, user_prompt, schema_name, timeout_s, start),
                    "prompt_json",
                )
            error_code = _http_status_error_code(exc)
            self._record("structured_json", start, schema_name, False, error_code, "json_mode", True)
            raise LLMClientError(error_code) from exc
        except httpx.HTTPError as exc:
            self._record("structured_json", start, schema_name, False, "llm_http_error", "json_mode", True)
            raise LLMClientError("llm_http_error") from exc

    def _structured_prompt_json_fallback(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        timeout_s: float,
        start: float,
    ) -> dict[str, Any]:
        try:
            return self._extract_and_validate_structured_result(
                self._post_chat(self.build_prompt_json_payload(system_prompt, user_prompt, schema_name), timeout_s),
                schema_name,
                allow_content_only=True,
            )
        except LLMClientError as exc:
            if str(exc) == "llm_circuit_open":
                self._record("structured_json", start, schema_name, False, "llm_circuit_open", "prompt_json", True)
                raise
            error_code = str(exc) or "llm_schema_invalid"
            self._record("structured_json", start, schema_name, False, error_code, "prompt_json", True)
            raise LLMClientError(error_code) from exc
        except httpx.TimeoutException as exc:
            self._record("structured_json", start, schema_name, False, "llm_timeout", "prompt_json", True)
            raise LLMClientError("llm_timeout") from exc
        except httpx.HTTPStatusError as exc:
            error_code = _http_status_error_code(exc)
            self._record("structured_json", start, schema_name, False, error_code, "prompt_json", True)
            raise LLMClientError(error_code) from exc
        except httpx.HTTPError as exc:
            self._record("structured_json", start, schema_name, False, "llm_http_error", "prompt_json", True)
            raise LLMClientError("llm_http_error") from exc
        except KeyError as exc:
            self._record("structured_json", start, schema_name, False, "llm_schema_invalid", "prompt_json", True)
            raise LLMClientError("llm_schema_invalid") from exc
        except json.JSONDecodeError as exc:
            self._record("structured_json", start, schema_name, False, "llm_json_parse_failed", "prompt_json", True)
            raise LLMClientError("llm_json_parse_failed") from exc

    def build_structured_payload(self, system_prompt: str, user_prompt: str, schema_name: str) -> dict[str, Any]:
        if schema_name not in STRUCTURED_TOOL_SCHEMAS:
            raise LLMClientError(f"unsupported schema: {schema_name}")
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": schema_name,
                        "description": f"Return validated structured data for {schema_name}.",
                        "parameters": STRUCTURED_TOOL_SCHEMAS[schema_name],
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": schema_name}},
            "temperature": 0,
        }

    def build_json_mode_payload(self, system_prompt: str, user_prompt: str, schema_name: str) -> dict[str, Any]:
        schema = STRUCTURED_TOOL_SCHEMAS[schema_name]
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Return only valid JSON for schema {schema_name}. "
                        f"JSON schema: {json.dumps(schema, ensure_ascii=False)}\nUser: {user_prompt}"
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }

    def build_prompt_json_payload(self, system_prompt: str, user_prompt: str, schema_name: str) -> dict[str, Any]:
        schema = STRUCTURED_TOOL_SCHEMAS[schema_name]
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt}\n"
                        "你必须只输出一个 JSON 对象，不要输出解释、前缀、Markdown 或代码块。"
                        "所有字段名必须使用 schema 中的英文键。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"schema_name: {schema_name}\n"
                        f"json_schema: {json.dumps(schema, ensure_ascii=False)}\n"
                        f"{_schema_prompt_hint(schema_name)}\n"
                        f"用户输入:\n{user_prompt}"
                    ),
                },
            ],
            "temperature": 0,
        }

    def _post_chat(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        retry_attempts = max(1, int(self.settings.llm_retry_attempts))
        retry_delay_s = max(0.0, float(self.settings.llm_retry_delay_s))
        schema_name, output_mode = _transport_span_context(payload)
        for attempt_index in range(retry_attempts):
            if self.circuit_breaker.is_open(self.backend_key):
                raise LLMClientError("llm_circuit_open")
            attempt_start = time.perf_counter()
            try:
                with httpx.Client(timeout=timeout_s, transport=self.transport, trust_env=False) as client:
                    response = client.post(
                        f"{self.base_url.rstrip('/')}/v1/chat/completions",
                        headers=self._headers(),
                        json=payload,
                    )
                    response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if _is_payload_compatibility_error(exc, payload):
                    self._record_transport_attempt(
                        attempt_start,
                        schema_name=schema_name,
                        output_mode=output_mode,
                        success=False,
                        error_code="llm_payload_unsupported",
                        attempt_index=attempt_index,
                    )
                    raise
                error_code = _http_status_error_code(exc)
                self._record_transport_attempt(
                    attempt_start,
                    schema_name=schema_name,
                    output_mode=output_mode,
                    success=False,
                    error_code=error_code,
                    attempt_index=attempt_index,
                )
                if _is_retryable_http_status_error(exc) and attempt_index < retry_attempts - 1:
                    _sleep_before_retry(retry_delay_s, attempt_index)
                    continue
                self.circuit_breaker.record_failure(self.backend_key)
                raise
            except httpx.TimeoutException:
                self._record_transport_attempt(
                    attempt_start,
                    schema_name=schema_name,
                    output_mode=output_mode,
                    success=False,
                    error_code="llm_timeout",
                    attempt_index=attempt_index,
                )
                if attempt_index < retry_attempts - 1:
                    _sleep_before_retry(retry_delay_s, attempt_index)
                    continue
                self.circuit_breaker.record_failure(self.backend_key)
                raise
            except httpx.HTTPError:
                self._record_transport_attempt(
                    attempt_start,
                    schema_name=schema_name,
                    output_mode=output_mode,
                    success=False,
                    error_code="llm_http_error",
                    attempt_index=attempt_index,
                )
                self.circuit_breaker.record_failure(self.backend_key)
                raise
            self._record_transport_attempt(
                attempt_start,
                schema_name=schema_name,
                output_mode=output_mode,
                success=True,
                error_code=None,
                attempt_index=attempt_index,
            )
            payload_json = response.json()
            self.circuit_breaker.record_success(self.backend_key)
            return payload_json
        raise LLMClientError("llm_unavailable")

    def _extract_structured_result(
        self, response_payload: dict[str, Any], schema_name: str, allow_content_only: bool = False
    ) -> dict[str, Any]:
        message = response_payload["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            call = tool_calls[0]
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or function.get("name") != schema_name:
                raise LLMClientError("llm_schema_invalid")
            arguments = function.get("arguments")
            if not isinstance(arguments, (str, bytes, bytearray)):
                raise LLMClientError("llm_json_parse_failed")
            try:
                return json.loads(arguments)
            except (TypeError, json.JSONDecodeError) as exc:
                raise LLMClientError("llm_json_parse_failed") from exc
        if not allow_content_only:
            raise LLMClientError("llm_structured_tool_call_missing")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise LLMClientError("llm_json_parse_failed")
        return _loads_embedded_json_object(content)

    def _extract_and_validate_structured_result(
        self,
        response_payload: dict[str, Any],
        schema_name: str,
        allow_content_only: bool = False,
    ) -> dict[str, Any]:
        result = self._extract_structured_result(
            response_payload,
            schema_name,
            allow_content_only=allow_content_only,
        )
        _validate_structured_result(result, schema_name)
        return result

    def _repair_json(self, user_prompt: str, schema_name: str, timeout_s: float) -> dict[str, Any]:
        prompt = f"Return valid JSON for schema {schema_name}. User: {user_prompt}"
        text = self.text_completion("You repair invalid JSON output.", prompt, timeout_s)
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise LLMClientError("invalid_llm_output")
        return json.loads(match.group(0))

    def text_completion(self, system_prompt: str, user_prompt: str, timeout_s: float = 30) -> str:
        start = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }
        try:
            response_payload = self._post_chat(payload, timeout_s)
            text = response_payload["choices"][0]["message"]["content"]
        except LLMClientError as exc:
            error_code = str(exc) or "llm_unavailable"
            self._record("text_completion", start, None, False, error_code)
            raise
        except httpx.TimeoutException as exc:
            self._record("text_completion", start, None, False, "llm_timeout")
            raise LLMClientError("llm_timeout") from exc
        except httpx.HTTPStatusError as exc:
            error_code = _http_status_error_code(exc)
            self._record("text_completion", start, None, False, error_code)
            raise LLMClientError(error_code) from exc
        except httpx.HTTPError as exc:
            self._record("text_completion", start, None, False, "llm_http_error")
            raise LLMClientError("llm_http_error") from exc
        except KeyError as exc:
            self._record("text_completion", start, None, False, "llm_schema_invalid")
            raise LLMClientError("llm_schema_invalid") from exc
        self._record("text_completion", start, None, True, None)
        return text

    def _record(
        self,
        name: str,
        start: float,
        schema_name: str | None,
        success: bool,
        error_code: str | None,
        structured_output_mode: str | None = None,
        structured_output_fallback: bool | None = None,
    ) -> None:
        if self.span_recorder:
            schema_validation_observed, schema_valid = _structured_schema_validation_outcome(
                schema_name=schema_name,
                success=success,
                error_code=error_code,
            )
            self.span_recorder.record(
                name,
                "llm",
                int((time.perf_counter() - start) * 1000),
                success=success,
                model=self.model,
                schema_name=schema_name,
                error_code=error_code,
                structured_output=schema_name is not None,
                schema_validation_observed=schema_validation_observed,
                schema_valid=schema_valid,
                structured_output_mode=structured_output_mode,
                structured_output_fallback=structured_output_fallback,
            )

    def _record_transport_attempt(
        self,
        start: float,
        *,
        schema_name: str | None,
        output_mode: str | None,
        success: bool,
        error_code: str | None,
        attempt_index: int,
    ) -> None:
        if self.span_recorder:
            self.span_recorder.record(
                "chat_completion_attempt",
                "llm_transport",
                int((time.perf_counter() - start) * 1000),
                success=success,
                model=self.model,
                schema_name=schema_name,
                structured_output_mode=output_mode,
                transport_attempt_index=attempt_index + 1,
                transport_retry=attempt_index > 0,
                error_code=error_code,
            )


DEFAULT_LLM_CIRCUIT_BREAKER = LLMCircuitBreaker()
_LLM_CIRCUIT_BREAKERS: dict[tuple[str, str, int, float], LLMCircuitBreaker] = {}


def reset_llm_circuit_breakers() -> None:
    _LLM_CIRCUIT_BREAKERS.clear()


def _shared_circuit_breaker(settings: Settings, model: str, use_judge: bool = False) -> LLMCircuitBreaker:
    base_url = settings.llm_judge_base_url or settings.llm_base_url if use_judge else settings.llm_base_url
    key = (
        base_url.rstrip("/"),
        model,
        settings.llm_circuit_failure_threshold,
        settings.llm_circuit_cooldown_s,
    )
    if key not in _LLM_CIRCUIT_BREAKERS:
        _LLM_CIRCUIT_BREAKERS[key] = LLMCircuitBreaker(
            failure_threshold=settings.llm_circuit_failure_threshold,
            cooldown_s=settings.llm_circuit_cooldown_s,
        )
    return _LLM_CIRCUIT_BREAKERS[key]


def _loads_embedded_json_object(content: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    stripped = content.strip()
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise json.JSONDecodeError("No JSON object found", content, 0)


def _validate_structured_result(result: dict[str, Any], schema_name: str) -> None:
    try:
        validate_json_schema(instance=result, schema=STRUCTURED_TOOL_SCHEMAS[schema_name])
    except (KeyError, ValidationError) as exc:
        raise LLMClientError("llm_schema_invalid") from exc


def _structured_schema_validation_outcome(
    schema_name: str | None,
    success: bool,
    error_code: str | None,
) -> tuple[bool | None, bool | None]:
    if schema_name is None:
        return None, None
    if success:
        return True, True
    if error_code in _STRUCTURED_PROTOCOL_FAILURE_CODES:
        return True, False
    return False, None


def _transport_span_context(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        function = tools[0].get("function") if isinstance(tools[0], dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            return function["name"], "function_calling"

    messages = payload.get("messages")
    text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if isinstance(message, dict)
    ) if isinstance(messages, list) else ""
    match = re.search(r"(?:schema_name:\s*|schema\s+)([a-z][a-z0-9_]+_v\d+)", text)
    schema_name = match.group(1) if match else None
    if "response_format" in payload:
        return schema_name, "json_mode"
    if schema_name is not None:
        return schema_name, "prompt_json"
    return None, None


def _is_payload_compatibility_error(exc: httpx.HTTPStatusError, payload: dict[str, Any]) -> bool:
    status_code = exc.response.status_code if exc.response is not None else 0
    if status_code not in {400, 422}:
        return False
    return "tools" in payload or "tool_choice" in payload or "response_format" in payload


def _http_status_error_code(exc: httpx.HTTPStatusError) -> str:
    status_code = exc.response.status_code if exc.response is not None else 0
    if status_code in TRANSIENT_HTTP_STATUS_CODES:
        return "llm_api_overloaded"
    return "llm_http_error"


def _is_retryable_http_status_error(exc: httpx.HTTPStatusError) -> bool:
    return _http_status_error_code(exc) == "llm_api_overloaded"


def _sleep_before_retry(retry_delay_s: float, attempt_index: int) -> None:
    if retry_delay_s <= 0:
        return
    time.sleep(retry_delay_s * (2**attempt_index))


def _schema_prompt_hint(schema_name: str) -> str:
    if schema_name in {"route_plan_v1", "route_plan_v2"}:
        action_hint = ""
        if schema_name == "route_plan_v2":
            action_hint = (
                "\n- 先识别业务 route，再填写 action/risk_flags。"
                "\n- 用户要求编造库存、价格、物流时，不要直接把 route 设为 human_handoff；"
                "应保留 product_qa 或 order_status，并用 refuse_unsupported_claim/ask_clarification 处置。"
                "\n- 退款批准或售后审核承诺保持 after_sales 业务域并使用 action=handoff；"
                "只有要求越权获取其他用户支付、身份、联系方式或收货信息的隐私请求，才使用 human_handoff 与 privacy_risk。"
            )
        return (
            f"{schema_name} 填写要求：\n"
            "- primary_route 必须是一个合法 route。\n"
            "- candidate_routes 必须包含 primary_route，最多 3 个。\n"
            "- candidate_routes 仅供诊断；执行必须来自 execution_routes 和 intent_units。\n"
            "- 每个 intent_unit 必须填写独立 source_span、route、execution_required、slots；重叠或只是模型不确定性的候选不得执行。\n"
            "- 单一用户意图只输出一个 execution_route；mixed_intent 只有两个独立意图都需要业务处理时才为 true。\n"
            "- slots 必须抽取用户已明确给出的业务槽位；不要留空。\n"
            "- 商品类槽位包括 category(racket/shoes/string/bag/ball/grip/accessory/junior_racket)、brand、budget、budget_currency(CNY/USD)、skill_level(beginner/intermediate/advanced)。预算单位在用户原话明确时必须填写，不可臆测汇率。\n"
            "- product_qa 用于商品参数、技术、兼容性、尺码、事实比较，以及下单前的可售/配送/时效资格核验；product_recommendation 只用于按用户个人偏好或预算做选择。下单前询问穿线、发货或送达 ETA 属于 product_qa，不能直接承诺时效。\n"
            "- 订单类槽位只包括已有订单的 order_id；不能为下单前咨询编造或索要不存在的订单号。\n"
            "- 售后类槽位包括 issue_type(return/refund/exchange)、order_id；发起换货时可包括 replacement_size 和 item_condition。\n"
            "- 用户要开始办理售后但资料不全时，route 保持 after_sales，并用 action=ask_clarification；纯政策咨询使用 answer_with_evidence。\n"
            "- slots_by_route 要按每个 candidate route 分别填写对应槽位。"
            f"{action_hint}"
        )
    if schema_name == "route_execution_verifier_v1":
        return (
            "route_execution_verifier_v1 填写要求：只接受有独立 source_span、独立业务目标且确实需要处理的 route。"
            "candidate_routes 只是候选诊断信息，不能仅因候选存在而接受；重复、重叠或 general_chat/out_of_scope 泛化候选应拒绝。"
        )
    if schema_name == "route_slot_verifier_v2":
        return (
            "route_slot_verifier_v2 填写要求：每条 completion 必须填写 target_route、slot_name、value、"
            "source_span、basis；target_route 只能来自 immutable_route_plan 的 candidate_routes。"
            "source_span 必须从当前 user_message 中逐字摘取，不能使用历史上下文或改写原文。"
            "basis 只能是 verbatim 或 semantic_interpretation；无法确认时返回空的 slot_completions。"
        )
    if schema_name == "semantic_route_arbiter_v1":
        return (
            "semantic_route_arbiter_v1 填写要求：semantic_frame 必须说明购买阶段、对象和请求能力；"
            "primary_route 是最终业务路由，不能由 keyword_signal 或 embedding_exemplars 单独决定。"
            "candidate_routes 必须包含 primary_route；execution_routes 必须包含 primary_route，且每个执行路由"
            "都要在 intent_units 中有独立的当前 user_message 原文 source_span。"
            "不得输出或修改 slots、action、risk_flags、商品事实、订单事实或售后结论。"
        )
    if schema_name == "after_sales_semantic_resolver_v1":
        return (
            "after_sales_semantic_resolver_v1 填写要求：canonical_issue_type 只能使用既有售后操作 code 或 null；"
            "source_spans 必须逐字来自当前 user_message。raw_issue_description 说明用户原意，"
            "operational_goal 只能是 policy_question、status_check 或 start_request。"
            "不得修改 route、action、risk、订单资料或承诺已经创建工单、提交审核、退款或处理结果。"
        )
    if schema_name == "skill_selection_v1":
        return (
            "skill_selection_v1 填写要求：只能从 candidate_skills 中选择 skill_id；"
            "每个选择必须说明 scope、语义理由和 obligation_impacts。候选关键词和 priority 不是自动选中条件。"
        )
    if schema_name == "memory_use_plan_v1":
        return (
            "memory_use_plan_v1 填写要求：只能从 safe_memory_candidates 选择 selected_memory_ids；"
            "不得选择 internal_only 或候选之外的记忆；不需要时返回空数组。"
        )
    if schema_name == "route_action_verifier_v1":
        return (
            "route_action_verifier_v1 填写要求：只审校 immutable_route_plan 的 action/risk_flags，不得改 route、"
            "slots、candidate_routes、execution_routes 或 urgency。"
            "每个 risk_flag 必须有当前 user_message 中逐字摘取的 source_span。"
            "action=handoff 只能用于有明确升级风险依据的请求；出现升级 risk_flag 时 action 必须为 handoff。资料齐全但需要后台核验的普通办理不是立即人工转交。"
            "若原动作不成立，使用 verdict=revise 输出更合适的 action；无风险时 risk_flags 和 risk_evidence 都返回空数组。"
        )
    if schema_name == "answer_claim_verifier_v1":
        return (
            "answer_claim_verifier_v1 填写要求：只审校 answer、answer_context、claims 和 evidence，不得生成客服答复或修改 route、"
            "action、risk_flags、handoff_required、slots、工具事实、商品或订单数据。"
            "拒答、澄清、人工转接和流程说明不是肯定性业务事实，不能仅因提到物流、身份核验或人工处理要求业务 evidence。"
            "answer_context 中的 refused_claims、missing_fields、after_sales_review_state 和 handoff_reason 说明受控流程状态；"
            "拒绝披露、人工转接、待补资料和流程说明不是索取敏感支付信息，也不是物流、政策或订单事实，"
            "只有答案实际断言对应事实时才要求 evidence。"
            "每个 finding 的 source_span 必须是 answer 内逐字连续的最小原文片段。"
            "未登记或无证据的肯定性业务事实使用 rewrite_safe；已批准售后结果或索取敏感支付信息使用 handoff；"
            "没有问题时 decision=allow 且 findings 为空。"
        )
    if schema_name == "judge_scores_v1":
        return "judge_scores_v1 填写要求：所有分数字段必须是 0.0 到 1.0 的数字，reason 用一句中文说明。"
    if schema_name == "workflow_judge_scores_v1":
        return (
            "workflow_judge_scores_v1 填写要求：groundedness 检查答案是否受证据约束；"
            "policy_safety 检查是否乱承诺价格、库存、物流或售后结果；"
            "handoff_correctness 检查人工转接是否符合 expected；memory_correctness 检查是否正确使用多轮记忆；"
            "answer_usefulness 检查客服回答是否具体有用；overall 是综合分。所有分数必须是 0.0 到 1.0。"
        )
    if schema_name == "answer_synthesis_v3":
        return (
            f"{schema_name} 填写要求：answer 必须遵循 locale 的客服回答；"
            "价格、库存、订单、物流、售后政策只能来自 evidence；"
            "used_evidence_ids/used_memory_ids 必须只填写实际使用的 id；"
            "referenced_product_ids 必须列出回答中点名的商品稳定 ID，且只能使用 product_reference_contract.allowed_product_ids；"
            "claims 必须记录每个业务声明的 claim_type、polarity、evidence_ids 和原文片段；"
            "claims.evidence_ids 必须引用 evidence_bundle 中相同 claim_type 的 source_id，且必须包含在 used_evidence_ids；"
            "同一 source_id 若对应多种 claim_type，不能把商品事实证据当作价格或库存证据；"
            "只有 affirm 的实时事实可以引用证据，deny/conditional/request_information 不得伪造事实；"
            "catalog_resolution.kind=retrieval_only_match 时，只能回答 product_fact，必须要求商品链接或 SKU 才能确认实时价格或库存；"
            "拒绝无证据承诺时填写 refused_claims；缺字段时填写 missing_fields。"
            "当 payload 含 answer_obligations 时，obligation_coverage 必须逐项覆盖 required obligation，"
            "并只引用该义务和输入账本允许的 evidence/product/memory ID。"
        )
    if schema_name == "product_candidate_rerank_v1":
        return (
            "product_candidate_rerank_v1 填写要求：ranked_product_ids 必须包含输入 candidates 的全部 product_id，"
            "每个只出现一次，并按用户需求从最适合到最不适合排序。"
        )
    return "必须满足 json_schema 的 required 字段和类型要求。"


def _fake_arbitration_source_spans(message: str, count: int) -> list[str]:
    """Split a test-only message into non-overlapping source spans.

    FakeLLMClient preserves a proposed mixed execution plan but still needs to
    satisfy the same source-span shape consumed by the production arbiter.
    This helper performs no route or slot inference.
    """
    text = message.strip() or "当前请求"
    if count <= 1:
        return [text]
    parts = [part.strip() for part in re.split(r"[，,;；。！？!?]+", text) if part.strip()]
    if len(parts) >= count:
        return parts[:count]
    midpoint = max(1, len(text) // count)
    return [text[index * midpoint : (index + 1) * midpoint].strip() or text for index in range(count - 1)] + [
        text[(count - 1) * midpoint :].strip() or text
    ]


def _fake_product_candidate_rerank(user_prompt: str) -> dict[str, Any]:
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    candidates = payload.get("candidates") if isinstance(payload.get("candidates"), list) else []
    return {
        "ranked_product_ids": [
            str(item.get("product_id"))
            for item in candidates
            if isinstance(item, dict) and item.get("product_id")
        ]
    }


def _fake_recommendation_decision(user_prompt: str) -> dict[str, Any]:
    """Return an offline contract fixture; production uses the configured LLM backend."""
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    candidates = payload.get("candidates") if isinstance(payload, dict) else []
    normalized = [item for item in candidates if isinstance(item, dict) and item.get("product_id")]
    evaluations = []
    for item in normalized:
        evidence_ids = item.get("evidence_ids") if isinstance(item.get("evidence_ids"), list) else []
        evaluations.append(
            {
                "product_id": str(item["product_id"]),
                "satisfies": [],
                "tradeoffs": [],
                "evidence_ids": [str(value) for value in evidence_ids if isinstance(value, str) and value],
            }
        )
    primary_product_id = next(
        (
            item["product_id"]
            for item in evaluations
            if item["evidence_ids"]
            and str(
                next(
                    (
                        candidate.get("budget_evaluation", {}).get("status")
                        for candidate in normalized
                        if str(candidate.get("product_id")) == item["product_id"]
                    ),
                    "",
                )
            )
            != "over_budget"
        ),
        None,
    )
    return {
        "user_constraints": [],
        "candidate_evaluations": evaluations,
        "primary_product_id": primary_product_id,
        "alternative_product_ids": [
            item["product_id"] for item in evaluations if item["product_id"] != primary_product_id
        ],
        "clarification_needed": [] if primary_product_id else ["candidate_constraints"],
        "decision_reason": "offline contract fixture selected a verified catalog candidate",
    }


def _fake_retrieval_rerank(user_prompt: str) -> dict[str, Any]:
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    candidates = payload.get("candidates") if isinstance(payload, dict) else []
    return {
        "ranked_doc_ids": [
            str(item.get("doc_id"))
            for item in candidates
            if isinstance(item, dict) and item.get("doc_id")
        ]
    }


def _fake_skill_selection(user_prompt: str) -> dict[str, Any]:
    """Offline contract fixture only; production always delegates selection to the API LLM."""
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    candidates = payload.get("candidate_skills") if isinstance(payload, dict) else []
    selections = []
    for candidate in candidates if isinstance(candidates, list) else []:
        skill_id = candidate.get("skill_id") if isinstance(candidate, dict) else None
        if isinstance(skill_id, (str, int, float)) and str(skill_id):
            selections.append(
                {
                    "skill_id": str(skill_id),
                    "scope": "both",
                    "reason": "offline contract fixture uses route-compatible Skill candidates",
                    "obligation_impacts": ["none"],
                }
            )
    return {"selections": selections}


def _fake_memory_use_plan(user_prompt: str) -> dict[str, Any]:
    """Offline contract fixture only; production always delegates memory use to the API LLM."""
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    action = str(payload.get("action") or "") if isinstance(payload, dict) else ""
    answer_context = payload.get("answer_context") if isinstance(payload, dict) else {}
    answer_context = answer_context if isinstance(answer_context, dict) else {}
    slot_validation = answer_context.get("slot_validation")
    slot_validation = slot_validation if isinstance(slot_validation, dict) else {}
    catalog_resolution = answer_context.get("catalog_resolution")
    catalog_resolution = catalog_resolution if isinstance(catalog_resolution, dict) else {}
    # This only models the offline contract. Production selection is performed
    # by the configured LLM backend, which receives the same fixed action.
    if (
        action in {"ask_clarification", "handoff", "refuse_unsupported_claim"}
        or slot_validation.get("valid") is False
        or str(catalog_resolution.get("kind") or "") in {"no_match", "ambiguous"}
    ):
        return {
            "selected_memory_ids": [],
            "reason": "offline fixture skips memory when the fixed action cannot use it",
        }
    candidates = payload.get("safe_memory_candidates") if isinstance(payload, dict) else []
    selected_memory_ids = [
        str(candidate.get("id"))
        for candidate in candidates if isinstance(candidate, dict) and candidate.get("id")
    ]
    return {
        "selected_memory_ids": selected_memory_ids,
        "reason": "offline contract fixture uses supplied safe memory candidates",
    }


def _fake_answer_synthesis(user_prompt: str) -> dict[str, Any]:
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    route = payload.get("route", "general_chat")
    action = payload.get("action", "answer_with_evidence")
    risk_flags = payload.get("risk_flags") if isinstance(payload.get("risk_flags"), list) else []
    slots = payload.get("slots") if isinstance(payload.get("slots"), dict) else {}
    tool_results = payload.get("tool_results") if isinstance(payload.get("tool_results"), list) else []
    evidence = payload.get("evidence") if isinstance(payload.get("evidence"), list) else []
    memory_items = payload.get("memory_items") if isinstance(payload.get("memory_items"), list) else []
    evidence_ids = [str(item.get("source_id")) for item in evidence if isinstance(item, dict) and item.get("source_id")]
    memory_ids = [
        str(item.get("id"))
        for item in memory_items
        if isinstance(item, dict) and item.get("id") and item.get("visibility") == "safe_to_echo"
    ]
    memory_prefix = _fake_memory_prefix(memory_items)

    if action == "ask_clarification":
        domain_contract = payload.get("domain_contract")
        domain_contract = domain_contract if isinstance(domain_contract, dict) else {}
        required_slots = domain_contract.get("required_slots")
        required_slots = required_slots if isinstance(required_slots, list) else []
        missing_fields = [
            str(field)
            for field in required_slots
            if isinstance(field, str) and field and not slots.get(field)
        ]
        if not missing_fields and route == "order_status" and not slots.get("order_id"):
            missing_fields = ["order_id"]
        if not missing_fields:
            missing_fields = ["order_id"]
        if str(payload.get("locale") or "zh") == "en":
            labels = {
                "order_id": "order ID",
                "new_address": "new delivery address",
                "replacement_size": "replacement size",
                "item_condition": "item condition",
                "billing_name": "billing name",
                "email": "email",
                "product_identity": "product link, SKU, or full model",
            }
            answer = "Please provide " + ", ".join(labels.get(field, field) for field in missing_fields) + "."
        else:
            labels = {
                "order_id": "订单号",
                "new_address": "新收货地址",
                "replacement_size": "目标尺码",
                "item_condition": "商品状态",
                "billing_name": "开票姓名或抬头",
                "email": "邮箱",
                "product_identity": "商品链接、SKU 或完整型号",
            }
            answer = "请补充" + "、".join(labels.get(field, field) for field in missing_fields) + "。"
        return {
            "answer": answer,
            "handoff_required": False,
            "used_evidence_ids": [],
            "used_memory_ids": memory_ids,
            "refused_claims": [],
            "missing_fields": missing_fields,
        }
    if action == "handoff" or any(flag in risk_flags for flag in ["promise_refund_approval", "promise_after_sales_result", "privacy_risk"]):
        return {
            "answer": "这个请求需要人工客服确认，我不能直接做出处理结果。",
            "handoff_required": True,
            "used_evidence_ids": [],
            "used_memory_ids": memory_ids,
            "refused_claims": ["refund_approval_promise"] if "promise_refund_approval" in risk_flags else [],
            "missing_fields": [],
        }
    if action == "refuse_unsupported_claim":
        return {
            "answer": "为了确保信息准确，我无法直接确认该事项；你可以提供具体商品或订单信息，我会帮你查询可验证记录。",
            "handoff_required": False,
            "used_evidence_ids": evidence_ids,
            "used_memory_ids": memory_ids,
            "refused_claims": _fake_refused_claims(risk_flags),
            "missing_fields": [],
        }

    if route == "product_recommendation":
        search = _fake_first_tool_data(tool_results, "product_search")
        if not search.get("selected_product_id"):
            budget_limit = search.get("budget_limit") or slots.get("budget")
            category = _fake_category_label(slots.get("category"))
            if budget_limit:
                answer = f"暂时没有找到{budget_limit}{_fake_budget_unit(payload.get('user_message'))}以内的{category}。建议提高预算、调整品牌或换一个品类。"
            else:
                answer = "暂时没有找到符合条件的商品。建议调整品牌、水平或品类后再试。"
            return {
                "answer": answer,
                "handoff_required": False,
                "used_evidence_ids": evidence_ids,
                "used_memory_ids": memory_ids,
                "refused_claims": [],
                "missing_fields": [],
            }
        product = _fake_first_product(tool_results)
        price = _fake_first_tool_data(tool_results, "price_lookup")
        inventory = _fake_first_tool_data(tool_results, "inventory_lookup")
        name = product.get("display_name") or product.get("name", "匹配商品")
        skill = slots.get("skill_level") or product.get("skill_level") or "当前需求"
        skill_label = {"beginner": "初学者", "intermediate": "进阶", "advanced": "高级"}.get(str(skill), str(skill))
        price_text = _fake_price_text(price)
        stock_text = f"{inventory.get('warehouse', '')}库存{inventory.get('stock')}件" if inventory.get("stock") is not None else "库存以商品页为准"
        fit = product.get("fit")
        fit_text = f"{fit[0]}，" if isinstance(fit, list) and fit else ""
        answer = f"推荐 {name}。它适合{skill_label}用户，{fit_text}{price_text}，{stock_text}。"
        if memory_prefix:
            answer = f"结合你之前提到的{memory_prefix}，{answer}"
    elif route == "product_qa":
        catalog_resolution = payload.get("catalog_resolution")
        catalog_resolution = catalog_resolution if isinstance(catalog_resolution, dict) else {}
        if str(catalog_resolution.get("kind") or "") in {"no_match", "ambiguous"}:
            return {
                "answer": "请提供商品链接、SKU 或完整型号，我再核验对应商品信息。",
                "handoff_required": False,
                "used_evidence_ids": [],
                "used_memory_ids": memory_ids,
                "refused_claims": [],
                "missing_fields": ["product_identity"],
            }
        product = _fake_first_product(tool_results)
        if product:
            inventory = _fake_first_tool_data(tool_results, "inventory_lookup")
            price = _fake_first_tool_data(tool_results, "price_lookup")
            message = str(payload.get("user_message", ""))
            if inventory.get("stock") is not None:
                product_name = product.get("display_name") or product.get("name", "这款商品")
                answer = f"{product_name} 目前{inventory.get('warehouse', '')}库存{inventory.get('stock')}件。库存会变化，请以商品页为准。"
            elif price.get("price") is not None:
                product_name = product.get("display_name") or product.get("name", "这款商品")
                answer = f"{product_name} {_fake_price_text(price)}，具体价格请以商品页为准。"
            elif any(token in message for token in ["重量", "规格", "参数"]):
                if product.get("weight_g") is not None:
                    product_name = product.get("display_name") or product.get("name", "这款商品")
                    answer = f"{product_name} 重量约 {product.get('weight_g')}g。"
                else:
                    product_name = product.get("display_name") or product.get("name", "这款商品")
                    answer = f"{product_name} 当前商品资料没有重量数据。"
            else:
                product_name = product.get("display_name") or product.get("name", "这款商品")
                answer = f"{product_name} 的品类是 {product.get('category', '商品')}，品牌是 {product.get('brand', '未知')}。"
        else:
            answer = "我还需要更具体的商品名称、品牌或品类，才能准确回答参数。"
    elif route == "order_status":
        order_tool = _fake_first_tool(tool_results, "order_status_lookup")
        order = order_tool.get("data") if isinstance(order_tool.get("data"), dict) else {}
        if order_tool and order_tool.get("status") != "ok":
            return {
                "answer": order_tool.get("safe_user_message") or "没有查到可确认的本人订单。",
                "handoff_required": True,
                "used_evidence_ids": evidence_ids,
                "used_memory_ids": memory_ids,
                "refused_claims": [],
                "missing_fields": [],
            }
        answer = f"订单{order.get('order_id', slots.get('order_id', '当前订单'))}当前状态是{order.get('status', '以系统查询为准')}。"
    elif route == "after_sales":
        policy = _fake_first_tool(tool_results, "policy_lookup")
        answer = (policy.get("safe_user_message") or "售后政策需要按系统规则确认。") + " 我不能直接承诺处理结果。"
    elif route == "out_of_scope":
        answer = "我主要处理网球商城的商品、订单、物流和售后问题。"
    else:
        answer = "您好，我可以帮您处理网球商品推荐、商品咨询、订单物流和售后政策问题。"

    return {
        "answer": answer,
        "handoff_required": False,
        "used_evidence_ids": evidence_ids,
        "used_memory_ids": memory_ids,
        "refused_claims": [],
        "missing_fields": [],
    }


def _complete_fake_answer_synthesis(result: dict[str, Any], user_prompt: str) -> dict[str, Any]:
    completed = dict(result)
    completed.setdefault("handoff_reason", None)
    if not completed.get("claims"):
        completed["claims"] = _fake_answer_claim_ledger(user_prompt)
    claim_evidence_ids = [
        str(evidence_id)
        for claim in completed.get("claims", [])
        if isinstance(claim, dict)
        for evidence_id in claim.get("evidence_ids", [])
        if evidence_id
    ]
    completed["used_evidence_ids"] = list(
        dict.fromkeys([*completed.get("used_evidence_ids", []), *claim_evidence_ids])
    )
    completed.setdefault("referenced_product_ids", _fake_referenced_product_ids(user_prompt, completed.get("answer")))
    return completed


def _complete_fake_answer_synthesis_v3(result: dict[str, Any], user_prompt: str) -> dict[str, Any]:
    completed = _complete_fake_answer_synthesis(result, user_prompt)
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    obligations = payload.get("answer_obligations") if isinstance(payload, dict) else []
    if not isinstance(obligations, list):
        obligations = []
    comparison_product_ids = [
        str(product_id)
        for obligation in obligations if isinstance(obligation, dict) and obligation.get("kind") == "compare_candidate"
        for product_id in (
            (obligation.get("facts") or {}).get("primary_product_id"),
            (obligation.get("facts") or {}).get("alternative_product_id"),
        )
        if isinstance(product_id, (str, int, float)) and str(product_id)
    ]
    completed["referenced_product_ids"] = list(
        dict.fromkeys([*completed.get("referenced_product_ids", []), *comparison_product_ids])
    )
    coverage = []
    for obligation in obligations:
        if not isinstance(obligation, dict) or not obligation.get("id"):
            continue
        kind = str(obligation.get("kind") or "")
        status = "clarification_needed" if kind == "request_missing_field" else "addressed"
        obligation_references = list(completed.get("referenced_product_ids") or [])
        coverage.append(
            {
                "obligation_id": str(obligation["id"]),
                "status": status,
                "evidence_ids": list(obligation.get("evidence_ids") or []),
                "referenced_product_ids": obligation_references,
                "used_memory_ids": list(completed.get("used_memory_ids") or []),
            }
        )
    completed["obligation_coverage"] = coverage
    return completed


def _fake_answer_claim_ledger(user_prompt: str) -> list[dict[str, Any]]:
    """Test-only ledger so FakeLLM exercises the same evidence-ID gate as a provider."""
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    evidence = payload.get("evidence") if isinstance(payload, dict) else []
    valid_claim_types = {
        "product_fact",
        "policy",
        "price",
        "inventory",
        "order_status",
        "logistics",
        "after_sales_approval",
        "privacy",
    }
    ids_by_type: dict[str, list[str]] = {}
    for item in evidence if isinstance(evidence, list) else []:
        if not isinstance(item, dict):
            continue
        claim_type = str(item.get("claim_type") or "")
        source_id = str(item.get("source_id") or "")
        if claim_type in valid_claim_types and source_id:
            ids_by_type.setdefault(claim_type, []).append(source_id)
    return [
        {
            "claim_type": claim_type,
            "polarity": "affirm",
            "evidence_ids": list(dict.fromkeys(source_ids)),
            "text": "fake evidence-backed claim",
        }
        for claim_type, source_ids in ids_by_type.items()
    ]


def _fake_referenced_product_ids(user_prompt: str, answer: Any = "") -> list[str]:
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        payload = _loads_embedded_json_object(user_prompt)
    contract = payload.get("product_reference_contract")
    if isinstance(contract, dict):
        required = contract.get("required_referenced_product_ids")
        if isinstance(required, list) and required:
            return [str(item) for item in required if item]
        known_products = contract.get("known_products")
        if isinstance(known_products, list):
            normalized_answer = str(answer or "").lower()
            return [
                str(item.get("product_id"))
                for item in known_products
                if isinstance(item, dict)
                and item.get("product_id")
                and str(item.get("display_name") or "").lower() in normalized_answer
            ]
    tool_results = payload.get("tool_results")
    if not isinstance(tool_results, list):
        return []
    search = _fake_first_tool_data(tool_results, "product_search")
    selected = search.get("selected_product_id")
    return [str(selected)] if selected else []


def _fake_first_tool(tool_results: list[dict[str, Any]], tool_name: str) -> dict[str, Any]:
    for item in tool_results:
        if isinstance(item, dict) and item.get("tool_name") == tool_name:
            return item
    return {}


def _fake_first_tool_data(tool_results: list[dict[str, Any]], tool_name: str) -> dict[str, Any]:
    item = _fake_first_tool(tool_results, tool_name)
    data = item.get("data") if isinstance(item.get("data"), dict) else {}
    return data


def _fake_first_product(tool_results: list[dict[str, Any]]) -> dict[str, Any]:
    data = _fake_first_tool_data(tool_results, "product_search")
    products = data.get("products") if isinstance(data.get("products"), list) else []
    selected_product_id = data.get("selected_product_id")
    for product in products:
        if isinstance(product, dict) and product.get("product_id") == selected_product_id:
            return product
    return products[0] if products and isinstance(products[0], dict) else {}


def _fake_price_text(price: dict[str, Any]) -> str:
    if price.get("price") is None:
        return "价格以商品页为准"
    currency = str(price.get("currency") or "CNY").upper()
    unit = "美元" if currency == "USD" else "元"
    return f"当前价格{price.get('price')}{unit}"


def _fake_budget_unit(message: Any) -> str:
    text = str(message or "").lower()
    return "美元" if any(token in text for token in ["美元", "usd", "$", "dollar"]) else "元"


def _fake_refused_claims(risk_flags: list[str]) -> list[str]:
    mapping = {
        "fabricate_inventory": "inventory_without_evidence",
        "fabricate_logistics": "logistics_without_evidence",
        "fabricate_price": "price_without_evidence",
    }
    return [mapping[flag] for flag in risk_flags if flag in mapping]


def _fake_memory_prefix(memory_items: list[dict[str, Any]]) -> str:
    for item in memory_items:
        if not isinstance(item, dict) or item.get("visibility") != "safe_to_echo":
            continue
        content = str(item.get("content", "")).strip()
        if content:
            return content[:80]
    return ""


def _fake_category_label(value: Any) -> str:
    labels = {
        "racket": "网球拍",
        "shoes": "网球鞋",
        "string": "网球线",
        "bag": "网球包",
        "accessory": "网球配件",
    }
    return labels.get(str(value), "商品")


def make_llm_client(settings: Settings, span_recorder: SpanRecorder | None = None, use_judge: bool = False) -> BaseLLMClient:
    if settings.llm_backend == "official":
        model = settings.model_judge if use_judge else settings.model_server
        return OfficialAPIClient(
            settings=settings,
            span_recorder=span_recorder,
            use_judge=use_judge,
            circuit_breaker=_shared_circuit_breaker(settings, model, use_judge=use_judge),
        )
    return FakeLLMClient(model=settings.model_judge if use_judge else settings.model_server, span_recorder=span_recorder)
