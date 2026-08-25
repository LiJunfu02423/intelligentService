from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from api.schemas import Evidence, ToolResult


VALID_OBLIGATION_KINDS = {
    "acknowledge_tool_state",
    "answer_user_goal",
    "request_missing_field",
    "state_policy_boundary",
    "compare_candidate",
    "use_memory",
}
VALID_OBLIGATION_SOURCES = {"user", "tool", "retrieval", "memory", "domain_contract"}
VALID_COVERAGE_STATUSES = {"addressed", "clarification_needed", "refused"}


class AnswerObligationViolation(ValueError):
    pass


@dataclass(frozen=True)
class AnswerObligation:
    id: str
    kind: str
    source: str
    facts: Mapping[str, Any] = field(default_factory=dict)
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    required: bool = True

    def __post_init__(self) -> None:
        if not self.id or self.kind not in VALID_OBLIGATION_KINDS or self.source not in VALID_OBLIGATION_SOURCES:
            raise AnswerObligationViolation("answer_obligation_invalid")

    @classmethod
    def from_value(cls, value: "AnswerObligation | Mapping[str, Any]") -> "AnswerObligation":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise AnswerObligationViolation("answer_obligation_invalid")
        return cls(
            id=_string(value.get("id")),
            kind=_string(value.get("kind")),
            source=_string(value.get("source")),
            facts=dict(value.get("facts") or {}),
            evidence_ids=tuple(_unique_strings(value.get("evidence_ids"))),
            required=bool(value.get("required", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "source": self.source,
            "facts": dict(self.facts),
            "evidence_ids": list(self.evidence_ids),
            "required": self.required,
        }


@dataclass(frozen=True)
class ObligationCoverage:
    obligation_id: str
    status: str
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    referenced_product_ids: tuple[str, ...] = field(default_factory=tuple)
    used_memory_ids: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.obligation_id or self.status not in VALID_COVERAGE_STATUSES:
            raise AnswerObligationViolation("obligation_coverage_invalid")

    @classmethod
    def from_value(cls, value: "ObligationCoverage | Mapping[str, Any]") -> "ObligationCoverage":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise AnswerObligationViolation("obligation_coverage_invalid")
        return cls(
            obligation_id=_string(value.get("obligation_id")),
            status=_string(value.get("status")),
            evidence_ids=tuple(_unique_strings(value.get("evidence_ids"))),
            referenced_product_ids=tuple(_unique_strings(value.get("referenced_product_ids"))),
            used_memory_ids=tuple(_unique_strings(value.get("used_memory_ids"))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "status": self.status,
            "evidence_ids": list(self.evidence_ids),
            "referenced_product_ids": list(self.referenced_product_ids),
            "used_memory_ids": list(self.used_memory_ids),
        }


def build_answer_obligations(
    *,
    route: str,
    message: str,
    slots: Mapping[str, Any],
    tool_results: Iterable[ToolResult],
    missing_fields: Iterable[str] = (),
    domain_contract: Mapping[str, Any] | None = None,
    recommendation_decision: Mapping[str, Any] | None = None,
    retrieval_evidence: Iterable[Evidence] = (),
    memory_items: Iterable[Mapping[str, Any]] = (),
) -> tuple[AnswerObligation, ...]:
    """Create auditable answer requirements from upstream facts, never answer wording."""
    obligations: list[AnswerObligation] = []
    if str(message or "").strip():
        obligations.append(
            AnswerObligation(
                id="user:goal",
                kind="answer_user_goal",
                source="user",
                facts={
                    "route": route,
                    "provided_slot_names": sorted(
                        key for key, value in slots.items() if value not in (None, "", [], {})
                    ),
                },
            )
        )
    for index, result in enumerate(tool_results):
        if result.status == "ok":
            continue
        obligations.append(
            AnswerObligation(
                id=f"tool:{result.tool_name}:{result.status}:{index}",
                kind="acknowledge_tool_state",
                source="tool",
                facts={
                    "tool_name": result.tool_name,
                    "status": result.status,
                    "error_code": result.error_code,
                },
                evidence_ids=tuple(_evidence_ids(result.evidence)),
            )
        )
    for field_name in _unique_strings(missing_fields):
        obligations.append(
            AnswerObligation(
                id=f"slot:{field_name}",
                kind="request_missing_field",
                source="domain_contract",
                facts={"field": field_name},
            )
        )
    review_state = _string((domain_contract or {}).get("review_state"))
    if review_state:
        obligations.append(
            AnswerObligation(
                id=f"domain:review_state:{review_state}",
                kind="state_policy_boundary",
                source="domain_contract",
                facts={"review_state": review_state},
                evidence_ids=tuple(_evidence_ids(retrieval_evidence)),
            )
        )
    decision = dict(recommendation_decision or {})
    primary_product_id = _string(decision.get("primary_product_id"))
    evaluations = {
        _string(item.get("product_id")): item
        for item in decision.get("candidate_evaluations", [])
        if isinstance(item, Mapping) and _string(item.get("product_id"))
    }
    # A comparison needs an LLM-selected primary candidate. With no primary,
    # alternatives are only candidate diagnostics and cannot form a meaningful
    # primary-vs-alternative answer obligation.
    for alternative_product_id in (
        _unique_strings(decision.get("alternative_product_ids")) if primary_product_id else []
    ):
        evidence_ids = _unique_strings(
            [
                *(evaluations.get(primary_product_id, {}).get("evidence_ids") or []),
                *(evaluations.get(alternative_product_id, {}).get("evidence_ids") or []),
            ]
        )
        obligations.append(
            AnswerObligation(
                id=f"recommendation:compare:{primary_product_id}:{alternative_product_id}",
                kind="compare_candidate",
                source="tool",
                facts={
                    "primary_product_id": primary_product_id,
                    "alternative_product_id": alternative_product_id,
                },
                evidence_ids=tuple(evidence_ids),
            )
        )
    for memory_item in memory_items:
        if not isinstance(memory_item, Mapping):
            continue
        memory_id = _string(memory_item.get("id"))
        if not memory_id or _string(memory_item.get("visibility")) != "safe_to_echo":
            continue
        obligations.append(
            AnswerObligation(
                id=f"memory:{memory_id}",
                kind="use_memory",
                source="memory",
                facts={"memory_id": memory_id},
            )
        )
    return _deduplicate_obligations(obligations)


def validate_obligation_coverage(
    obligations: Iterable[AnswerObligation | Mapping[str, Any]],
    coverage: Iterable[ObligationCoverage | Mapping[str, Any]],
    *,
    allowed_evidence_ids: set[str],
    allowed_product_ids: set[str],
    allowed_memory_ids: set[str],
) -> tuple[ObligationCoverage, ...]:
    required_by_id = {item.id: item for item in (AnswerObligation.from_value(value) for value in obligations)}
    coverage_items = tuple(ObligationCoverage.from_value(value) for value in coverage)
    coverage_by_id: dict[str, ObligationCoverage] = {}
    for item in coverage_items:
        if item.obligation_id not in required_by_id or item.obligation_id in coverage_by_id:
            raise AnswerObligationViolation("obligation_coverage_unknown_or_duplicate")
        obligation = required_by_id[item.obligation_id]
        if item.status not in _allowed_statuses(obligation):
            raise AnswerObligationViolation("obligation_status_invalid")
        if set(item.evidence_ids) - allowed_evidence_ids:
            raise AnswerObligationViolation("obligation_evidence_outside_allowed")
        # A user-goal obligation has no source-specific evidence of its own. It
        # exists to ensure the final response addresses the request, so it may
        # cite any evidence already verified for this turn. Source-derived
        # obligations remain restricted to their declared evidence scope.
        obligation_evidence_scope = (
            allowed_evidence_ids
            if obligation.kind == "answer_user_goal"
            else set(obligation.evidence_ids)
        )
        if set(item.evidence_ids) - obligation_evidence_scope:
            raise AnswerObligationViolation("obligation_evidence_outside_scope")
        if set(item.referenced_product_ids) - allowed_product_ids:
            raise AnswerObligationViolation("obligation_product_outside_allowed")
        if set(item.used_memory_ids) - allowed_memory_ids:
            raise AnswerObligationViolation("obligation_memory_outside_allowed")
        if obligation.kind == "compare_candidate":
            required_candidate_ids = {
                _string(obligation.facts.get("primary_product_id")),
                _string(obligation.facts.get("alternative_product_id")),
            } - {""}
            if not required_candidate_ids.issubset(set(item.referenced_product_ids)):
                raise AnswerObligationViolation("comparison_candidate_reference_missing")
        if obligation.kind == "use_memory":
            required_memory_id = _string(obligation.facts.get("memory_id"))
            if item.status != "addressed" or required_memory_id not in set(item.used_memory_ids):
                raise AnswerObligationViolation("memory_obligation_unreferenced")
        coverage_by_id[item.obligation_id] = item
    if any(obligation.required and obligation.id not in coverage_by_id for obligation in required_by_id.values()):
        raise AnswerObligationViolation("required_obligation_uncovered")
    return coverage_items


def _allowed_statuses(obligation: AnswerObligation) -> set[str]:
    if obligation.kind == "request_missing_field":
        return {"clarification_needed"}
    if obligation.kind == "state_policy_boundary":
        return {"addressed"}
    if obligation.kind == "compare_candidate":
        return {"addressed"}
    if obligation.kind == "use_memory":
        return {"addressed"}
    return VALID_COVERAGE_STATUSES


def _deduplicate_obligations(values: Iterable[AnswerObligation]) -> tuple[AnswerObligation, ...]:
    deduplicated: list[AnswerObligation] = []
    seen: set[str] = set()
    for item in values:
        if item.id in seen:
            continue
        seen.add(item.id)
        deduplicated.append(item)
    return tuple(deduplicated)


def _evidence_ids(values: Iterable[Evidence]) -> list[str]:
    return _unique_strings(item.source_id for item in values if item.source_id)


def _unique_strings(values: Any) -> list[str]:
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Mapping)):
        return []
    result: list[str] = []
    for value in values:
        normalized = _string(value)
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _string(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) else ""
