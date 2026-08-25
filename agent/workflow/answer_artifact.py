from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from api.schemas import AnswerClaim, Evidence, ToolResult
from agent.workflow.answer_obligations import (
    AnswerObligation,
    AnswerObligationViolation,
    ObligationCoverage,
    validate_obligation_coverage,
)


ANSWER_ARTIFACT_CONTRACT_VERSION = "answer_artifact_v2"


class AnswerArtifactViolation(ValueError):
    """A rewrite attempted to leave the verified answer-artifact boundary."""


class QualityGateRepairViolation(AnswerArtifactViolation):
    """A repair proof contract violation with a redacted raw-output digest."""

    def __init__(self, code: str, repair_proof_digest: str):
        super().__init__(code)
        self.repair_proof_digest = repair_proof_digest


@dataclass(frozen=True)
class ArtifactClaim:
    claim_type: str
    polarity: str
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    text: str = ""

    @classmethod
    def from_value(cls, value: AnswerClaim | Mapping[str, Any]) -> "ArtifactClaim":
        if isinstance(value, AnswerClaim):
            payload = _model_dump(value)
        elif isinstance(value, Mapping):
            payload = value
        else:
            raise AnswerArtifactViolation("invalid_artifact_claim")
        return cls(
            claim_type=str(payload.get("claim_type") or ""),
            polarity=str(payload.get("polarity") or ""),
            evidence_ids=_unique_strings(payload.get("evidence_ids")),
            text=str(payload.get("text") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_type": self.claim_type,
            "polarity": self.polarity,
            "evidence_ids": list(self.evidence_ids),
            "text": self.text,
        }


@dataclass(frozen=True)
class RecommendationCandidate:
    product_id: str
    display_name: str
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    selection_reason: str = "catalog_candidate"
    allowed_fields: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "product_id": self.product_id,
            "display_name": self.display_name,
            "evidence_ids": list(self.evidence_ids),
            "selection_reason": self.selection_reason,
            "allowed_fields": list(self.allowed_fields),
        }


@dataclass(frozen=True)
class AnswerArtifact:
    """Immutable, auditable state that is allowed to reach a user-facing answer.

    Rewriters may alter the answer wording and remove claims, but candidate and
    evidence identity remains owned by this artifact rather than by free text.
    """

    route: str
    answer_text: str
    handoff_required: bool
    source: str
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    claims: tuple[ArtifactClaim, ...] = field(default_factory=tuple)
    catalog_resolution: Mapping[str, Any] = field(default_factory=dict)
    recommendation_candidates: tuple[RecommendationCandidate, ...] = field(default_factory=tuple)
    referenced_product_ids: tuple[str, ...] = field(default_factory=tuple)
    used_memory_ids: tuple[str, ...] = field(default_factory=tuple)
    refused_claims: tuple[str, ...] = field(default_factory=tuple)
    missing_fields: tuple[str, ...] = field(default_factory=tuple)
    after_sales_review_state: str | None = None
    required_next_fields: tuple[str, ...] = field(default_factory=tuple)
    locale: str = "zh"
    handoff_reason: str | None = None
    answer_obligations: tuple[AnswerObligation, ...] = field(default_factory=tuple)
    obligation_coverage: tuple[ObligationCoverage, ...] = field(default_factory=tuple)
    contract_version: str = ANSWER_ARTIFACT_CONTRACT_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "catalog_resolution", _freeze_mapping(self.catalog_resolution))
        candidate_ids = [candidate.product_id for candidate in self.recommendation_candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise AnswerArtifactViolation("duplicate_recommendation_candidate_id")
        allowed_product_ids = set(self.allowed_product_ids)
        invalid_references = set(self.referenced_product_ids) - allowed_product_ids
        if invalid_references:
            raise AnswerArtifactViolation("referenced_product_ids_outside_allowed_product_ids")
        if self.answer_obligations:
            try:
                validate_obligation_coverage(
                    self.answer_obligations,
                    self.obligation_coverage,
                    allowed_evidence_ids=set(self.evidence_ids),
                    allowed_product_ids=set(self.allowed_product_ids),
                    allowed_memory_ids=set(self.used_memory_ids),
                )
            except AnswerObligationViolation as exc:
                raise AnswerArtifactViolation(str(exc)) from exc

    @classmethod
    def from_business_result(
        cls,
        *,
        route: str,
        answer_text: str,
        handoff_required: bool,
        answer_synthesis: Mapping[str, Any] | None,
        tool_results: list[ToolResult],
        retrieval_evidence: list[Evidence] | None = None,
        catalog_resolution: Mapping[str, Any] | None,
        after_sales_review_state: str | None,
        locale: str,
        source: str = "business_agent",
        answer_obligations: Iterable[AnswerObligation | Mapping[str, Any]] = (),
    ) -> "AnswerArtifact":
        synthesis = dict(answer_synthesis or {})
        resolution = dict(catalog_resolution or synthesis.get("catalog_resolution") or {})
        evidence_ids = _unique_strings(
            [
                *synthesis.get("used_evidence_ids", []),
                *(evidence.source_id for result in tool_results for evidence in result.evidence),
                *(evidence.source_id for evidence in retrieval_evidence or []),
            ]
        )
        candidates = _recommendation_candidates(
            route=route,
            tool_results=tool_results,
            candidate_rerank=synthesis.get("product_candidate_rerank"),
        )
        allowed_product_ids = _allowed_product_ids(
            tool_results,
            resolution,
            candidates,
            evidence=retrieval_evidence,
        )
        resolution["verified_product_ids"] = list(allowed_product_ids)
        resolution["verified_products"] = _known_products_from_tools(
            tool_results,
            resolution,
            candidates,
            evidence=retrieval_evidence,
        )
        referenced_product_ids = _unique_strings(synthesis.get("referenced_product_ids"))
        invalid_references = set(referenced_product_ids) - set(allowed_product_ids)
        if invalid_references:
            raise AnswerArtifactViolation("referenced_product_ids_outside_allowed_product_ids")
        claims = tuple(_artifact_claims(synthesis.get("claims")))
        missing_fields = _unique_strings(synthesis.get("missing_fields"))
        obligations = tuple(AnswerObligation.from_value(item) for item in answer_obligations)
        obligation_coverage = tuple(
            ObligationCoverage.from_value(item)
            for item in synthesis.get("obligation_coverage", [])
        )
        artifact = cls(
            route=route,
            answer_text=str(answer_text or "").strip(),
            handoff_required=bool(handoff_required),
            source=source,
            evidence_ids=evidence_ids,
            claims=claims,
            catalog_resolution=resolution,
            recommendation_candidates=candidates,
            referenced_product_ids=referenced_product_ids,
            used_memory_ids=_unique_strings(synthesis.get("used_memory_ids")),
            refused_claims=_unique_strings(synthesis.get("refused_claims")),
            missing_fields=missing_fields,
            after_sales_review_state=after_sales_review_state,
            required_next_fields=missing_fields if route == "after_sales" else (),
            locale=locale,
            handoff_reason=_optional_string(synthesis.get("handoff_reason")),
            answer_obligations=obligations,
            obligation_coverage=obligation_coverage,
        )
        if route == "product_recommendation":
            product_fact_evidence_product_ids = {
                str(
                    (evidence.value.get("product_id") if isinstance(evidence.value, Mapping) else None)
                    or evidence.source_id
                )
                for result in tool_results
                for evidence in result.evidence
                if evidence.claim_type == "product_fact" and evidence.source_id
            }
            product_fact_evidence_product_ids.update(
                str(
                    (evidence.value.get("product_id") if isinstance(evidence.value, Mapping) else None)
                    or evidence.source_id
                )
                for evidence in retrieval_evidence or []
                if evidence.claim_type == "product_fact" and evidence.source_id
            )
            _validate_referenced_recommendation_evidence(artifact, product_fact_evidence_product_ids)
        return artifact

    @classmethod
    def compose(
        cls,
        artifacts: Iterable["AnswerArtifact"],
        *,
        route: str,
        answer_text: str,
        handoff_required: bool,
        locale: str,
        source: str,
        after_sales_review_state: str | None = None,
        handoff_reason: str | None = None,
    ) -> "AnswerArtifact":
        items = list(artifacts)
        primary = next((item for item in items if item.route == route), items[0] if items else None)
        candidates = _unique_candidates(candidate for item in items for candidate in item.recommendation_candidates)
        catalog_resolution = _thaw(primary.catalog_resolution) if primary else {}
        catalog_resolution["referenced_product_ids"] = list(
            _unique_strings(
                product_id
                for artifact in items
                for product_id in _resolution_product_ids(artifact.catalog_resolution)
            )
        )
        catalog_resolution["verified_product_ids"] = list(
            _unique_strings(
                product_id
                for artifact in items
                for product_id in artifact.allowed_product_ids
            )
        )
        catalog_resolution["verified_products"] = _unique_known_products(
            product
            for artifact in items
            for product in _known_products_from_resolution_and_candidates(
                artifact.catalog_resolution,
                artifact.recommendation_candidates,
            )
        )
        return cls(
            route=route,
            answer_text=str(answer_text or "").strip(),
            handoff_required=bool(handoff_required),
            source=source,
            evidence_ids=_unique_strings(item for artifact in items for item in artifact.evidence_ids),
            claims=tuple(claim for artifact in items for claim in artifact.claims),
            catalog_resolution=catalog_resolution,
            recommendation_candidates=candidates,
            referenced_product_ids=_unique_strings(item for artifact in items for item in artifact.referenced_product_ids),
            used_memory_ids=_unique_strings(item for artifact in items for item in artifact.used_memory_ids),
            refused_claims=_unique_strings(item for artifact in items for item in artifact.refused_claims),
            missing_fields=_unique_strings(item for artifact in items for item in artifact.missing_fields),
            after_sales_review_state=after_sales_review_state
            if after_sales_review_state is not None
            else primary.after_sales_review_state if primary else None,
            required_next_fields=_unique_strings(item for artifact in items for item in artifact.required_next_fields),
            locale=locale,
            handoff_reason=handoff_reason if handoff_required else None,
            answer_obligations=_unique_obligations(
                obligation for artifact in items for obligation in artifact.answer_obligations
            ),
            obligation_coverage=_unique_coverage(
                coverage for artifact in items for coverage in artifact.obligation_coverage
            ),
        )

    @property
    def allowed_product_ids(self) -> tuple[str, ...]:
        resolution_ids = _resolution_product_ids(self.catalog_resolution)
        return _unique_strings(
            [
                *(candidate.product_id for candidate in self.recommendation_candidates),
                *resolution_ids,
            ]
        )

    def product_reference_contract(self) -> dict[str, Any]:
        known_products = _known_products_from_resolution_and_candidates(
            self.catalog_resolution,
            self.recommendation_candidates,
        )
        return {
            "allowed_product_ids": list(self.allowed_product_ids),
            "required_referenced_product_ids": list(self.referenced_product_ids),
            "known_products": known_products,
            "recommendation_candidates": [item.to_dict() for item in self.recommendation_candidates],
            "instruction": (
                "Only use allowed_product_ids. referenced_product_ids must list every product identity "
                "named in the rewritten answer. Do not introduce an outside product."
            ),
        }

    def with_synthesis_output(
        self,
        output: Any,
        *,
        source: str,
        locale: str | None = None,
        preserve_referenced_product_ids: bool = False,
        handoff_required: bool | None = None,
        handoff_reason: str | None = None,
    ) -> "AnswerArtifact":
        output_references = _unique_strings(getattr(output, "referenced_product_ids", []))
        if preserve_referenced_product_ids and not output_references:
            output_references = self.referenced_product_ids
        invalid_references = set(output_references) - set(self.allowed_product_ids)
        if invalid_references:
            raise AnswerArtifactViolation("outside_allowed_product_ids")
        if source == "locale_rewrite" and self.referenced_product_ids and not output_references:
            raise AnswerArtifactViolation("missing_referenced_product_ids")
        output_evidence_ids = _unique_strings(getattr(output, "used_evidence_ids", []))
        invalid_evidence = set(output_evidence_ids) - set(self.evidence_ids)
        if invalid_evidence:
            raise AnswerArtifactViolation("outside_allowed_evidence_ids")
        output_claims = tuple(_artifact_claims(getattr(output, "claims", [])))
        resolved_handoff_required = (
            bool(getattr(output, "handoff_required", self.handoff_required))
            if handoff_required is None
            else bool(handoff_required)
        )
        resolved_handoff_reason = (
            _optional_string(getattr(output, "handoff_reason", None))
            if handoff_required is None
            else _optional_string(handoff_reason)
        )
        return AnswerArtifact(
            route=self.route,
            answer_text=str(getattr(output, "answer", "") or "").strip(),
            handoff_required=resolved_handoff_required,
            source=source,
            evidence_ids=self.evidence_ids,
            claims=output_claims,
            catalog_resolution=self.catalog_resolution,
            recommendation_candidates=self.recommendation_candidates,
            referenced_product_ids=output_references,
            used_memory_ids=_unique_strings(getattr(output, "used_memory_ids", [])),
            refused_claims=_unique_strings(getattr(output, "refused_claims", [])),
            missing_fields=_unique_strings(getattr(output, "missing_fields", [])),
            after_sales_review_state=self.after_sales_review_state,
            required_next_fields=self.required_next_fields,
            locale=locale or self.locale,
            handoff_reason=resolved_handoff_reason if resolved_handoff_required else None,
            answer_obligations=self.answer_obligations,
            obligation_coverage=(
                tuple(ObligationCoverage.from_value(item) for item in getattr(output, "obligation_coverage", []))
                or self.obligation_coverage
            ),
        )

    def with_controlled_answer(
        self,
        answer_text: str,
        *,
        source: str,
        handoff_required: bool | None = None,
        locale: str | None = None,
        claims: Iterable[AnswerClaim | Mapping[str, Any]] | None = None,
        refused_claims: Iterable[str] | None = None,
        referenced_product_ids: Iterable[str] | None = None,
    ) -> "AnswerArtifact":
        return AnswerArtifact(
            route=self.route,
            answer_text=answer_text,
            handoff_required=self.handoff_required if handoff_required is None else handoff_required,
            source=source,
            evidence_ids=self.evidence_ids,
            claims=tuple(_artifact_claims(claims)) if claims is not None else self.claims,
            catalog_resolution=self.catalog_resolution,
            recommendation_candidates=self.recommendation_candidates,
            referenced_product_ids=(
                _unique_strings(referenced_product_ids)
                if referenced_product_ids is not None
                else self.referenced_product_ids
            ),
            used_memory_ids=self.used_memory_ids,
            refused_claims=_unique_strings(refused_claims) if refused_claims is not None else self.refused_claims,
            missing_fields=self.missing_fields,
            after_sales_review_state=self.after_sales_review_state,
            required_next_fields=self.required_next_fields,
            locale=locale or self.locale,
            handoff_reason=self.handoff_reason,
            answer_obligations=self.answer_obligations,
            obligation_coverage=self.obligation_coverage,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "route": self.route,
            "answer_text": self.answer_text,
            "handoff_required": self.handoff_required,
            "handoff_reason": self.handoff_reason,
            "source": self.source,
            "evidence_ids": list(self.evidence_ids),
            "claims": [item.to_dict() for item in self.claims],
            "catalog_resolution": _thaw(self.catalog_resolution),
            "recommendation_candidates": [item.to_dict() for item in self.recommendation_candidates],
            "referenced_product_ids": list(self.referenced_product_ids),
            "used_memory_ids": list(self.used_memory_ids),
            "refused_claims": list(self.refused_claims),
            "missing_fields": list(self.missing_fields),
            "after_sales_review_state": self.after_sales_review_state,
            "required_next_fields": list(self.required_next_fields),
            "answer_obligations": [item.to_dict() for item in self.answer_obligations],
            "obligation_coverage": [item.to_dict() for item in self.obligation_coverage],
            "locale": self.locale,
        }


def validate_quality_gate_repair(
    artifact: AnswerArtifact,
    output: Any,
    *,
    handoff_required_floor: bool,
    allowed_memory_ids: Iterable[str] | None = None,
) -> None:
    """Keep a quality-gate rewrite inside the already verified artifact scope."""
    proof_digest = quality_gate_repair_proof_digest(output)

    def fail(code: str) -> None:
        raise QualityGateRepairViolation(code, proof_digest)

    allowed_evidence_ids = set(artifact.evidence_ids)
    output_evidence_ids = set(_unique_strings(getattr(output, "used_evidence_ids", [])))
    output_claim_evidence_ids = {
        evidence_id
        for claim in _artifact_claims(getattr(output, "claims", []))
        for evidence_id in claim.evidence_ids
    }
    if not output_evidence_ids.issubset(allowed_evidence_ids) or not output_claim_evidence_ids.issubset(
        allowed_evidence_ids
    ):
        fail("quality_gate_repair_evidence_boundary")
    if not output_claim_evidence_ids.issubset(output_evidence_ids):
        fail("quality_gate_repair_evidence_boundary")

    allowed_product_ids = set(artifact.product_reference_contract().get("allowed_product_ids", []))
    output_product_ids = set(_unique_strings(getattr(output, "referenced_product_ids", [])))
    if not output_product_ids.issubset(allowed_product_ids):
        fail("quality_gate_repair_product_boundary")

    permitted_memory_ids = set(
        _unique_strings(artifact.used_memory_ids if allowed_memory_ids is None else allowed_memory_ids)
    )
    output_memory_ids = set(_unique_strings(getattr(output, "used_memory_ids", [])))
    if not output_memory_ids.issubset(permitted_memory_ids):
        fail("quality_gate_repair_memory_boundary")

    if bool(getattr(output, "handoff_required", False)) and not handoff_required_floor:
        fail("quality_gate_repair_handoff_escalation")
    if handoff_required_floor and not bool(getattr(output, "handoff_required", False)):
        fail("quality_gate_repair_handoff_downgrade")


def quality_gate_repair_proof_digest(output: Any) -> str:
    """Hash only raw structural proof fields, never answer or user text."""
    claim_evidence_ids = sorted(
        {
            evidence_id
            for claim in _artifact_claims(getattr(output, "claims", []))
            for evidence_id in claim.evidence_ids
        }
    )
    payload = {
        "claim_evidence_ids": claim_evidence_ids,
        "handoff_required": bool(getattr(output, "handoff_required", False)),
        "referenced_product_ids": sorted(
            set(_unique_strings(getattr(output, "referenced_product_ids", [])))
        ),
        "used_evidence_ids": sorted(set(_unique_strings(getattr(output, "used_evidence_ids", [])))),
        "used_memory_ids": sorted(set(_unique_strings(getattr(output, "used_memory_ids", [])))),
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def product_reference_contract(
    tool_results: list[ToolResult],
    catalog_resolution: Mapping[str, Any] | None = None,
    route: str = "product_recommendation",
    evidence: list[Evidence] | None = None,
) -> dict[str, Any]:
    """Expose stable product identities to native answer synthesis without answer text parsing."""
    resolution = dict(catalog_resolution or {})
    candidates = _recommendation_candidates(route, tool_results, candidate_rerank=None)
    allowed_ids = _allowed_product_ids(tool_results, resolution, candidates, evidence=evidence)
    return {
        "allowed_product_ids": list(allowed_ids),
        "required_referenced_product_ids": [],
        "known_products": _known_products_from_tools(tool_results, resolution, candidates, evidence=evidence),
        "recommendation_candidates": [item.to_dict() for item in candidates],
        "instruction": (
            "Use only allowed_product_ids. When the answer names a product, include that stable ID in "
            "referenced_product_ids. Do not introduce other product IDs."
        ),
    }


def _recommendation_candidates(
    route: str,
    tool_results: list[ToolResult],
    candidate_rerank: Any,
) -> tuple[RecommendationCandidate, ...]:
    if route != "product_recommendation":
        return ()
    search = _product_search(tool_results)
    if not search:
        return ()
    products = search.data.get("products")
    if not isinstance(products, list):
        return ()
    requested_ids = []
    if isinstance(candidate_rerank, Mapping):
        requested_ids = _unique_strings(candidate_rerank.get("candidate_product_ids"))
    product_by_id = {
        str(item.get("product_id")): item
        for item in products
        if isinstance(item, Mapping) and item.get("product_id")
    }
    candidate_ids = requested_ids or tuple(product_by_id)
    product_fact_evidence_by_product: dict[str, list[str]] = {}
    for result in tool_results:
        for evidence in result.evidence:
            if not evidence.source_id or evidence.claim_type != "product_fact":
                continue
            value = evidence.value if isinstance(evidence.value, Mapping) else {}
            product_id = str(value.get("product_id") or evidence.source_id).strip()
            if product_id:
                product_fact_evidence_by_product.setdefault(product_id, []).append(evidence.source_id)
    selected_product_id = _selected_product_id(tool_results, candidate_rerank)
    candidates: list[RecommendationCandidate] = []
    for product_id in candidate_ids:
        product = product_by_id.get(product_id)
        if product is None:
            continue
        allowed_fields = tuple(
            key
            for key in ("brand", "category", "summary", "fit", "scenarios", "positioning", "comparison", "specs", "weight_g")
            if product.get(key) is not None
        )
        candidates.append(
            RecommendationCandidate(
                product_id=product_id,
                display_name=str(product.get("display_name") or product.get("name") or product_id),
                evidence_ids=_unique_strings(product_fact_evidence_by_product.get(product_id)),
                selection_reason="selected_candidate" if product_id == selected_product_id else "reranked_candidate",
                allowed_fields=allowed_fields,
            )
        )
    return tuple(candidates)


def _allowed_product_ids(
    tool_results: list[ToolResult],
    catalog_resolution: Mapping[str, Any],
    candidates: Iterable[RecommendationCandidate],
    evidence: Iterable[Evidence] | None = None,
) -> tuple[str, ...]:
    product_ids: list[str] = [candidate.product_id for candidate in candidates]
    for result in tool_results:
        if result.tool_name != "product_search":
            continue
        for key in ("products", "referenced_products"):
            values = result.data.get(key)
            if isinstance(values, list):
                product_ids.extend(
                    str(item.get("product_id"))
                    for item in values
                    if isinstance(item, Mapping) and item.get("product_id")
                )
        selected = result.data.get("selected_product_id")
        if selected:
            product_ids.append(str(selected))
    product_ids.extend(_resolution_product_ids(catalog_resolution))
    for item in evidence or []:
        if item.claim_type != "product_fact":
            continue
        value = item.value if isinstance(item.value, Mapping) else {}
        product_id = value.get("product_id") if isinstance(value, Mapping) else None
        product_ids.append(str(product_id or item.source_id))
    return _unique_strings(product_ids)


def _known_products_from_tools(
    tool_results: list[ToolResult],
    catalog_resolution: Mapping[str, Any],
    candidates: Iterable[RecommendationCandidate],
    evidence: Iterable[Evidence] | None = None,
) -> list[dict[str, str]]:
    products: list[dict[str, str]] = []
    for candidate in candidates:
        products.append({"product_id": candidate.product_id, "display_name": candidate.display_name})
    for result in tool_results:
        if result.tool_name != "product_search":
            continue
        for key in ("products", "referenced_products"):
            values = result.data.get(key)
            if not isinstance(values, list):
                continue
            for item in values:
                if not isinstance(item, Mapping) or not item.get("product_id"):
                    continue
                products.append(
                    {
                        "product_id": str(item["product_id"]),
                        "display_name": str(item.get("display_name") or item.get("name") or item["product_id"]),
                    }
                )
    product = catalog_resolution.get("product")
    if isinstance(product, Mapping) and product.get("product_id"):
        products.append(
            {
                "product_id": str(product["product_id"]),
                "display_name": str(product.get("display_name") or product.get("name") or product["product_id"]),
            }
        )
    for item in evidence or []:
        if item.claim_type != "product_fact" or not isinstance(item.value, Mapping):
            continue
        product_id = str(item.value.get("product_id") or item.source_id or "")
        if not product_id:
            continue
        products.append(
            {
                "product_id": product_id,
                "display_name": str(item.value.get("display_name") or item.value.get("name") or product_id),
            }
        )
    return _unique_known_products(products)


def _known_products_from_resolution_and_candidates(
    catalog_resolution: Mapping[str, Any],
    candidates: Iterable[RecommendationCandidate],
) -> list[dict[str, str]]:
    products = [
        {"product_id": candidate.product_id, "display_name": candidate.display_name}
        for candidate in candidates
    ]
    product = catalog_resolution.get("product")
    if isinstance(product, Mapping) and product.get("product_id"):
        products.append(
            {
                "product_id": str(product["product_id"]),
                "display_name": str(product.get("display_name") or product.get("name") or product["product_id"]),
            }
        )
    verified = catalog_resolution.get("verified_products")
    if isinstance(verified, (list, tuple)):
        products.extend(item for item in verified if isinstance(item, Mapping))
    return _unique_known_products(products)


def _unique_known_products(products: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    unique: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for product in products:
        product_id = str(product.get("product_id") or "").strip()
        display_name = str(product.get("display_name") or "").strip()
        normalized_name = " ".join(display_name.casefold().split())
        if not product_id or not display_name or product_id in seen_ids or normalized_name in seen_names:
            continue
        seen_ids.add(product_id)
        seen_names.add(normalized_name)
        unique.append({"product_id": product_id, "display_name": display_name})
    return unique


def _resolution_product_ids(resolution: Mapping[str, Any]) -> tuple[str, ...]:
    values: list[str] = []
    product_id = resolution.get("product_id")
    if product_id:
        values.append(str(product_id))
    referenced = resolution.get("referenced_product_ids")
    if isinstance(referenced, (list, tuple)):
        values.extend(str(item) for item in referenced if item)
    candidates = resolution.get("recommendation_candidate_ids")
    if isinstance(candidates, (list, tuple)):
        values.extend(str(item) for item in candidates if item)
    verified = resolution.get("verified_product_ids")
    if isinstance(verified, (list, tuple)):
        values.extend(str(item) for item in verified if item)
    product = resolution.get("product")
    if isinstance(product, Mapping) and product.get("product_id"):
        values.append(str(product["product_id"]))
    return _unique_strings(values)


def _selected_product_id(tool_results: list[ToolResult], candidate_rerank: Any) -> str | None:
    if isinstance(candidate_rerank, Mapping) and candidate_rerank.get("selected_product_id"):
        return str(candidate_rerank["selected_product_id"])
    search = _product_search(tool_results)
    if search and search.data.get("selected_product_id"):
        return str(search.data["selected_product_id"])
    return None


def _product_search(tool_results: list[ToolResult]) -> ToolResult | None:
    return next((item for item in tool_results if item.tool_name == "product_search" and item.status == "ok"), None)


def _validate_referenced_recommendation_evidence(
    artifact: AnswerArtifact,
    product_fact_evidence_ids: Iterable[str],
) -> None:
    verified_product_fact_ids = set(product_fact_evidence_ids)
    candidate_by_id = {item.product_id: item for item in artifact.recommendation_candidates}
    for product_id in artifact.referenced_product_ids:
        candidate = candidate_by_id.get(product_id)
        if candidate is not None and candidate.evidence_ids:
            continue
        if product_id not in verified_product_fact_ids:
            raise AnswerArtifactViolation("recommendation_product_fact_evidence_missing")


def _artifact_claims(values: Any) -> list[ArtifactClaim]:
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Mapping)):
        return []
    claims: list[ArtifactClaim] = []
    for value in values:
        try:
            claims.append(ArtifactClaim.from_value(value))
        except AnswerArtifactViolation:
            continue
    return claims


def _unique_candidates(candidates: Iterable[RecommendationCandidate]) -> tuple[RecommendationCandidate, ...]:
    unique: list[RecommendationCandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.product_id in seen:
            continue
        seen.add(candidate.product_id)
        unique.append(candidate)
    return tuple(unique)


def _unique_obligations(values: Iterable[AnswerObligation]) -> tuple[AnswerObligation, ...]:
    unique: list[AnswerObligation] = []
    seen: set[str] = set()
    for item in values:
        if item.id in seen:
            continue
        seen.add(item.id)
        unique.append(item)
    return tuple(unique)


def _unique_coverage(values: Iterable[ObligationCoverage]) -> tuple[ObligationCoverage, ...]:
    unique: list[ObligationCoverage] = []
    seen: set[str] = set()
    for item in values:
        if item.obligation_id in seen:
            continue
        seen.add(item.obligation_id)
        unique.append(item)
    return tuple(unique)


def _unique_strings(values: Any) -> tuple[str, ...]:
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Mapping)):
        values = [values] if isinstance(values, (str, int, float)) else []
    unique: list[str] = []
    for value in values:
        if not isinstance(value, (str, int, float)):
            continue
        text = str(value).strip()
        if text and text not in unique:
            unique.append(text)
    return tuple(unique)


def _freeze_mapping(value: Mapping[str, Any] | Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        return MappingProxyType({})
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _optional_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _model_dump(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return dict(value)
