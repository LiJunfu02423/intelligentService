from __future__ import annotations

import copy
import json
from typing import Any

from core.llm_client import BaseLLMClient, LLMClientError, LLMServiceUnavailable


PRODUCT_RERANK_SYSTEM_PROMPT = (
    "你是网球商城商品候选重排 Agent。"
    "只能根据用户需求、已提取槽位和目录候选资料排序。"
    "不得编造商品、价格、库存或任何候选外的 product_id。"
    "必须返回全部候选 product_id 的排序。"
)


class ProductCandidateReranker:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def rerank(
        self,
        message: str,
        slots: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if len(candidates) <= 1:
            return [copy.deepcopy(item) for item in candidates]
        product_ids = [str(item.get("product_id") or "") for item in candidates]
        if not all(product_ids) or len(set(product_ids)) != len(product_ids):
            raise LLMServiceUnavailable("catalog_candidate_contract_invalid")
        payload = {
            "user_message": message,
            "slots": dict(slots),
            "candidates": [_candidate_payload(item) for item in candidates],
        }
        try:
            result = self.llm.structured_json(
                PRODUCT_RERANK_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                "product_candidate_rerank_v1",
                timeout_s=self.timeout_s,
            )
        except LLMServiceUnavailable:
            raise
        except LLMClientError as exc:
            raise LLMServiceUnavailable.from_exception(exc) from exc
        ranked_ids = result.get("ranked_product_ids") if isinstance(result, dict) else None
        if not isinstance(ranked_ids, list):
            raise LLMServiceUnavailable("llm_schema_invalid")
        normalized_ids = [str(item) for item in ranked_ids]
        if len(normalized_ids) != len(product_ids) or set(normalized_ids) != set(product_ids):
            raise LLMServiceUnavailable("llm_schema_invalid")
        by_id = {str(item["product_id"]): item for item in candidates}
        return [copy.deepcopy(by_id[product_id]) for product_id in normalized_ids]


def _candidate_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "product_id": candidate.get("product_id"),
        "display_name": candidate.get("display_name") or candidate.get("name"),
        "brand": candidate.get("brand"),
        "category": candidate.get("category"),
        "summary": candidate.get("summary"),
        "fit": candidate.get("fit"),
        "scenarios": candidate.get("scenarios"),
        "positioning": candidate.get("positioning"),
        "comparison": candidate.get("comparison"),
        "specs": candidate.get("specs"),
        "store_price_usd": candidate.get("store_price_usd"),
    }
