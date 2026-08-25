from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from api.schemas import ToolResult


WITHIN_ESTIMATED_BUDGET = "within_estimated_budget"
NEAR_BUDGET = "near_budget"
OVER_BUDGET = "over_budget"
UNVERIFIED = "unverified"
NO_BUDGET = "no_budget"


@dataclass(frozen=True)
class BudgetEvaluation:
    status: str
    budget_amount: str | None
    budget_currency: str | None
    source_price: str | None
    source_currency: str | None
    estimated_quote_price: str | None
    rate: str | None
    rate_as_of: str | None
    exchange_evidence_id: str | None
    budget_match: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_budget(
    *,
    budget: Any,
    budget_currency: str | None,
    price: Any,
    price_currency: str | None,
    exchange_result: ToolResult | None = None,
) -> BudgetEvaluation:
    budget_value = _decimal(budget)
    price_value = _decimal(price)
    budget_code = _currency(budget_currency)
    price_code = _currency(price_currency)
    base = {
        "budget_amount": _as_text(budget_value),
        "budget_currency": budget_code,
        "source_price": _as_text(price_value),
        "source_currency": price_code,
        "estimated_quote_price": None,
        "rate": None,
        "rate_as_of": None,
        "exchange_evidence_id": None,
        "budget_match": False,
    }
    if budget_value is None:
        return BudgetEvaluation(status=NO_BUDGET, **base)
    if price_value is None or not budget_code or not price_code:
        return BudgetEvaluation(status=UNVERIFIED, **base)
    if budget_code == price_code:
        return _from_estimate(base, budget_value, price_value)
    rate_data = _valid_exchange_rate(exchange_result, price_code, budget_code)
    if rate_data is None:
        return BudgetEvaluation(status=UNVERIFIED, **base)
    rate, as_of, evidence_id = rate_data
    estimate = price_value * rate
    base.update(
        {
            "estimated_quote_price": _as_text(estimate),
            "rate": _as_text(rate),
            "rate_as_of": as_of,
            "exchange_evidence_id": evidence_id,
        }
    )
    return _from_estimate(base, budget_value, estimate)


def _from_estimate(base: dict[str, Any], budget: Decimal, estimate: Decimal) -> BudgetEvaluation:
    values = dict(base)
    if estimate <= budget * Decimal("0.98"):
        values["budget_match"] = True
        return BudgetEvaluation(status=WITHIN_ESTIMATED_BUDGET, **values)
    if estimate <= budget * Decimal("1.02"):
        values["budget_match"] = False
        return BudgetEvaluation(status=NEAR_BUDGET, **values)
    values["budget_match"] = False
    return BudgetEvaluation(status=OVER_BUDGET, **values)


def _valid_exchange_rate(
    exchange_result: ToolResult | None,
    base_currency: str,
    quote_currency: str,
) -> tuple[Decimal, str, str | None] | None:
    if not exchange_result or exchange_result.status != "ok":
        return None
    data = exchange_result.data
    if data.get("stale") is True:
        return None
    if _currency(data.get("base_currency")) != base_currency:
        return None
    if _currency(data.get("quote_currency")) != quote_currency:
        return None
    rate = _decimal(data.get("rate"))
    as_of = str(data.get("as_of") or "")
    if rate is None or rate <= 0 or not as_of:
        return None
    evidence_id = exchange_result.evidence[0].source_id if exchange_result.evidence else None
    return rate, as_of, evidence_id


def _decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None


def _currency(value: str | None) -> str | None:
    currency = str(value or "").strip().upper()
    return currency if currency in {"CNY", "USD"} else None


def _as_text(value: Decimal | None) -> str | None:
    return format(value, "f") if value is not None else None
