from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from api.schemas import Evidence, ToolResult


DEFAULT_RATES_PATH = Path(__file__).resolve().parents[2] / "data" / "fx" / "rates.json"


class ExchangeRateProvider(Protocol):
    def get_rate(self, base_currency: str, quote_currency: str) -> dict[str, Any] | None:
        ...


@dataclass
class StaticExchangeRateProvider:
    rates: dict[str, dict[str, Any]]
    now: datetime | None = None
    max_age_s: int = 3600

    @classmethod
    def from_path(cls, path: str | Path = DEFAULT_RATES_PATH) -> "StaticExchangeRateProvider":
        file_path = Path(path)
        if not file_path.exists():
            return cls(rates={})
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        return cls(
            rates=dict(payload.get("rates", {})),
            max_age_s=int(payload.get("max_age_s", 3600)),
        )

    def get_rate(self, base_currency: str, quote_currency: str) -> dict[str, Any] | None:
        pair = _pair(base_currency, quote_currency)
        if base_currency.upper() == quote_currency.upper():
            return {
                "rate": "1",
                "base_currency": base_currency.upper(),
                "quote_currency": quote_currency.upper(),
                "as_of": _iso_now(self.now),
                "provider": "identity",
                "source_url": "internal://identity-rate",
                "stale": False,
            }
        value = self.rates.get(pair)
        if not isinstance(value, dict) or value.get("rate") is None:
            return None
        as_of = str(value.get("as_of") or "")
        stale = _is_stale(as_of, self.now, self.max_age_s)
        return {
            "rate": str(value["rate"]),
            "base_currency": pair.split("/", 1)[0],
            "quote_currency": pair.split("/", 1)[1],
            "as_of": as_of,
            "provider": str(value.get("provider") or "static_fixture"),
            "source_url": str(value.get("source_url") or "fixture://exchange-rates"),
            "stale": stale,
        }


@dataclass
class HttpExchangeRateProvider:
    base_url: str
    api_key: str | None = None
    timeout_s: float = 2.0

    def get_rate(self, base_currency: str, quote_currency: str) -> dict[str, Any] | None:
        query = urlencode({"base": base_currency.upper(), "quote": quote_currency.upper()})
        url = f"{self.base_url}{'&' if '?' in self.base_url else '?'}{query}"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(url, headers=headers, method="GET")
        with urlopen(request, timeout=self.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rate = payload.get("rate")
        if rate is None:
            rates = payload.get("rates")
            if isinstance(rates, dict):
                rate = rates.get(quote_currency.upper())
        if rate is None:
            return None
        return {
            "rate": str(rate),
            "base_currency": base_currency.upper(),
            "quote_currency": quote_currency.upper(),
            "as_of": str(payload.get("as_of") or _iso_now(None)),
            "provider": str(payload.get("provider") or "http_exchange_rate_provider"),
            "source_url": str(payload.get("source_url") or url),
            "stale": bool(payload.get("stale", False)),
        }


def default_exchange_rate_provider() -> ExchangeRateProvider:
    base_url = os.getenv("EXCHANGE_RATE_URL")
    if base_url:
        return HttpExchangeRateProvider(
            base_url=base_url,
            api_key=os.getenv("EXCHANGE_RATE_API_KEY"),
            timeout_s=float(os.getenv("EXCHANGE_RATE_TIMEOUT_S", "2")),
        )
    return StaticExchangeRateProvider.from_path()


def lookup_exchange_rate(
    base_currency: str,
    quote_currency: str,
    provider: ExchangeRateProvider | None = None,
    **_: object,
) -> ToolResult:
    base = str(base_currency or "").strip().upper()
    quote = str(quote_currency or "").strip().upper()
    if not base or not quote or base not in {"CNY", "USD"} or quote not in {"CNY", "USD"}:
        return _error("exchange_rate_not_found", "暂时没有可验证的汇率信息，请稍后再试。")
    try:
        value = (provider or default_exchange_rate_provider()).get_rate(base, quote)
    except Exception:
        return _error("exchange_rate_unavailable", "汇率服务暂时不可用，预算暂时无法换算。")
    if not value or value.get("rate") is None:
        return _error("exchange_rate_not_found", "暂时没有可验证的汇率信息，请稍后再试。")
    source_id = f"fx:{value['base_currency']}:{value['quote_currency']}:{value['as_of']}"
    return ToolResult(
        tool_name="exchange_rate_lookup",
        source_system="exchange_rate",
        status="ok",
        data=value,
        evidence=[Evidence(claim_type="exchange_rate", source_id=source_id, value=value, updated_at=value["as_of"])],
    )


def _pair(base_currency: str, quote_currency: str) -> str:
    return f"{base_currency.strip().upper()}/{quote_currency.strip().upper()}"


def _parse_datetime(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _is_stale(value: str, now: datetime | None, max_age_s: int) -> bool:
    as_of = _parse_datetime(value)
    if as_of is None:
        return True
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0.0, (current - as_of).total_seconds()) > max_age_s


def _iso_now(value: datetime | None) -> str:
    current = value or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.isoformat()


def _error(error_code: str, message: str) -> ToolResult:
    return ToolResult(
        tool_name="exchange_rate_lookup",
        source_system="exchange_rate",
        status="error",
        safe_user_message=message,
        error_code=error_code,
    )
