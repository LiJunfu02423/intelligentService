from __future__ import annotations

from api.schemas import Evidence, ToolResult
from mcp.repositories import JSONLCommerceRepository


def lookup_order_status(
    order_id: str,
    user_id: str,
    repository: JSONLCommerceRepository | None = None,
    **_: object,
) -> ToolResult:
    repo = repository or JSONLCommerceRepository()
    order = repo.get_order(order_id)
    if not order:
        return ToolResult(
            tool_name="order_status_lookup",
            source_system="order_service",
            status="not_found",
            safe_user_message="没有查到这个订单号，请确认订单号是否正确。",
        )
    if order["user_id"] != user_id:
        return ToolResult(
            tool_name="order_status_lookup",
            source_system="order_service",
            status="forbidden",
            safe_user_message="为了保护隐私，我只能查询当前账号的本人订单。",
            error_code="order_user_mismatch",
        )
    return ToolResult(
        tool_name="order_status_lookup",
        source_system="order_service",
        status="ok",
        data={"order_id": order_id, **order},
        evidence=[
            Evidence(claim_type="order_status", source_id=order_id, value=order, updated_at=order["updated_at"])
        ],
    )


def lookup_logistics(
    order_id: str,
    user_id: str,
    repository: JSONLCommerceRepository | None = None,
    **_: object,
) -> ToolResult:
    repo = repository or JSONLCommerceRepository()
    status = lookup_order_status(order_id=order_id, user_id=user_id, repository=repo)
    if status.status != "ok":
        return ToolResult(
            tool_name="logistics_lookup",
            source_system="logistics",
            status=status.status,
            safe_user_message=status.safe_user_message,
            error_code=status.error_code,
        )
    logistics = repo.get_logistics(order_id)
    if not logistics:
        return ToolResult(
            tool_name="logistics_lookup",
            source_system="logistics",
            status="not_found",
            safe_user_message="暂时没有查到物流轨迹，请稍后再试或转人工确认。",
        )
    return ToolResult(
        tool_name="logistics_lookup",
        source_system="logistics",
        status="ok",
        data={"order_id": order_id, **logistics},
        evidence=[
            Evidence(claim_type="logistics", source_id=order_id, value=logistics, updated_at=logistics["updated_at"])
        ],
    )
