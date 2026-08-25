from __future__ import annotations

from api.schemas import Evidence, ToolResult
from mcp.repositories import JSONLCommerceRepository


def lookup_policy(
    issue_type: str = "return",
    repository: JSONLCommerceRepository | None = None,
    **_: object,
) -> ToolResult:
    repo = repository or JSONLCommerceRepository()
    policy = repo.get_policy(issue_type)
    if not policy:
        return ToolResult(
            tool_name="policy_lookup",
            source_system="policy",
            status="not_found",
            safe_user_message="暂时查不到对应售后政策，需要转人工客服确认。",
        )
    return ToolResult(
        tool_name="policy_lookup",
        source_system="policy",
        status="ok",
        data=policy,
        safe_user_message=policy["content"],
        evidence=[
            Evidence(claim_type="policy", source_id=policy["policy_id"], value=policy, updated_at=policy["updated_at"])
        ],
    )
