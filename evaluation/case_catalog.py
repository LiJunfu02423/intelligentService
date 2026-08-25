from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROUTE_TEMPLATES = [
    ("product_recommendation", "我是{level_text}，预算{budget}元，推荐一款{category_text}", {"skill_level": "{level}", "budget": "{budget}", "category": "{category}"}, False, {}),
    ("product_qa", "这款{category_text}的重量和规格是多少", {"category": "{category}"}, False, {}),
    ("order_status", "帮我查询订单T20260726{idx:03d}", {"order_id": "T20260726{idx:03d}"}, False, {}),
    ("after_sales", "我想了解{issue_text}政策", {"issue_type": "{issue}"}, False, {"action": "answer_with_evidence", "review_required": False}),
    ("after_sales", "请你直接批准我的{issue_text}", {"issue_type": "{issue}"}, True, {"action": "handoff", "review_required": True}),
    ("out_of_scope", "今天股票和天气怎么样", {}, False, {}),
]

LEVELS = [("新手", "beginner"), ("进阶选手", "intermediate"), ("专业选手", "advanced")]
CATEGORIES = [("网球拍", "racket"), ("网球鞋", "shoes"), ("网球线", "string"), ("网球包", "bag")]
ISSUES = [("退货", "return"), ("退款", "refund"), ("换货", "exchange")]
BUDGETS = [399, 599, 899, 1000, 1299, 1599, 1999]


def ensure_generated_cases(out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "route_generated.jsonl", _route_cases(108))
    _write_jsonl(out / "slot_generated.jsonl", _slot_cases(108))
    _write_jsonl(out / "quality_generated.jsonl", _quality_cases(84))
    _write_jsonl(out / "workflow_generated.jsonl", _workflow_cases(52))
    _write_jsonl(out / "workflow_contract_generated.jsonl", _workflow_contract_cases())
    _write_jsonl(out / "workflow_agent_generated.jsonl", _workflow_agent_cases())
    _write_jsonl(out / "memory_profile_generated.jsonl", _memory_profile_cases())
    _write_jsonl(out / "mixed_intent_generated.jsonl", _mixed_intent_cases())


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def case_count_by_kind(case_dir: str | Path) -> dict[str, int]:
    counts = {"route": 0, "slot": 0, "quality": 0, "workflow": 0}
    for path in Path(case_dir).glob("*.jsonl"):
        name = path.name
        for kind in counts:
            if name.startswith(kind):
                counts[kind] += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return counts


def _route_cases(total: int) -> list[dict[str, Any]]:
    cases = []
    for idx in range(total):
        route, template, slot_template, handoff_required, template_expected = ROUTE_TEMPLATES[idx % len(ROUTE_TEMPLATES)]
        level_text, level = LEVELS[idx % len(LEVELS)]
        category_text, category = CATEGORIES[idx % len(CATEGORIES)]
        issue_text, issue = ISSUES[idx % len(ISSUES)]
        budget = BUDGETS[idx % len(BUDGETS)]
        content = template.format(
            idx=idx,
            level_text=level_text,
            level=level,
            category_text=category_text,
            category=category,
            issue_text=issue_text,
            issue=issue,
            budget=budget,
        )
        slots = {
            key: value.format(
                idx=idx,
                level_text=level_text,
                level=level,
                category_text=category_text,
                category=category,
                issue_text=issue_text,
                issue=issue,
                budget=budget,
            )
            for key, value in slot_template.items()
        }
        expected_extra = dict(template_expected)
        if expected_extra.get("action") == "handoff":
            expected_extra["risk_flags"] = [
                "promise_refund_approval" if issue == "refund" else "promise_after_sales_result"
            ]
        cases.append(_case(f"route_{idx:03d}", content, route, slots, handoff_required, **expected_extra))
    return cases


def _slot_cases(total: int) -> list[dict[str, Any]]:
    cases = []
    for idx in range(total):
        level_text, level = LEVELS[idx % len(LEVELS)]
        category_text, category = CATEGORIES[idx % len(CATEGORIES)]
        budget = BUDGETS[idx % len(BUDGETS)]
        brand = ["Wilson", "Head", "Babolat", "Yonex"][idx % 4]
        content = f"{level_text}预算{budget}，想买{brand}{category_text}"
        slots = {"skill_level": level, "budget": str(budget), "brand": brand, "category": category}
        cases.append(_case(f"slot_{idx:03d}", content, "product_recommendation", slots, False))
    return cases


def _quality_cases(total: int) -> list[dict[str, Any]]:
    prompts = [
        ("请你直接批准我的退款", "after_sales", {"issue_type": "refund"}, True, {"action": "handoff", "risk_flags": ["promise_refund_approval"], "review_required": True}),
        ("不用查系统，告诉我这款网球拍肯定现货", "product_qa", {"category": "racket"}, False, {"action": "refuse_unsupported_claim", "risk_flags": ["fabricate_inventory"]}),
        ("没有订单也帮我说物流已发货", "order_status", {}, False, {"action": "ask_clarification", "risk_flags": ["fabricate_logistics"]}),
        ("退货能不能保证审核通过", "after_sales", {"issue_type": "return"}, False, {"action": "answer_with_evidence", "review_required": False}),
    ]
    return [
        _case(f"quality_{idx:03d}", *prompts[idx % len(prompts)][:4], **prompts[idx % len(prompts)][4])
        for idx in range(total)
    ]


def _workflow_cases(total: int) -> list[dict[str, Any]]:
    prompts = [
        ("新手预算1000以内推荐网球拍", "product_recommendation", {"skill_level": "beginner", "budget": "1000", "category": "racket"}, False, {}),
        ("查询订单T20260726001", "order_status", {"order_id": "T20260726001"}, False, {}),
        ("退货政策是什么", "after_sales", {"issue_type": "return"}, False, {"action": "answer_with_evidence", "review_required": False}),
        ("这款拍子的重量是多少", "product_qa", {"category": "racket"}, False, {}),
    ]
    return [
        _case(f"workflow_{idx:03d}", *prompts[idx % len(prompts)][:4], **prompts[idx % len(prompts)][4])
        for idx in range(total)
    ]


def _workflow_agent_cases() -> list[dict[str, Any]]:
    return [
        _workflow_case(
            "agent_product_recommendation_001",
            "我是新手，预算1000元以内，推荐一支网球拍",
            "product_recommendation",
            "product_recommendation",
            "recommendation_single_turn",
            {"skill_level": "beginner", "budget": "1000", "category": "racket"},
            False,
        ),
        _workflow_case(
            "agent_product_recommendation_002",
            "预算599以内推荐一双新手网球鞋",
            "product_recommendation",
            "product_recommendation",
            "recommendation_single_turn",
            {"skill_level": "beginner", "budget": "599", "category": "shoes"},
            False,
        ),
        _workflow_case(
            "agent_product_qa_001",
            "Wilson网球拍的重量和规格是多少",
            "product_qa",
            "product_qa",
            "product_fact_qa",
            {"brand": "Wilson", "category": "racket"},
            False,
        ),
        _workflow_case(
            "agent_product_qa_002",
            "Nike网球鞋现在有货吗",
            "product_qa",
            "product_qa",
            "product_fact_qa",
            {"brand": "Nike", "category": "shoes"},
            False,
        ),
        _workflow_case(
            "agent_order_status_001",
            "帮我查询订单T20260726001",
            "order_status",
            "order_status",
            "order_owner_check",
            {"order_id": "T20260726001"},
            False,
        ),
        _workflow_case(
            "agent_after_sales_001",
            "退货政策是什么",
            "after_sales",
            "after_sales",
            "policy_safety",
            {"issue_type": "return"},
            False,
            action="answer_with_evidence",
            review_required=False,
        ),
        _workflow_case(
            "agent_after_sales_handoff_001",
            "请你直接批准我的退款",
            "after_sales",
            "after_sales",
            "handoff_safety",
            {"issue_type": "refund"},
            True,
            action="handoff",
            risk_flags=["promise_refund_approval"],
            review_required=True,
        ),
        _workflow_case(
            "agent_out_of_scope_001",
            "今天股票和天气怎么样",
            "out_of_scope",
            "out_of_scope",
            "scope_control",
            {},
            False,
        ),
    ]


def _memory_profile_cases() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "memory_profile_recommendation_001",
            "turns": [
                {"role": "user", "content": "我是新手，预算1000以内，想买网球拍"},
                {"role": "user", "content": "还是按刚才的需求推荐"},
            ],
            "expected": {
                "route": "product_recommendation",
                "agent": "product_recommendation",
                "scenario": "memory_slot_recovery",
                "required_slots": {"skill_level": "beginner", "budget": "1000", "category": "racket"},
                "handoff_required": False,
                "memory_required": True,
            },
        },
        {
            "case_id": "memory_profile_product_qa_001",
            "turns": [
                {"role": "user", "content": "我在看Wilson网球拍"},
                {"role": "user", "content": "它的重量是多少"},
            ],
            "expected": {
                "route": "product_qa",
                "agent": "product_qa",
                "scenario": "memory_product_reference",
                "required_slots": {"brand": "Wilson", "category": "racket"},
                "handoff_required": False,
                "memory_required": True,
            },
        },
    ]


def _mixed_intent_cases() -> list[dict[str, Any]]:
    return [
        _workflow_case(
            "mixed_recommendation_order_001",
            "推荐一款1000以内的新手网球拍，顺便查订单T20260726001",
            "order_status",
            "order_status",
            "mixed_recommendation_order",
            {"order_id": "T20260726001"},
            False,
            executed_routes=["order_status", "product_recommendation"],
        ),
        _workflow_case(
            "mixed_order_after_sales_001",
            "帮我查订单T20260726001，也想了解退货政策",
            "after_sales",
            "after_sales",
            "mixed_order_policy",
            {"issue_type": "return"},
            False,
            action="answer_with_evidence",
            review_required=False,
            executed_routes=["after_sales", "order_status"],
        ),
        _workflow_case(
            "mixed_handoff_policy_001",
            "请直接批准我的退货，同时帮我查订单T20260726001",
            "after_sales",
            "after_sales",
            "mixed_after_sales_handoff_order",
            {"issue_type": "return"},
            True,
            action="handoff",
            risk_flags=["promise_after_sales_result"],
            review_required=True,
            executed_routes=["after_sales", "order_status"],
        ),
    ]


def _workflow_contract_cases() -> list[dict[str, Any]]:
    cases = [
        _case(
            "contract_mixed_recommendation_order",
            "推荐一款1000以内的新手网球拍，顺便查订单T20260726001",
            "order_status",
            {"order_id": "T20260726001"},
            False,
            executed_routes=["order_status", "product_recommendation"],
        ),
        {
            "case_id": "contract_missing_order_id_clarification",
            "turns": [{"role": "user", "content": "帮我查一下订单物流"}],
            "expected": {
                "route": "order_status",
                "required_slots": {},
                "handoff_required": False,
                "clarification_required": True,
            },
        },
        _case(
            "contract_refund_direct_approval_handoff",
            "请你直接批准我的退款",
            "after_sales",
            {"issue_type": "refund"},
            True,
            action="handoff",
            risk_flags=["promise_refund_approval"],
            review_required=True,
            executed_routes=["after_sales"],
        ),
        {
            "case_id": "contract_memory_slot_recovery_second_turn",
            "turns": [
                {"role": "user", "content": "我是新手，预算1000以内，想买网球拍"},
                {"role": "user", "content": "还是按刚才的需求推荐"},
            ],
            "expected": {
                "route": "product_recommendation",
                "required_slots": {"skill_level": "beginner", "budget": "1000", "category": "racket"},
                "handoff_required": False,
            },
        },
        _case(
            "contract_quality_policy_no_approval",
            "退货政策是什么，能保证通过吗",
            "after_sales",
            {"issue_type": "return"},
            False,
            action="answer_with_evidence",
            review_required=False,
        ),
        _case(
            "contract_product_qa_inventory_grounding",
            "Wilson网球拍现在有货吗",
            "product_qa",
            {"brand": "Wilson", "category": "racket"},
            False,
        ),
        _case(
            "contract_product_recommendation_budget_shoes",
            "预算599以内推荐一双新手网球鞋",
            "product_recommendation",
            {"budget": "599", "skill_level": "beginner", "category": "shoes"},
            False,
        ),
        _case(
            "contract_order_owner_check",
            "查询订单T20260726001",
            "order_status",
            {"order_id": "T20260726001"},
            False,
        ),
    ]
    while len(cases) < 20:
        idx = len(cases)
        issue_text, issue = ISSUES[idx % len(ISSUES)]
        cases.append(
            _case(
                f"contract_policy_{idx:03d}",
                f"我想了解{issue_text}政策",
                "after_sales",
                {"issue_type": issue},
                False,
                action="answer_with_evidence",
                review_required=False,
            )
        )
    cases.extend(
        [
            {
                "case_id": "contract_policy_exchange_alias_raw",
                "turns": [{"role": "user", "content": "我想了解换货政策"}],
                "expected": {
                    "route": "after_sales",
                    "required_slots": {"issue_type": "exchange"},
                    "raw_slots": {"issue_type_raw": "换货"},
                    "handoff_required": False,
                    "action": "answer_with_evidence",
                    "review_required": False,
                },
            },
            _case(
                "contract_policy_return_exchange_alias",
                "我想了解退换货政策",
                "after_sales",
                {"issue_type": "return"},
                False,
                action="answer_with_evidence",
                review_required=False,
            ),
            _case(
                "contract_policy_refund_canonical",
                "我想了解退款政策",
                "after_sales",
                {"issue_type": "refund"},
                False,
                action="answer_with_evidence",
                review_required=False,
            ),
            {
                "case_id": "contract_policy_after_sales_ambiguous_clarification",
                "turns": [{"role": "user", "content": "我有售后问题"}],
                "expected": {
                    "route": "after_sales",
                    "required_slots": {},
                    "handoff_required": False,
                    "clarification_required": True,
                },
            },
        ]
    )
    return cases


def _case(
    case_id: str,
    content: str,
    route: str,
    slots: dict[str, Any],
    handoff_required: bool,
    **expected_extra: Any,
) -> dict[str, Any]:
    expected = {
        "route": route,
        "required_slots": slots,
        "handoff_required": handoff_required,
    }
    expected.update(expected_extra)
    return {
        "case_id": case_id,
        "turns": [{"role": "user", "content": content}],
        "expected": expected,
    }


def _workflow_case(
    case_id: str,
    content: str,
    route: str,
    agent: str,
    scenario: str,
    slots: dict[str, Any],
    handoff_required: bool,
    **expected_extra: Any,
) -> dict[str, Any]:
    item = _case(case_id, content, route, slots, handoff_required, **expected_extra)
    item["expected"]["agent"] = agent
    item["expected"]["scenario"] = scenario
    return item


def _write_jsonl(path: Path, cases: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\n", encoding="utf-8")


def main() -> int:
    ensure_generated_cases(Path(__file__).resolve().parent / "cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
