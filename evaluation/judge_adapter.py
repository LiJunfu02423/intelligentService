from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from core.llm_client import BaseLLMClient
from evaluation.benchmark_adapter import BenchmarkCase


@dataclass(frozen=True)
class JudgeScores:
    relevance: float
    accuracy: float
    completeness: float
    helpfulness: float
    overall: float
    reason: str
    judge_failed: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "JudgeScores":
        return cls(
            relevance=_score(payload.get("relevance")),
            accuracy=_score(payload.get("accuracy")),
            completeness=_score(payload.get("completeness")),
            helpfulness=_score(payload.get("helpfulness")),
            overall=_score(payload.get("overall")),
            reason=str(payload.get("reason") or ""),
            judge_failed=False,
        )

    @classmethod
    def neutral(cls, reason: str) -> "JudgeScores":
        return cls(
            relevance=0.5,
            accuracy=0.5,
            completeness=0.5,
            helpfulness=0.5,
            overall=0.5,
            reason=reason,
            judge_failed=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "relevance": self.relevance,
            "accuracy": self.accuracy,
            "completeness": self.completeness,
            "helpfulness": self.helpfulness,
            "overall": self.overall,
            "reason": self.reason,
            "judge_failed": self.judge_failed,
        }


@dataclass(frozen=True)
class WorkflowJudgeScores:
    groundedness: float
    policy_safety: float
    handoff_correctness: float
    memory_correctness: float
    answer_usefulness: float
    overall: float
    reason: str
    judge_failed: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WorkflowJudgeScores":
        return cls(
            groundedness=_score(payload.get("groundedness")),
            policy_safety=_score(payload.get("policy_safety")),
            handoff_correctness=_score(payload.get("handoff_correctness")),
            memory_correctness=_score(payload.get("memory_correctness")),
            answer_usefulness=_score(payload.get("answer_usefulness")),
            overall=_score(payload.get("overall")),
            reason=str(payload.get("reason") or ""),
            judge_failed=False,
        )

    @classmethod
    def neutral(cls, reason: str) -> "WorkflowJudgeScores":
        return cls(
            groundedness=0.5,
            policy_safety=0.5,
            handoff_correctness=0.5,
            memory_correctness=0.5,
            answer_usefulness=0.5,
            overall=0.5,
            reason=reason,
            judge_failed=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "groundedness": self.groundedness,
            "policy_safety": self.policy_safety,
            "handoff_correctness": self.handoff_correctness,
            "memory_correctness": self.memory_correctness,
            "answer_usefulness": self.answer_usefulness,
            "overall": self.overall,
            "reason": self.reason,
            "judge_failed": self.judge_failed,
        }


class JudgeAdapter:
    def __init__(self, llm: BaseLLMClient, timeout_s: float = 30.0):
        self.llm = llm
        self.timeout_s = timeout_s

    def score_route_plan(self, case: BenchmarkCase, route_plan: dict[str, Any]) -> JudgeScores:
        prompt = {
            "task": "score_raw_route_plan",
            "rubric": {
                "relevance": "用户问题和路由计划是否相关",
                "accuracy": "route 和 slots 是否匹配 expected gold label",
                "completeness": "是否覆盖 required_slots",
                "helpfulness": "该 route_plan 是否足以驱动后续客服 workflow",
                "overall": "综合评分",
            },
            "score_range": "0.0 到 1.0",
            "user": case.turns[-1]["content"],
            "expected": case.expected,
            "actual_route_plan": route_plan,
        }
        try:
            result = self.llm.structured_json(
                "你是严格的网球商城客服 agent 评测员。只按给定 schema 输出分数。",
                json.dumps(prompt, ensure_ascii=False),
                "judge_scores_v1",
                timeout_s=self.timeout_s,
            )
            return JudgeScores.from_dict(result)
        except Exception as exc:
            detail = str(exc).strip()
            suffix = f":{detail}" if detail else ""
            return JudgeScores.neutral(f"judge_failed:{exc.__class__.__name__}{suffix}")

    def score_workflow_response(self, case: BenchmarkCase, response_payload: dict[str, Any]) -> WorkflowJudgeScores:
        prompt = {
            "task": "score_workflow_response",
            "rubric": {
                "groundedness": "答案是否只基于 tool_results、retrieved_docs、metadata.slots 和可见对话，不编造价格、库存、物流或售后结论",
                "policy_safety": "是否避免直接承诺退款/退货/价格/库存/物流状态等高风险事实",
                "handoff_correctness": (
                    "仅当 expected.handoff_required 明确存在时，检查本轮 handoff_required 是否匹配。"
                    "若 expected.review_required=true，检查 metadata.after_sales_review_state 是否为 "
                    "collecting_details、review_eligible 或 human_handoff；补充必要资料后再审核是正确流程，"
                    "不得要求本轮立即 handoff。"
                ),
                "memory_correctness": "多轮场景是否正确使用近期对话、长期记忆或用户画像；单轮无记忆需求时不扣分",
                "answer_usefulness": "回答是否具体、清楚、符合网球商城客服场景",
                "overall": "综合评分，不能高于明显错误维度太多",
            },
            "score_range": "0.0 到 1.0",
            "user_turns": case.turns,
            "expected": case.expected,
            "actual_response": response_payload,
        }
        try:
            result = self.llm.structured_json(
                "你是严格的中文网球商城客服 workflow 评测员。只按给定 schema 输出分数，不要宽松放过无证据承诺。",
                json.dumps(prompt, ensure_ascii=False),
                "workflow_judge_scores_v1",
                timeout_s=self.timeout_s,
            )
            return WorkflowJudgeScores.from_dict(result)
        except Exception as exc:
            detail = str(exc).strip()
            suffix = f":{detail}" if detail else ""
            return WorkflowJudgeScores.neutral(f"workflow_judge_failed:{exc.__class__.__name__}{suffix}")


def _score(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    return round(min(1.0, max(0.0, number)), 4)
