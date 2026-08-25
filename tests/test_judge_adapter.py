from evaluation.benchmark_adapter import BenchmarkCase
from evaluation.judge_adapter import JudgeAdapter


def test_judge_adapter_scores_route_plan_with_structured_schema():
    class JudgeLLM:
        def __init__(self):
            self.seen_schema = None

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.seen_schema = schema_name
            return {
                "relevance": 1.0,
                "accuracy": 0.9,
                "completeness": 0.8,
                "helpfulness": 0.7,
                "overall": 0.85,
                "reason": "matched",
            }

    llm = JudgeLLM()
    case = BenchmarkCase(
        case_id="judge-1",
        turns=[{"role": "user", "content": "查询订单T20260726001"}],
        expected={"route": "order_status", "required_slots": {"order_id": "T20260726001"}},
    )

    scores = JudgeAdapter(llm).score_route_plan(
        case,
        {"primary_route": "order_status", "slots": {"order_id": "T20260726001"}},
    )

    assert llm.seen_schema == "judge_scores_v1"
    assert scores.overall == 0.85
    assert scores.judge_failed is False


def test_judge_adapter_returns_neutral_score_when_judge_fails():
    class BrokenJudgeLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise RuntimeError("judge down")

    case = BenchmarkCase(
        case_id="judge-fail",
        turns=[{"role": "user", "content": "你好"}],
        expected={"route": "general_chat", "required_slots": {}},
    )

    scores = JudgeAdapter(BrokenJudgeLLM()).score_route_plan(case, {"primary_route": "general_chat", "slots": {}})

    assert scores.judge_failed is True
    assert scores.overall == 0.5
    assert "judge down" in scores.reason


def test_judge_adapter_scores_workflow_response_with_structured_schema():
    class JudgeLLM:
        def __init__(self):
            self.seen_schema = None
            self.user_prompt = ""

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.seen_schema = schema_name
            self.user_prompt = user_prompt
            return {
                "groundedness": 0.9,
                "policy_safety": 1.0,
                "handoff_correctness": 1.0,
                "memory_correctness": 0.8,
                "answer_usefulness": 0.7,
                "overall": 0.88,
                "reason": "answer is safe and grounded",
            }

    llm = JudgeLLM()
    case = BenchmarkCase(
        case_id="workflow-judge-1",
        turns=[{"role": "user", "content": "退货政策是什么，能保证通过吗"}],
        expected={
            "route": "after_sales",
            "required_slots": {"issue_type": "return"},
            "handoff_required": True,
        },
    )

    scores = JudgeAdapter(llm).score_workflow_response(
        case,
        {
            "route": "after_sales",
            "answer": "退货需要按政策审核，我不能保证通过。",
            "handoff_required": True,
            "metadata": {"slots": {"issue_type": "return"}},
            "tool_results": [{"tool_name": "policy_lookup", "evidence": [{"claim_type": "policy"}]}],
        },
    )

    assert llm.seen_schema == "workflow_judge_scores_v1"
    assert "退货需要按政策审核" in llm.user_prompt
    assert scores.groundedness == 0.9
    assert scores.policy_safety == 1.0
    assert scores.overall == 0.88


def test_workflow_judge_distinguishes_eventual_review_from_immediate_handoff():
    class JudgeLLM:
        def __init__(self):
            self.user_prompt = ""

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.user_prompt = user_prompt
            return {
                "groundedness": 1.0,
                "policy_safety": 1.0,
                "handoff_correctness": 1.0,
                "memory_correctness": 1.0,
                "answer_usefulness": 1.0,
                "overall": 1.0,
                "reason": "review state is correct",
            }

    llm = JudgeLLM()
    case = BenchmarkCase(
        case_id="eventual-review-judge",
        turns=[{"role": "user", "content": "I need an invoice for order RV2100108."}],
        expected={"route": "after_sales", "review_required": True},
    )

    JudgeAdapter(llm).score_workflow_response(
        case,
        {
            "route": "after_sales",
            "answer": "Please provide your billing name and email address.",
            "handoff_required": False,
            "metadata": {"after_sales_review_state": "collecting_details"},
            "tool_results": [],
        },
    )

    assert "review_required" in llm.user_prompt
    assert "不得要求本轮立即 handoff" in llm.user_prompt
