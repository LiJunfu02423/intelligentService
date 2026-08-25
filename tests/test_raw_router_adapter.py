from core.llm_client import LLMClientError, LLMServiceUnavailable
from evaluation.benchmark_adapter import BenchmarkCase
from evaluation.judge_adapter import JudgeAdapter
from evaluation.raw_router_adapter import RawLLMRoutePlanAdapter, _classify_raw_error


def _case() -> BenchmarkCase:
    return BenchmarkCase(
        case_id="raw-1",
        turns=[{"role": "user", "content": "我是新手，预算1000元以内，推荐一支网球拍"}],
        expected={
            "route": "product_recommendation",
            "required_slots": {"category": "racket", "budget": "1000", "skill_level": "beginner"},
        },
    )


def test_raw_router_adapter_scores_llm_output_without_workflow_slot_repair():
    class PartialSlotLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket"},
                "slots_by_route": {"product_recommendation": {"category": "racket"}},
                "confidence": 0.82,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    report = RawLLMRoutePlanAdapter(llm=PartialSlotLLM()).run_cases([_case()])
    metrics = report["metrics"]

    assert metrics["raw_structured_json_valid_rate"] == 1.0
    assert metrics["raw_route_accuracy"] == 1.0
    assert metrics["raw_slot_f1"] < 1.0
    assert metrics["raw_missing_required_slot_rate"] == 2 / 3
    assert report["failure_examples"][0]["actual"]["slots"] == {"category": "racket"}
    assert report["failure_examples"][0]["actual"]["raw_payload"]["slots"] == {"category": "racket"}


def test_raw_router_adapter_reports_all_failure_case_ids_even_when_examples_are_limited():
    class BadSchemaLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {"primary_route": "unknown"}

    cases = [
        BenchmarkCase(
            case_id=f"raw-bad-{index}",
            turns=[{"role": "user", "content": "新手预算1000推荐网球拍"}],
            expected={"route": "product_recommendation", "required_slots": {"budget": "1000"}},
        )
        for index in range(21)
    ]

    report = RawLLMRoutePlanAdapter(llm=BadSchemaLLM()).run_cases(cases)

    assert report["failed_cases"] == 21
    assert len(report["failure_examples"]) == 20
    assert report["failure_case_ids"] == [f"raw-bad-{index}" for index in range(21)]


def test_raw_router_adapter_reports_slot_failure_diagnostics():
    class PartialSlotLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket"},
                "slots_by_route": {"product_recommendation": {"category": "racket"}},
                "confidence": 0.82,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    report = RawLLMRoutePlanAdapter(llm=PartialSlotLLM()).run_cases([_case()])
    metrics = report["metrics"]

    assert metrics["raw_empty_slots_rate"] == 0.0
    assert metrics["raw_slots_by_route_empty_rate"] == 0.0
    assert metrics["raw_missing_slot_counts"] == {"budget": 1, "skill_level": 1}
    assert metrics["raw_wrong_slot_counts"] == {}
    assert metrics["raw_slot_recall_by_slot"] == {
        "budget": 0.0,
        "category": 1.0,
        "skill_level": 0.0,
    }
    assert metrics["raw_slot_recall_by_route"] == {"product_recommendation": 0.3333}


def test_raw_router_adapter_reports_wrong_slot_values_and_empty_slots():
    class WrongSlotLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "shoes"},
                "slots_by_route": {},
                "confidence": 0.82,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    report = RawLLMRoutePlanAdapter(llm=WrongSlotLLM()).run_cases([_case()])
    metrics = report["metrics"]

    assert metrics["raw_empty_slots_rate"] == 0.0
    assert metrics["raw_slots_by_route_empty_rate"] == 1.0
    assert metrics["raw_missing_slot_counts"] == {"budget": 1, "skill_level": 1}
    assert metrics["raw_wrong_slot_counts"] == {"category": 1}
    assert metrics["raw_slot_recall_by_slot"]["category"] == 0.0


def test_raw_router_adapter_passes_provider_mode_and_user_fewshot_prompt():
    class SpyLLM:
        def __init__(self):
            self.calls = []

        def structured_json_variant(self, system_prompt, user_prompt, schema_name, timeout_s=30, provider_mode="auto"):
            self.calls.append(
                {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "schema_name": schema_name,
                    "provider_mode": provider_mode,
                }
            )
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket", "budget": "1000", "skill_level": "beginner"},
                "slots_by_route": {
                    "product_recommendation": {
                        "category": "racket",
                        "budget": "1000",
                        "skill_level": "beginner",
                    }
                },
                "confidence": 0.9,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise AssertionError("provider_mode != auto must call structured_json_variant")

    llm = SpyLLM()
    adapter = RawLLMRoutePlanAdapter(
        llm=llm,
        provider_mode="prompt_json",
        prompt_variant="user_fewshot",
    )

    report = adapter.run_cases([_case()])

    assert llm.calls[0]["provider_mode"] == "prompt_json"
    assert "示例" in llm.calls[0]["user_prompt"]
    assert "用户输入:" in llm.calls[0]["user_prompt"]
    assert report["metrics"]["raw_provider_mode"] == "prompt_json"
    assert report["metrics"]["raw_prompt_variant"] == "user_fewshot"


def test_raw_router_adapter_reports_schema_errors_without_fallback():
    class BadSchemaLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {"primary_route": "unknown"}

    report = RawLLMRoutePlanAdapter(llm=BadSchemaLLM()).run_cases([_case()])
    metrics = report["metrics"]

    assert metrics["raw_structured_json_valid_rate"] == 0.0
    assert metrics["raw_route_accuracy"] == 0.0
    assert metrics["raw_route_error_counts"] == {"llm_schema_invalid": 1}
    assert report["failed_cases"] == 1
    assert len(report["failure_examples"]) == 1
    assert report["failure_examples"][0]["actual"]["error_code"] == "llm_schema_invalid"


def test_raw_router_adapter_preserves_payload_unsupported_error_code():
    assert _classify_raw_error(LLMClientError("llm_payload_unsupported")) == "llm_payload_unsupported"


def test_raw_router_adapter_includes_judge_scores_when_enabled():
    class RouteLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket", "budget": "1000"},
                "slots_by_route": {},
                "confidence": 0.8,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    class JudgeLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "judge_scores_v1"
            return {
                "relevance": 0.9,
                "accuracy": 0.8,
                "completeness": 0.7,
                "helpfulness": 0.6,
                "overall": 0.75,
                "reason": "route ok, one slot missing",
            }

    report = RawLLMRoutePlanAdapter(llm=RouteLLM(), judge=JudgeAdapter(JudgeLLM())).run_cases([_case()])
    metrics = report["metrics"]

    assert metrics["judge_overall_avg"] == 0.75
    assert metrics["judge_failed_rate"] == 0.0
    assert report["judge_examples"][0]["scores"]["accuracy"] == 0.8


def test_raw_router_adapter_reports_judge_failed_case_ids():
    class RouteLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket", "budget": "1000", "skill_level": "beginner"},
                "slots_by_route": {},
                "confidence": 0.8,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    class BrokenJudgeLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise RuntimeError("judge down")

    report = RawLLMRoutePlanAdapter(llm=RouteLLM(), judge=JudgeAdapter(BrokenJudgeLLM())).run_cases([_case()])

    assert report["metrics"]["judge_failed_rate"] == 1.0
    assert report["judge_failed_case_ids"] == ["raw-1"]


def test_raw_router_adapter_retries_transient_llm_errors():
    class FlakyLLM:
        def __init__(self):
            self.calls = 0
            self.resets = 0

        def reset_circuit_breaker(self):
            self.resets += 1

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.calls += 1
            if self.calls == 1:
                raise LLMClientError("llm_http_error")
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket", "budget": "1000", "skill_level": "beginner"},
                "slots_by_route": {
                    "product_recommendation": {
                        "category": "racket",
                        "budget": "1000",
                        "skill_level": "beginner",
                    }
                },
                "confidence": 0.9,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    llm = FlakyLLM()
    report = RawLLMRoutePlanAdapter(llm=llm, retry_attempts=2).run_cases([_case()])

    assert llm.calls == 2
    assert llm.resets == 1
    assert report["failed_cases"] == 0
    assert report["metrics"]["raw_retry_count"] == 1
    assert report["metrics"]["raw_retry_error_counts"] == {"llm_http_error": 1}


def test_raw_router_adapter_does_not_retry_schema_errors():
    class BadSchemaLLM:
        def __init__(self):
            self.calls = 0

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.calls += 1
            return {"primary_route": "unknown"}

    llm = BadSchemaLLM()
    report = RawLLMRoutePlanAdapter(llm=llm, retry_attempts=3).run_cases([_case()])

    assert llm.calls == 1
    assert report["metrics"]["raw_route_error_counts"] == {"llm_schema_invalid": 1}
    assert report["metrics"]["raw_retry_count"] == 0


def test_raw_router_adapter_applies_case_delay_between_cases_and_resets_per_case(monkeypatch):
    sleeps = []

    class StableLLM:
        def __init__(self):
            self.resets = 0

        def reset_circuit_breaker(self):
            self.resets += 1

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            return {
                "primary_route": "product_recommendation",
                "candidate_routes": ["product_recommendation"],
                "slots": {"category": "racket", "budget": "1000", "skill_level": "beginner"},
                "slots_by_route": {
                    "product_recommendation": {
                        "category": "racket",
                        "budget": "1000",
                        "skill_level": "beginner",
                    }
                },
                "confidence": 0.9,
                "urgency": "normal",
                "mixed_intent": False,
                "handoff_reason": None,
                "clarification": None,
            }

    monkeypatch.setattr("evaluation.raw_router_adapter.time.sleep", lambda seconds: sleeps.append(seconds))
    llm = StableLLM()
    report = RawLLMRoutePlanAdapter(
        llm=llm,
        case_delay_s=0.25,
        reset_circuit_per_case=True,
    ).run_cases([_case(), _case()])

    assert sleeps == [0.25]
    assert llm.resets == 2
    assert report["metrics"]["raw_case_delay_s"] == 0.25
    assert report["metrics"]["raw_reset_circuit_per_case"] is True


def test_raw_router_adapter_separates_llm_503_from_schema_quality_failure():
    class DownLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            raise LLMServiceUnavailable("llm_http_error", trace_id="raw-trace-503")

    report = RawLLMRoutePlanAdapter(llm=DownLLM()).run_cases([_case()])

    assert report["service_unavailable_case_ids"] == ["raw-1"]
    assert report["metrics"]["service_unavailable_rate"] == 1.0
    assert report["metrics"]["quality_evaluable_cases"] == 0
    assert report["metrics"]["raw_structured_json_valid_rate"] is None
    assert report["metrics"]["raw_route_accuracy"] is None
    assert report["judge_failed_case_ids"] == []
    assert report["error_examples"] == [
        {
            "case_id": "raw-1",
            "http_status": 503,
            "failure_layer": "llm",
            "error_code": "llm_http_error",
            "trace_id": "raw-trace-503",
        }
    ]
