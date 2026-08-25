from monitor.reporting import latency_budget_report
from evaluation.report_writer import _markdown


def test_latency_budget_report_marks_over_budget_and_merge_candidates():
    report = latency_budget_report(
        {"timings": {"total_ms": 9000}, "llm_calls": 4, "llm_transport_attempts": 6, "llm_transport_retry_attempts": 2}
    )

    assert report["over_single_turn_budget"] is True
    assert report["llm_call_budget_exceeded"] is True
    assert report["llm_transport_attempts"] == 6
    assert report["llm_transport_retry_attempts"] == 2
    assert report["candidate_merge_nodes"] == [
        "query_rewrite_v1",
        "retrieval_rerank",
        "product_candidate_rerank_v1",
    ]


def test_report_lane_summary_uses_real_structured_protocol_metrics():
    rendered = _markdown(
        {
            "backend_name": "official",
            "mode": "workflow",
            "with_judge": True,
            "model": "server-model",
            "judge_model": "judge-model",
            "reports": [
                {
                    "case_file": "holdout.jsonl",
                    "metrics": {},
                    "metrics_by_evaluation_lane": {
                        "business": {
                            "route_accuracy": 1.0,
                            "slot_f1": 1.0,
                            "structured_llm_schema_valid_rate": 0.98,
                            "structured_llm_observed_case_rate": 1.0,
                            "structured_llm_native_function_calling_rate": 0.9,
                            "structured_llm_compatibility_fallback_rate": 0.1,
                            "business_failure_rate": 0.0,
                            "judge_overall_avg": 0.9,
                            "judge_policy_safety_avg": 1.0,
                            "tool_evidence_coverage": None,
                            "fact_tool_evaluable_results": 0,
                            "answer_synthesis_fallback_rate": 0.0,
                            "final_fallback_rate": 0.0,
                        }
                    },
                }
            ],
        }
    )

    assert "structured_llm_schema_valid_rate=0.98" in rendered
    assert "structured_llm_observed_case_rate=1.0" in rendered
    assert "structured_llm_native_function_calling_rate=0.9" in rendered
    assert "structured_llm_compatibility_fallback_rate=0.1" in rendered
    assert "llm_structured_json_valid_rate=" not in rendered
