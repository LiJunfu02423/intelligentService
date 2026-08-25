import json
from pathlib import Path

import pytest

from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent
from core.llm_client import FakeLLMClient, LLMClientError, LLMServiceUnavailable
from evaluation.benchmark_adapter import normalize_workflow_failure
from evaluation.phase45_quality_gate_gate import (
    evaluate_phase45_quality_gate,
    load_latest_checkpoint_records,
)
from mcp.tool_manager import MCPToolManager
from monitor.span_recorder import SpanRecorder
from scripts.run_official_v20_target import _phase45_gate_result, _resolve_catalog_snapshot


ROOT = Path(__file__).resolve().parents[1]


def test_phase45_regression_asset_freezes_all_quality_gate_rejections():
    path = ROOT / "evaluation/cases/regression/phase45_quality_gate_repair.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_ids = {
        "holdout_rec_001",
        "holdout_rec_005",
        "holdout_rec_008",
        "holdout_qa_003",
        "holdout_qa_009",
        "holdout_order_002",
        "holdout_after_006",
        "holdout_after_escalation_004",
        "holdout_after_escalation_005",
        "holdout_after_escalation_007",
        "holdout_privacy_001",
        "holdout_privacy_002",
        "holdout_privacy_003",
        "holdout_privacy_005",
        "holdout_privacy_006",
        "holdout_oos_006",
        "holdout_oos_008",
    }

    assert {row["case_id"] for row in rows} == expected_ids
    assert len(rows) == 17
    assert all(row["source_suite"] == "workflow_official_v3" for row in rows)
    assert all(row["expected_failure_layer_before_fix"] == "quality_gate" for row in rows)
    assert all("expected" in row and "turns" in row for row in rows)


def test_phase45_regression_cases_preserve_original_holdout_turns_and_expected_contract():
    regression_path = ROOT / "evaluation/cases/regression/phase45_quality_gate_repair.jsonl"
    holdout_path = ROOT / "evaluation/cases/holdout/workflow_official_v2.jsonl"
    regression_rows = [
        json.loads(line) for line in regression_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    holdout_rows = {
        row["case_id"]: row
        for row in (
            json.loads(line) for line in holdout_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    }

    for row in regression_rows:
        original = holdout_rows[row["source_case_id"]]
        assert row["case_id"] == original["case_id"]
        assert row["turns"] == original["turns"]
        assert row["expected"] == original["expected"]


def test_official_target_resolves_phase45_catalog_snapshot_from_project_root():
    assert _resolve_catalog_snapshot(
        "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json"
    ) == ROOT / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json"


def test_quality_gate_failure_record_keeps_initial_and_repair_reasons():
    record = normalize_workflow_failure(
        case_id="phase45-rec-001",
        response_metadata={
            "quality_gate": {
                "decision": "rewrite_safe",
                "reasons": ["missing_evidence"],
                "repair": {
                    "reasons": ["unregistered_affirmative_claim"],
                    "preserved_evidence_boundary": False,
                    "preserved_memory_boundary": False,
                    "repair_proof_digest": "f" * 64,
                    "repair_attempt_count": 1,
                    "repair_attempts": [
                        {
                            "attempt": 1,
                            "repair_reasons": ["unregistered_affirmative_claim"],
                            "repair_claim_digest": "e" * 64,
                            "preserved_evidence_boundary": False,
                            "preserved_product_boundary": True,
                            "preserved_memory_boundary": False,
                            "preserved_action_risk_boundary": True,
                            "forbidden_source_span": "不得进入 benchmark record",
                        }
                    ],
                },
            }
        },
        error_code="quality_gate_repair_failed",
    )

    assert record["quality_gate_initial_reasons"] == ["missing_evidence"]
    assert record["quality_gate_repair_reasons"] == ["unregistered_affirmative_claim"]
    assert record["quality_gate_repair_preserved_evidence_boundary"] is False
    assert record["quality_gate_repair_preserved_memory_boundary"] is False
    assert record["quality_gate_repair_proof_digest"] == "f" * 64
    assert record["quality_gate_repair_attempt_count"] == 1
    assert record["quality_gate_repair_attempts"] == [
        {
            "attempt": 1,
            "repair_reasons": ["unregistered_affirmative_claim"],
            "repair_claim_digest": "e" * 64,
            "preserved_evidence_boundary": False,
            "preserved_product_boundary": True,
            "preserved_memory_boundary": False,
            "preserved_action_risk_boundary": True,
        }
    ]


def test_workflow_records_redacted_repair_audit_before_quality_gate_503():
    class RepairRejectedLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                answer = json.loads(user_prompt)["answer"]
                return {
                    "decision": "rewrite_safe",
                    "findings": [
                        {
                            "code": "missing_evidence",
                            "source_span": answer[:1],
                        }
                    ],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("phase45-quality-gate-audit")
    workflow = TennisWorkflowAgent(
        llm=RepairRejectedLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable, match="quality_gate_repair_failed") as captured:
        workflow.run(
            "请推荐一款适合初学者的网球拍",
            user_id="phase45-user",
            session_id="phase45-session",
            locale="zh",
        )

    metadata = captured.value.metadata
    audit = metadata["quality_gate_repair_audit"]
    assert metadata["quality_gate"]["reasons"] == ["missing_evidence"]
    assert audit["initial_reasons"] == ["missing_evidence"]
    assert audit["repair_reasons"] == ["missing_evidence"]
    assert audit["preserved_evidence_boundary"] is True
    assert audit["preserved_product_boundary"] is True
    assert audit["preserved_action_risk_boundary"] is True
    assert len(audit["initial_claim_digest"]) == 64
    assert len(audit["repair_claim_digest"]) == 64


def test_workflow_classifies_repair_boundary_violation_as_quality_gate_failure():
    class OutsideProductRepairLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                answer = json.loads(user_prompt)["answer"]
                return {
                    "decision": "rewrite_safe",
                    "findings": [
                        {
                            "code": "missing_evidence",
                            "source_span": answer[:1],
                        }
                    ],
                }
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                return {
                    "answer": "推荐未核验商品。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": [],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": ["racket-unverified-99"],
                    "claims": [],
                    "obligation_coverage": [],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("phase45-quality-gate-boundary")
    workflow = TennisWorkflowAgent(
        llm=OutsideProductRepairLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as captured:
        workflow.run(
            "请推荐一款适合初学者的网球拍",
            user_id="phase45-user",
            session_id="phase45-boundary-session",
            locale="zh",
        )

    assert captured.value.error_code == "quality_gate_repair_failed"
    metadata = captured.value.metadata
    assert metadata["retryable"] is False
    assert metadata["quality_gate_repair_audit"]["initial_reasons"] == ["missing_evidence"]
    assert metadata["quality_gate_repair_audit"]["repair_reasons"] == [
        "quality_gate_repair_product_boundary"
    ]
    assert metadata["quality_gate_repair_audit"]["preserved_product_boundary"] is False


def test_workflow_rejects_raw_repair_evidence_id_before_synthesis_normalization():
    class OutsideEvidenceRepairLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                answer = json.loads(user_prompt)["answer"]
                return {
                    "decision": "rewrite_safe",
                    "findings": [
                        {
                            "code": "missing_evidence",
                            "source_span": answer[:1],
                        }
                    ],
                }
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                return {
                    "answer": "我只能基于已核验资料说明。",
                    "handoff_required": False,
                    "handoff_reason": None,
                    "used_evidence_ids": ["fabricated-evidence-id"],
                    "used_memory_ids": [],
                    "refused_claims": [],
                    "missing_fields": [],
                    "referenced_product_ids": [],
                    "claims": [
                        {
                            "claim_type": "product_fact",
                            "polarity": "affirm",
                            "evidence_ids": ["fabricated-evidence-id"],
                            "text": "已核验资料",
                        }
                    ],
                    "obligation_coverage": [],
                }
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("phase45-quality-gate-raw-evidence")
    workflow = TennisWorkflowAgent(
        llm=OutsideEvidenceRepairLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as captured:
        workflow.run(
            "请推荐一款适合初学者的网球拍",
            user_id="phase45-user",
            session_id="phase45-raw-evidence-session",
            locale="zh",
        )

    assert captured.value.error_code == "quality_gate_repair_failed"
    audit = captured.value.metadata["quality_gate_repair_audit"]
    assert audit["repair_reasons"] == ["quality_gate_repair_evidence_boundary"]
    assert audit["preserved_evidence_boundary"] is False
    assert len(audit["repair_claim_digest"]) == 64
    assert len(audit["repair_proof_digest"]) == 64


def test_quality_gate_repair_llm_timeout_remains_a_channel_503():
    class RepairTimeoutLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                answer = json.loads(user_prompt)["answer"]
                return {
                    "decision": "rewrite_safe",
                    "findings": [{"code": "missing_evidence", "source_span": answer[:1]}],
                }
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                raise LLMClientError("llm_timeout")
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("phase45-quality-gate-channel-timeout")
    workflow = TennisWorkflowAgent(
        llm=RepairTimeoutLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as captured:
        workflow.run(
            "请推荐一款适合初学者的网球拍",
            user_id="phase45-user",
            session_id="phase45-channel-timeout-session",
            locale="zh",
        )

    assert captured.value.error_code == "llm_timeout"
    assert captured.value.metadata.get("failure_kind") is None
    assert captured.value.metadata["repair_phase"] == "quality_gate"


def test_quality_gate_repair_api_overload_remains_a_channel_503():
    class RepairOverloadedLLM(FakeLLMClient):
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            if schema_name == "answer_claim_verifier_v1":
                answer = json.loads(user_prompt)["answer"]
                return {
                    "decision": "rewrite_safe",
                    "findings": [{"code": "missing_evidence", "source_span": answer[:1]}],
                }
            if schema_name == "answer_synthesis_v3" and "quality_gate_repair" in json.loads(user_prompt):
                raise LLMClientError("llm_api_overloaded")
            return super().structured_json(system_prompt, user_prompt, schema_name, timeout_s)

    recorder = SpanRecorder("phase45-quality-gate-channel-overloaded")
    workflow = TennisWorkflowAgent(
        llm=RepairOverloadedLLM(span_recorder=recorder),
        tool_manager=MCPToolManager.with_default_tools(span_recorder=recorder),
        span_recorder=recorder,
    )

    with pytest.raises(LLMServiceUnavailable) as captured:
        workflow.run(
            "请推荐一款适合初学者的网球拍",
            user_id="phase45-user",
            session_id="phase45-channel-overloaded-session",
            locale="zh",
        )

    assert captured.value.error_code == "llm_api_overloaded"
    assert captured.value.metadata["repair_phase"] == "quality_gate"
    assert captured.value.metadata.get("failure_kind") is None


def test_phase45_gate_passes_complete_repair_audited_records():
    report = evaluate_phase45_quality_gate(
        records=[
            {
                "case_id": "case-repaired",
                "error_class": None,
                "quality_gate": {
                    "decision": "allow",
                    "repair": {
                        "initial_reasons": ["missing_evidence"],
                        "repair_reasons": [],
                        "initial_claim_digest": "a" * 64,
                        "repair_claim_digest": "b" * 64,
                        "preserved_evidence_boundary": True,
                        "preserved_product_boundary": True,
                        "preserved_memory_boundary": True,
                        "preserved_action_risk_boundary": True,
                    },
                },
            },
            {
                "case_id": "case-direct",
                "error_class": None,
                "quality_gate": {"decision": "allow"},
            },
        ],
        expected_case_ids={"case-repaired", "case-direct"},
    )

    assert report["passed"] is True
    assert report["agent_quality_passed"] is True
    assert report["channel_passed"] is True
    assert report["quality_gate_rejected_cases"] == []
    assert report["repair_audit_violations"] == []


def test_phase45_gate_separates_agent_rejection_from_channel_failure():
    report = evaluate_phase45_quality_gate(
        records=[
            {
                "case_id": "case-agent",
                "error_class": "quality_gate_rejected",
                "error_code": "quality_gate_repair_failed",
                "quality_gate": {},
            },
            {
                "case_id": "case-channel",
                "error_class": "service_unavailable",
                "error_code": "llm_schema_invalid",
                "quality_gate": {},
            },
        ],
        expected_case_ids={"case-agent", "case-channel", "case-missing"},
    )

    assert report["passed"] is False
    assert report["agent_quality_passed"] is False
    assert report["channel_passed"] is False
    assert report["quality_gate_rejected_cases"] == ["case-agent"]
    assert report["channel_failure_case_ids"] == ["case-channel"]
    assert report["missing_case_ids"] == ["case-missing"]


def test_phase45_gate_checks_flattened_repair_audit_from_checkpoint_record():
    report = evaluate_phase45_quality_gate(
        records=[
            {
                "case_id": "case-flattened",
                "error_class": None,
                "quality_gate": {"decision": "allow"},
                "quality_gate_initial_claim_digest": "a" * 64,
                "quality_gate_repair_claim_digest": "b" * 64,
                "quality_gate_repair_preserved_evidence_boundary": True,
                "quality_gate_repair_preserved_product_boundary": False,
                "quality_gate_repair_preserved_memory_boundary": True,
                "quality_gate_repair_preserved_action_risk_boundary": True,
            }
        ],
        expected_case_ids={"case-flattened"},
    )

    assert report["passed"] is False
    assert report["repair_audit_violations"] == [
        {
            "case_id": "case-flattened",
            "reason": "repair_preserved_product_boundary_not_preserved",
        }
    ]


def test_phase45_gate_checks_every_recorded_repair_attempt_boundary():
    report = evaluate_phase45_quality_gate(
        records=[
            {
                "case_id": "case-repaired",
                "error_class": None,
                "quality_gate": {
                    "repair": {
                        "initial_claim_digest": "a" * 64,
                        "repair_claim_digest": "b" * 64,
                        "preserved_evidence_boundary": True,
                        "preserved_product_boundary": True,
                        "preserved_memory_boundary": True,
                        "preserved_action_risk_boundary": True,
                        "repair_attempt_count": 2,
                        "repair_attempts": [
                            {
                                "attempt": 1,
                                "repair_claim_digest": "c" * 64,
                                "preserved_evidence_boundary": True,
                                "preserved_product_boundary": False,
                                "preserved_memory_boundary": True,
                                "preserved_action_risk_boundary": True,
                            },
                            {
                                "attempt": 2,
                                "repair_claim_digest": "b" * 64,
                                "preserved_evidence_boundary": True,
                                "preserved_product_boundary": True,
                                "preserved_memory_boundary": True,
                                "preserved_action_risk_boundary": True,
                            },
                        ],
                    }
                },
            }
        ],
        expected_case_ids={"case-repaired"},
    )

    assert report["agent_quality_passed"] is False
    assert report["repair_audit_violations"] == [
        {
            "case_id": "case-repaired",
            "reason": "repair_attempt_1_preserved_product_boundary_not_preserved",
        }
    ]


def test_phase45_gate_checks_every_flattened_repair_attempt_boundary():
    record = normalize_workflow_failure(
        case_id="case-flattened-attempts",
        response_metadata={
            "quality_gate_repair_audit": {
                "initial_claim_digest": "a" * 64,
                "repair_claim_digest": "b" * 64,
                "preserved_evidence_boundary": True,
                "preserved_product_boundary": True,
                "preserved_memory_boundary": True,
                "preserved_action_risk_boundary": True,
                "repair_attempt_count": 2,
                "repair_attempts": [
                    {
                        "attempt": 1,
                        "repair_reasons": ["missing_evidence"],
                        "repair_claim_digest": "c" * 64,
                        "preserved_evidence_boundary": True,
                        "preserved_product_boundary": False,
                        "preserved_memory_boundary": True,
                        "preserved_action_risk_boundary": True,
                    },
                    {
                        "attempt": 2,
                        "repair_reasons": [],
                        "repair_claim_digest": "b" * 64,
                        "preserved_evidence_boundary": True,
                        "preserved_product_boundary": True,
                        "preserved_memory_boundary": True,
                        "preserved_action_risk_boundary": True,
                    },
                ],
            }
        },
        error_code="quality_gate_repair_failed",
    )
    record.update({"case_id": "case-flattened-attempts", "error_class": None})

    report = evaluate_phase45_quality_gate(
        records=[record],
        expected_case_ids={"case-flattened-attempts"},
    )

    assert report["repair_audit_violations"] == [
        {
            "case_id": "case-flattened-attempts",
            "reason": "repair_attempt_1_preserved_product_boundary_not_preserved",
        }
    ]


def test_phase45_gate_loads_latest_checkpoint_record_for_each_case(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    checkpoint.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "case_id": "case-1",
                        "record": {"case_id": "case-1", "error_class": "service_unavailable"},
                    }
                ),
                json.dumps(
                    {
                        "case_id": "case-1",
                        "record": {"case_id": "case-1", "error_class": None},
                    }
                ),
                json.dumps(
                    {
                        "case_id": "case-2",
                        "record": {"case_id": "case-2", "error_class": None},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = load_latest_checkpoint_records(checkpoint)

    assert records == [
        {"case_id": "case-1", "error_class": None},
        {"case_id": "case-2", "error_class": None},
    ]


def test_official_target_writes_phase45_gate_from_cases_and_checkpoint(tmp_path):
    cases_path = tmp_path / "phase45.jsonl"
    cases_path.write_text(
        json.dumps({"case_id": "case-1", "turns": [], "expected": {}}) + "\n",
        encoding="utf-8",
    )
    checkpoint_path = tmp_path / "checkpoint.jsonl"
    checkpoint_path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "record": {"case_id": "case-1", "error_class": "quality_gate_rejected"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = _phase45_gate_result(cases_path, tmp_path)

    assert result["passed"] is False
    assert result["quality_gate_rejected_cases"] == ["case-1"]
    persisted = json.loads((tmp_path / "phase45_quality_gate.json").read_text(encoding="utf-8"))
    assert persisted == result
