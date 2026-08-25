from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts.run_rag_multi_agent_review import _leader_prompt, build_leader_evidence, build_specialist_evidence


ROOT = Path(__file__).resolve().parents[1]


def test_rag_multi_agent_review_script_has_a_direct_cli_entrypoint() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/run_rag_multi_agent_review.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "RAG architecture review" in result.stdout


def test_leader_prompt_bounds_each_specialist_handoff() -> None:
    _, prompt = _leader_prompt(
        "evidence",
        [
            {
                "id": "retrieval_pipeline",
                "title": "检索链路审计员",
                "model": "gpt-5.6-terra",
                "reasoning": "中高",
                "status": "ok",
                "report": "x" * 12_000,
            }
        ],
    )

    assert "x" * 1_400 in prompt
    assert "x" * 1_401 not in prompt


def test_specialist_evidence_is_compact_but_keeps_candidate_failure_trace() -> None:
    evidence = build_specialist_evidence(
        ROOT / "evaluation" / "reports" / "component_validation_20260821" / "official_rag_r5",
        "retrieval_pipeline",
    )

    assert len(evidence) <= 14_000
    assert "component_rag_recommend_adidas_advanced" in evidence
    assert "bag_babolat_pure_aero_backpack_black_red" in evidence
    assert "rerank_top1_gain_rate" in evidence


def test_leader_evidence_is_smaller_than_specialist_evidence() -> None:
    report_dir = ROOT / "evaluation" / "reports" / "component_validation_20260821" / "official_rag_r5"

    leader_evidence = build_leader_evidence(report_dir)
    specialist_evidence = build_specialist_evidence(report_dir, "retrieval_pipeline")

    assert len(leader_evidence) < len(specialist_evidence)
    assert "component_rag_recommend_adidas_advanced" in leader_evidence
    assert "rerank_top1_gain_rate" in leader_evidence
