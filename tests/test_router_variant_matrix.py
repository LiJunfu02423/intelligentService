import json
from pathlib import Path

import evaluation.router_variant_matrix as matrix


def test_router_variant_matrix_runs_fixed_variants_and_writes_summary(tmp_path, monkeypatch):
    calls = []
    resets = []

    def fake_run_evaluation(
        cases_dir,
        backend,
        out_dir,
        mode="workflow",
        with_judge=False,
        raw_router_provider_mode="auto",
        raw_router_prompt_variant="system",
        **kwargs,
    ):
        calls.append(
            {
                "provider_mode": raw_router_provider_mode,
                "prompt_variant": raw_router_prompt_variant,
                "out_dir": str(out_dir),
                "with_judge": with_judge,
            }
        )
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(
            json.dumps(
                {
                    "reports": [
                        {
                            "case_file": str(cases_dir),
                            "metrics": {
                                "raw_route_accuracy": 1.0,
                                "raw_slot_f1": 0.25,
                                "raw_missing_required_slot_rate": 0.75,
                                "raw_route_error_counts": {"llm_timeout": 1},
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(matrix, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(matrix, "reset_llm_circuit_breakers", lambda: resets.append("reset"))

    summary = matrix.run_variant_matrix(
        cases_dir="cases.jsonl",
        backend="official",
        out_dir=tmp_path / "matrix",
        with_judge=True,
    )

    assert [call["provider_mode"] for call in calls] == [
        "function_calling",
        "json_mode",
        "prompt_json",
        "prompt_json",
    ]
    assert [call["prompt_variant"] for call in calls] == [
        "system",
        "system",
        "system",
        "user_fewshot",
    ]
    assert all(call["with_judge"] is True for call in calls)
    assert len(resets) == 4
    assert (tmp_path / "matrix" / "summary.json").exists()
    assert (tmp_path / "matrix" / "summary.md").exists()
    assert "raw_route_error_counts" in (tmp_path / "matrix" / "summary.md").read_text(encoding="utf-8")
    assert summary["variants"][0]["name"] == "function_calling_system"


def test_router_variant_matrix_passes_resilience_options(tmp_path, monkeypatch):
    calls = []

    def fake_run_evaluation(
        cases_dir,
        backend,
        out_dir,
        mode="workflow",
        with_judge=False,
        raw_router_provider_mode="auto",
        raw_router_prompt_variant="system",
        **kwargs,
    ):
        calls.append(kwargs)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(
            json.dumps({"reports": [{"metrics": {"raw_route_accuracy": 1.0}}]}),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(matrix, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(matrix, "reset_llm_circuit_breakers", lambda: None)

    matrix.run_variant_matrix(
        cases_dir="cases.jsonl",
        backend="official",
        out_dir=tmp_path / "matrix",
        llm_retry_attempts=3,
        llm_retry_delay_s=0.5,
        case_delay_s=0.2,
        reset_llm_circuit_per_case=True,
    )

    assert calls
    assert all(
        call == {
            "llm_retry_attempts": 3,
            "llm_retry_delay_s": 0.5,
            "case_delay_s": 0.2,
            "reset_llm_circuit_per_case": True,
        }
        for call in calls
    )
