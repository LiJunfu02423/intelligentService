from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluator import (
    OFFICIAL_BASELINE_MAX_THRESHOLDS,
    OFFICIAL_BASELINE_MIN_THRESHOLDS,
    run_evaluation,
)


DEFAULT_OUT = ROOT / "evaluation" / "reports" / f"official_v20_smoke_{time.strftime('%Y%m%d_%H%M%S')}"


def _configure_official_backend() -> None:
    server_path = ROOT / "server.json"
    judge_path = ROOT / "judge.json"
    legacy_path = ROOT / "luna.json"
    if server_path.exists() and judge_path.exists():
        with server_path.open("r", encoding="utf-8") as handle:
            server_config = json.load(handle)
        with judge_path.open("r", encoding="utf-8") as handle:
            judge_config = json.load(handle)
    else:
        with legacy_path.open("r", encoding="utf-8") as handle:
            server_config = json.load(handle)
        judge_config = server_config

    base_url = server_config["base_url"]
    api_key = server_config["api-key"]
    model = server_config.get("model-server") or server_config.get("model") or server_config.get("model-judge")
    judge_base_url = judge_config["base_url"]
    judge_api_key = judge_config["api-key"]
    judge_model = judge_config.get("model-judge") or judge_config.get("model") or model
    os.environ.update(
        {
            "LLM_BACKEND": "official",
            "LLM_BASE_URL": str(base_url),
            "LLM_API_KEY": str(api_key),
            "LLM_MODEL": str(model),
            "LLM_JUDGE_BASE_URL": str(judge_base_url),
            "LLM_JUDGE_API_KEY": str(judge_api_key),
            "LLM_JUDGE_MODEL": str(judge_model),
            "LLM_TIMEOUT_S": os.getenv("LLM_TIMEOUT_S", "30"),
            "LLM_CIRCUIT_FAILURE_THRESHOLD": os.getenv("LLM_CIRCUIT_FAILURE_THRESHOLD", "3"),
            "LLM_CIRCUIT_COOLDOWN_S": os.getenv("LLM_CIRCUIT_COOLDOWN_S", "30"),
        }
    )


def main() -> int:
    _configure_official_backend()
    out_root = Path(os.getenv("OFFICIAL_SMOKE_OUT", str(DEFAULT_OUT)))
    out_root.mkdir(parents=True, exist_ok=True)
    common = {
        "backend": "official",
        "with_judge": False,
        "llm_retry_attempts": 3,
        "llm_retry_delay_s": 1.0,
        "case_delay_s": 1.0,
        "reset_llm_circuit_per_case": True,
        "thresholds": dict(OFFICIAL_BASELINE_MIN_THRESHOLDS),
        "max_thresholds": dict(OFFICIAL_BASELINE_MAX_THRESHOLDS),
    }
    suites = [
        ("raw_route_slot", "evaluation/cases/route_slot_smoke.jsonl", "raw-router"),
        ("workflow_route_slot", "evaluation/cases/route_slot_smoke.jsonl", "workflow"),
        ("workflow_quality_gate", "evaluation/cases/quality_gate_smoke.jsonl", "workflow"),
        ("workflow_after_sales", "evaluation/cases/after_sales_contract_regression.jsonl", "workflow"),
        ("workflow_catalog", "evaluation/cases/catalog_recommendation_regression.jsonl", "workflow"),
        ("workflow_memory", "evaluation/cases/memory_profile_generated.jsonl", "workflow"),
    ]
    results = []
    for name, case_path, mode in suites:
        print(f"START {name}", flush=True)
        exit_code = run_evaluation(
            cases_dir=ROOT / case_path,
            out_dir=out_root / name,
            mode=mode,
            **common,
        )
        results.append({"suite": name, "mode": mode, "exit_code": exit_code})
        print(f"DONE {name} exit_code={exit_code}", flush=True)

    (out_root / "summary.json").write_text(
        json.dumps({"out": str(out_root), "suites": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 1 if any(item["exit_code"] for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
