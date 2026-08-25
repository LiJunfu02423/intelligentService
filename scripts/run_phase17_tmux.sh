#!/usr/bin/env bash
set -u

base=/home/junfu/data/mini_qwen/intelligentServer
cd "$base" || exit 1

run_id="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export RUN_ID="$run_id"
runner_root="evaluation/reports/phase17_official_parts/${run_id}"
final_out="evaluation/reports/phase17_official_full_workflow_baseline"
baseline_out="evaluation/baselines/phase17_official_full_workflow_baseline.json"
runner_log="${runner_root}/runner.log"
status_file="${runner_root}/status.tsv"

mkdir -p "$runner_root" "$final_out" "$(dirname "$baseline_out")"
: >"$runner_log"
: >"$status_file"

files=(
  evaluation/cases/quality_gate_smoke.jsonl
  evaluation/cases/route_slot_smoke.jsonl
  evaluation/cases/memory_profile_generated.jsonl
  evaluation/cases/mixed_intent_generated.jsonl
  evaluation/cases/workflow_agent_generated.jsonl
  evaluation/cases/workflow_contract_generated.jsonl
  evaluation/cases/workflow_generated.jsonl
  evaluation/cases/quality_generated.jsonl
  evaluation/cases/route_generated.jsonl
  evaluation/cases/slot_generated.jsonl
)

echo "=== Phase 17 official benchmark run_id=${run_id} ===" | tee -a "$runner_log"
echo "runner_root=${runner_root}" | tee -a "$runner_log"
echo "final_out=${final_out}" | tee -a "$runner_log"
echo "baseline_out=${baseline_out}" | tee -a "$runner_log"

for file in "${files[@]}"; do
  name=$(basename "$file" .jsonl)
  out="${runner_root}/${name}"
  log="${out}/run.log"
  mkdir -p "$out"
  start_ts=$(date +%s)

  echo "=== START ${file} -> ${out} at $(date -Is) ===" | tee -a "$runner_log" "$log"
  if LLM_TIMEOUT_S=60 PYTHONPATH=. python3 evaluation/evaluator.py \
    --cases "$file" \
    --backend official \
    --out "$out" \
    --mode workflow \
    --with-judge \
    --llm-retry-attempts 3 \
    --llm-retry-delay-s 1 \
    --case-delay-s 0.2 \
    --reset-llm-circuit-per-case >>"$log" 2>&1; then
    rc=0
  else
    rc=$?
  fi

  elapsed=$(( $(date +%s) - start_ts ))
  echo -e "${name}\t${rc}\t${elapsed}\t${out}" >>"$status_file"
  echo "=== DONE ${file} rc=${rc} elapsed=${elapsed}s at $(date -Is) ===" | tee -a "$runner_log" "$log"
done

echo "=== COMBINE reports at $(date -Is) ===" | tee -a "$runner_log"
PYTHONPATH=. python3 - <<'PY' >>"$runner_log" 2>&1
import json
import shutil
import time
from pathlib import Path

from evaluation.report_writer import write_reports

base = Path("/home/junfu/data/mini_qwen/intelligentServer")
runner_root = base / "evaluation" / "reports" / "phase17_official_parts" / Path(__import__("os").environ["RUN_ID"]).name
final_out = base / "evaluation" / "reports" / "phase17_official_full_workflow_baseline"
baseline_out = base / "evaluation" / "baselines" / "phase17_official_full_workflow_baseline.json"

reports = []
source_reports = []
for path in sorted(runner_root.glob("*/report.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    source_reports.append(str(path.relative_to(base)))
    reports.extend(payload.get("reports", []))

if not reports:
    raise SystemExit("no part reports found")

first_report = json.loads((runner_root / Path(source_reports[0]).parent.name / "report.json").read_text(encoding="utf-8"))
combined = {
    "run_id": f"phase17-official-{int(time.time())}",
    "timestamp": int(time.time()),
    "backend_name": "official",
    "mode": "workflow",
    "with_judge": True,
    "model": first_report.get("model"),
    "judge_model": first_report.get("judge_model"),
    "reports": reports,
    "source_reports": source_reports,
    "regressions": [],
}
write_reports(combined, final_out)
baseline_out.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"combined_reports": len(reports), "final_out": str(final_out), "baseline_out": str(baseline_out)}, ensure_ascii=False))
PY
combine_rc=$?
echo "=== COMBINE_DONE rc=${combine_rc} at $(date -Is) ===" | tee -a "$runner_log"
exit "$combine_rc"
