#!/usr/bin/env bash
set -u

base=/home/junfu/data/mini_qwen/intelligentServer
cd "$base" || exit 1

server_cfg="$base/server.json"
judge_cfg="$base/judge.json"
if [[ ! -f "$server_cfg" || ! -f "$judge_cfg" ]]; then
  server_cfg="$base/luna.json"
  judge_cfg="$base/luna.json"
fi
run_id="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
export RUN_ID="$run_id"
root="evaluation/reports/luna_benchmark/${run_id}"
summary_json="${root}/summary.json"
summary_md="${root}/summary.md"
status_tsv="${root}/status.tsv"
log_root="${root}/logs"

mkdir -p "$root" "$log_root"
: >"$status_tsv"

export_eval_env="$(
python3 - "$server_cfg" "$judge_cfg" <<'PY'
import json
import shlex
import sys

server_path = sys.argv[1]
judge_path = sys.argv[2]
with open(server_path, "r", encoding="utf-8") as handle:
    server = json.load(handle)
with open(judge_path, "r", encoding="utf-8") as handle:
    judge_config = json.load(handle)

base_url = server["base_url"]
api_key = server["api-key"]
model = server.get("model-server") or server.get("model") or server.get("model-judge")
judge_base_url = judge_config["base_url"]
judge_api_key = judge_config["api-key"]
judge = judge_config.get("model-judge") or judge_config.get("model") or model

items = {
    "LLM_BACKEND": "official",
    "LLM_BASE_URL": base_url,
    "LLM_API_KEY": api_key,
    "LLM_MODEL": model,
    "LLM_JUDGE_BASE_URL": judge_base_url,
    "LLM_JUDGE_API_KEY": judge_api_key,
    "LLM_JUDGE_MODEL": judge,
    "LLM_TIMEOUT_S": "50",
    "LLM_CIRCUIT_FAILURE_THRESHOLD": "3",
    "LLM_CIRCUIT_COOLDOWN_S": "30",
}
for key, value in items.items():
    print(f"export {key}={shlex.quote(str(value))}")
PY
)"
eval "$export_eval_env"

suite_specs=(
  "raw_route|raw-router|evaluation/cases/route_generated.jsonl|true"
  "raw_slot|raw-router|evaluation/cases/slot_generated.jsonl|true"
  "workflow_contract|workflow|evaluation/cases/workflow_contract_generated.jsonl|true"
)

run_suite() {
  local name="$1"
  local mode="$2"
  local cases="$3"
  local with_judge="$4"
  local out="${root}/${name}"
  local log="${log_root}/${name}.log"
  mkdir -p "$out"

  local -a cmd=(
    env
    PYTHONPATH=.
    python3
    evaluation/evaluator.py
    --cases "$cases"
    --backend official
    --out "$out"
    --mode "$mode"
    --llm-retry-attempts 3
    --llm-retry-delay-s 1
    --case-delay-s 0.2
    --reset-llm-circuit-per-case
    --max-service-unavailable-rate "${MAX_SERVICE_UNAVAILABLE_RATE:-0.05}"
  )
  if [[ "$with_judge" == "true" ]]; then
    cmd+=(--with-judge)
  fi

  echo "=== START ${name} $(date -Is) ===" | tee -a "$log"
  if "${cmd[@]}" >>"$log" 2>&1; then
    rc=0
  else
    rc=$?
  fi

  if [[ -f "$out/report.json" ]]; then
    python3 - "$out/report.json" "$name" "$rc" >>"$status_tsv" <<'PY'
import json
import sys

report_path = sys.argv[1]
name = sys.argv[2]
rc = sys.argv[3]
with open(report_path, "r", encoding="utf-8") as handle:
    report = json.load(handle)

items = report.get("reports", [])
metrics = items[0].get("metrics", {}) if items else {}
print(
    "\t".join(
        [
            name,
            rc,
            str(report.get("mode")),
            str(report.get("backend_name")),
            str(items[0].get("total_cases") if items else ""),
            str(items[0].get("passed_cases") if items else ""),
            str(items[0].get("failed_cases") if items else ""),
            str(metrics.get("route_accuracy", "")),
            str(metrics.get("raw_route_accuracy", "")),
            str(metrics.get("slot_f1", "")),
            str(metrics.get("raw_slot_f1", "")),
            str(metrics.get("judge_overall_avg", "")),
            str(metrics.get("judge_failed_rate", "")),
            str(metrics.get("service_unavailable_rate", "")),
            str(metrics.get("response_success_rate", "")),
        ]
    )
)
PY
  else
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "$name" "$rc" "missing_report" "" "" "" "" "" "" "" "" "" "" "" "" >>"$status_tsv"
  fi

  echo "=== DONE ${name} rc=${rc} $(date -Is) ===" | tee -a "$log"
  return 0
}

collect_retry_cases() {
  local suite_name="$1"
  local cases_file="$2"
  local out="$3"
  local report_json="${out}/report.json"
  local retry_cases="${out}/retry_cases.jsonl"
  python3 - "$cases_file" "$report_json" "$retry_cases" <<'PY'
import json
import sys
from pathlib import Path

cases_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])
retry_path = Path(sys.argv[3])

with cases_path.open("r", encoding="utf-8") as handle:
    cases = [json.loads(line) for line in handle if line.strip()]
if not report_path.exists():
    retry_path.write_text("", encoding="utf-8")
    print(json.dumps({
        "cases_file": str(cases_path),
        "report": str(report_path),
        "retry_cases": str(retry_path),
        "retry_count": 0,
        "failure_case_ids": [],
    }, ensure_ascii=False))
    raise SystemExit(0)

with report_path.open("r", encoding="utf-8") as handle:
    report = json.load(handle)

items = report.get("reports", [])
if not items:
    retry_path.write_text("", encoding="utf-8")
    raise SystemExit(0)

payload = items[0]
failed_ids = set(payload.get("failure_case_ids") or [])
failed_ids.update(payload.get("judge_failed_case_ids") or [])

selected = [case for case in cases if case.get("case_id") in failed_ids]
with retry_path.open("w", encoding="utf-8") as handle:
    for case in selected:
        handle.write(json.dumps(case, ensure_ascii=False) + "\n")

summary = {
    "cases_file": str(cases_path),
    "report": str(report_path),
    "retry_cases": str(retry_path),
    "retry_count": len(selected),
    "failure_case_ids": sorted(failed_ids),
}
print(json.dumps(summary, ensure_ascii=False))
PY
}

run_retry_suite() {
  local name="$1"
  local mode="$2"
  local retry_cases="$3"
  local with_judge="$4"
  local out="${root}/${name}_retry"
  local log="${log_root}/${name}_retry.log"
  if [[ ! -s "$retry_cases" ]]; then
    echo "=== SKIP RETRY ${name} no failed cases ===" | tee -a "$log"
    return 0
  fi
  mkdir -p "$out"

  local -a cmd=(
    env
    PYTHONPATH=.
    python3
    evaluation/evaluator.py
    --cases "$retry_cases"
    --backend official
    --out "$out"
    --mode "$mode"
    --llm-retry-attempts 3
    --llm-retry-delay-s 1
    --case-delay-s 0.2
    --reset-llm-circuit-per-case
    --max-service-unavailable-rate "${MAX_SERVICE_UNAVAILABLE_RATE:-0.05}"
  )
  if [[ "$with_judge" == "true" ]]; then
    cmd+=(--with-judge)
  fi

  echo "=== RETRY START ${name} $(date -Is) ===" | tee -a "$log"
  if "${cmd[@]}" >>"$log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  echo "=== RETRY DONE ${name} rc=${rc} $(date -Is) ===" | tee -a "$log"
  return 0
}

for spec in "${suite_specs[@]}"; do
  IFS="|" read -r name mode cases with_judge <<<"$spec"
  run_suite "$name" "$mode" "$cases" "$with_judge"
done

retry_map=()
for spec in "${suite_specs[@]}"; do
  IFS="|" read -r name mode cases with_judge <<<"$spec"
  report_dir="${root}/${name}"
  retry_info="$(
    collect_retry_cases "$name" "$cases" "$report_dir"
  )"
  retry_cases="${report_dir}/retry_cases.jsonl"
  retry_map+=("${name}|${mode}|${retry_cases}|${with_judge}")
  echo "$retry_info" >>"${report_dir}/retry_summary.json"
done

for spec in "${retry_map[@]}"; do
  IFS="|" read -r name mode retry_cases with_judge <<<"$spec"
  run_retry_suite "$name" "$mode" "$retry_cases" "$with_judge"
done

python3 - "$root" "$summary_json" "$summary_md" "$status_tsv" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary_json = Path(sys.argv[2])
summary_md = Path(sys.argv[3])
status_tsv = Path(sys.argv[4])

suite_rows = []
for report_path in sorted(root.glob("*/report.json")):
    if report_path.name != "report.json":
        continue
    suite = report_path.parent.name
    report = json.loads(report_path.read_text(encoding="utf-8"))
    items = report.get("reports", [])
    metrics = items[0].get("metrics", {}) if items else {}
    suite_rows.append(
        {
            "suite": suite,
            "mode": report.get("mode"),
            "total_cases": items[0].get("total_cases") if items else None,
            "passed_cases": items[0].get("passed_cases") if items else None,
            "failed_cases": items[0].get("failed_cases") if items else None,
            "failure_case_ids": items[0].get("failure_case_ids", []) if items else [],
            "judge_failed_case_ids": items[0].get("judge_failed_case_ids", []) if items else [],
            "service_unavailable_case_ids": items[0].get("service_unavailable_case_ids", []) if items else [],
            "metrics": metrics,
        }
    )

summary = {"root": str(root), "suites": suite_rows}
summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

lines = ["# Luna Benchmark Summary", ""]
for row in suite_rows:
    metrics = row["metrics"]
    lines.append(f"## {row['suite']}")
    lines.append(f"- mode: {row['mode']}")
    lines.append(f"- total_cases: {row['total_cases']}")
    lines.append(f"- passed_cases: {row['passed_cases']}")
    lines.append(f"- failed_cases: {row['failed_cases']}")
    if metrics:
        for key in [
            "route_accuracy",
            "raw_route_accuracy",
            "slot_f1",
            "raw_slot_f1",
            "judge_overall_avg",
            "judge_failed_rate",
            "service_unavailable_rate",
            "response_success_rate",
            "quality_evaluable_cases",
            "latency_p95_ms",
            "llm_calls_avg",
        ]:
            if key in metrics:
                lines.append(f"- {key}: {metrics[key]}")
    if row["failure_case_ids"]:
        lines.append(f"- failure_case_ids: {', '.join(row['failure_case_ids'])}")
    if row["judge_failed_case_ids"]:
        lines.append(f"- judge_failed_case_ids: {', '.join(row['judge_failed_case_ids'])}")
    lines.append("")

summary_md.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"summary_json": str(summary_json), "summary_md": str(summary_md)}, ensure_ascii=False))
PY

echo "summary_json=${summary_json}"
echo "summary_md=${summary_md}"
echo "status_tsv=${status_tsv}"
