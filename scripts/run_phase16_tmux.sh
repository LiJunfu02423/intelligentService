#!/usr/bin/env bash
set -euo pipefail

base=/home/junfu/data/mini_qwen/intelligentServer
cd "$base"

runner_root="evaluation/reports/phase16_parts/tmux_runner"
mkdir -p "$runner_root"

files=(
  evaluation/cases/route_generated.jsonl
  evaluation/cases/slot_generated.jsonl
  evaluation/cases/quality_generated.jsonl
  evaluation/cases/workflow_generated.jsonl
  evaluation/cases/workflow_contract_generated.jsonl
  evaluation/cases/workflow_agent_generated.jsonl
  evaluation/cases/memory_profile_generated.jsonl
  evaluation/cases/mixed_intent_generated.jsonl
  evaluation/cases/quality_gate_smoke.jsonl
  evaluation/cases/route_slot_smoke.jsonl
)

wait_for_existing() {
  local needle=$1
  while pgrep -af -- "$needle" >/dev/null 2>&1; do
    sleep 30
  done
}

for file in "${files[@]}"; do
  name=$(basename "$file" .jsonl)
  out="$runner_root/$name"
  log="$out/run.log"
  mkdir -p "$out"

  wait_for_existing "python3 evaluation/evaluator.py --cases $file"

  if [[ -f "$out/report.json" ]]; then
    echo "=== SKIP $file existing report ===" | tee -a "$log"
    continue
  fi

  echo "=== START $file -> $out ===" | tee -a "$log"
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
  echo "=== DONE $file rc=$rc ===" | tee -a "$log"
done
