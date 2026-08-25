from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.full_benchmark_retry import BenchmarkRetryOptions, run_full_benchmark_retry
from scripts.run_official_v20_smoke import _configure_official_backend


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the official full benchmark with per-case retry accounting.")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gate-profile", default=None)
    parser.add_argument("--catalog-snapshot", default=None)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--without-judge", action="store_true")
    parser.add_argument("--llm-retry-attempts", type=int, default=3)
    parser.add_argument("--llm-retry-delay-s", type=float, default=60.0)
    parser.add_argument("--case-delay-s", type=float, default=60.0)
    parser.add_argument("--retry-cycle-delay-s", type=float, default=300.0)
    parser.add_argument("--max-service-unavailable-rate", type=float, default=0.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("LLM_TIMEOUT_S", "60")
    _configure_official_backend()
    run_full_benchmark_retry(
        BenchmarkRetryOptions(
            cases_path=ROOT / args.cases,
            out_dir=ROOT / args.out,
            max_attempts=args.max_attempts,
            with_judge=not args.without_judge,
            llm_retry_attempts=args.llm_retry_attempts,
            llm_retry_delay_s=args.llm_retry_delay_s,
            case_delay_s=args.case_delay_s,
            retry_cycle_delay_s=args.retry_cycle_delay_s,
            max_service_unavailable_rate=args.max_service_unavailable_rate,
            resume=not args.no_resume,
            gate_profile_id=args.gate_profile,
            catalog_snapshot_path=ROOT / args.catalog_snapshot if args.catalog_snapshot else None,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
