from __future__ import annotations

import json
import sys

import agent.runner as runner_module
from core.config import load_settings
from core.llm_client import LLMServiceUnavailable
from scripts.run_official_v20_smoke import _configure_official_backend


class DebugLLM:
    supports_answer_synthesis = True

    def __init__(self, inner):
        self.inner = inner

    def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
        print(json.dumps({"schema": schema_name}, ensure_ascii=False), flush=True)
        result = self.inner.structured_json(system_prompt, user_prompt, schema_name, timeout_s)
        if schema_name == "route_slot_verifier_v2":
            completions = result.get("slot_completions", []) if isinstance(result, dict) else []
            print(
                json.dumps(
                    {
                        "schema": schema_name,
                        "completions": [
                            {
                                "target_route": item.get("target_route"),
                                "slot_name": item.get("slot_name"),
                                "basis": item.get("basis"),
                            }
                            for item in completions
                            if isinstance(item, dict)
                        ],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if schema_name == "answer_synthesis_v3":
            payload = json.loads(user_prompt)
            coverage = result.get("obligation_coverage", []) if isinstance(result, dict) else []
            print(
                json.dumps(
                    {
                        "schema": schema_name,
                        "obligations": [
                            {
                                "id": item.get("id"),
                                "kind": item.get("kind"),
                                "required": item.get("required"),
                                "evidence_ids": item.get("evidence_ids"),
                            }
                            for item in payload.get("answer_obligations", [])
                            if isinstance(item, dict)
                        ],
                        "coverage": coverage,
                    },
                    ensure_ascii=False,
                )
            )
        return result

    def text_completion(self, *args, **kwargs):
        return self.inner.text_completion(*args, **kwargs)

    def reset_circuit_breaker(self):
        return self.inner.reset_circuit_breaker()


def main() -> None:
    _configure_official_backend()
    original = runner_module.make_llm_client

    def make_debug(settings, span_recorder=None, use_judge=False):
        return DebugLLM(original(settings, span_recorder=span_recorder, use_judge=use_judge))

    runner_module.make_llm_client = make_debug
    try:
        print(json.dumps({"event": "runner_start"}), flush=True)
        settings = load_settings(backend="official")
        app_runner = runner_module.AgentRunner(settings=settings)
        response = app_runner.chat(
            sys.argv[1] if len(sys.argv) > 1 else "I want to cancel order RV2100512 before it leaves the warehouse.",
            user_id="benchmark-user",
            locale="en",
        )
        print(
            json.dumps(
                {
                    "route": response.route,
                    "action": response.metadata.get("action"),
                    "http_equivalent": 200,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except LLMServiceUnavailable as exc:
        print(
            json.dumps({"error_code": exc.error_code, "metadata": exc.metadata}, ensure_ascii=False),
            flush=True,
        )
    except BaseException as exc:
        print(json.dumps({"event": "unexpected_exception", "type": type(exc).__name__}), flush=True)
        raise
    finally:
        runner_module.make_llm_client = original
        print(json.dumps({"event": "runner_end"}), flush=True)


if __name__ == "__main__":
    main()
