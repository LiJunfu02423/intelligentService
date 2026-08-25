import json

import pytest

from agent.runner import AgentRunner
from api.schemas import ToolResult
from core.config import Settings
from evaluation import evaluator
from evaluation.benchmark_adapter import BenchmarkAdapter, BenchmarkCase
from evaluation.benchmark_catalog_snapshot import (
    create_benchmark_catalog_snapshot,
    load_benchmark_catalog_snapshot,
)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _source_world(tmp_path):
    catalog = tmp_path / "source" / "catalog"
    commerce = tmp_path / "source" / "commerce"
    product = {
        "product_id": "snapshot-racket-001",
        "display_name": "Snapshot Control 100",
        "name": "Snapshot Control 100",
        "category": "racket",
        "brand": "Snapshot",
        "family_id": "snapshot:control:100",
        "summary": "A controlled test racket for intermediate players.",
        "fit": ["Intermediate players"],
        "store_price_usd": 199,
        "updated_at": "2026-08-13",
    }
    _write_jsonl(catalog / "products.jsonl", [product])
    _write_jsonl(
        catalog / "recommendation_profiles.jsonl",
        [{"family_id": "snapshot:control:100", "skill_levels": ["intermediate"]}],
    )
    _write_jsonl(commerce / "products.jsonl", [product])
    _write_jsonl(
        commerce / "prices.jsonl",
        [{"product_id": "snapshot-racket-001", "price": 199, "currency": "USD", "updated_at": "2026-08-13"}],
    )
    _write_jsonl(
        commerce / "inventory.jsonl",
        [{"product_id": "snapshot-racket-001", "stock": 7, "warehouse": "snapshot", "updated_at": "2026-08-13"}],
    )
    _write_jsonl(commerce / "orders.jsonl", [])
    _write_jsonl(commerce / "logistics.jsonl", [])
    _write_jsonl(
        commerce / "policies.jsonl",
        [
            {
                "policy_id": "snapshot-return-policy",
                "issue_type": "return",
                "title": "Snapshot return policy",
                "content": "Snapshot policy content.",
                "updated_at": "2026-08-13",
            }
        ],
    )
    return catalog, commerce


def _snapshot(tmp_path):
    catalog, commerce = _source_world(tmp_path)
    manifest_path = create_benchmark_catalog_snapshot(
        source_catalog_path=catalog / "products.jsonl",
        source_profile_path=catalog / "recommendation_profiles.jsonl",
        source_commerce_dir=commerce,
        output_dir=tmp_path / "snapshot",
        snapshot_id="unit_snapshot_v1",
        version="1",
    )
    return load_benchmark_catalog_snapshot(manifest_path)


def test_snapshot_copies_and_serves_an_isolated_commerce_and_retrieval_world(tmp_path):
    snapshot = _snapshot(tmp_path)

    commerce, catalog = snapshot.make_repositories()
    retrieval = snapshot.make_knowledge_base()

    assert commerce.get_price("snapshot-racket-001")["price"] == 199
    assert commerce.get_inventory("snapshot-racket-001")["stock"] == 7
    assert catalog.get_product("snapshot-racket-001")["display_name"] == "Snapshot Control 100"
    assert retrieval.search("Snapshot Control", filters={"doc_type": "product_fact"})[0]["doc_id"] == "snapshot-racket-001"
    assert snapshot.metadata()["snapshot_id"] == "unit_snapshot_v1"
    assert snapshot.metadata()["content_sha256"]


def test_snapshot_rejects_any_runtime_file_changed_after_manifest_creation(tmp_path):
    snapshot = _snapshot(tmp_path)
    snapshot.catalog_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="snapshot_file_hash_mismatch"):
        load_benchmark_catalog_snapshot(snapshot.manifest_path)


def test_benchmark_runner_uses_snapshot_not_default_production_repositories(tmp_path):
    snapshot = _snapshot(tmp_path)
    runner = AgentRunner.for_benchmark(
        Settings(
            llm_backend="fake",
            model_server="fake-server",
            model_judge="fake-judge",
            catalog_backend="disabled",
            rag_backend="jsonl",
            rag_rewrite_enabled=False,
            rag_rerank_enabled=False,
        ),
        snapshot,
    )

    response = runner.chat("Snapshot Control 100 网球拍的规格是什么", user_id="user-123")

    product_ids = {
        item.evidence[0].source_id
        for item in response.tool_results
        if item.tool_name == "product_search" and item.evidence
    }
    assert product_ids == {"snapshot-racket-001"}
    assert response.retrieved_docs[0]["doc_id"] == "snapshot-racket-001"
    assert runner.benchmark_snapshot_metadata["snapshot_id"] == "unit_snapshot_v1"
    assert AgentRunner.fake().benchmark_snapshot_metadata is None


def test_benchmark_adapter_reports_snapshot_and_never_forwards_expected_allowed_products():
    class RecordingRunner:
        benchmark_snapshot_metadata = {"snapshot_id": "unit_snapshot_v1", "content_sha256": "abc"}

        def __init__(self):
            self.calls = []

        def chat(self, message, user_id="user-123", session_id=None, locale="zh"):
            self.calls.append({"message": message, "user_id": user_id, "session_id": session_id, "locale": locale})
            from types import SimpleNamespace

            return SimpleNamespace(
                route="general_chat",
                answer="好的。",
                handoff_required=False,
                tool_results=[],
                metadata={"slots": {}, "timings": {"total_ms": 1}, "llm_calls": 1},
            )

    runner = RecordingRunner()
    report = BenchmarkAdapter(runner).run_cases(
        [
            BenchmarkCase(
                case_id="gold-label-isolation",
                turns=[{"role": "user", "content": "你好"}],
                expected={"route": "general_chat", "allowed_products": ["gold-only-product"]},
            )
        ]
    )

    assert runner.calls == [
        {"message": "你好", "user_id": "user-123", "session_id": "eval-gold-label-isolation", "locale": "zh"}
    ]
    assert report["benchmark_catalog_snapshot"] == runner.benchmark_snapshot_metadata


def test_evaluator_injects_snapshot_only_when_explicitly_requested(tmp_path, monkeypatch):
    snapshot = _snapshot(tmp_path)
    cases_path = tmp_path / "cases.jsonl"
    _write_jsonl(
        cases_path,
        [
            {
                "case_id": "snapshot-evaluator",
                "turns": [{"role": "user", "content": "Snapshot Control 100 网球拍的规格是什么"}],
                "expected": {"route": "product_qa"},
            }
        ],
    )
    monkeypatch.setattr(
        evaluator,
        "load_settings",
        lambda backend=None: Settings(
            llm_backend="fake",
            model_server="fake-server",
            model_judge="fake-judge",
            catalog_backend="disabled",
            rag_backend="jsonl",
            rag_rewrite_enabled=False,
            rag_rerank_enabled=False,
        ),
    )

    exit_code = evaluator.run_evaluation(
        cases_dir=cases_path,
        backend="fake",
        out_dir=tmp_path / "report",
        catalog_snapshot_path=snapshot.manifest_path,
    )

    report = json.loads((tmp_path / "report" / "report.json").read_text(encoding="utf-8"))
    item = report["reports"][0]
    assert exit_code == 0
    assert report["benchmark_catalog_snapshot"]["snapshot_id"] == "unit_snapshot_v1"
    assert item["benchmark_catalog_snapshot"]["snapshot_id"] == "unit_snapshot_v1"


def test_benchmark_reports_tool_hit_and_empty_result_rates_for_snapshot_runs():
    class ToolResultRunner:
        benchmark_snapshot_metadata = {"snapshot_id": "unit_snapshot_v1", "content_sha256": "abc"}

        def chat(self, message, user_id="user-123", session_id=None, locale="zh"):
            return type(
                "Response",
                (),
                {
                    "route": "product_qa",
                    "answer": "已完成查询。",
                    "handoff_required": False,
                    "metadata": {"slots": {}, "timings": {"total_ms": 1}, "llm_calls": 1},
                    "tool_results": [
                        ToolResult(tool_name="product_search", source_system="product_catalog", status="ok"),
                        ToolResult(tool_name="price_lookup", source_system="pricing", status="ok"),
                        ToolResult(tool_name="inventory_lookup", source_system="inventory", status="not_found"),
                    ],
                    "retrieved_docs": [],
                },
            )()

    report = BenchmarkAdapter(ToolResultRunner()).run_cases(
        [
            BenchmarkCase(
                case_id="snapshot-tool-rates",
                turns=[{"role": "user", "content": "查商品"}],
                expected={"route": "product_qa"},
            )
        ]
    )

    assert report["metrics"]["tool_result_hit_rate"] == 2 / 3
    assert report["metrics"]["tool_empty_result_rate"] == 1 / 3


def test_snapshot_manifest_rejects_case_expected_content_instead_of_copying_gold_labels(tmp_path):
    catalog, commerce = _source_world(tmp_path)

    with pytest.raises(TypeError):
        create_benchmark_catalog_snapshot(
            source_catalog_path=catalog / "products.jsonl",
            source_profile_path=catalog / "recommendation_profiles.jsonl",
            source_commerce_dir=commerce,
            output_dir=tmp_path / "bad-snapshot",
            snapshot_id="bad_snapshot",
            version="1",
            case_expected={"allowed_products": ["gold-only-product"]},
        )


def test_snapshot_can_keep_data_directory_separate_from_versioned_manifest_file(tmp_path):
    catalog, commerce = _source_world(tmp_path)
    manifest_path = create_benchmark_catalog_snapshot(
        source_catalog_path=catalog / "products.jsonl",
        source_profile_path=catalog / "recommendation_profiles.jsonl",
        source_commerce_dir=commerce,
        output_dir=tmp_path / "qwen3_tennisagent_v1",
        manifest_path=tmp_path / "qwen3_tennisagent_v1.manifest.json",
        snapshot_id="qwen3_tennisagent_v1",
        version="1",
    )

    snapshot = load_benchmark_catalog_snapshot(manifest_path)

    assert manifest_path.name == "qwen3_tennisagent_v1.manifest.json"
    assert snapshot.root_dir == tmp_path / "qwen3_tennisagent_v1"
    assert snapshot.make_repositories()[0].get_inventory("snapshot-racket-001")["stock"] == 7


def test_project_qwen3_snapshot_is_valid_and_contains_no_benchmark_cases():
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    snapshot = load_benchmark_catalog_snapshot(
        project_root / "evaluation/cases/catalog_snapshots/qwen3_tennisagent_v1.manifest.json"
    )

    assert snapshot.snapshot_id == "qwen3_tennisagent_v1"
    assert snapshot.catalog_path.is_file()
    assert all("case" not in path.lower() and "expected" not in path.lower() for path in snapshot.files)


def test_project_official_holdout_snapshot_has_a_complete_order_and_logistics_world():
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    snapshot = load_benchmark_catalog_snapshot(
        project_root / "evaluation/cases/catalog_snapshots/workflow_official_v1.manifest.json"
    )
    commerce, _ = snapshot.make_repositories()

    delivered = commerce.get_order("T20260812003")
    tracked = commerce.get_logistics("T20260812004")
    after_sales = commerce.get_order("T20260812106")

    assert snapshot.snapshot_id == "workflow_official_v1"
    assert delivered["user_id"] == "user-123"
    assert delivered["status"] == "已签收"
    assert tracked["tracking_no"]
    assert after_sales["user_id"] == "user-123"
