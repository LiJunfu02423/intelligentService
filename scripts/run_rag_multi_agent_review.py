#!/usr/bin/env python3
"""Run a read-only RAG architecture review with a Terra specialist team and a Sol leader."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import load_settings
from core.llm_client import LLMClientError, make_llm_client


DEFAULT_CONFIG = ROOT / "server.json"
DEFAULT_RAG_REPORT = ROOT / "evaluation" / "reports" / "component_validation_20260821" / "official_rag_r5"
DEFAULT_OUTPUT = ROOT / "evaluation" / "reports" / "component_validation_20260821" / "rag_multi_agent_review"
MAX_SPECIALIST_HANDOFF_CHARS = 1_400


SPECIALISTS = [
    {
        "id": "retrieval_pipeline",
        "title": "检索链路审计员",
        "reasoning": "中高",
        "focus": "审计查询改写、候选合并、Chroma/JSONL 回退、LLM 重排及其观测缺口。判断每个失败是否能由代码和记录直接证明。",
    },
    {
        "id": "catalog_semantics",
        "title": "商品语义与索引审计员",
        "reasoning": "高",
        "focus": "审计 SKU/商品族粒度、推荐画像、商品文本字段、中文查询和英文商品文本的语义断裂，以及目录检索与 RAG 检索是否重复且脱节。",
    },
    {
        "id": "evaluation_adversary",
        "title": "评测反证审计员",
        "reasoning": "中",
        "focus": "挑战当前 8 条组件基准的结论：检查 gold 是否合理、样本能证明什么、不能证明什么，并给出能区分各假设的最小增补测试。",
    },
    {
        "id": "solution_architect",
        "title": "RAG 整改架构师",
        "reasoning": "高",
        "focus": "在不写死 case、不中断 Evidence 合同的约束下，设计可验证的候选召回和排序改造路径。优先可泛化的多通道召回、元数据约束、商品族候选与离线评测。",
    },
]


def _read_text(path: Path, limit: int) -> str:
    return path.read_text(encoding="utf-8")[:limit]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _architecture_evidence() -> str:
    return """\
## 已核验的实现事实

1. `mcp/knowledge_base.py`
   - `KnowledgeBase.from_settings` 在 `rag_backend=auto` 时会尝试创建默认持久化 Chroma；`rag_backend=jsonl` 才显式选 JSONL。
   - Chroma 空集合或任意查询异常时，静默转 JSONL fallback，并把 `backend_name` 设为 `jsonl_fallback`。
   - Chroma 查询只使用 `query_texts=[query]` 与精确 `where=filters`，没有品牌、品类、skill_level、商品族等推荐元数据过滤或多通道融合。
   - `add_documents` 只会由调用者显式执行；本次评测记录没有索引版本、集合 count、embedding model、每条改写或每个召回通道的 trace。

2. `mcp/retrieval_pipeline.py`
   - 先搜索原 query；LLM 最多再生成 3 个 query。每个 query 独立取 `max(limit, 3)`，按 doc_id 去重；然后只把合并后的 docs 交给 LLM reranker，最后截断到 limit。
   - 改写器使用 `query_rewrite_v2`，重排器只允许重排既有候选。因此 gold 未进入候选集时，重排不可能修复。
   - 改写、重排除服务不可用外的大多数异常均回落至较短链路，但没有将改写内容和候选来源写进评测记录。

3. `mcp/retrieval_adapter.py`
   - JSONL fallback 是词面子串打分；空格分词不足时会把中文逐字拆分；不存在 embedding、BM25、字段权重或商品族去重。
   - catalog document 是每个 SKU 一篇 product_fact，snippet 主要由英文商品字段串接而成。

4. `mcp/catalog_repository.py` 与 `agent/subgraphs/product_recommendation.py`
   - 推荐业务子图直接调用独立的 `product_search`，带来自 router 的 category / brand / skill_level / budget；这不是 KnowledgeBase RAG 的同一候选集。
   - CatalogRepository 支持 category、brand、skill_level、budget 的结构化过滤与 `recommendation_profiles.jsonl`，但文本匹配仍要求 query terms 命中商品英文文本。
   - 目录共 320 个 SKU，其中 racket 90、shoe 44；同一产品的多个尺码/握把 SKU 独立作为文档。推荐 profile 按商品族维护。

5. 本次组件 RAG 基准只对 `KnowledgeBase.for_request` 直接运行，filters 仅为 `{doc_type: product_fact}`；不经过 router、product_search、业务推荐决策或答案合成。
"""


def _case_trace_summary(rag_report_dir: Path) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    for line in (rag_report_dir / "records.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        traces.append(
            {
                "case_id": record.get("case_id"),
                "case_kind": record.get("case_kind"),
                "query": record.get("query"),
                "expected_product_ids": record.get("expected_product_ids"),
                "pre_rerank_doc_ids": record.get("pre_rerank_doc_ids"),
                "retrieved_doc_ids": record.get("retrieved_doc_ids"),
                "top_product_id": record.get("top_product_id"),
                "recall_at_1": record.get("recall_at_1"),
                "recall_at_3": record.get("recall_at_3"),
                "rerank_top1_gain": record.get("rerank_top1_gain"),
                "wrong_top1_product": record.get("wrong_top1_product"),
            }
        )
    return traces


def build_specialist_evidence(rag_report_dir: Path, specialist_id: str) -> str:
    report = _read_json(rag_report_dir / "report.json")
    rag_report = next(
        (
            item
            for item in report.get("reports", [])
            if isinstance(item, dict) and item.get("component") == "rag"
        ),
        {},
    )
    manifest = _read_text(ROOT / "data" / "catalog" / "catalog_manifest.json", 5000)
    trace_summary = _case_trace_summary(rag_report_dir)
    scope_by_specialist = {
        "retrieval_pipeline": "重点审阅检索、改写、候选合并、重排和回退事实。",
        "catalog_semantics": "重点审阅目录字段、商品族、SKU 变体、推荐画像与跨语言语义事实。",
        "evaluation_adversary": "重点审阅指标、case 覆盖和结论边界；不允许把小样本当作全量结论。",
        "solution_architect": "重点审阅现有接口边界与可验证的通用架构改造空间。",
        "leader": "综合审阅所有事实、指标和 case 轨迹。",
    }
    return "\n\n".join(
        [
            "# RAG 审计证据包（只允许据此下结论）",
            "## 本成员范围\n" + scope_by_specialist.get(specialist_id, scope_by_specialist["leader"]),
            _architecture_evidence(),
            "## 最新组件 RAG 汇总（official_rag_r5）\n"
            + json.dumps(rag_report.get("metrics", {}), ensure_ascii=False, indent=2),
            "## 逐 case 候选轨迹摘要\n" + json.dumps(trace_summary, ensure_ascii=False, indent=2),
            "## 商品库清单\n" + manifest,
        ]
    )


def build_leader_evidence(rag_report_dir: Path) -> str:
    report = _read_json(rag_report_dir / "report.json")
    rag_report = next(
        (
            item
            for item in report.get("reports", [])
            if isinstance(item, dict) and item.get("component") == "rag"
        ),
        {},
    )
    recommendation_traces = [
        item
        for item in _case_trace_summary(rag_report_dir)
        if item.get("case_kind") == "recommendation"
    ]
    implementation_facts = [
        "本次组件基准仅调用 KnowledgeBase，输入是 query 与 doc_type，不经过 router、product_search、推荐决策或答案合成。",
        "Reranker 只能重排已有候选；目标未进入候选集时它无法补回。",
        "KnowledgeBase 的被测 filters 仅为 doc_type；推荐所需的 category、brand、skill_level、budget 不在该链路中。",
        "检索文档按 SKU 建立，推荐 profile 按商品族维护；候选合并仅按 doc_id 去重。",
        "评测没有记录 backend、fallback、索引版本、改写内容或每通道候选来源。",
    ]
    return "\n\n".join(
        [
            "# Leader 裁决证据摘要",
            "## RAG 指标\n" + json.dumps(rag_report.get("metrics", {}), ensure_ascii=False, indent=2),
            "## 推荐候选轨迹\n" + json.dumps(recommendation_traces, ensure_ascii=False, indent=2),
            "## 已核验实现事实\n" + "\n".join(f"- {fact}" for fact in implementation_facts),
        ]
    )


def _specialist_prompt(specialist: dict[str, str], evidence: str) -> tuple[str, str]:
    system = f"""你是智能网球商城客服系统的 {specialist['title']}，模型为 gpt-5.6-terra。
【推理强度：{specialist['reasoning']}】
你在一个多 Agent 架构评审团队中工作。必须严格以证据包为准，不能假定未给出的实现或运行结果。
输出中文 Markdown，结论先行；每个结论必须标记为“已证实”“高可信推断”或“待验证假设”。总长度不超过 1,800 个中文字符。
禁止给出基于具体品牌、具体 case 或关键词的硬编码规则。可以提出通用的架构、数据建模、检索和评测改进。
"""
    user = f"""你的职责：{specialist['focus']}

请按以下结构输出：
1. 关键结论（最多 5 条，按严重性排序）
2. 根因链：用“现象 -> 机制 -> 证据”描述；区分直接根因与系统性根因
3. 不能下结论的地方与需要的验证
4. 建议实验：每项包含改动假设、对照、指标、通过阈值、可能反证
5. 对其他团队成员最重要的提醒

{evidence}
"""
    return system, user


def _run_specialist(specialist: dict[str, str], settings, evidence: str, timeout_s: float) -> dict[str, Any]:
    terra_settings = settings.model_copy(update={"model_server": "gpt-5.6-terra"})
    client = make_llm_client(terra_settings)
    system, user = _specialist_prompt(specialist, evidence)
    try:
        return {
            "id": specialist["id"],
            "title": specialist["title"],
            "model": client.model,
            "reasoning": specialist["reasoning"],
            "status": "ok",
            "report": client.text_completion(system, user, timeout_s=timeout_s).strip(),
        }
    except LLMClientError as exc:
        return {
            "id": specialist["id"],
            "title": specialist["title"],
            "model": client.model,
            "reasoning": specialist["reasoning"],
            "status": "error",
            "error": str(exc),
        }


def _leader_prompt(evidence: str, specialists: list[dict[str, Any]]) -> tuple[str, str]:
    specialist_text = "\n\n".join(
        f"## {item['title']} ({item['model']}，推理强度 {item['reasoning']}，{item['status']})\n"
        + (item.get("report") or f"调用失败：{item.get('error', 'unknown')}")[:MAX_SPECIALIST_HANDOFF_CHARS]
        for item in specialists
    )
    system = """你是本次 RAG 架构评审的 team leader，模型为 gpt-5.6-sol。
【推理强度：高】
你的职责是对成员报告进行反驳、归因排序和收敛，不能简单拼接。只能采纳证据包或成员报告中有明确证据支撑的结论；不确定处明确标为假设和验证项。
面向资深工程团队，输出严厉、具体、可执行的中文 Markdown，总长度不超过 2,200 个中文字符。禁止 case/品牌/关键词硬编码方案；禁止把 LLM 重排说成能修复未被召回的候选。
"""
    user = f"""请交付最终 RAG 分析报告，必须包含：
1. 执行摘要：当前 RAG 的真实能力边界和是否可用于推荐上线
2. 事实表：链路、当前实现、已测指标、可信度、限制
3. 失败归因树：按 P0/P1/P2 排序，说明哪些是架构、数据/索引、观测、评测问题
4. 对“是否仅仅是 agent 架构问题”的回答；明确 RAG、工具目录、推荐 Agent 如何相互影响
5. 不写死规则的整改路线图：每步的接口边界、数据变化、离线指标、门禁和回滚；优先保证 candidate recall，再讨论 rerank
6. 最小验证矩阵：具体需要新增哪些类型的 case 和 trace，不要求针对特定品牌
7. 明确不建议做的事情

## 证据包
{evidence}

## 成员报告
{specialist_text}
"""
    return system, user


def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings(args.config, backend="official").model_copy(
        update={"llm_timeout_s": args.timeout_s, "llm_retry_attempts": args.retry_attempts}
    )
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(SPECIALISTS)), thread_name_prefix="rag-terra") as executor:
        futures = {
            executor.submit(
                _run_specialist,
                specialist,
                settings,
                build_specialist_evidence(args.rag_report_dir, specialist["id"]),
                args.timeout_s,
            ): specialist["id"]
            for specialist in SPECIALISTS
        }
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["id"])

    leader_settings = settings.model_copy(update={"model_server": "gpt-5.6-sol"})
    leader = make_llm_client(leader_settings)
    system, user = _leader_prompt(build_leader_evidence(args.rag_report_dir), results)
    try:
        leader_report = leader.text_completion(system, user, timeout_s=args.timeout_s).strip()
        leader_status = "ok"
        leader_error = None
    except LLMClientError as exc:
        leader_report = ""
        leader_status = "error"
        leader_error = str(exc)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "team": {
            "leader": {"model": leader.model, "reasoning": "high", "status": leader_status, "error": leader_error},
            "specialists": results,
        },
        "evidence_sources": [
            str(args.rag_report_dir / "report.json"),
            str(args.rag_report_dir / "records.jsonl"),
            str(ROOT / "evaluation" / "cases" / "component_isolation" / "rag.jsonl"),
            str(ROOT / "data" / "catalog" / "catalog_manifest.json"),
        ],
        "leader_report": leader_report,
    }


def write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "team-run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    header = "# RAG 多 Agent 架构评审报告\n\n"
    team = result["team"]
    header += "## 团队构成\n\n"
    header += f"- Leader：`{team['leader']['model']}`，推理强度 high，状态：`{team['leader']['status']}`\n"
    for member in team["specialists"]:
        header += f"- {member['title']}：`{member['model']}`，推理强度 {member['reasoning']}，状态：`{member['status']}`\n"
    header += "\n## Leader 裁决\n\n"
    body = result["leader_report"] or "Leader 调用失败，详见 `team-run.json` 中 error 字段。"
    (output_dir / "report.md").write_text(header + body + "\n", encoding="utf-8")
    for member in team["specialists"]:
        if member["status"] == "ok":
            (output_dir / f"{member['id']}.md").write_text(member["report"] + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a read-only RAG architecture review with a Terra specialist team and a Sol leader.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rag-report-dir", type=Path, default=DEFAULT_RAG_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--retry-attempts", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")
    result = run(args)
    write_outputs(result, args.output_dir)
    if result["team"]["leader"]["status"] != "ok":
        print(f"leader_failed: {result['team']['leader']['error']}")
        return 2
    print(f"report: {args.output_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
