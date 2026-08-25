from agent.workflow.agent_pool import AgentPool
from monitor.alert_manager import AlertManager
from monitor.alert_store import AlertStore
from monitor.feedback_loop import MonitorFeedbackLoop
from monitor.performance_monitor import PerformanceMonitor
from monitor.trace_store import TraceStore


class _Registry:
    def __init__(self):
        self.route_penalties = {}
        self.instance_penalties = {}

    def stats_snapshot(self):
        return {}

    def update_monitor_penalties(self, penalties):
        self.route_penalties = dict(penalties)

    def update_monitor_instance_penalties(self, penalties):
        self.instance_penalties = {route: dict(values) for route, values in penalties.items()}


class _Subgraphs:
    def __init__(self):
        self.penalties = {}

    def stats_snapshot(self):
        return {}

    def update_monitor_penalties(self, penalties):
        self.penalties = dict(penalties)


def test_trace_store_persists_only_auditable_workflow_contract(tmp_path):
    store = TraceStore(tmp_path / "monitor.sqlite3")
    metadata = {
        "primary_route": "after_sales",
        "executed_routes": ["after_sales"],
        "route_source": "llm_semantic_arbiter",
        "route_action": {"action": "answer_with_evidence", "risk_flags": []},
        "skills": {
            "by_route": {
                "after_sales": {
                    "matched": ["after_sales_sop"],
                    "selection": {"injected_skill_ids": ["after_sales_sop"]},
                }
            }
        },
        "memory": {"used_memory_ids_count": 1, "synthesis_used": True},
        "answer_synthesis": {
            "by_route": {
                "after_sales": {
                    "repair_used": True,
                    "answer_obligations": [{"id": "domain:review_state:review_eligible", "kind": "state_policy_boundary"}],
                    "obligation_coverage": [{"obligation_id": "domain:review_state:review_eligible", "status": "addressed"}],
                }
            }
        },
        "business_agents": {
            "executed": [{"route": "after_sales", "agent_id": "after-sales-primary", "success": True}]
        },
        "spans": [
            {"name": "structured_json", "kind": "llm", "schema_name": "answer_synthesis_v3", "success": True},
            {"name": "policy_lookup", "kind": "tool", "tool_name": "policy_lookup", "success": True},
            {"name": "skill_selection", "kind": "workflow_event", "route": "after_sales", "selected_count": 1, "success": True},
            {"name": "memory_use_plan", "kind": "workflow_event", "route": "after_sales", "selected_count": 1, "actual_used_count": 1, "success": True},
            {"name": "answer_obligation_contract", "kind": "workflow_event", "route": "after_sales", "required_count": 1, "covered_count": 1, "repair_used": True, "success": True},
        ],
        "message": "用户原文不得持久化",
        "answer": "答案原文不得持久化",
        "tool_results": [{"secret": "不得持久化"}],
    }

    store.record(trace_id="trace-phase41", metadata=metadata, http_status=200)
    trace = store.get("trace-phase41")

    assert trace["route"] == "after_sales"
    assert trace["http_status"] == 200
    assert trace["agents"] == [{"agent_id": "after-sales-primary", "route": "after_sales", "success": True}]
    assert trace["structured"][0]["schema_name"] == "answer_synthesis_v3"
    assert trace["obligations"]["required_count"] == 1
    assert {item["name"] for item in trace["workflow_events"]} == {
        "skill_selection",
        "memory_use_plan",
        "answer_obligation_contract",
    }
    assert "用户原文" not in str(trace)
    assert "答案原文" not in str(trace)
    assert "不得持久化" not in str(trace)


def test_alerts_include_recent_trace_ids_without_request_content(tmp_path):
    monitor = PerformanceMonitor(backend_info={"backend_name": "official"})
    monitor.record_chat(
        {
            "trace_id": "trace-alert-1",
            "timings": {"total_ms": 9000},
            "llm_calls": 1,
            "message": "不得进入告警",
        },
        success=False,
    )
    loop = MonitorFeedbackLoop(
        monitor=monitor,
        subgraph_registry=_Subgraphs(),
        business_agent_registry=_Registry(),
        alert_manager=AlertManager(store=AlertStore(tmp_path / "alerts.sqlite3")),
    )

    alerts = loop.poll_once()

    assert alerts
    assert all("trace-alert-1" in alert["trace_ids"] for alert in alerts)
    assert "不得进入告警" not in str(alerts)


def test_instance_penalty_ttl_changes_only_same_route_pool_and_expires(tmp_path):
    pool = AgentPool("product_qa")
    pool.register("product-qa-primary", object())
    pool.register("product-qa-secondary", object())
    store = AlertStore(tmp_path / "alerts.sqlite3")
    alert, _ = store.create_or_refresh(
        {
            "kind": "business_agent_fallback",
            "route": "product_qa",
            "metric": "business_agent_stats",
            "title": "业务 Agent product_qa 兜底偏多",
            "severity": "warning",
            "message": "监控摘要。",
        },
        cooldown_s=0,
    )
    feedback = store.set_agent_penalty(
        route="product_qa",
        agent_id="product-qa-primary",
        penalty=0.8,
        operator="oncall",
        reason="实例异常，暂时降权",
        alert_id=alert["id"],
        ttl_s=60,
    )

    pool.update_feedback_penalties(store.active_agent_penalty_overrides()["product_qa"])

    assert pool.select().agent_id == "product-qa-secondary"
    assert feedback["expires_at"] > feedback["timestamp"]
    assert store.active_agent_penalty_overrides(now=feedback["expires_at"] + 1) == {}
    pool.update_feedback_penalties({})
    assert pool.select().agent_id == "product-qa-primary"
    assert store.list_events(alert["id"])[-1]["event_type"] == "penalty_expired"
