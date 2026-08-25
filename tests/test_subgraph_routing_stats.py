from agent.workflow.subgraph_registry import SubgraphRegistry, SubgraphStats


def test_subgraph_routing_score_penalizes_failures_more_than_latency():
    healthy = SubgraphStats(total=10, success=10, total_ms=20000)
    failing = SubgraphStats(total=10, success=4, total_ms=1000)

    assert healthy.routing_score() > failing.routing_score()


def test_registry_records_success_and_failures_per_route():
    registry = SubgraphRegistry.default()

    registry.record("product_recommendation", success=True, latency_ms=300)
    registry.record("product_recommendation", success=False, latency_ms=700)

    snapshot = registry.stats_snapshot()
    stats = snapshot["product_recommendation"]
    assert stats["total"] == 2
    assert stats["success"] == 1
    assert stats["consecutive_fails"] == 1


def test_subgraph_registry_updates_monitor_penalties():
    registry = SubgraphRegistry.default()

    before = registry.stats_snapshot()["product_qa"]["routing_score"]
    registry.update_monitor_penalties({"product_qa": 0.4, "unknown_route": 1.0})

    stats = registry.stats_snapshot()["product_qa"]
    assert stats["monitor_penalty"] == 0.4
    assert stats["routing_score"] < before


def test_zero_monitor_penalty_means_no_score_reduction():
    registry = SubgraphRegistry.default()

    before = registry.stats_snapshot()["product_qa"]["routing_score"]
    registry.update_monitor_penalties({"product_qa": 0.0})

    stats = registry.stats_snapshot()["product_qa"]
    assert stats["monitor_penalty"] == 0.0
    assert stats["routing_score"] == before
