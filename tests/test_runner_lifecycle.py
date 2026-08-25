from concurrent.futures import ThreadPoolExecutor
import threading

from agent.runner import AgentRunner
from core.config import Settings


def test_agent_runner_preserves_subgraph_stats_across_chat_turns():
    runner = AgentRunner.fake()

    first = runner.chat("新手预算1000以内推荐网球拍", user_id="user-123", session_id="s1")
    second = runner.chat("新手预算1000以内再推荐网球拍", user_id="user-123", session_id="s2")

    assert first.route == "product_recommendation"
    assert second.route == "product_recommendation"
    assert second.metadata["subgraph_stats"]["product_recommendation"]["total"] >= 2
    assert second.metadata["business_agent_stats"]["product_recommendation"]["total"] >= 2


def test_agent_runner_reuses_tool_manager_without_reusing_trace_spans():
    runner = AgentRunner.fake()

    first = runner.chat("查询订单T20260726001", user_id="user-123", session_id="s1")
    second = runner.chat("查询订单T20260726001", user_id="user-123", session_id="s2")

    assert first.trace_id != second.trace_id
    assert first.metadata["spans"]
    assert second.metadata["spans"]
    assert all(span.get("trace_id") is None for span in second.metadata["spans"])


def test_agent_runner_does_not_store_request_dependencies_on_shared_services():
    runner = AgentRunner.fake()

    response = runner.chat("查询订单T20260726001", user_id="user-123", session_id="s1")

    assert response.metadata["spans"]
    assert runner.tool_manager.span_recorder is None
    assert runner.retrieval.rewriter is None
    assert runner.retrieval.reranker is None


def test_agent_runner_parallel_chats_keep_shared_dependencies_request_free():
    runner = AgentRunner.fake()
    ready = threading.Barrier(2)

    def chat(session_id: str):
        ready.wait(timeout=2)
        return runner.chat("查询订单T20260726001", user_id="user-123", session_id=session_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(chat, "s1")
        second = executor.submit(chat, "s2")
        responses = [first.result(timeout=5), second.result(timeout=5)]

    assert {response.session_id for response in responses} == {"s1", "s2"}
    assert all(response.metadata["spans"] for response in responses)
    assert runner.tool_manager.span_recorder is None
    assert runner.retrieval.rewriter is None
    assert runner.retrieval.reranker is None


def test_agent_runner_isolates_same_external_session_between_users():
    runner = AgentRunner.fake()

    runner.chat("我预算1000以内", user_id="alice", session_id="shared-session")
    response = runner.chat("继续推荐", user_id="bob", session_id="shared-session")

    assert response.session_id == "shared-session"
    assert response.metadata["session_message_count"] == 2


def test_runner_prewarm_uses_only_enabled_non_fake_runtime():
    class PrewarmableRetriever:
        def __init__(self):
            self.calls = 0

        def prewarm_semantic(self):
            self.calls += 1
            return None

    runner = AgentRunner.__new__(AgentRunner)
    runner.settings = Settings(llm_backend="official", product_family_semantic_prewarm=True)
    runner.product_family_retriever = PrewarmableRetriever()

    assert runner._prewarm_product_family_semantic() is None
    assert runner.product_family_retriever.calls == 1

    runner.settings = Settings(llm_backend="fake", product_family_semantic_prewarm=True)
    assert runner._prewarm_product_family_semantic() == "semantic_prewarm_skipped_fake_backend"
    assert runner.product_family_retriever.calls == 1
