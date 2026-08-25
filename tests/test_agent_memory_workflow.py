from agent.runner import AgentRunner
from core.config import Settings
from memory.memory_manager import InMemoryWorkingMemory, MemoryManager


def test_agent_runner_records_memory_context_without_profile_writes():
    manager = MemoryManager(working_memory=InMemoryWorkingMemory(max_messages=6), profile_write_enabled=False)
    runner = AgentRunner.fake()
    runner.memory_manager = manager

    first = runner.chat("我预算1000以内，想买新手网球拍", user_id="u-memory", session_id="s-memory")
    second = runner.chat("继续推荐轻一点的", user_id="u-memory", session_id="s-memory")

    assert first.metadata["memory"]["profile_write_enabled"] is False
    assert first.metadata["memory"]["long_term_memory_write_enabled"] is False
    assert second.metadata["memory"]["recent_messages_count"] >= 2
    assert second.metadata["memory"]["profile_write_enabled"] is False
    assert second.metadata["memory"]["long_term_memory_write_enabled"] is False
    assert manager.profile_write_enabled is False


def test_agent_runner_honors_jsonl_rag_backend():
    settings = Settings(llm_backend="fake", model_server="fake-server", model_judge="fake-judge", rag_backend="jsonl")
    runner = AgentRunner(settings=settings)

    response = runner.chat("退货政策是什么", user_id="u-rag", session_id="s-rag")

    assert response.metadata["retrieval_backend"] == "jsonl"


def test_agent_runner_wires_llm_memory_helpers_without_default_profile_write():
    runner = AgentRunner.fake()

    assert runner.memory_manager.summarizer is not None
    assert runner.memory_manager.profile_extractor is not None
    assert runner.memory_manager.profile_write_enabled is False
