import pytest
import sys
from types import SimpleNamespace

from core.llm_client import LLMClientError, LLMServiceUnavailable
from memory.memory_manager import InMemoryWorkingMemory, MemoryContext, MemoryManager


class RecordingProfileStore:
    def __init__(self):
        self.writes = []

    def search(self, user_id, query, limit=3):
        return [{"type": "preference", "content": "偏好轻量球拍", "score": 0.8}]

    def upsert_profile(self, user_id, profile):
        self.writes.append((user_id, profile))


class RecordingEpisodicStore:
    def __init__(self):
        self.writes = []

    def search(self, user_id, query, limit=3):
        return [{"content": "用户之前说预算 1000 元以内", "score": 0.7}]

    def add_episode(self, user_id, session_id, messages, summary):
        self.writes.append((user_id, session_id, list(messages), summary))


def test_memory_context_collects_recent_history_profile_and_summary():
    profile_store = RecordingProfileStore()
    episodic_store = RecordingEpisodicStore()
    manager = MemoryManager(
        working_memory=InMemoryWorkingMemory(max_messages=5),
        profile_store=profile_store,
        episodic_store=episodic_store,
        summary_threshold=99,
        profile_write_enabled=False,
    )

    manager.add_message("u1", "s1", "user", "我预算 1000 元以内")
    manager.add_message("u1", "s1", "assistant", "可以看初学拍")

    context = manager.get_context("u1", "s1", "继续推荐轻一点的")

    assert isinstance(context, MemoryContext)
    assert [m["content"] for m in context.recent_messages] == ["我预算 1000 元以内", "可以看初学拍"]
    assert context.relevant_history[0]["content"] == "用户之前说预算 1000 元以内"
    assert context.user_profile[0]["content"] == "偏好轻量球拍"
    assert "近期对话" in context.to_prompt_text()


def test_profile_write_is_disabled_by_default_even_when_store_can_write():
    profile_store = RecordingProfileStore()
    manager = MemoryManager(profile_store=profile_store)

    wrote = manager.update_profile("u1", [{"role": "user", "content": "我喜欢 Wilson"}])

    assert wrote is False
    assert profile_store.writes == []


def test_summary_failure_does_not_break_memory_and_old_turns_are_compressed():
    episodic_store = RecordingEpisodicStore()

    def failing_summarizer(messages):
        raise RuntimeError("llm unavailable")

    manager = MemoryManager(
        working_memory=InMemoryWorkingMemory(max_messages=3),
        episodic_store=episodic_store,
        summary_threshold=3,
        summarizer=failing_summarizer,
    )

    manager.add_message("u1", "s1", "user", "第一句")
    manager.add_message("u1", "s1", "assistant", "第二句")
    manager.add_message("u1", "s1", "user", "第三句")
    manager.add_message("u1", "s1", "assistant", "第四句")

    context = manager.get_context("u1", "s1", "继续")

    assert [m["content"] for m in context.recent_messages] == ["第二句", "第三句", "第四句"]
    assert context.summary == ""
    assert episodic_store.writes == []


def test_summary_llm_failure_propagates_service_unavailable():
    def failing_summarizer(messages):
        raise LLMClientError("llm_timeout")

    manager = MemoryManager(
        working_memory=InMemoryWorkingMemory(max_messages=3),
        summary_threshold=3,
        summarizer=failing_summarizer,
        long_term_memory_write_enabled=True,
    )

    manager.add_message("u1", "s1", "user", "第一句")
    manager.add_message("u1", "s1", "assistant", "第二句")

    with pytest.raises(LLMServiceUnavailable) as raised:
        manager.add_message("u1", "s1", "user", "第三句")

    assert raised.value.error_code == "llm_timeout"


def test_memory_manager_uses_summarizer_to_store_episode():
    episodic_store = RecordingEpisodicStore()
    manager = MemoryManager(
        working_memory=InMemoryWorkingMemory(max_messages=5),
        episodic_store=episodic_store,
        summary_threshold=2,
        summarizer=lambda messages: "用户想买入门球拍",
        long_term_memory_write_enabled=True,
    )

    manager.add_message("u1", "s1", "user", "我是新手")
    manager.add_message("u1", "s1", "assistant", "请问预算")

    context = manager.get_context("u1", "s1")
    assert context.summary == "用户想买入门球拍"
    assert episodic_store.writes[0][3] == "用户想买入门球拍"


def test_long_term_memory_writes_are_disabled_by_default():
    episodic_store = RecordingEpisodicStore()
    manager = MemoryManager(
        episodic_store=episodic_store,
        summary_threshold=2,
        summarizer=lambda messages: "不应调用摘要器",
    )

    manager.add_message("u1", "s1", "user", "第一句")
    manager.add_message("u1", "s1", "assistant", "第二句")

    context = manager.get_context("u1", "s1")
    assert context.summary == ""
    assert episodic_store.writes == []


def test_memory_manager_extracts_profile_but_respects_write_flag():
    profile_store = RecordingProfileStore()
    manager = MemoryManager(
        profile_store=profile_store,
        profile_write_enabled=False,
        profile_extractor=lambda messages: {"key": "skill_level", "content": "beginner"},
    )

    wrote = manager.extract_and_update_profile("u1", [{"role": "user", "content": "我是新手"}])

    assert wrote is False
    assert profile_store.writes == []


def test_memory_manager_extracts_and_writes_profile_when_enabled():
    profile_store = RecordingProfileStore()
    manager = MemoryManager(
        profile_store=profile_store,
        profile_write_enabled=True,
        long_term_memory_write_enabled=True,
        profile_extractor=lambda messages: {"key": "skill_level", "content": "beginner"},
    )

    wrote = manager.extract_and_update_profile("u1", [{"role": "user", "content": "我是新手"}])

    assert wrote is True
    assert profile_store.writes == [("u1", {"key": "skill_level", "content": "beginner"})]


def test_profile_write_requires_long_term_memory_write_opt_in():
    profile_store = RecordingProfileStore()
    manager = MemoryManager(
        profile_store=profile_store,
        profile_write_enabled=True,
        profile_extractor=lambda messages: {"key": "skill_level", "content": "beginner"},
    )

    wrote = manager.extract_and_update_profile("u1", [{"role": "user", "content": "我是新手"}])

    assert wrote is False
    assert profile_store.writes == []


def test_profile_llm_failure_propagates_service_unavailable():
    profile_store = RecordingProfileStore()

    def failing_extractor(messages):
        raise LLMClientError("llm_http_error")

    manager = MemoryManager(
        profile_store=profile_store,
        profile_write_enabled=True,
        long_term_memory_write_enabled=True,
        profile_extractor=failing_extractor,
    )

    with pytest.raises(LLMServiceUnavailable) as raised:
        manager.extract_and_update_profile("u1", [{"role": "user", "content": "我是新手"}])

    assert raised.value.error_code == "llm_http_error"


def test_chroma_vector_store_skips_embedding_query_when_collection_is_empty():
    from memory.memory_manager import ChromaVectorStore

    class EmptyCollection:
        def __init__(self):
            self.queried = False

        def count(self):
            return 0

        def query(self, *args, **kwargs):
            self.queried = True
            raise AssertionError("empty collection must not query embeddings")

    store = ChromaVectorStore.__new__(ChromaVectorStore)
    store.collection = EmptyCollection()

    assert store.search("u1", "轻量球拍") == []
    assert store.collection.queried is False


def test_chroma_vector_store_read_only_does_not_create_missing_collection(monkeypatch):
    from memory.memory_manager import ChromaVectorStore

    class Client:
        def __init__(self):
            self.read_calls = []

        def get_collection(self, collection_name):
            self.read_calls.append(collection_name)
            return object()

        def get_or_create_collection(self, collection_name):
            raise AssertionError("read-only memory must not create a Chroma collection")

    client = Client()
    monkeypatch.setitem(sys.modules, "chromadb", SimpleNamespace(PersistentClient=lambda path: client))

    store = ChromaVectorStore("episodic", "/tmp/chroma", write_enabled=False)

    assert store.collection is not None
    assert client.read_calls == ["episodic"]
