from agent.runner import AgentRunner
from memory.memory_manager import InMemoryWorkingMemory, MemoryManager


class ProfileStoreSpy:
    def __init__(self):
        self.writes = []

    def search(self, user_id, query, limit=3):
        return [{"content": "偏好轻量球拍"}]

    def upsert_profile(self, user_id, profile):
        self.writes.append((user_id, profile))


def test_profile_write_disabled_during_chat_by_default():
    profile = ProfileStoreSpy()
    memory = MemoryManager(
        working_memory=InMemoryWorkingMemory(max_messages=8),
        profile_store=profile,
        profile_write_enabled=False,
    )
    runner = AgentRunner.fake()
    runner.memory_manager = memory

    response = runner.chat("我喜欢轻一点的 Wilson 球拍", user_id="u1", session_id="s1")

    assert response.metadata["memory"]["profile_write_enabled"] is False
    assert profile.writes == []
    assert "偏好轻量球拍" not in str(response.metadata)
