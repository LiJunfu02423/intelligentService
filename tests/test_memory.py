from memory.conversation_memory import ConversationMemory


def test_conversation_memory_is_session_scoped_and_windowed():
    memory = ConversationMemory(max_messages=2)

    memory.append("s1", "user", "第一句")
    memory.append("s1", "assistant", "第二句")
    memory.append("s1", "user", "第三句")
    memory.append("s2", "user", "另一个会话")

    assert [m["content"] for m in memory.recent("s1")] == ["第二句", "第三句"]
    assert [m["content"] for m in memory.recent("s2")] == ["另一个会话"]


def test_summary_failure_does_not_break_memory():
    def failing_summarizer(messages):
        raise RuntimeError("llm down")

    memory = ConversationMemory(max_messages=2, summary_threshold=1, summarizer=failing_summarizer)

    memory.append("s1", "user", "很长的历史")

    assert memory.summary("s1") == ""
    assert memory.recent("s1")[0]["content"] == "很长的历史"
