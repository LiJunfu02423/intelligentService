from memory.llm_memory import LLMMemorySummarizer, LLMProfileExtractor


def test_llm_memory_summarizer_uses_summary_schema():
    class SpyLLM:
        def __init__(self):
            self.calls = []

        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            self.calls.append((system_prompt, user_prompt, schema_name, timeout_s))
            return {"summary": "用户是新手，预算1000以内，想买轻量球拍。"}

    llm = SpyLLM()
    summary = LLMMemorySummarizer(llm, timeout_s=7)([{"role": "user", "content": "我是新手"}])

    assert summary == "用户是新手，预算1000以内，想买轻量球拍。"
    assert llm.calls[0][2] == "summary_v1"
    assert llm.calls[0][3] == 7


def test_llm_profile_extractor_packages_summary_as_profile():
    class SpyLLM:
        def structured_json(self, system_prompt, user_prompt, schema_name, timeout_s=30):
            assert schema_name == "summary_v1"
            assert "用户画像" in system_prompt
            return {"summary": "偏好：轻量球拍；水平：beginner"}

    profile = LLMProfileExtractor(SpyLLM())([{"role": "user", "content": "我喜欢轻一点的球拍"}])

    assert profile == {
        "key": "conversation_preference",
        "type": "profile",
        "content": "偏好：轻量球拍；水平：beginner",
    }
