from __future__ import annotations

import hashlib
import uuid

from api.schemas import ChatResponse
from core.config import Settings, load_settings
from core.llm_client import LLMServiceUnavailable, make_llm_client, reset_llm_circuit_breakers
from core.skill_loader import SkillManager
from mcp.knowledge_base import KnowledgeBase
from mcp.product_family_retriever import (
    LocalBGEEmbedder,
    ProductFamilyRetriever,
    ProductFamilySemanticIndex,
    family_documents_from_repository,
)
from mcp.repository_factory import make_catalog_repository, make_commerce_repository
from mcp.tool_manager import MCPToolManager
from memory.llm_memory import LLMMemorySummarizer, LLMProfileExtractor
from memory.memory_manager import MemoryManager
from memory.session_store import InMemorySessionStore
from monitor.span_recorder import SpanRecorder

from agent.workflow.business_agents import BusinessAgentRegistry
from agent.workflow.subgraph_registry import SubgraphRegistry
from agent.workflow.tennis_workflow_agent import TennisWorkflowAgent


class AgentRunner:
    def __init__(
        self,
        settings: Settings | None = None,
        session_store: InMemorySessionStore | None = None,
        memory_manager: MemoryManager | None = None,
    ):
        self.settings = settings or load_settings()
        self.session_store = session_store or InMemorySessionStore()
        self.memory_manager = memory_manager or self._make_memory_manager()
        self.skill_manager = SkillManager(
            root_dir=self.settings.skills_dir,
            max_prompt_chars=self.settings.skills_max_prompt_chars,
        )
        self.skill_manager.load()
        self.commerce_repository = make_commerce_repository(self.settings)
        self.catalog_repository = make_catalog_repository(self.settings)
        self.retrieval = KnowledgeBase.from_settings(self.settings)
        self.product_family_retriever = self._make_product_family_retriever(self.retrieval)
        self.product_family_semantic_prewarm_reason = self._prewarm_product_family_semantic()
        self.tool_manager = MCPToolManager.with_default_tools(
            repository=self.commerce_repository,
            catalog_repository=self.catalog_repository,
            product_family_retriever=self.product_family_retriever,
            product_search_timeout_s=self.settings.product_search_timeout_s,
        )
        self.subgraph_registry = SubgraphRegistry.default()
        self.business_agent_registry = BusinessAgentRegistry.default(self.skill_manager)
        self.benchmark_snapshot_metadata: dict | None = None

    def _make_product_family_retriever(self, retrieval: KnowledgeBase) -> ProductFamilyRetriever:
        semantic_index = None
        if self.settings.product_family_semantic_enabled:
            semantic_index = ProductFamilySemanticIndex(
                chroma_path=self.settings.chroma_path,
                embedder=LocalBGEEmbedder(self.settings.product_family_embedding_model),
                model_id=self.settings.product_family_embedding_model_id,
                expected_documents=(
                    family_documents_from_repository(self.catalog_repository)
                    if self.catalog_repository is not None
                    else None
                ),
            )
        return ProductFamilyRetriever.from_runtime(
            catalog_repository=self.catalog_repository,
            lexical_retrieval=retrieval,
            semantic_index=semantic_index,
            max_channel_candidates=self.settings.product_family_max_candidates,
        )

    def _prewarm_product_family_semantic(self) -> str | None:
        if not self.settings.product_family_semantic_prewarm:
            return "semantic_prewarm_disabled"
        if self.settings.llm_backend == "fake":
            return "semantic_prewarm_skipped_fake_backend"
        return self.product_family_retriever.prewarm_semantic()

    def _make_memory_manager(self) -> MemoryManager:
        llm = make_llm_client(self.settings)
        return MemoryManager.from_settings(
            self.settings,
            summarizer=LLMMemorySummarizer(llm, timeout_s=self.settings.llm_timeout_s),
            profile_extractor=LLMProfileExtractor(llm, timeout_s=self.settings.llm_timeout_s),
        )

    @classmethod
    def fake(cls) -> "AgentRunner":
        settings = Settings(
            llm_backend="fake",
            model_server="fake-server",
            model_judge="fake-judge",
            catalog_backend="disabled",
        )
        return cls(settings=settings)

    @classmethod
    def for_benchmark(cls, settings: Settings, snapshot) -> "AgentRunner":
        """Construct a benchmark-only runner from an already validated snapshot."""
        runner = cls.__new__(cls)
        runner.settings = settings
        runner.session_store = InMemorySessionStore()
        runner.memory_manager = runner._make_memory_manager()
        runner.skill_manager = SkillManager(
            root_dir=settings.skills_dir,
            max_prompt_chars=settings.skills_max_prompt_chars,
        )
        runner.skill_manager.load()
        runner.commerce_repository, runner.catalog_repository = snapshot.make_repositories()
        runner.retrieval = snapshot.make_knowledge_base()
        runner.product_family_retriever = runner._make_product_family_retriever(runner.retrieval)
        runner.product_family_semantic_prewarm_reason = runner._prewarm_product_family_semantic()
        runner.tool_manager = MCPToolManager.with_default_tools(
            repository=runner.commerce_repository,
            catalog_repository=runner.catalog_repository,
            product_family_retriever=runner.product_family_retriever,
            product_search_timeout_s=runner.settings.product_search_timeout_s,
        )
        runner.subgraph_registry = SubgraphRegistry.default()
        runner.business_agent_registry = BusinessAgentRegistry.default(runner.skill_manager)
        runner.benchmark_snapshot_metadata = snapshot.metadata()
        return runner

    def chat(
        self, message: str, user_id: str = "anonymous", session_id: str | None = None, locale: str = "zh"
    ) -> ChatResponse:
        sid = session_id or str(uuid.uuid4())
        storage_sid = self._storage_session_key(user_id, sid)
        trace_id = str(uuid.uuid4())
        span_recorder = SpanRecorder(trace_id=trace_id)
        try:
            self.session_store.append(storage_sid, "user", message)
            self.memory_manager.add_message(user_id, storage_sid, "user", message)
            memory_context = self.memory_manager.get_context(user_id, storage_sid, message)
            llm = make_llm_client(self.settings, span_recorder=span_recorder)
            request_retrieval = self.retrieval.for_request(
                llm,
                timeout_s=self.settings.llm_timeout_s,
                rewrite_enabled=self.settings.rag_rewrite_enabled,
                rerank_enabled=self.settings.rag_rerank_enabled,
            )
            request_tool_manager = self.tool_manager.for_request(
                span_recorder,
                llm=llm,
                retrieval=request_retrieval,
                timeout_s=self.settings.llm_timeout_s,
            )
            workflow = TennisWorkflowAgent(
                llm=llm,
                tool_manager=request_tool_manager,
                span_recorder=span_recorder,
                llm_timeout_s=self.settings.llm_timeout_s,
                retrieval=request_retrieval,
                skill_manager=self.skill_manager,
                subgraph_registry=self.subgraph_registry,
                business_agent_registry=self.business_agent_registry,
            )
            response = workflow.run(
                message=message,
                user_id=user_id,
                session_id=sid,
                locale=locale,
                memory_context=memory_context,
                long_term_memory_write_enabled=self.memory_manager.long_term_memory_write_enabled,
                profile_write_enabled=self.memory_manager.profile_write_enabled,
            )
            self.session_store.append(storage_sid, "assistant", response.answer)
            self.memory_manager.add_message(user_id, storage_sid, "assistant", response.answer)
            self.memory_manager.extract_and_update_profile(user_id, self.memory_manager.working_memory.recent(storage_sid))
            response.metadata["session_message_count"] = self.session_store.count(storage_sid)
            return response
        except LLMServiceUnavailable as exc:
            exc.attach_context(
                trace_id,
                {
                    "timings": {"total_ms": span_recorder.summary()["total_ms"]},
                    "llm_calls": span_recorder.summary()["llm_calls"],
                    "llm_transport_attempts": span_recorder.summary()["llm_transport_attempts"],
                    "llm_transport_failed_attempts": span_recorder.summary()["llm_transport_failed_attempts"],
                    "llm_transport_retry_attempts": span_recorder.summary()["llm_transport_retry_attempts"],
                    "spans": span_recorder.summary()["spans"],
                    "route_source": "llm_unavailable",
                    "route_error_code": exc.error_code,
                    "llm_unavailable": True,
                },
            )
            raise

    @staticmethod
    def _storage_session_key(user_id: str, session_id: str) -> str:
        payload = f"{user_id}\0{session_id}".encode("utf-8")
        return f"session:{hashlib.sha256(payload).hexdigest()}"

    def skills_summary(self) -> dict:
        return self.skill_manager.summary()

    def reload_skills(self) -> dict:
        self.skill_manager.load()
        return self.skill_manager.summary()

    def reset_llm_circuit_breaker(self) -> None:
        reset_llm_circuit_breakers()
