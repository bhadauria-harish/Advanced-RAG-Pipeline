import time
from pathlib import Path
from typing import List, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from rag_app.core.config import Settings, get_settings, setup_logger
from rag_app.ingestion.indexer import DocumentIndexer
from rag_app.rag.generator import AnswerGenerator
from rag_app.rag.reranker import CrossEncoderReranker
from rag_app.rag.retriever import QueryTransformationRetriever, WebRetriever
from rag_app.rag.router import QueryRouter
from rag_app.rag.store import HybridStore, build_embeddings, build_llm
from rag_app.schemas.rag import (
    HealthResponse,
    IngestResponse,
    QueryResponse,
    RAGOverrides,
    RetrievedChunk,
)


class RAGState(TypedDict):
    question: str
    generation: str
    route: str
    strategy: str
    tried_strategies: List[str]
    web_query: str
    tried_web_queries: List[str]
    documents: List[Document]
    is_relevant: bool
    rewrite_count: int
    is_grounded: bool
    hallucination_count: int
    is_sufficient: bool
    insufficiency_count: int
    # Per-request runtime toggles
    use_routing: bool
    use_hybrid: bool
    use_dedup: bool
    use_reranking: bool
    use_self_correction: bool


class RAGPipeline:
    """Full LangGraph Adaptive + Corrective + Self-RAG pipeline."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.logger = setup_logger(__name__, self.settings.log_file)

        self.gen_model = build_llm(
            self.settings.generation_model,
            self.settings.llm_temperature,
            self.settings.groq_api_key,
        )
        self.router_model = build_llm(
            self.settings.router_model,
            self.settings.llm_temperature,
            self.settings.groq_api_key,
        )

        self.embeddings = build_embeddings(self.settings)
        self.store = HybridStore(self.settings, self.embeddings)
        self.indexer = DocumentIndexer(self.store, self.router_model, self.settings)

        # Index any PDFs already present in data/
        self.indexer.ingest_directory(self.settings.data_dir)

        self.reranker = CrossEncoderReranker(self.settings.reranker_model)
        self.router = QueryRouter(self.router_model, self.settings.corpus_description)
        self.retriever = QueryTransformationRetriever(
            self.router_model, self.store, self.reranker, self.settings
        )
        self.web = WebRetriever(self.router_model, self.settings)
        self.generator = AnswerGenerator(self.gen_model, self.router_model)

        self.app = self._build_graph()

    # --- Graph Nodes ---

    def _analyze_query(self, state: RAGState) -> RAGState:
        if not state["use_routing"]:
            route = "index_lookup" if self.store.chunk_count() > 0 else "web_search"
        else:
            route = self.router.route(state["question"])
            if route == "index_lookup" and self.store.chunk_count() == 0:
                self.logger.warning("No PDFs indexed yet; redirecting index_lookup -> web_search")
                route = "web_search"
        self.logger.info("Routed to: %s", route)
        return {**state, "route": route}

    def _clarify(self, state: RAGState) -> RAGState:
        return {**state, "generation": self.router.clarify(state["question"])}

    def _select_strategy(self, state: RAGState) -> RAGState:
        if not state["use_routing"]:
            strategy = self.settings.default_strategy
        else:
            strategy = self.router.select_strategy(state["question"], state["tried_strategies"])
        self.logger.info("Strategy chosen: %s", strategy)
        return {**state, "strategy": strategy}

    def _retrieve_index(self, state: RAGState) -> RAGState:
        docs = self.retriever.retrieve(
            question=state["question"],
            strategy=state["strategy"],
            use_hybrid=state["use_hybrid"],
            use_dedup=state["use_dedup"],
            use_reranking=state["use_reranking"],
        )
        return {**state, "documents": docs}

    def _generate_web_query(self, state: RAGState) -> RAGState:
        query = self.web.generate_query(state["question"], state["tried_web_queries"])
        self.logger.info("Web query: %s", query)
        return {**state, "route": "web_search", "web_query": query}

    def _run_web_search(self, state: RAGState) -> RAGState:
        docs = self.web.search(state["web_query"])
        return {**state, "documents": docs}

    def _grade_retrieval(self, state: RAGState) -> RAGState:
        if not state["use_self_correction"]:
            return {**state, "is_relevant": True}

        relevant = self.generator.is_relevant(state["question"], state["documents"])
        self.logger.info("Retrieval relevant: %s", relevant)
        if relevant:
            return {**state, "is_relevant": True}

        tried_strats = list(state["tried_strategies"])
        tried_web = list(state["tried_web_queries"])
        if state["route"] == "index_lookup" and state["strategy"]:
            tried_strats.append(state["strategy"])
        elif state["route"] == "web_search" and state["web_query"]:
            tried_web.append(state["web_query"])

        return {
            **state,
            "is_relevant": False,
            "rewrite_count": state["rewrite_count"] + 1,
            "tried_strategies": tried_strats,
            "tried_web_queries": tried_web,
        }

    def _generate_answer(self, state: RAGState) -> RAGState:
        answer = self.generator.generate(
            question=state["question"],
            docs=state["documents"],
            strict=state["hallucination_count"] > 0,
        )
        return {**state, "generation": answer}

    def _grade_hallucination(self, state: RAGState) -> RAGState:
        if not state["use_self_correction"]:
            return {**state, "is_grounded": True}

        grounded = self.generator.is_grounded(state["documents"], state["generation"])
        self.logger.info("Grounded: %s", grounded)
        if grounded:
            return {**state, "is_grounded": True}
        return {
            **state,
            "is_grounded": False,
            "hallucination_count": state["hallucination_count"] + 1,
        }

    def _grade_sufficiency(self, state: RAGState) -> RAGState:
        if not state["use_self_correction"]:
            return {**state, "is_sufficient": True}

        sufficient = self.generator.is_sufficient(state["question"], state["generation"])
        self.logger.info("Sufficient: %s", sufficient)
        if sufficient:
            return {**state, "is_sufficient": True}
        return {
            **state,
            "is_sufficient": False,
            "insufficiency_count": state["insufficiency_count"] + 1,
        }

    def _re_retrieve(self, state: RAGState) -> RAGState:
        if state["route"] == "web_search":
            tried_web = list(state["tried_web_queries"]) + ([state["web_query"]] if state["web_query"] else [])
            new_q = self.web.generate_query(state["question"], tried_web)
            docs = self.web.search(new_q)
            return {
                **state,
                "web_query": new_q,
                "tried_web_queries": tried_web,
                "documents": docs,
                "hallucination_count": 0,
            }

        fallback = "rag_fusion" if state["strategy"] == "decomposition" else "decomposition"
        docs = self.retriever.retrieve(
            question=state["question"],
            strategy=fallback,
            use_hybrid=state["use_hybrid"],
            use_dedup=state["use_dedup"],
            use_reranking=state["use_reranking"],
        )
        return {**state, "strategy": fallback, "documents": docs, "hallucination_count": 0}

    # --- Conditional Edges ---

    @staticmethod
    def _decide_route(state: RAGState) -> str:
        return state["route"]

    def _decide_after_grade(self, state: RAGState) -> str:
        if state["is_relevant"]:
            return "proceed"
        if state["rewrite_count"] < self.settings.max_retries:
            return "retry_web" if state["route"] == "web_search" else "retry_index"
        if state["route"] == "index_lookup":
            return "fallback_web"
        return "proceed"

    def _decide_after_hallucination(self, state: RAGState) -> str:
        if state["is_grounded"] or state["hallucination_count"] >= self.settings.max_retries:
            return "check_sufficiency"
        return "regenerate"

    def _decide_after_sufficiency(self, state: RAGState) -> str:
        if state["is_sufficient"] or state["insufficiency_count"] >= self.settings.max_retries:
            return "done"
        return "re_retrieve"

    def _build_graph(self):
        g = StateGraph(RAGState)
        g.add_node("analyze_query", self._analyze_query)
        g.add_node("clarify", self._clarify)
        g.add_node("select_strategy", self._select_strategy)
        g.add_node("retrieve_index", self._retrieve_index)
        g.add_node("generate_web_query", self._generate_web_query)
        g.add_node("run_web_search", self._run_web_search)
        g.add_node("grade_retrieval", self._grade_retrieval)
        g.add_node("generate_answer", self._generate_answer)
        g.add_node("grade_hallucination", self._grade_hallucination)
        g.add_node("grade_sufficiency", self._grade_sufficiency)
        g.add_node("re_retrieve", self._re_retrieve)

        g.add_edge(START, "analyze_query")
        g.add_conditional_edges(
            "analyze_query",
            self._decide_route,
            {
                "needs_clarification": "clarify",
                "index_lookup": "select_strategy",
                "web_search": "generate_web_query",
            },
        )
        g.add_edge("clarify", END)
        g.add_edge("select_strategy", "retrieve_index")
        g.add_edge("retrieve_index", "grade_retrieval")
        g.add_edge("generate_web_query", "run_web_search")
        g.add_edge("run_web_search", "grade_retrieval")

        g.add_conditional_edges(
            "grade_retrieval",
            self._decide_after_grade,
            {
                "retry_index": "select_strategy",
                "retry_web": "generate_web_query",
                "fallback_web": "generate_web_query",
                "proceed": "generate_answer",
            },
        )
        g.add_edge("generate_answer", "grade_hallucination")
        g.add_conditional_edges(
            "grade_hallucination",
            self._decide_after_hallucination,
            {"regenerate": "generate_answer", "check_sufficiency": "grade_sufficiency"},
        )
        g.add_conditional_edges(
            "grade_sufficiency",
            self._decide_after_sufficiency,
            {"re_retrieve": "re_retrieve", "done": END},
        )
        g.add_edge("re_retrieve", "generate_answer")
        return g.compile()

    # --- Public API ---

    def ingest_pdf(self, file_path: Path) -> IngestResponse:
        return self.indexer.ingest_pdf(file_path)

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            total_chunks=self.store.chunk_count(),
            indexed_files=self.store.indexed_files(),
            generation_model=self.settings.generation_model,
            reranker_model=self.settings.reranker_model,
            toggles={
                "routing": self.settings.routing,
                "hybrid_search": self.settings.hybrid_search,
                "deduplication": self.settings.deduplication,
                "reranking": self.settings.reranking,
                "self_correction": self.settings.self_correction,
            },
        )

    def run(self, question: str, overrides: RAGOverrides | None = None) -> QueryResponse:
        ov = overrides or RAGOverrides()
        init_state: RAGState = {
            "question": question,
            "generation": "",
            "route": "",
            "strategy": "",
            "tried_strategies": [],
            "web_query": "",
            "tried_web_queries": [],
            "documents": [],
            "is_relevant": False,
            "rewrite_count": 0,
            "is_grounded": False,
            "hallucination_count": 0,
            "is_sufficient": False,
            "insufficiency_count": 0,
            "use_routing": self.settings.routing if ov.routing is None else ov.routing,
            "use_hybrid": self.settings.hybrid_search if ov.hybrid_search is None else ov.hybrid_search,
            "use_dedup": self.settings.deduplication if ov.deduplication is None else ov.deduplication,
            "use_reranking": self.settings.reranking if ov.reranking is None else ov.reranking,
            "use_self_correction": self.settings.self_correction if ov.self_correction is None else ov.self_correction,
        }

        t0 = time.perf_counter()
        result = self.app.invoke(init_state)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        sources = [
            RetrievedChunk(
                content=d.page_content,
                source_file=str(d.metadata.get("source_file", "unknown")),
                page=d.metadata.get("page"),
                rerank_score=d.metadata.get("rerank_score"),
            )
            for d in result["documents"]
        ]

        return QueryResponse(
            question=question,
            answer=result["generation"],
            route=result["route"],
            strategy=result["strategy"],
            web_query=result["web_query"],
            sources=sources,
            rewrite_count=result["rewrite_count"],
            hallucination_count=result["hallucination_count"],
            insufficiency_count=result["insufficiency_count"],
            latency_ms=latency_ms,
        )