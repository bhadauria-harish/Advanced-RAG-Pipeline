from tavily import TavilyClient
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from rag_app.core.config import Settings, setup_logger
from rag_app.rag.deduplicator import deduplicate_documents, normalize_document
from rag_app.rag.prompts import (
    DECOMPOSITION_PROMPT,
    HYDE_PROMPT,
    RAG_FUSION_PROMPT,
    STEP_BACK_PROMPT,
    WEB_QUERY_PROMPT,
)
from rag_app.rag.reranker import CrossEncoderReranker
from rag_app.rag.store import HybridStore
from rag_app.schemas.rag import QueryList


def reciprocal_rank_fusion(doc_lists: list[list[Document]], rrf_k: int = 60) -> list[Document]:
    """Fuse multiple ranked Document lists by normalized content using RRF."""
    scores: dict[str, float] = {}
    doc_by_key: dict[str, Document] = {}

    for docs in doc_lists:
        for rank, doc in enumerate(docs):
            clean = normalize_document(doc)
            key = clean.page_content.strip()
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + rrf_k)
            if key not in doc_by_key:
                doc_by_key[key] = clean

    ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return [doc_by_key[k] for k in ranked_keys]


class QueryTransformationRetriever:
    """Runs Dense/Hybrid BM25 search + 5 query strategies + dedup + CrossEncoder reranking."""

    def __init__(
        self,
        router_model,
        store: HybridStore,
        reranker: CrossEncoderReranker,
        settings: Settings,
    ):
        self.store = store
        self.reranker = reranker
        self.settings = settings

        self._rag_fusion_queries = RAG_FUSION_PROMPT | router_model.with_structured_output(QueryList)
        self._sub_questions = DECOMPOSITION_PROMPT | router_model.with_structured_output(QueryList)
        self._step_back_query = STEP_BACK_PROMPT | router_model | StrOutputParser()
        self._hyde_doc = HYDE_PROMPT | router_model | StrOutputParser()

    def _base_search(self, query: str, use_hybrid: bool) -> list[Document]:
        dense_docs = self.store.dense_search(query, k=self.settings.dense_top_k)
        if not use_hybrid:
            return [normalize_document(d) for d in dense_docs]

        bm25_docs = self.store.bm25_search(query, k=self.settings.bm25_top_k)
        return reciprocal_rank_fusion([dense_docs, bm25_docs], rrf_k=self.settings.rrf_k)

    def retrieve(
        self,
        question: str,
        strategy: str,
        use_hybrid: bool = True,
        use_dedup: bool = True,
        use_reranking: bool = True,
    ) -> list[Document]:
        if strategy == "rag_fusion":
            queries = [question] + self._rag_fusion_queries.invoke({"question": question}).queries
            candidates = reciprocal_rank_fusion(
                [self._base_search(q, use_hybrid) for q in queries],
                rrf_k=self.settings.rrf_k,
            )
        elif strategy == "decomposition":
            sub_qs = self._sub_questions.invoke({"question": question}).queries
            candidates = [d for sq in sub_qs for d in self._base_search(sq, use_hybrid)]
        elif strategy == "step_back":
            step_q = self._step_back_query.invoke({"question": question})
            candidates = self._base_search(question, use_hybrid) + self._base_search(step_q, use_hybrid)
        elif strategy == "hyde":
            hypo_doc = self._hyde_doc.invoke({"question": question})
            candidates = self._base_search(hypo_doc, use_hybrid)
        else:
            candidates = self._base_search(question, use_hybrid)

        if use_dedup:
            candidates = deduplicate_documents(candidates)
        else:
            candidates = [normalize_document(d) for d in candidates]

        if use_reranking:
            return self.reranker.rerank(question, candidates, top_k=self.settings.rerank_top_k)
        return candidates[: self.settings.rerank_top_k]


class WebRetriever:
    """Rewrites question into a search query (avoiding past failures) and runs Tavily."""

    def __init__(self, router_model, settings: Settings):
        self.logger = setup_logger(__name__, settings.log_file)
        self._max_results = settings.web_max_results
        self._generate_query = WEB_QUERY_PROMPT | router_model | StrOutputParser()
        self._client = TavilyClient(api_key=settings.tavily_api_key) if settings.tavily_api_key else None

    def generate_query(self, question: str, tried_queries: list[str] | None = None) -> str:
        tried_str = ", ".join(tried_queries) if tried_queries else "none"
        return self._generate_query.invoke({"question": question, "tried_queries": tried_str}).strip()

    def search(self, query: str) -> list[Document]:
        if not self._client:
            self.logger.warning("TAVILY_API_KEY is not set; skipping web search.")
            return []
        try:
            response = self._client.search(query=query, max_results=self._max_results)
            results = response.get("results", [])
        except Exception as exc:
            self.logger.warning("Tavily search failed: %s", exc)
            return []

        return [
            Document(
                page_content=item["content"],
                metadata={"source_file": item.get("url", "web_search"), "node_type": "web_result"},
            )
            for item in results
            if isinstance(item, dict) and item.get("content")
        ]