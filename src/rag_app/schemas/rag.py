from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# --- LLM Structured Outputs ---

class RouteQuery(BaseModel):
    """Route a user question to the correct branch."""

    route: Literal["needs_clarification", "index_lookup", "web_search"] = Field(
        description=(
            "needs_clarification: question is ambiguous or missing context. "
            "index_lookup: question can be answered from the indexed documents. "
            "web_search: question is about current events or topics outside the indexed documents."
        )
    )


class SelectStrategy(BaseModel):
    """Pick the single best query-transformation strategy for this question."""

    strategy: Literal["rag_fusion", "decomposition", "step_back", "hyde", "direct"] = Field(
        description=(
            "rag_fusion: broad or comparative questions benefiting from multiple rephrased searches. "
            "decomposition: complex multi-part questions needing separate sub-queries. "
            "step_back: specific technical or troubleshooting questions needing broader conceptual context. "
            "hyde: conceptual/explanatory questions where a hypothetical passage matches textbook phrasing. "
            "direct: simple, unambiguous factual questions requiring no rewriting."
        )
    )


class QueryList(BaseModel):
    """Structured list of generated search queries (no numbering or preamble)."""

    queries: List[str] = Field(description="Clean search queries with no numbering or preamble.")


class GradeRetrieval(BaseModel):
    is_relevant: bool = Field(
        description="True if the retrieved documents contain information that helps answer the question."
    )


class GradeHallucination(BaseModel):
    is_grounded: bool = Field(
        description=(
            "True if every claim in the answer is supported by the documents. "
            "False if the answer adds, infers, or generalizes beyond the documents."
        )
    )


class GradeSufficiency(BaseModel):
    is_sufficient: bool = Field(
        description=(
            "True if the answer meaningfully addresses the question. "
            "False if it is a non-answer, unnecessary refusal, or only partially answers."
        )
    )


# --- API & Pipeline DTOs ---

class RAGOverrides(BaseModel):
    routing: Optional[bool] = None
    hybrid_search: Optional[bool] = None
    deduplication: Optional[bool] = None
    reranking: Optional[bool] = None
    self_correction: Optional[bool] = None


class RetrievedChunk(BaseModel):
    content: str
    source_file: str = "unknown"
    page: Optional[int] = None
    rerank_score: Optional[float] = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    overrides: Optional[RAGOverrides] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    route: str
    strategy: str
    web_query: str = ""
    sources: List[RetrievedChunk] = Field(default_factory=list)
    rewrite_count: int = 0
    hallucination_count: int = 0
    insufficiency_count: int = 0
    latency_ms: float = 0.0


class IngestResponse(BaseModel):
    filename: str
    file_hash: str
    chunks_added: int
    skipped: bool
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    total_chunks: int
    indexed_files: List[str]
    generation_model: str
    reranker_model: str
    toggles: dict[str, bool]