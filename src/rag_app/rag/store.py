import math
import re
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from rag_app.core.config import Settings, setup_logger


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_llm(model_name: str, temperature: float, api_key: str) -> ChatGroq:
    return ChatGroq(
        model_name=model_name,
        temperature=temperature,
        api_key=api_key or None,
    )


class LuceneBM25(BM25Okapi):
    """BM25Okapi with Lucene-style non-negative IDF: ln(1 + (N - df + 0.5) / (df + 0.5))."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        self.idf = {
            word: math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for word, freq in nd.items()
        }
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


class BM25Store:
    """In-memory BM25 index synced directly from Chroma base chunks."""

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._bm25: LuceneBM25 | None = None

    def rebuild(self, docs: list[Document]) -> None:
        self._docs = [d for d in docs if d.page_content.strip()]
        if not self._docs:
            self._bm25 = None
            return
        corpus = [tokenize(d.page_content) for d in self._docs]
        self._bm25 = LuceneBM25(corpus)

    def search(self, query: str, k: int = 10) -> list[Document]:
        if not self._bm25 or not self._docs:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._docs[i] for i in ranked_indices[:k] if scores[i] > 0]


class HybridStore:
    """Manages persistent Chroma vectorstore + synced BM25 keyword index."""

    def __init__(self, settings: Settings, embeddings: HuggingFaceEmbeddings):
        self.settings = settings
        self.embeddings = embeddings
        self.logger = setup_logger(__name__, settings.log_file)
        settings.db_dir.mkdir(parents=True, exist_ok=True)

        self.vectorstore = Chroma(
            persist_directory=str(settings.db_dir),
            embedding_function=embeddings,
        )
        self.bm25 = BM25Store()
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        data = self.vectorstore.get(include=["documents", "metadatas"])
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        base_docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(docs, metas)
            if not (meta or {}).get("node_type")
        ]
        self.bm25.rebuild(base_docs)
        self.logger.info("BM25 index synced with %d base chunks", len(base_docs))

    def add_documents(self, docs: List[Document]) -> None:
        if not docs:
            return
        self.vectorstore.add_documents(docs)
        self.refresh_bm25()

    def dense_search(self, query: str, k: int) -> list[Document]:
        if self.chunk_count() == 0:
            return []
        return self.vectorstore.similarity_search(query, k=k)

    def bm25_search(self, query: str, k: int) -> list[Document]:
        return self.bm25.search(query, k=k)

    def chunk_count(self) -> int:
        return self.vectorstore._collection.count()

    def indexed_hashes(self) -> set[str]:
        meta_only = self.vectorstore.get(include=["metadatas"])
        return {
            m.get("file_hash")
            for m in (meta_only.get("metadatas") or [])
            if m and m.get("file_hash")
        }

    def indexed_files(self) -> list[str]:
        meta_only = self.vectorstore.get(include=["metadatas"])
        files = {
            m.get("source_file")
            for m in (meta_only.get("metadatas") or [])
            if m and m.get("source_file")
        }
        return sorted(files)