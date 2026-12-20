from pathlib import Path

import numpy as np
from langchain_core.output_parsers import StrOutputParser
from sklearn.cluster import KMeans

from rag_app.core.config import Settings, setup_logger
from rag_app.ingestion.loader import get_file_hash, load_and_split_pdf
from rag_app.rag.prompts import MULTI_QUERY_PROMPT, RAPTOR_SUMMARY_PROMPT
from rag_app.rag.store import HybridStore
from rag_app.schemas.rag import IngestResponse, QueryList


class RaptorIndexer:
    """Hierarchical K-Means summary tree with dynamic cluster sizing."""

    def __init__(self, model, embedding_model, vectorstore, settings: Settings):
        self.model = model
        self.embedding_model = embedding_model
        self.vectorstore = vectorstore
        self.max_levels = settings.raptor_max_levels
        self.min_cluster_size = settings.raptor_min_cluster_size
        self.target_cluster_size = settings.raptor_target_cluster_size
        self.logger = setup_logger(__name__, settings.log_file)
        self._summarize = RAPTOR_SUMMARY_PROMPT | self.model | StrOutputParser()

    def _n_clusters(self, n_texts: int) -> int:
        return min(max(2, n_texts // self.target_cluster_size), n_texts - 1)

    def _cluster(self, texts: list[str]) -> np.ndarray:
        embeddings = np.array(self.embedding_model.embed_documents(texts))
        n_clusters = self._n_clusters(len(texts))
        return KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit_predict(embeddings)

    def _summarize_cluster(self, texts: list[str]) -> str:
        return self._summarize.invoke({"text": "\n\n".join(texts)})

    def _add_summary(self, summary: str, level: int, file_hash: str, source_file: str) -> None:
        self.vectorstore.add_texts(
            texts=[summary],
            metadatas=[{
                "node_type": "raptor_summary",
                "level": level,
                "file_hash": file_hash,
                "source_file": source_file,
            }],
        )

    def build(self, texts: list[str], file_hash: str, source_file: str, level: int = 1) -> None:
        if not texts:
            return
        if len(texts) <= self.min_cluster_size or level > self.max_levels:
            summary = self._summarize_cluster(texts)
            self._add_summary(summary, level, file_hash, source_file)
            self.logger.info("RAPTOR level %d: 1 root summary", level)
            return

        labels = self._cluster(texts)
        summaries = []
        for cid in sorted(set(labels)):
            cluster_texts = [t for t, lbl in zip(texts, labels) if lbl == cid]
            summary = self._summarize_cluster(cluster_texts)
            self._add_summary(summary, level, file_hash, source_file)
            summaries.append(summary)

        self.logger.info("RAPTOR level %d: %d summaries", level, len(summaries))
        if len(summaries) > 1:
            self.build(summaries, file_hash, source_file, level=level + 1)


class MultiQueryIndexer:
    """Adds question aliases pointing back to original chunks via source_chunk metadata."""

    def __init__(self, model, vectorstore, settings: Settings):
        self.vectorstore = vectorstore
        self.phrasings_per_chunk = settings.multi_query_phrasings
        self.logger = setup_logger(__name__, settings.log_file)
        self._generate = MULTI_QUERY_PROMPT | model.with_structured_output(QueryList)

    def index(self, chunks: list[str], file_hash: str, source_file: str) -> None:
        for chunk in chunks:
            phrasings = self._generate.invoke({"text": chunk, "n": self.phrasings_per_chunk}).queries
            if not phrasings:
                continue
            self.vectorstore.add_texts(
                texts=phrasings,
                metadatas=[
                    {
                        "node_type": "multi_query_alias",
                        "source_chunk": chunk,
                        "file_hash": file_hash,
                        "source_file": source_file,
                    }
                    for _ in phrasings
                ],
            )
        self.logger.info("Multi-query: added aliases for %d chunks", len(chunks))


class DocumentIndexer:
    """Handles hash-deduplicated PDF ingestion into Chroma + BM25 refresh."""

    def __init__(self, store: HybridStore, router_model, settings: Settings):
        self.store = store
        self.router_model = router_model
        self.settings = settings
        self.logger = setup_logger(__name__, settings.log_file)

    def ingest_pdf(self, file_path: Path) -> IngestResponse:
        file_hash = get_file_hash(file_path)
        existing_hashes = self.store.indexed_hashes()

        if file_hash in existing_hashes:
            self.logger.info("Skipping %s (already indexed: %s)", file_path.name, file_hash[:8])
            if self.settings.use_advanced_indexing:
                self._maybe_run_advanced_indexing(file_hash, file_path.name)
            return IngestResponse(
                filename=file_path.name,
                file_hash=file_hash,
                chunks_added=0,
                skipped=True,
                total_chunks=self.store.chunk_count(),
            )

        splits, file_hash = load_and_split_pdf(
            file_path,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.store.add_documents(splits)
        self.logger.info("Indexed %s (%d chunks)", file_path.name, len(splits))

        if self.settings.use_advanced_indexing:
            self._maybe_run_advanced_indexing(file_hash, file_path.name)

        return IngestResponse(
            filename=file_path.name,
            file_hash=file_hash,
            chunks_added=len(splits),
            skipped=False,
            total_chunks=self.store.chunk_count(),
        )

    def ingest_directory(self, directory: Path) -> list[IngestResponse]:
        directory.mkdir(parents=True, exist_ok=True)
        pdfs = sorted(directory.glob("*.pdf"))
        return [self.ingest_pdf(pdf) for pdf in pdfs]

    def _maybe_run_advanced_indexing(self, file_hash: str, source_file: str) -> None:
        file_data = self.store.vectorstore.get(where={"file_hash": file_hash})
        metadatas = file_data.get("metadatas") or []
        documents = file_data.get("documents") or []

        base_chunks = [t for t, m in zip(documents, metadatas) if not m.get("node_type")]
        raptor_exists = any(m.get("node_type") == "raptor_summary" for m in metadatas)
        mq_exists = any(m.get("node_type") == "multi_query_alias" for m in metadatas)

        if not raptor_exists:
            RaptorIndexer(self.router_model, self.store.embeddings, self.store.vectorstore, self.settings).build(
                base_chunks, file_hash=file_hash, source_file=source_file
            )
        if not mq_exists:
            MultiQueryIndexer(self.router_model, self.store.vectorstore, self.settings).index(
                base_chunks, file_hash=file_hash, source_file=source_file
            )