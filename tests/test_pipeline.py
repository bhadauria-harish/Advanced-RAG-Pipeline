from langchain_core.documents import Document

from rag_app.rag.deduplicator import deduplicate_documents, resolve_content
from rag_app.rag.retriever import reciprocal_rank_fusion
from rag_app.rag.store import BM25Store


def test_deduplicate_unwraps_aliases():
    docs = [
        Document(page_content="What is RAG?", metadata={"source_chunk": "RAG combines retrieval and generation."}),
        Document(page_content="Define RAG.", metadata={"source_chunk": "RAG combines retrieval and generation."}),
        Document(page_content="BM25 is lexical search.", metadata={}),
    ]
    assert resolve_content(docs[0]) == "RAG combines retrieval and generation."
    deduped = deduplicate_documents(docs)
    assert len(deduped) == 2
    assert deduped[0].page_content == "RAG combines retrieval and generation."


def test_bm25_empty_and_ranked():
    bm25 = BM25Store()
    assert bm25.search("hybrid search") == []

    bm25.rebuild([
        Document(page_content="BM25 excels at exact keyword matching for error codes.", metadata={"page": 1}),
        Document(page_content="Dense embeddings capture semantic similarity.", metadata={"page": 2}),
    ])
    hits = bm25.search("exact keyword error codes", k=2)
    assert len(hits) == 1
    assert "BM25" in hits[0].page_content


def test_rrf_prioritizes_consensus_doc():
    d1 = Document(page_content="Chunk A")
    d2 = Document(page_content="Chunk B")
    d3 = Document(page_content="Chunk C")

    fused = reciprocal_rank_fusion([[d1, d2], [d2, d3]], rrf_k=60)
    assert fused[0].page_content == "Chunk B"