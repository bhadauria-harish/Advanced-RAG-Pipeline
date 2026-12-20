from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Reranks candidate documents using cross-encoder/ms-marco-MiniLM-L-6-v2."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: list[Document], top_k: int = 5) -> list[Document]:
        if not docs:
            return []

        pairs = [(query, d.page_content) for d in docs]
        scores = self._model.predict(pairs)

        scored_docs: list[tuple[float, Document]] = []
        for doc, score in zip(docs, scores):
            meta = dict(doc.metadata)
            meta["rerank_score"] = round(float(score), 4)
            scored_docs.append((float(score), Document(page_content=doc.page_content, metadata=meta)))

        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_docs[:top_k]]