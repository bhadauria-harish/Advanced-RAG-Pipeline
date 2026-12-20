from langchain_core.documents import Document


def resolve_content(doc: Document) -> str:
    """Unwrap multi-query aliases to their original source chunk."""
    return doc.metadata.get("source_chunk", doc.page_content)


def normalize_document(doc: Document) -> Document:
    """Return a Document guaranteed to hold real content (not an alias question)."""
    content = resolve_content(doc)
    meta = {k: v for k, v in doc.metadata.items() if k != "source_chunk"}
    return Document(page_content=content, metadata=meta)


def deduplicate_documents(docs: list[Document]) -> list[Document]:
    """Resolve aliases and remove exact duplicates while preserving rank order."""
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in docs:
        clean_doc = normalize_document(doc)
        key = clean_doc.page_content.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(clean_doc)
    return unique