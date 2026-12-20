import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_file_hash(file_path: Path) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_and_split_pdf(
    file_path: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[Document], str]:
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found at: {file_path}")

    file_hash = get_file_hash(file_path)
    docs = PyPDFLoader(str(file_path)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    splits = splitter.split_documents(docs)

    for split in splits:
        split.metadata["file_hash"] = file_hash
        split.metadata["source_file"] = file_path.name

    return splits, file_hash