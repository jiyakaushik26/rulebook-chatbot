"""Persist rulebook chunks in a local Chroma vector database."""

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_PATH = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "rulebook_chunks"


def get_vector_store(embeddings: Embeddings) -> Chroma:
    """Open the persistent Chroma collection used by this project."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=embeddings,
    )


def index_documents(
    documents: list[Document], embeddings: Embeddings, source_hash: str
) -> tuple[Chroma, bool]:
    """Index a PDF once; replace only this app's collection for a new PDF."""
    if not documents:
        raise ValueError("There are no text chunks to index.")

    indexed_documents = []
    for document in documents:
        metadata = dict(document.metadata)
        metadata["source_hash"] = source_hash
        indexed_documents.append(
            Document(page_content=document.page_content, metadata=metadata)
        )

    store = get_vector_store(embeddings)
    existing = store.get(include=["metadatas"])
    existing_ids = existing.get("ids", [])
    existing_metadata = existing.get("metadatas", [])
    same_source_is_indexed = (
        len(existing_ids) == len(indexed_documents)
        and all(
            metadata and metadata.get("source_hash") == source_hash
            for metadata in existing_metadata
        )
    )

    if same_source_is_indexed:
        return store, False

    if existing_ids:
        store.delete(ids=existing_ids)

    document_ids = [
        hashlib.sha256(
            f"{source_hash}:{index}:{document.metadata.get('page_number', '')}:"
            f"{document.page_content}".encode("utf-8")
        ).hexdigest()
        for index, document in enumerate(indexed_documents)
    ]
    # Chroma calls the embedding model to turn each chunk into a searchable vector.
    store.add_documents(documents=indexed_documents, ids=document_ids)
    return store, True
