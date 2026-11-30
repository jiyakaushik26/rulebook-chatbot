"""Clean extracted PDF text and split it into retrieval-friendly chunks."""

import re
import unicodedata

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize whitespace and common invisible formatting characters."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"[\u200b-\u200f\uFEFF]", "", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t\f\v]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def clean_documents(documents: list[Document]) -> list[Document]:
    """Clean each page without changing its original metadata."""
    cleaned = []
    for document in documents:
        text = clean_text(document.page_content or "")
        if text:
            cleaned.append(
                Document(page_content=text, metadata=dict(document.metadata))
            )
    return cleaned


def split_documents(
    documents: list[Document], chunk_size: int = 500, chunk_overlap: int = 100
) -> list[Document]:
    """Split page text while carrying its source and page metadata to each chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)
