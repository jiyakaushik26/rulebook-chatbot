"""Load each page of a rulebook PDF with its source metadata."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf.errors import PdfReadError


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """Read PDF pages and keep their original, one-based page numbers."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Rulebook PDF was not found: {path}")

    try:
        page_documents = PyPDFLoader(str(path)).load()
    except (OSError, PdfReadError, ValueError) as error:
        raise ValueError(f"Could not read the rulebook PDF: {error}") from error
    readable_documents = []
    empty_pages = []

    for document in page_documents:
        page_number = int(document.metadata.get("page", 0)) + 1
        text = document.page_content or ""
        if not text.strip():
            empty_pages.append(page_number)
            continue

        metadata = dict(document.metadata)
        metadata["page_number"] = page_number
        metadata["source"] = path.name
        readable_documents.append(
            Document(page_content=text, metadata=metadata)
        )

    if not readable_documents:
        pages = ", ".join(str(page) for page in empty_pages) or "unknown"
        raise ValueError(f"No readable text was found in the PDF (empty pages: {pages}).")

    return readable_documents
