"""Find the most relevant rulebook chunks for a question."""

from langchain_core.documents import Document
from langchain_chroma import Chroma


def retrieve_relevant_chunks(
    question: str, vector_store: Chroma, k: int = 3
) -> list[Document]:
    """Return the top-k semantically similar chunks from Chroma."""
    if not question.strip():
        return []
    # Chroma embeds this question with the same model, then finds nearby chunk vectors.
    return vector_store.similarity_search(question, k=k)
