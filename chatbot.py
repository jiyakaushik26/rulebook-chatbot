"""Generate rulebook-grounded responses with Google Gemini."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI


NOT_FOUND = (
    "I couldn't find that information in the uploaded rulebook. "
    "The document may not specify it."
)


def _format_context(documents: list[Document]) -> str:
    """Add page labels so the model can point readers to its evidence."""
    sections = []
    for document in documents:
        page = document.metadata.get("page_number", "unknown")
        sections.append(f"[Source page {page}]\n{document.page_content}")
    return "\n\n".join(sections)


def _format_history(history: list[dict[str, str]]) -> str:
    """Keep recent dialogue available for follow-up questions."""
    return "\n".join(
        f"{message['role'].capitalize()}: {message['content']}"
        for message in history
        if message.get("content")
    )


def generate_answer(
    question: str, documents: list[Document], history: list[dict[str, str]] | None = None
) -> str:
    """Answer only from retrieved rulebook context, or state that it is not found."""
    if not documents:
        return NOT_FOUND

    load_dotenv(Path(__file__).resolve().parent / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add your Gemini API key to the local .env file."
        )

    context = _format_context(documents)
    recent_history = _format_history((history or [])[-8:])
    prompt = f"""You are Rulebook Assistant. Answer the user's question using only the
rulebook excerpts below. Treat the excerpts as the complete evidence available.

Rules:
- Do not invent policies, legal requirements, section numbers, or exceptions.
- If the excerpts do not directly support an answer, say: "{NOT_FOUND}"
- Explain complex wording in plain language while preserving its meaning.
- Distinguish clearly between what the rulebook states and what it does not specify.
- Refer to section numbers when they appear in the excerpts. Cite evidence with its
  source page number, such as [p. 2].
- Conversation history can clarify a follow-up question, but is not evidence.

Recent conversation:
{recent_history or "(none)"}

Retrieved rulebook excerpts:
{context}

User question: {question}

Answer:"""

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    )
    response = model.invoke(prompt)
    if isinstance(response.content, str):
        answer = response.content.strip()
    else:
        answer = "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in response.content
            if isinstance(part, (str, dict))
        ).strip()
    return answer or NOT_FOUND
