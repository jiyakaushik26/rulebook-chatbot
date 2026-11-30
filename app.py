"""Streamlit interface for the Rulebook Assistant."""

import hashlib
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from chromadb.errors import ChromaError
from langchain_google_genai._common import GoogleGenerativeAIError

from chatbot import generate_answer
from embeddings import get_embeddings
from load import load_pdf
from preprocess import clean_documents, split_documents
from retriever import retrieve_relevant_chunks
from vector_store import get_vector_store, index_documents


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RULEBOOK_PATH = DATA_DIR / "rulebook.pdf"


def get_file_hash(file_bytes: bytes) -> str:
    """Return a stable fingerprint so an unchanged PDF is not indexed again."""
    return hashlib.sha256(file_bytes).hexdigest()


def render_sources(documents: list) -> str:
    """Format the page numbers used for an answer."""
    page_numbers = sorted(
        {
            document.metadata.get("page_number")
            for document in documents
            if document.metadata.get("page_number") is not None
        }
    )
    return ", ".join(f"p. {page}" for page in page_numbers) or "Page numbers unavailable"


def main() -> None:
    load_dotenv(PROJECT_DIR / ".env")
    st.set_page_config(page_title="Rulebook Assistant", page_icon="📘", layout="wide")

    st.title("Rulebook Assistant")
    st.caption("Ask questions and get answers grounded in your uploaded rulebook.")

    with st.sidebar:
        st.header("Rulebook Chatbot")
        st.write(
            "Upload and process a PDF rulebook, then ask questions about its policies, "
            "sections, and procedures."
        )
        uploaded_file = st.file_uploader("Upload your rulebook PDF", type=["pdf"])
        process_clicked = st.button(
            "Process Rulebook", type="primary", use_container_width=True
        )
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["messages"] = []

    selected_file_bytes = uploaded_file.getvalue() if uploaded_file else None
    if selected_file_bytes is not None:
        selected_hash = get_file_hash(selected_file_bytes)
    elif RULEBOOK_PATH.exists():
        selected_hash = get_file_hash(RULEBOOK_PATH.read_bytes())
    else:
        selected_hash = None

    if process_clicked:
        try:
            if selected_file_bytes is not None:
                if not selected_file_bytes.lstrip().startswith(b"%PDF-"):
                    raise ValueError("The uploaded file does not appear to be a valid PDF.")
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                RULEBOOK_PATH.write_bytes(selected_file_bytes)
                pdf_bytes = selected_file_bytes
            elif RULEBOOK_PATH.exists():
                pdf_bytes = RULEBOOK_PATH.read_bytes()
            else:
                raise ValueError("Upload a PDF rulebook before processing it.")

            source_hash = get_file_hash(pdf_bytes)
            documents = clean_documents(load_pdf(RULEBOOK_PATH))
            if not documents:
                raise ValueError("No readable text was found in the uploaded PDF.")

            chunks = split_documents(documents)
            embeddings = get_embeddings()
            _, was_indexed = index_documents(chunks, embeddings, source_hash)
            st.session_state["indexed_hash"] = source_hash
            st.session_state["indexed_chunk_count"] = len(chunks)
            if was_indexed:
                st.success(f"Processed {len(chunks)} text chunks and saved the index.")
            else:
                st.success(
                    f"This rulebook is already indexed ({len(chunks)} chunks); "
                    "the existing local index was reused."
                )
        except (
            ChromaError,
            GoogleGenerativeAIError,
            OSError,
            ValueError,
            RuntimeError,
        ) as error:
            st.error(f"Could not process the rulebook: {error}")

    if st.session_state.get("indexed_hash") and selected_hash:
        if st.session_state["indexed_hash"] == selected_hash:
            st.info(
                f"Rulebook ready: {st.session_state.get('indexed_chunk_count', 0)} "
                "chunks indexed."
            )
        elif uploaded_file is not None:
            st.warning("The selected PDF has changed. Process it before asking questions.")
    elif RULEBOOK_PATH.exists() and not st.session_state.get("indexed_hash"):
        st.caption("A local PDF is available. Select it above or click Process Rulebook.")

    st.subheader("Chat")
    messages = st.session_state.setdefault("messages", [])
    if not messages:
        st.chat_message("assistant").write(
            "Hello! I'm your Rulebook Assistant. Ask me anything about the uploaded "
            "rulebook, and I'll help you understand its rules, sections, and regulations."
        )

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption(f"Source pages: {message['sources']}")
            if message.get("context"):
                with st.expander("Retrieved context (for learning and debugging)"):
                    for index, chunk in enumerate(message["context"], start=1):
                        page = chunk.metadata.get("page_number", "unknown")
                        st.markdown(f"**Chunk {index} · page {page}**")
                        st.write(chunk.page_content)

    with st.form("question_form", clear_on_submit=True):
        question = st.text_input("Ask a question about the rulebook")
        submitted = st.form_submit_button("Send")

    if submitted and question.strip():
        indexed_hash = st.session_state.get("indexed_hash")
        if not indexed_hash:
            st.warning("Upload and process a rulebook before asking questions.")
        elif selected_hash != indexed_hash:
            st.warning("Process the currently selected PDF before asking questions.")
        else:
            try:
                embeddings = get_embeddings()
                store = get_vector_store(embeddings)
                retrieved = retrieve_relevant_chunks(question.strip(), store, k=3)
                history = [
                    item
                    for item in messages
                    if item["role"] in {"user", "assistant"}
                ][-8:]
                answer = generate_answer(question.strip(), retrieved, history)
                messages.append({"role": "user", "content": question.strip()})
                messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": render_sources(retrieved),
                        "context": retrieved,
                    }
                )
                st.rerun()
            except (
                ChromaError,
                GoogleGenerativeAIError,
                OSError,
                RuntimeError,
                ValueError,
            ) as error:
                st.error(f"Could not answer the question: {error}")


if __name__ == "__main__":
    main()
