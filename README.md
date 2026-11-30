# Rulebook Assistant

A beginner-friendly retrieval-augmented generation (RAG) chatbot that answers
questions from a PDF rulebook you upload. It uses LangChain to load and split
the PDF, Gemini to create embeddings and draft answers, and a persistent local
Chroma database to find relevant passages.

The rulebook itself is selected and processed locally. The uploaded PDF and
Chroma index are excluded from Git because company handbooks can contain
confidential information. The LLM and embedding requests send the question and
retrieved rulebook excerpts to Google's Gemini API.

## Features

- Upload a PDF rulebook and extract text page by page.
- Clean text while retaining headings, section numbers, page numbers, and source metadata.
- Split text into 500-character chunks with 100-character overlap.
- Create Gemini embeddings and persist them in local Chroma.
- Reuse an existing index for an unchanged PDF instead of adding duplicate chunks.
- Retrieve the three most relevant chunks for each question.
- Answer from retrieved rulebook evidence, include source pages, and state when the
  excerpts do not specify an answer.
- Maintain recent conversation history to support follow-up questions.
- Inspect retrieved passages in an expandable section.

## Technology

- Python and Streamlit
- LangChain and `PyPDFLoader`
- `RecursiveCharacterTextSplitter`
- Google Gemini chat and Google Generative AI embeddings
- ChromaDB with local persistence
- `python-dotenv` for local API-key configuration

## Requirements

- Python 3.10 or newer
- A Google Gemini API key with access to the configured chat and embedding models

## Installation

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a local `.env` file from the example and add your API key:

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. The example file contains placeholders only and
is safe to commit; `.env` is ignored by Git.

## Run

```bash
streamlit run app.py
```

In the app, upload your rulebook PDF and select **Process Rulebook**. Once
processing completes, ask a question in the chat form and select **Send**.
The first processing run creates a local Chroma index in `chroma_db/`; later
runs reuse the index if the same PDF is supplied. Uploading a different PDF
replaces the app's rulebook collection.

The app also keeps a local copy at `data/rulebook.pdf` so that it can be
reprocessed without uploading it again. Both that PDF and the vector database
are ignored by Git.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI, upload/process flow, chat history, and source display. |
| `load.py` | Reads PDF pages with `PyPDFLoader` and records page/source metadata. |
| `preprocess.py` | Normalizes extracted text and splits pages into overlapping chunks. |
| `embeddings.py` | Creates the Google Generative AI embeddings client. |
| `vector_store.py` | Creates and updates the persistent Chroma collection without duplicate chunks. |
| `retriever.py` | Finds the top three chunks most similar to a user's question. |
| `chatbot.py` | Builds the grounding prompt and asks Gemini to draft an answer. |
| `requirements.txt` | Python package dependencies. |
| `.env.example` | Placeholder configuration for local Gemini settings. |
| `data/` | Local upload location; the actual PDF is not tracked by Git. |
| `chroma_db/` | Persistent local vector index; database files are not tracked by Git. |

## How the RAG pipeline works

1. **Load:** `PyPDFLoader` extracts each PDF page. Empty pages are skipped, and
   page numbers are converted to human-readable one-based numbering.
2. **Clean:** whitespace and invisible formatting characters are normalized
   without removing section headings or rule references.
3. **Chunk:** LangChain's recursive splitter creates chunks of up to 500
   characters, overlapping adjacent chunks by 100 characters. Each chunk keeps
   its page and source metadata.
4. **Embed:** Google's embedding model converts every chunk into a numeric
   vector. Similar ideas are represented by vectors that are close together.
5. **Store:** Chroma saves each chunk, its metadata, and its vector locally.
   The PDF's SHA-256 fingerprint is used to reuse a matching index; a changed
   PDF replaces the contents of this app's collection.
6. **Retrieve:** The question is embedded using the same model, and Chroma
   returns the three closest chunks by semantic similarity.
7. **Generate:** Gemini receives the question, recent dialogue for follow-ups,
   and retrieved excerpts with page labels. The prompt requires it to stay
   within that evidence and say when the excerpts do not contain the answer.
8. **Show evidence:** The app displays page references beside the answer and
   lets you expand the exact retrieved passages.

LangChain connects the PDF loader, text splitter, embedding model, vector store,
and chat model through consistent document and model interfaces. The Gemini
embedding model handles semantic search; the Gemini chat model turns retrieved
evidence into a plain-language response. Chroma persists vectors between
application runs.

## Privacy and limitations

- Do not commit the uploaded rulebook, `.env`, or `chroma_db/`; `.gitignore`
  excludes them.
- Rulebook chunks and questions are sent to the configured Google Gemini API
  for embeddings, and retrieved excerpts plus questions are sent for answers.
  Confirm that your organization's data-handling rules permit this before using
  confidential materials.
- Answers are generated from retrieved passages and can still be imperfect.
  Check the cited pages in the original rulebook for important decisions.
- This sample is educational software, not legal or HR advice.
