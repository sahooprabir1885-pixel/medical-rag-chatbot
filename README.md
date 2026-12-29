# 🩺 End-to-End Medical RAG Chatbot

An end-to-end Generative AI project that turns a medical reference PDF into a
question-answering assistant using **Retrieval-Augmented Generation (RAG)**.

> **Important:** This project is for educational/demo purposes. It is not a
> medical diagnostic or treatment system. The supplied reference is an older
> edition and may not reflect current medical guidance. Do not use the chatbot
> for emergencies, diagnosis, or medication decisions.

## Source document

The project is designed around *The Gale Encyclopedia of Medicine, Third Edition*.
The PDF's front matter identifies it as the third edition and lists five volumes
covering A-B, C-F, G-M, N-S and T-Z. The publisher copyright notice is retained
in the source document.

**The copyrighted PDF is intentionally not included in this GitHub repository.**
Place a copy you are legally permitted to use at:

```text
data/medical_book.pdf
```

Then run the ingestion script locally.

## Architecture

```text
                         ┌─────────────────────┐
                         │  Medical PDF         │
                         │  4,505 pages        │
                         └──────────┬──────────┘
                                    │
                              PyMuPDF extraction
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Text cleaning       │
                         │ Page metadata       │
                         └──────────┬──────────┘
                                    │
                           Recursive chunking
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ SentenceTransformers│
                         │ Embeddings          │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ FAISS Vector Index  │
                         └──────────┬──────────┘
                                    │
                         User question
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Semantic Retrieval  │
                         │ Top-K chunks        │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ LangChain Prompt    │
                         │ + OpenAI LLM        │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │ Grounded Answer     │
                         │ + Page Sources      │
                         └─────────────────────┘
```

## What this project demonstrates

- PDF ingestion and text extraction
- Page-aware document chunking
- Semantic embeddings with Sentence Transformers
- FAISS vector similarity search
- Retrieval-Augmented Generation
- LangChain prompt orchestration
- OpenAI LLM integration
- FastAPI REST API
- Streamlit chat UI
- Source/page citations
- Grounding and "not found in source" behavior
- Basic medical-safety guardrails
- Docker support
- Unit test example

## Project structure

```text
medical-rag-chatbot/
├── app/
│   ├── config.py
│   ├── main.py
│   ├── rag.py
│   ├── retriever.py
│   └── schemas.py
├── data/
│   └── README.md
├── scripts/
│   └── ingest.py
├── storage/
│   └── .gitkeep
├── tests/
│   └── test_cleaning.py
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── streamlit_app.py
└── README.md
```

## 1. Prerequisites

- Python 3.11+
- An OpenAI API key for answer generation
- A legally usable copy of the medical PDF

## 2. Setup

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key.

```text
OPENAI_API_KEY=your_key_here
```

## 3. Add the PDF

Copy your PDF to:

```text
data/medical_book.pdf
```

## 4. Build the RAG index

```bash
python scripts/ingest.py
```

This creates:

```text
storage/index.faiss
storage/metadata.json
storage/stats.json
```

The generated index is ignored by Git because it is derived from the local
source document.

## 5. Start the API

```bash
uvicorn app.main:app --reload
```

API:

```text
http://localhost:8000
```

Swagger:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/health
```

## 6. Start the UI

In another terminal:

```bash
streamlit run streamlit_app.py
```

Open:

```text
http://localhost:8501
```

## Example questions

Try questions that are directly answerable from the reference, such as:

- What is asthma?
- What are common symptoms associated with allergies?
- What does the reference say about diabetes mellitus?
- What is a blood culture?
- What is a chest x ray?
- What is the purpose of a cholesterol test?

The application retrieves relevant PDF passages and displays their page numbers.

## RAG pipeline explained

### 1. Ingestion

PyMuPDF extracts text page by page. Page number is retained as metadata.

### 2. Chunking

`RecursiveCharacterTextSplitter` creates overlapping chunks so relevant
information can be retrieved without sending the complete book to the LLM.

### 3. Embedding

Each chunk is converted to a vector using:

`sentence-transformers/all-MiniLM-L6-v2`

### 4. Vector search

FAISS performs cosine-style similarity search using normalized embeddings.

### 5. Retrieval

The API retrieves the most relevant chunks for the user's question.

### 6. Generation

LangChain formats the retrieved chunks into a grounding prompt. The OpenAI
chat model generates the final answer.

### 7. Source attribution

Every retrieved chunk carries its original PDF page number, which is returned
to the UI.

## API example

Request:

```json
{
  "question": "What is asthma?",
  "top_k": 5
}
```

Endpoint:

```text
POST /api/chat
```

Response shape:

```json
{
  "answer": "... [Page 123]",
  "sources": [
    {
      "page": 123,
      "score": 0.82,
      "text": "..."
    }
  ],
  "disclaimer": "Educational information only..."
}
```

## Docker

After the PDF has been placed in `data/` and the index has been built:

```bash
docker compose up --build
```

The API runs on port 8000 and Streamlit on port 8501.

## GitHub workflow

Before pushing:

```bash
git init
git add .
git commit -m "Initial medical RAG chatbot"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

Do **not** add:

- `.env`
- the source PDF
- generated FAISS indexes
- generated metadata containing source text

The `.gitignore` already excludes these local artifacts.

## Interview explanation

**Project:** End-to-End Medical RAG Chatbot

**Problem:** Users need a simple conversational interface to search a large
medical reference without manually navigating thousands of PDF pages.

**Solution:** I built a page-aware RAG pipeline. I extracted the PDF with
PyMuPDF, cleaned and chunked the content, generated embeddings with
Sentence Transformers, stored them in FAISS, retrieved the most relevant
chunks for each question, and passed only those chunks to an OpenAI LLM
through a LangChain prompt. The API is exposed through FastAPI and the user
interface is implemented in Streamlit.

**How hallucination is reduced:** The prompt explicitly restricts the model to
the retrieved context, requires it to say when the source does not contain
enough information, and returns page-level source references.

**Why RAG instead of fine-tuning:** The objective is knowledge retrieval from
a document. RAG keeps the source content external to the model, makes source
attribution possible, and allows the index to be rebuilt when the document
changes.

**Tech stack:** Python, FastAPI, LangChain, OpenAI, Sentence Transformers,
FAISS, PyMuPDF, Streamlit, Docker.

## Limitations and next improvements

1. The source is an older medical reference, so current clinical guidance
   should be checked independently.
2. OCR/text extraction quality depends on the PDF.
3. Retrieval can be improved with hybrid BM25 + vector search.
4. A reranker can improve top-K relevance.
5. Production deployment should add authentication, rate limiting, logging,
   monitoring and secret management.
6. A current, licensed medical knowledge source should be used for any
   real-world clinical application.
