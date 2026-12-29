from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .schemas import ChatRequest, ChatResponse, Source
from .retriever import MedicalRetriever
from .rag import build_llm, answer_question

retriever = None
llm = None

mukesh

prabir sahoo

@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, llm
    index_path = settings.storage_dir / "index.faiss"
    metadata_path = settings.storage_dir / "metadata.json"
    retriever = MedicalRetriever(index_path, metadata_path, settings.embedding_model)
    llm = build_llm(settings.openai_api_key, settings.openai_chat_model)
    yield

app = FastAPI(
    title="End-to-End Medical RAG Chatbot",
    version="1.0.0",
    description="A PDF-grounded medical information chatbot using FastAPI, LangChain, FAISS and OpenAI."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "index_loaded": retriever is not None}

@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if retriever is None or llm is None:
        raise HTTPException(status_code=503, detail="RAG service is not ready.")
    try:
        results = retriever.search(
            request.question,
            request.top_k or settings.top_k
        )
        if not results:
            return ChatResponse(
                answer="I could not find relevant information in the provided medical reference.",
                sources=[],
                disclaimer=(
                    "Educational information only. This chatbot is not a substitute "
                    "for a qualified healthcare professional."
                ),
            )
        answer = answer_question(request.question, results, llm)
        sources = [
            Source(page=r["page"], score=round(r["score"], 4), text=r["text"][:500])
            for r in results
        ]
        return ChatResponse(
            answer=answer,
            sources=sources,
            disclaimer=(
                "Educational information only. The source is an older medical reference "
                "and may not reflect current medical guidance. Do not use this chatbot "
                "for diagnosis, emergency decisions, or medication decisions."
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
