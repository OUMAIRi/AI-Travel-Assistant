import logging
import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from langgraph.checkpoint.memory import MemorySaver
from ollama import Client
from pydantic import BaseModel, Field

from app.config import OLLAMA_HOST, OLLAMA_TIMEOUT
from app.graph import build_graph, run_chat

logger = logging.getLogger(__name__)


# schemas

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        max_length=100,
        description="Identifiant de conversation (active la mémoire).",
    )


class SourceRef(BaseModel):
    id: int
    chunk_id: str
    source: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    source: str  
    session_id: str
    is_simulated: bool
    sources: list[SourceRef] = []


# app

def create_app(graph=None) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resources = None
        if app.state.graph is None:
            from app.rag.pipeline import rag_answer
            from app.rag.resources import load_resources

            resources = load_resources()
            app.state.graph = build_graph(
                lambda q: rag_answer(q, resources),
                llm=Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT),
                checkpointer=MemorySaver(),
            )
        yield
        if resources is not None:
            resources.close()

    app = FastAPI(title="AI Travel Assistant", lifespan=lifespan)
    app.state.graph = graph
    lock = threading.Lock()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}


    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request) -> ChatResponse:
        session_id = body.session_id or str(uuid.uuid4())

        try:
            with lock:
                result = run_chat(
                    request.app.state.graph, body.message, thread_id=session_id
                )
        except Exception:  
            logger.exception("Erreur pendant le traitement de /chat")
            raise HTTPException(
                status_code=500,
                detail="Erreur interne : la demande n'a pas pu être traitée.",
            )

        return ChatResponse(
            answer=result["answer"],
            source=result["source"],
            session_id=session_id,
            is_simulated=result["is_simulated"],
            sources=result.get("sources") or [],
        )

    return app


app = create_app()
