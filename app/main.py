import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.config import settings
from app.database import init_db
from app.routers import documents, rag
from app.services.embeddings import UpstreamServiceError


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    await init_db()
    yield


app = FastAPI(
    title="RAG AI Assistant",
    description="Document ingestion, vector retrieval, and grounded RAG Q&A API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(UpstreamServiceError)
async def handle_upstream_error(_request: Request, exc: UpstreamServiceError):
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


app.include_router(documents.router, prefix="/documents", tags=["Documents"])
app.include_router(rag.router, prefix="/rag", tags=["RAG"])


@app.get("/")
async def root():
    return {"status": "ok", "version": "2.0.0"}
