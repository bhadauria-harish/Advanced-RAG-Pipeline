from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from rag_app.core.config import get_settings
from rag_app.rag.pipeline import RAGPipeline
from rag_app.schemas.rag import HealthResponse, IngestResponse, QueryRequest, QueryResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = RAGPipeline(get_settings())
    yield


app = FastAPI(title="Advanced RAG API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return app.state.pipeline.health()


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    return app.state.pipeline.run(payload.question, payload.overrides)


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest = settings.data_dir / safe_name

    content = await file.read()
    dest.write_bytes(content)

    try:
        return app.state.pipeline.ingest_pdf(dest)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {exc}") from exc