from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.config import get_settings
from app.ingest import ingest_site, ingest_url
from app.rag import answer_question
from app.retrieval import retrieve_hybrid
from app.logger import logger


app = FastAPI(
    title="Web RAG API"
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1
    )


class IngestRequest(BaseModel):
    url: str | None = None
    crawl_site: bool = False


@app.get("/health")
def health() -> dict:

    settings = get_settings()

    logger.info(
        "/health called"
    )

    return {
        "status": "ok",
        "collection_name": settings.collection_name,
        "qdrant_url": settings.qdrant_url,
        "qdrant_path": (
            str(settings.qdrant_path)
            if settings.qdrant_path
            else None
        ),
    }


@app.post("/retrieve")
def retrieve(
    request: AskRequest
) -> dict:

    logger.info(
        f"/retrieve called | query={request.question}"
    )

    docs = retrieve_hybrid(
        request.question
    )

    return {
        "results": [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in docs
        ]
    }


@app.post("/ask")
def ask(
    request: AskRequest
) -> dict:

    logger.info(
        f"/ask called | query={request.question}"
    )

    return answer_question(
        request.question
    )


@app.post("/ingest")
async def ingest(
    request: IngestRequest
) -> dict:

    logger.info(
        f"/ingest called | crawl_site={request.crawl_site}"
    )

    if request.crawl_site:

        documents, chunks = await ingest_site(
            request.url
        )

        logger.info(
            f"Ingest completed | documents={documents} chunks={chunks}"
        )

        return {
            "documents": documents,
            "chunks": chunks,
        }

    chunks = ingest_url(
        request.url
    )

    logger.info(
        f"Ingest completed | documents=1 chunks={chunks}"
    )

    return {
        "documents": 1,
        "chunks": chunks,
    }