from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from app.config import Settings, get_settings
from app.logger import logger


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:

    settings = get_settings()

    logger.info(
        f"Loading embedding model: {settings.embedding_model}"
    )

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model
    )


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:

    settings = get_settings()

    logger.info(
        f"Connecting to collection: {settings.collection_name}"
    )

    kwargs = {
        "embedding": get_embedding_model(),
        "collection_name": settings.collection_name,
    }

    if settings.qdrant_url:
        kwargs["url"] = settings.qdrant_url
    else:
        kwargs["path"] = str(settings.qdrant_path)

    return QdrantVectorStore.from_existing_collection(
        **kwargs
    )


def create_vector_store(
    documents,
    settings: Settings | None = None
) -> QdrantVectorStore:

    settings = settings or get_settings()

    logger.info(
        f"Creating vector store with {len(documents)} chunks"
    )

    kwargs = {
        "documents": documents,
        "embedding": get_embedding_model(),
        "collection_name": settings.collection_name,
    }

    if settings.qdrant_url:
        kwargs["url"] = settings.qdrant_url
    else:
        kwargs["path"] = str(settings.qdrant_path)

    return QdrantVectorStore.from_documents(
        **kwargs
    )