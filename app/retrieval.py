from collections import defaultdict
from dataclasses import dataclass
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import Settings, get_settings
from app.vectorstore import get_vector_store
from app.logger import logger
from app.reranker import rerank_documents


@dataclass(frozen=True)
class RetrievedDocument:
    document: Document
    score: float


def retrieve_dense(
    query: str,
    k: int | None = None,
    settings: Settings | None = None
) -> list[Document]:

    settings = settings or get_settings()

    return get_vector_store().similarity_search(
        query,
        k=k or settings.retrieval_k
    )


def retrieve_hybrid(
    query: str,
    k: int | None = None,
    settings: Settings | None = None
) -> list[Document]:

    settings = settings or get_settings()

    limit = k or settings.retrieval_k

    logger.info(
        f"Retrieving documents for query: {query}"
    )

    dense_docs = retrieve_dense(
    query,
    settings.retrieval_pool_size,
    settings
)

    if not dense_docs:

        logger.warning(
            f"No documents found for query: {query}"
        )

        return []

    logger.info(
        f"Retrieved {len(dense_docs)} candidate documents"
    )

    dense_scores = {
        doc_key(doc): 1.0 / rank
        for rank, doc in enumerate(
            dense_docs,
            start=1
        )
    }

    query_terms = tokenize(query)

    bm25 = BM25Okapi(
        [
            tokenize(doc.page_content)
            for doc in dense_docs
        ]
    )

    raw_bm25_scores = bm25.get_scores(
        query_terms
    )

    bm25_scores = {
        doc_key(doc): float(
            raw_bm25_scores[index]
        )
        for index, doc in enumerate(
            dense_docs
        )
    }

    max_bm25 = max(
        bm25_scores.values()
    ) or 1.0

    combined = defaultdict(float)
    by_key = {}

    for doc in dense_docs:

        key = doc_key(doc)

        by_key[key] = doc

        combined[key] = (
            settings.hybrid_dense_weight
            * dense_scores[key]
            + (
                1
                - settings.hybrid_dense_weight
            )
            * (
                bm25_scores[key]
                / max_bm25
            )
        )

    hybrid_results = [
        by_key[key]
        for key, _ in sorted(
            combined.items(),
            key=lambda item: item[1],
            reverse=True
        )[:settings.retrieval_pool_size]
    ]

    logger.info(
        f"Running reranker on {len(hybrid_results)} documents"
    )

    reranked = rerank_documents(
        query=query,
        documents=hybrid_results,
        top_k=settings.rerank_top_k
    )

    logger.info(
        f"Returning {len(reranked)} reranked documents"
    )

    return reranked


def doc_key(
    doc: Document
) -> tuple[str, int]:

    return (
        doc.metadata.get(
            "source",
            ""
        ),
        hash(doc.page_content)
    )


def tokenize(
    text: str
) -> list[str]:

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )