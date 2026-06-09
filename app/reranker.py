from functools import lru_cache

from FlagEmbedding import FlagReranker

from app.logger import logger


@lru_cache(maxsize=1)
def get_reranker():

    logger.info(
        "Loading BGE reranker"
    )

    return FlagReranker(
        "BAAI/bge-reranker-base",
        use_fp16=False
    )


def rerank_documents(
    query: str,
    documents: list,
    top_k: int = 5
):

    if not documents:
        return []

    reranker = get_reranker()

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.compute_score(
        pairs
    )

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    logger.info(
        f"Reranked {len(documents)} documents"
    )

    return [
        doc
        for doc, score in ranked[:top_k]
    ]