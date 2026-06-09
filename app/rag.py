from app.config import Settings, get_settings
from app.retrieval import retrieve_hybrid
from app.llm import get_ollama_client
from app.logger import logger


client = get_ollama_client()

FALLBACK_ANSWER = "I could not find that information in the knowledge base."


def build_prompt(question: str, context: str) -> str:
    return f"""
You are a retrieval-augmented assistant.

Answer ONLY using the provided context.

Include all relevant steps and details found in the context.

Do not omit important instructions.

If the answer cannot be found in the context, respond:
"I could not find that information in the knowledge base."

"{FALLBACK_ANSWER}"

CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""


def answer_question(
    question: str,
    settings: Settings | None = None
) -> dict:

    settings = settings or get_settings()

    logger.info(f"Question received: {question}")

    docs = retrieve_hybrid(
        question,
        settings=settings
    )

    logger.info(
        f"Retrieved {len(docs)} documents"
    )

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    sources = sorted(
        {
            doc.metadata.get(
                "source",
                "Unknown"
            )
            for doc in docs
        }
    )

    logger.info(
        "Sending prompt to Ollama"
    )

    response = client.generate(
        model=settings.ollama_model,
        prompt=build_prompt(
            question,
            context
        )
    )

    logger.info(
        "Answer generated successfully"
    )

    return {
        "answer": response["response"],
        "sources": sources,
        "contexts": [
            doc.page_content
            for doc in docs
        ],
    }