from functools import lru_cache
from ollama import Client

from app.config import get_settings

@lru_cache(maxsize=1)
def get_ollama_client():

    settings = get_settings()

    return Client(
        host=settings.ollama_base_url
    )