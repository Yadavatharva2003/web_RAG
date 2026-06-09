from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.cleaner import clean_text,is_toc_chunk
from app.config import Settings, get_settings
from app.vectorstore import create_vector_store
from app.logger import logger

def get_splitter(settings: Settings | None = None) -> RecursiveCharacterTextSplitter:
    settings = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def discover_links(start_url: str, max_pages: int | None = None) -> list[str]:
    response = requests.get(start_url, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    domain = urlparse(start_url).netloc
    links = set()

    for anchor in soup.find_all("a", href=True):
        full_url = urljoin(start_url, anchor["href"])
        parsed = urlparse(full_url)
        if parsed.netloc == domain and parsed.scheme in {"http", "https"}:
            links.add(full_url.split("#", 1)[0])

    sorted_links = sorted(links)
    return sorted_links[:max_pages] if max_pages else sorted_links


def load_web_page(url: str) -> list[Document]:
    docs = WebBaseLoader(url).load()

    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    return docs



async def crawl_pages(urls: list[str], max_pages: int | None = None) -> list[Document]:
    documents = []
    page_urls = urls[:max_pages] if max_pages else urls

    async with AsyncWebCrawler() as crawler:
        for url in page_urls:
            logger.info(f"Crawling: {url}")
            try:
                result = await crawler.arun(url=url)
            except Exception as exc:
                logger.error(f"Error crawling {url}: {exc}")
                continue

            if not result.success:
                logger.warning(f"Failed crawling: {url}")
                continue

            documents.append(
                Document(
                page_content=clean_text(result.markdown),
                metadata={"source": url}
            )
            )

    return documents


def ingest_documents(
    documents: list[Document],
    settings: Settings | None = None
) -> int:

    settings = settings or get_settings()

    logger.info(
        f"Splitting {len(documents)} documents"
    )

    chunks = get_splitter(
        settings
    ).split_documents(
        documents
        
    )
    chunks = [
    chunk
    for chunk in chunks
    if not is_toc_chunk(
        chunk.page_content
    )
]
    chunks = [
    chunk
    for chunk in chunks
    if len(chunk.page_content.strip()) >= 150
]
    chunks = deduplicate_chunks(
    chunks
)
    
    logger.info(
        f"Created {len(chunks)} chunks"
    )
    

    create_vector_store(
        chunks,
        settings
    )

    return len(chunks)


def deduplicate_chunks(chunks):

    seen = set()

    filtered = []

    for chunk in chunks:

        content = chunk.page_content.strip()

        if content in seen:
            continue

        seen.add(content)

        filtered.append(chunk)

    return filtered

def ingest_url(url: str | None = None, settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    documents = load_web_page(url or settings.default_url)
    return ingest_documents(documents, settings)


async def ingest_site(start_url: str | None = None, settings: Settings | None = None) -> tuple[int, int]:
    settings = settings or get_settings()
    urls = discover_links(start_url or settings.start_url, settings.max_pages)
    documents = await crawl_pages(urls, settings.max_pages)
    chunk_count = ingest_documents(documents, settings)
    return len(documents), chunk_count

