import shutil
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from sources import REGULATIONS_PAGE_URL

load_dotenv()

RAW_DOCS_PATH = Path("data/raw/regulations")
CHROMA_PATH = Path("data/chroma_db")


def ensure_data_dirs():
    RAW_DOCS_PATH.mkdir(parents=True, exist_ok=True)
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)


def get_latest_f1_2026_pdf_sources():
    headers = {"User-Agent": "F1-RAG-Project/1.0"}
    response = requests.get(REGULATIONS_PAGE_URL, headers=headers, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    pdf_sources = []
    seen = set()

    for link in soup.find_all("a", href=True):
        href = link["href"]
        full_url = urljoin(REGULATIONS_PAGE_URL, href)
        text = link.get_text(" ", strip=True).lower()
        url_lower = full_url.lower()

        if ".pdf" not in url_lower:
            continue

        is_f1_2026 = (
            ("2026" in text and ("f1" in text or "formula 1" in text))
            or "fia_2026_f1_regulations" in url_lower
        )

        if not is_f1_2026:
            continue

        if full_url in seen:
            continue

        filename = full_url.split("/")[-1].split("?")[0]

        pdf_sources.append({
            "name": filename,
            "url": full_url
        })
        seen.add(full_url)

    return pdf_sources


def download_file(url: str, destination: Path):
    headers = {"User-Agent": "F1-RAG-Project/1.0"}
    response = requests.get(url, headers=headers, timeout=120)
    response.raise_for_status()

    with open(destination, "wb") as f:
        f.write(response.content)


def download_regulation_documents(force_refresh: bool = False):
    ensure_data_dirs()
    sources = get_latest_f1_2026_pdf_sources()

    if not sources:
        raise ValueError("Aucun document FIA F1 2026 trouvé.")

    print("Documents détectés :")
    for source in sources:
        print(f" - {source['name']}")

    for source in sources:
        file_path = RAW_DOCS_PATH / source["name"]

        if file_path.exists() and not force_refresh:
            print(f"[SKIP] {source['name']} déjà présent.")
            continue

        print(f"[DOWNLOAD] {source['name']}")
        download_file(source["url"], file_path)


def load_all_pdfs(folder_path: Path):
    documents = []

    for pdf_file in folder_path.glob("*.pdf"):
        loader = PyMuPDFLoader(str(pdf_file))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = pdf_file.name

        documents.extend(docs)

    return documents


def add_chunk_ids(chunks):
    counters = {}

    for chunk in chunks:
        source_file = chunk.metadata.get("source_file", "unknown")
        page = chunk.metadata.get("page", "unknown")

        key = (source_file, page)
        counters[key] = counters.get(key, 0) + 1

        chunk_number = counters[key]
        chunk.metadata["chunk_id"] = f"{source_file}_p{page}_c{chunk_number}"

    return chunks


def reset_vectorstore_dir():
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)


def build_vectorstore(force_refresh: bool = False):
    ensure_data_dirs()

    download_regulation_documents(force_refresh=force_refresh)

    documents = load_all_pdfs(RAW_DOCS_PATH)

    if not documents:
        raise ValueError("Aucun PDF disponible pour construire l'index.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)
    chunks = add_chunk_ids(chunks)

    reset_vectorstore_dir()

    embeddings = OpenAIEmbeddings()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_PATH)
    )

    print(f"Base vectorielle créée avec {len(chunks)} chunks.")


if __name__ == "__main__":
    build_vectorstore(force_refresh=True)