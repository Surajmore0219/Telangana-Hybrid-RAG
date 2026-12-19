import json
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import PDF_PATH, VECTOR_DIR, DOCS_PATH, CHUNK_SIZE, CHUNK_OVERLAP, validate_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def ingest():
    validate_config()
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Reference PDF not found: {PDF_PATH}")
    pages = PyPDFLoader(str(PDF_PATH)).load()
    if not pages:
        raise ValueError("No pages were extracted from the PDF.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = [doc for doc in splitter.split_documents(pages) if doc.page_content.strip()]
    if not chunks:
        raise ValueError("No readable text was extracted. The PDF may require OCR.")
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(VECTOR_DIR))
    # JSONL stores text and metadata for BM25; avoids loading arbitrary pickle files.
    with DOCS_PATH.open("w", encoding="utf-8") as handle:
        for doc in chunks:
            handle.write(json.dumps({"page_content": doc.page_content, "metadata": doc.metadata}, ensure_ascii=False) + "\n")
    logger.info("Ingestion complete: %d pages -> %d chunks; FAISS saved to %s", len(pages), len(chunks), VECTOR_DIR)

if __name__ == "__main__":
    try:
        ingest()
    except Exception as exc:
        logger.exception("Ingestion failed: %s", exc)
        raise SystemExit(1)
