import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
VECTOR_DIR = ROOT_DIR / "vectorstore"
PDF_PATH = DATA_DIR / "Invest Telangana Global Summit 2026 Report.pdf"
DOCS_PATH = VECTOR_DIR / "chunks.jsonl"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

def validate_config(require_key=True):
    if require_key and not GOOGLE_API_KEY:
        raise EnvironmentError("GOOGLE_API_KEY is missing. Add your key to the .env file.")
    if CHUNK_SIZE <= 0 or not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ValueError("Chunk settings must satisfy CHUNK_SIZE > CHUNK_OVERLAP >= 0.")
    if TOP_K <= 0:
        raise ValueError("TOP_K must be a positive integer.")
