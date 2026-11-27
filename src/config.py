"""
Centralized configuration for the Maharashtra GR Legislative Research Assistant.
Loads settings from the .env file and resolves all paths relative to the project root.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve the project root directory (parent of 'src/')
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)#
DATA_DIR: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data/home_department")
CHROMA_DB_DIR: Path = PROJECT_ROOT / os.getenv("CHROMA_DB_DIR", "chroma_db")

# --- ChromaDB Settings ---
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "maharashtra_gr_english")

# --- Embedding Model ---
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# --- Ingestion & Chunking Defaults (we will tune these in later steps) ---
TARGET_LANGUAGE: str = "English"
DEPARTMENT_NAME: str = "Home"
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

# --- Retrieval Defaults ---
DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "5"))
RRF_K: int = int(os.getenv("RRF_K", "60"))
HYBRID_CANDIDATES: int = int(os.getenv("HYBRID_CANDIDATES", "20"))
NEIGHBOR_CHUNKS: int = int(os.getenv("NEIGHBOR_CHUNKS", "2"))

# --- LLM Settings ---
# --- LLM Settings ---
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash-lite")
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
