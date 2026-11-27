"""
Ingestion pipeline for Maharashtra Government General Resolutions (GRs).
Discovers English .txt files, extracts metadata, chunks text, generates embeddings,
and stores everything in a persistent ChromaDB collection.
"""

import re
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src import config
from src.utils import get_logger

logger = get_logger(__name__)

# Regex to capture the 8-digit YYYYMMDD date prefix and unique ID from filenames
FILENAME_PATTERN = re.compile(r"^(?P<date>\d{8})(?P<seq>\d+)")

# Regex to capture GR / Government Order number from the document header
GR_NUMBER_PATTERN = re.compile(
    r"GOVERNMENT\s+(?:RESOLUTION|ORDER|CIRCULAR|CORRIGENDUM)\s+NO\.?\s*[:\-]*\s*([^\n]+)",
    re.IGNORECASE,
)

# Separators ordered from largest natural boundary to smallest
RECURSIVE_SEPARATORS = ["\n# Page ", "\n\n", "\n", ". ", " "]


def discover_english_files(data_dir: Path) -> List[Path]:
    """Recursively find all English GR text files (*.en.txt) inside data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = sorted(data_dir.rglob("*.en.txt"))
    logger.info(f"Discovered {len(files)} English GR files in {data_dir}")
    return files


def extract_metadata(file_path: Path, text: str) -> Dict[str, Any]:
    """Extract ChromaDB-compatible metadata from a GR filename and its text content."""
    file_name = file_path.name
    doc_id = file_name.split(".")[0]
    year = 0
    gr_date = "Unknown"

    name_match = FILENAME_PATTERN.match(doc_id)
    if name_match:
        raw_date = name_match.group("date")
        year = int(raw_date[:4])
        gr_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"

    gr_number = "Unknown"
    gr_match = GR_NUMBER_PATTERN.search(text[:1500])
    if gr_match:
        cleaned = gr_match.group(1).strip().rstrip(",.")
        if cleaned:
            gr_number = cleaned

    return {
        "document_id": doc_id,
        "file_name": file_name,
        "file_path": str(file_path),
        "department": config.DEPARTMENT_NAME,
        "language": config.TARGET_LANGUAGE,
        "year": year,
        "gr_date": gr_date,
        "gr_number": gr_number,
    }


def get_indexed_document_ids() -> set[str]:
    """Fetch document_ids already stored in ChromaDB so re-runs skip them."""
    if not config.CHROMA_DB_DIR.exists():
        return set()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DB_DIR))
    try:
        col = client.get_collection(config.COLLECTION_NAME)
        metas = col.get(include=["metadatas"])["metadatas"]
        return {m["document_id"] for m in metas if m and "document_id" in m}
    except Exception:
        return set()


def load_documents(data_dir: Path) -> List[Dict[str, Any]]:
    """Read all English GR files and pair their text with extracted metadata."""
    files = discover_english_files(data_dir)
    existing_ids = get_indexed_document_ids()
    documents: List[Dict[str, Any]] = []
    skipped = 0

    for file_path in files:
        if file_path.name.split('.')[0] in existing_ids:
            skipped += 1
            continue
        try:
            text = file_path.read_text(encoding="utf-8").strip()
            if not text:
                logger.warning(f"Skipping empty file: {file_path.name}")
                skipped += 1
                continue

            metadata = extract_metadata(file_path, text)
            documents.append({"text": text, "metadata": metadata})

        except (UnicodeDecodeError, OSError) as exc:
            logger.error(f"Error reading {file_path.name}: {exc}")
            skipped += 1

    logger.info(
        f"Loaded {len(documents)} English documents successfully (skipped: {skipped})"
    )
    return documents


def _split_recursively(text: str, chunk_size: int, separators: List[str]) -> List[str]:
    """Split text using the first separator that breaks it into pieces <= chunk_size."""
    if len(text) <= chunk_size or not separators:
        return [text]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep not in text:
        return _split_recursively(text, chunk_size, remaining_seps)

    parts = text.split(sep)
    pieces: List[str] = []
    current = ""

    for i, part in enumerate(parts):
        piece = part if i == 0 else sep + part
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                pieces.append(current.strip())
            if len(piece) > chunk_size:
                pieces.extend(_split_recursively(piece.strip(), chunk_size, remaining_seps))
                current = ""
            else:
                current = piece

    if current.strip():
        pieces.append(current.strip())

    return pieces


def recursive_chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping chunks using recursive natural boundaries."""
    raw_chunks = _split_recursively(text, chunk_size, RECURSIVE_SEPARATORS)

    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped_chunks: List[str] = [raw_chunks[0]]
    for i in range(1, len(raw_chunks)):
        prev_tail = raw_chunks[i - 1][-chunk_overlap:].strip()
        combined = f"{prev_tail}\n{raw_chunks[i]}" if prev_tail else raw_chunks[i]
        overlapped_chunks.append(combined)

    return overlapped_chunks


def chunk_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert loaded documents into a flat list of chunks ready for embedding."""
    all_chunks: List[Dict[str, Any]] = []

    for doc in documents:
        chunks = recursive_chunk_text(doc["text"])
        doc_id = doc["metadata"]["document_id"]

        for idx, chunk_text in enumerate(chunks):
            chunk_meta = dict(doc["metadata"])
            chunk_meta["chunk_index"] = idx
            chunk_meta["total_chunks"] = len(chunks)

            all_chunks.append(
                {
                    "id": f"{doc_id}_chunk_{idx}",
                    "text": chunk_text,
                    "metadata": chunk_meta,
                }
            )

    logger.info(
        f"Created {len(all_chunks)} chunks from {len(documents)} documents "
        f"(avg {len(all_chunks) / max(len(documents), 1):.1f} chunks/doc)"
    )
    return all_chunks


def embed_and_store(chunks: List[Dict[str, Any]], batch_size: int = 64) -> None:
    """
    Generate embeddings for all chunks and upsert them into ChromaDB in batches.

    Args:
        chunks: List of chunk dicts containing 'id', 'text', and 'metadata'.
        batch_size: Number of chunks to embed and insert per batch.
    """
    if not chunks:
        logger.warning("No chunks to store. Skipping ChromaDB indexing.")
        return

    logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    model = SentenceTransformer(config.EMBEDDING_MODEL)

    # Ensure ChromaDB directory exists and initialize persistent client
    config.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DB_DIR))

    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    logger.info(
        f"Indexing {len(chunks)} chunks into collection '{config.COLLECTION_NAME}' "
        f"(batch_size={batch_size})..."
    )

    for start in tqdm(range(0, len(chunks), batch_size), desc="Embedding & Storing"):
        batch = chunks[start : start + batch_size]

        ids = [item["id"] for item in batch]
        texts = [item["text"] for item in batch]
        metadatas = [item["metadata"] for item in batch]

        # Generate normalized embeddings and convert from NumPy array to Python list
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    logger.info(
        f"Ingestion complete! Total chunks in '{config.COLLECTION_NAME}': {collection.count()}"
    )


def run_ingestion() -> None:
    """Execute the full ingestion pipeline end-to-end."""
    documents = load_documents(config.DATA_DIR)
    chunks = chunk_documents(documents)
    embed_and_store(chunks)


if __name__ == "__main__":
    run_ingestion()