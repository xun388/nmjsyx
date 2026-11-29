from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pypdf import PdfReader


PDF_PATH = Path(__file__).with_name("test.pdf")
CHROMA_DB_PATH = Path(__file__).with_name("chroma_db")
COLLECTION_NAME = "rag_collection"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def extract_text(pdf_path: Path) -> str:
    """Read and combine text from every page of a PDF."""
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into fixed-size character chunks with adjacent overlap."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    step = chunk_size - overlap
    return [text[start : start + chunk_size] for start in range(0, len(text), step)]


def save_chunks(chunks: list[str]) -> int:
    """Embed chunks and persist them in the local Chroma database."""
    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )

    ids = [f"chunk_{index}" for index in range(len(chunks))]
    # upsert makes subsequent runs update the same chunk IDs instead of failing.
    collection.upsert(documents=chunks, ids=ids)
    return len(chunks)


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

    text = extract_text(PDF_PATH)
    chunks = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    print(f"总共切分为 {len(chunks)} 块。")
    print("\n前 3 块内容：")
    for index, chunk in enumerate(chunks[:3], start=1):
        print(f"\n--- 第 {index} 块 ---")
        print(chunk)

    saved_count = save_chunks(chunks)
    print(f"\n成功存入数据库 {saved_count} 条。")


if __name__ == "__main__":
    main()
