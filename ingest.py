from pathlib import Path

from pypdf import PdfReader


PDF_PATH = Path(__file__).with_name("test.pdf")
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


if __name__ == "__main__":
    main()
