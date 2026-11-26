
from pathlib import Path

from pypdf import PdfReader

from app.embeddings.ollama_embedder import OllamaEmbedder
from app.vectorstore.qdrant_store import QdrantStore


PDF_PATH = Path("data/processed/knowledge_ocr.pdf")
STORAGE_PATH = "storage/qdrant"
COLLECTION_NAME = "knowledge_chunks"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def split_into_chunks(text: str) -> list[str]:
    """Split text into overlapping character chunks."""
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def main() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH.resolve()}"
        )

    print(f"Reading PDF: {PDF_PATH}")

    reader = PdfReader(str(PDF_PATH))
    chunks: list[str] = []
    metadata: list[dict] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        page_chunks = split_into_chunks(text)

        for chunk in page_chunks:
            chunks.append(chunk)
            metadata.append(
                {
                    "source": PDF_PATH.name,
                    "page": page_number,
                }
            )

    if not chunks:
        raise ValueError(
            "No text was extracted from the PDF. "
            "Check that the OCR-processed PDF contains readable text."
        )

    print(f"Extracted {len(reader.pages)} pages.")
    print(f"Created {len(chunks)} text chunks.")

    print("Generating embeddings with Ollama...")
    embedder = OllamaEmbedder(model="nomic-embed-text")
    embeddings = embedder.embed_texts(chunks)

    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "The number of embeddings does not match the number of chunks."
        )

    print(f"Generated {len(embeddings)} embeddings.")
    print(f"Embedding dimensions: {len(embeddings[0])}")

    if len(embeddings[0]) != 768:
        raise ValueError(
            "Expected 768-dimensional embeddings from nomic-embed-text."
        )

    store = QdrantStore(
        storage_path=STORAGE_PATH,
        collection_name=COLLECTION_NAME,
    )

    try:
        store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            metadata=metadata,
        )

        print("\nPDF indexed successfully!")
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Vector storage: {STORAGE_PATH}")
        print(f"Chunks indexed: {len(chunks)}")

        # Verify that the collection contains searchable results.
        results = store.search(embeddings[0], limit=1)
        print(f"Search verification: {len(results)} result(s) found.")

    finally:
        store.close()


if __name__ == "__main__":
    main()
