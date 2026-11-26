
from app.vectorstore.qdrant_store import QdrantStore


def main() -> None:
    print("Starting Qdrant test...")

    store = QdrantStore(
        storage_path="storage/qdrant_test",
        collection_name="test_chunks",
    )

    try:
        # Use three-dimensional sample vectors for this isolated test.
        chunks = [
            "Pega is a low-code application development platform.",
            "Qdrant stores and searches vector embeddings.",
            "Python is a programming language.",
        ]

        embeddings = [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0],
        ]

        metadata = [
            {"source": "pega.pdf"},
            {"source": "qdrant.pdf"},
            {"source": "python.pdf"},
        ]

        print("Inserting test chunks...")
        store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            metadata=metadata,
        )

        print("Searching for similar chunks...")
        results = store.search(
            query_embedding=[1.0, 0.0, 0.0],
            limit=2,
        )

        if not results:
            print("No results found.")
            return

        print("\nSearch results:")

        for result in results:
            print(f"\nText: {result['text']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Metadata: {result['metadata']}")

        print("\nQdrant test completed successfully.")

    finally:
        store.close()


if __name__ == "__main__":
    main()
