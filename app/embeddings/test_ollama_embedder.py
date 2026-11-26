
from app.embeddings.ollama_embedder import OllamaEmbedder


def main():
    embedder = OllamaEmbedder()

    texts = [
        "How do I reset my application password?",
        "The user cannot log in to the application.",
    ]

    vectors = embedder.embed_texts(texts)

    print("Input texts:", len(texts))
    print("Generated embeddings:", len(vectors))
    print("Vector dimensions:", len(vectors[0]))
    print("First 5 vector values:", vectors[0][:5])

    query_vector = embedder.embed_query(
        "I am unable to access my account."
    )

    print("Query vector dimensions:", len(query_vector))


if __name__ == "__main__":
    main()
