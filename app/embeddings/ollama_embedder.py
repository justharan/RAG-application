
from ollama import Client


class OllamaEmbedder:
    """Generate text embeddings using a local Ollama model."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
    ):
        self.model = model
        self.client = Client(host=host)

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Convert multiple text chunks into embedding vectors."""

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All input texts must be non-empty strings.")

        embeddings = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            response = self.client.embed(
                model=self.model,
                input=batch,
            )

            embeddings.extend(response.embeddings)

        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single search query."""

        if not text.strip():
            raise ValueError("Query text must not be empty.")

        response = self.client.embed(
            model=self.model,
            input=text,
        )

        return response.embeddings[0]
