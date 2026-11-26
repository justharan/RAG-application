
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models


class QdrantStore:
    """Store and search text embeddings using local Qdrant."""

    def __init__(
        self,
        storage_path: str = "storage/qdrant",
        collection_name: str = "knowledge_chunks",
    ):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.collection_name = collection_name
        self.client = QdrantClient(path=str(self.storage_path))

    def create_collection(self, vector_size: int = 768) -> None:
        """Create the collection if it does not already exist."""

        if vector_size <= 0:
            raise ValueError("vector_size must be greater than zero.")

        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            existing_size = info.config.params.vectors.size

            if existing_size != vector_size:
                raise ValueError(
                    f"Collection '{self.collection_name}' already exists "
                    f"with vector size {existing_size}, but {vector_size} "
                    "was requested. Use a different collection name or "
                    "recreate the collection."
                )
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: list[dict] | None = None,
    ) -> None:
        """Insert or update text chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if not chunks:
            return

        if metadata is not None and len(metadata) != len(chunks):
            raise ValueError(
                "The number of metadata records must match the chunks."
            )

        vector_size = len(embeddings[0])

        if vector_size == 0:
            raise ValueError("Embeddings must not be empty.")

        if any(len(vector) != vector_size for vector in embeddings):
            raise ValueError("All embeddings must have the same dimensions.")

        self.create_collection(vector_size=vector_size)

        points = []

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            point_id = str(
                uuid5(NAMESPACE_URL, f"{self.collection_name}:{chunk}:{index}")
            )

            payload = {
                "text": chunk,
                "chunk_index": index,
            }

            if metadata is not None:
                payload.update(metadata[index])

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_embedding: list[float],
        limit: int = 5,
    ) -> list[dict]:
        """Search for the most similar chunks."""

        if not query_embedding:
            raise ValueError("Query embedding must not be empty.")

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        if not self.client.collection_exists(self.collection_name):
            return []

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "id": str(point.id),
                "score": point.score,
                "text": (point.payload or {}).get("text", ""),
                "metadata": {
                    key: value
                    for key, value in (point.payload or {}).items()
                    if key not in {"text", "chunk_index"}
                },
                "chunk_index": (point.payload or {}).get("chunk_index"),
            }
            for point in results.points
        ]

    def close(self) -> None:
        """Close the local Qdrant client."""

        self.client.close()
