import chromadb
import torch
from chromadb.api.types import Metadata


class ClipDB:
    """Local ChromaDB wrapper for storing and querying video frame embeddings."""

    def __init__(self, db_path: str = "./data", collection_name: str = "clips"):
        self.client = chromadb.PersistentClient(path=db_path)

        # Use cosine space to match L2-normalized embeddings from ClipEngine
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_video(self, video_path: str, timestamps: list[float], embeddings: torch.Tensor):
        """
        Upserts all sampled frames for a single video into the collection.

        Args:
            video_path: Absolute or relative path to the source video file.
            timestamps: Frame timestamps in milliseconds.
            embeddings: L2-normalized tensor of shape [num_frames, embedding_dim].
        """
        # Cast to float32 before converting to Python lists (ChromaDB does not support bfloat16)
        vectors = embeddings.detach().cpu().float().tolist()

        # Deterministic IDs keep re-indexing idempotent via upsert
        ids = [f"{video_path}::frame_{i}" for i in range(len(timestamps))]

        metadatas: list[Metadata] = [
            {
                "video_path": video_path,
                "timestamp_ms": float(ts),
                "timestamp_s": round(float(ts) / 1000.0, 2),
            }
            for ts in timestamps
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=vectors,
            metadatas=metadatas,
        )

    def is_indexed(self, video_path: str) -> bool:
        """Returns True if at least one frame from video_path exists in the collection."""
        existing = self.collection.get(
            where={"video_path": video_path},
            limit=1,
        )
        return len(existing["ids"]) > 0

    def search(self, query_embedding: torch.Tensor, top_k: int = 5) -> list[dict]:
        """
        Queries the collection for the top_k most similar frames.

        Args:
            query_embedding: L2-normalized text embedding tensor of shape [1, embedding_dim].
            top_k: Maximum number of matching frames to return.

        Returns:
            List of dicts containing video_path, timestamp_s, and cosine similarity score.
        """
        query_vector = query_embedding.detach().cpu().float().tolist()

        raw = self.collection.query(
            query_embeddings=query_vector,
            n_results=top_k,
            include=["metadatas", "distances"],
        )

        if not raw["metadatas"] or not raw["distances"]:
            return []

        # Chroma returns batched results; index 0 corresponds to the single query
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        results = []
        for meta, dist in zip(metadatas, distances):
            # Convert cosine distance [0, 2] to cosine similarity [-1, 1]
            results.append(
                {
                    "video_path": meta["video_path"],
                    "timestamp_s": meta["timestamp_s"],
                    "score": round(1.0 - dist, 4),
                }
            )

        return results