import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class MedicalRetriever:
    def __init__(self, index_path: Path, metadata_path: Path, embedding_model: str):
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "RAG index not found. Run: python scripts/ingest.py"
            )
        self.index = faiss.read_index(str(index_path))
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(embedding_model)

    def search(self, query: str, k: int = 5):
        vector = self.model.encode([query], normalize_embeddings=True)
        vector = np.asarray(vector, dtype="float32")
        scores, indices = self.index.search(vector, min(k, len(self.metadata)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.metadata[int(idx)].copy()
            item["score"] = float(score)
            results.append(item)
        return results
