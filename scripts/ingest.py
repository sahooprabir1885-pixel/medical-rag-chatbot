"""
Build a page-aware FAISS index from the supplied medical PDF.

Input:
  data/medical_book.pdf

Outputs:
  storage/index.faiss
  storage/metadata.json

The PDF itself is intentionally not included in the Git repository.
"""

import json
from pathlib import Path

import faiss
import fitz
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "data" / "medical_book.pdf"
STORAGE = ROOT / "storage"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

from app.text_utils import clean_text

def main():
    if not PDF_PATH.exists():
        raise SystemExit(
            f"PDF not found: {PDF_PATH}\n"
            "Place your legally usable copy of the medical PDF at that path."
        )

    STORAGE.mkdir(exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )

    doc = fitz.open(PDF_PATH)
    records = []

    print(f"Reading {len(doc)} PDF pages...")
    for page_idx in range(len(doc)):
        page_text = clean_text(doc[page_idx].get_text("text"))
        if not page_text:
            continue

        chunks = splitter.split_text(page_text)
        for chunk_idx, chunk in enumerate(chunks):
            if len(chunk.strip()) < 80:
                continue
            records.append({
                "page": page_idx + 1,
                "chunk_id": chunk_idx,
                "text": chunk,
            })

        if (page_idx + 1) % 250 == 0:
            print(f"Processed {page_idx + 1}/{len(doc)} pages...")

    print(f"Created {len(records):,} chunks.")
    texts = [r["text"] for r in records]

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(STORAGE / "index.faiss"))
    (STORAGE / "metadata.json").write_text(
        json.dumps(records, ensure_ascii=False),
        encoding="utf-8",
    )

    stats = {
        "pages": len(doc),
        "chunks": len(records),
        "embedding_model": MODEL_NAME,
        "dimension": int(embeddings.shape[1]),
    }
    (STORAGE / "stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )
    print("RAG index created successfully.")
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
