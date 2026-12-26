
import os
import re
import pickle
import numpy as np
import faiss

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from document_processing import process_pdf


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(PROJECT_DIR, "thinkpython.pdf")

CHUNK_SIZE = 500
OVERLAP = 100

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"


def tokenize(text):
    return re.findall(r"\b[a-z0-9_]+\b", text.lower())


def build_index():

    artifact_path = os.path.join(
        PROJECT_DIR, "rag_artifacts.pkl"
    )

    existing_vectorizer = None
    existing_classifier = None

    if os.path.exists(artifact_path):
        with open(artifact_path, "rb") as f:
            old_artifacts = pickle.load(f)

        existing_vectorizer = old_artifacts.get("vectorizer")
        existing_classifier = old_artifacts.get("classifier")

    print("Processing PDF...")
    chunks = process_pdf(
        PDF_PATH,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP
    )

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    chunk_texts = [chunk["text"] for chunk in chunks]

    print("\nGenerating embeddings...")
    embeddings = embedding_model.encode(
        chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = embeddings / np.linalg.norm(
        embeddings, axis=1, keepdims=True
    )

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype("float32"))

    faiss_path = os.path.join(PROJECT_DIR, "faiss_index.bin")
    faiss.write_index(index, faiss_path)

    print("FAISS index saved successfully!")
    print("Total vectors:", index.ntotal)

    print("\nBuilding BM25 index...")
    tokenized_chunks = [
        tokenize(chunk["text"]) for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    artifacts = {
        "vectorizer": existing_vectorizer,
        "classifier": existing_classifier,
        "bm25": bm25,
        "chunks": chunks
    }

    with open(artifact_path, "wb") as f:
        pickle.dump(artifacts, f)

    project_config = {
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL,
        "pdf_filename": os.path.basename(PDF_PATH),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": OVERLAP
    }

    config_path = os.path.join(PROJECT_DIR, "config.pkl")

    with open(config_path, "wb") as f:
        pickle.dump(project_config, f)

    print("\nArtifacts and configuration saved successfully!")

if __name__ == "__main__":
    build_index()
