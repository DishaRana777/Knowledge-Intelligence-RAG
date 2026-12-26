
import os
import pickle
import numpy as np
import faiss
import pandas as pd

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from document_processing import process_pdf


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

ARTIFACT_PATH = os.path.join(PROJECT_DIR, "rag_artifacts.pkl")
CONFIG_PATH = os.path.join(PROJECT_DIR, "config.pkl")
FAISS_PATH = os.path.join(PROJECT_DIR, "faiss_index.bin")
PDF_PATH = os.path.join(PROJECT_DIR, "thinkpython.pdf")


evaluation_data = [
    {
        "question": "What is a Python variable?",
        "relevant_pages": [36, 86]
    },
    {
        "question": "What are the rules for naming Python variables?",
        "relevant_pages": [34, 35]
    },
    {
        "question": "What is an assignment statement in Python?",
        "relevant_pages": [36]
    },
    {
        "question": "Why must a variable be initialized before updating it?",
        "relevant_pages": [86]
    },
    {
        "question": "What is an expression in Python?",
        "relevant_pages": [36]
    }
]


def tokenize(text):
    import re
    return re.findall(r"\b[a-z0-9_]+\b", text.lower())


def calculate_recall(retrieved_pages, relevant_pages):
    relevant_pages = set(relevant_pages)
    retrieved_pages = set(retrieved_pages)

    if not relevant_pages:
        return 0

    return len(
        retrieved_pages.intersection(relevant_pages)
    ) / len(relevant_pages)


def calculate_mrr(retrieved_pages, relevant_pages):
    relevant_pages = set(relevant_pages)

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            return 1 / rank

    return 0


def calculate_ndcg(retrieved_pages, relevant_pages, k=3):
    relevant_pages = set(relevant_pages)
    retrieved_pages = list(dict.fromkeys(retrieved_pages))[:k]

    dcg = sum(
        1 / np.log2(rank + 1)
        for rank, page in enumerate(retrieved_pages, start=1)
        if page in relevant_pages
    )

    ideal_count = min(len(relevant_pages), k)

    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0


def get_dense_results(question, top_k=3):
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding,
        axis=1,
        keepdims=True
    )

    scores, indices = index.search(
        query_embedding.astype("float32"),
        top_k
    )

    return [chunks[idx] for idx in indices[0] if idx >= 0]


def get_bm25_results(question, top_k=3):
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [chunks[idx] for idx in top_indices]



def get_hybrid_results(question, top_k=3):
    query_embedding = embedding_model.encode(
        [question], convert_to_numpy=True
    )

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding, axis=1, keepdims=True
    )

    dense_scores, dense_indices = index.search(
        query_embedding.astype("float32"), len(chunks)
    )

    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_indices = np.argsort(bm25_scores)[::-1]

    rrf_scores = {}
    rrf_k = 60

    for rank, idx in enumerate(dense_indices[0]):
        if idx >= 0:
            rrf_scores[idx] = rrf_scores.get(idx, 0) + (
                1 / (rrf_k + rank + 1)
            )

    for rank, idx in enumerate(bm25_indices):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + (
            1 / (rrf_k + rank + 1)
        )

    ranked_indices = sorted(
        rrf_scores, key=rrf_scores.get, reverse=True
    )[:top_k]

    return [chunks[idx] for idx in ranked_indices]



def get_small_results(question, top_k=3):
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding,
        axis=1,
        keepdims=True
    )

    _, indices = small_index.search(
        query_embedding.astype("float32"),
        top_k
    )

    return [
        small_chunks[idx]
        for idx in indices[0]
        if idx >= 0
    ]


if __name__ == "__main__":

    print("Loading saved project artifacts...")

    with open(ARTIFACT_PATH, "rb") as f:
        artifacts = pickle.load(f)

    with open(CONFIG_PATH, "rb") as f:
        config = pickle.load(f)

    chunks = artifacts["chunks"]
    bm25 = artifacts["bm25"]
    index = faiss.read_index(FAISS_PATH)

    embedding_model = SentenceTransformer(
        config["embedding_model"]
    )

    print("Loaded chunks:", len(chunks))

    print("\nEvaluating Dense, BM25 and Hybrid retrieval...")

    results = []

    for item in evaluation_data:
        question = item["question"]
        relevant_pages = item["relevant_pages"]

        dense = get_dense_results(question)
        keyword = get_bm25_results(question)
        hybrid = get_hybrid_results(question)

        dense_pages = [c["start_page"] for c in dense]
        bm25_pages = [c["start_page"] for c in keyword]
        hybrid_pages = [c["start_page"] for c in hybrid]

        results.append({
            "Question": question,
            "Dense Recall@3": calculate_recall(
                dense_pages, relevant_pages
            ),
            "BM25 Recall@3": calculate_recall(
                bm25_pages, relevant_pages
            ),
            "Hybrid Recall@3": calculate_recall(
                hybrid_pages, relevant_pages
            )
        })

    evaluation_df = pd.DataFrame(results)

    print("\nRetrieval Recall Results:")
    print(evaluation_df.to_string(index=False))

    print("\nAverage Recall@3:")
    print(evaluation_df.iloc[:, 1:].mean())

    print("\nBuilding 300-character experimental chunks...")

    small_chunks = process_pdf(
        PDF_PATH,
        chunk_size=300,
        overlap=50
    )

    small_chunk_texts = [
        chunk["text"] for chunk in small_chunks
    ]

    small_embeddings = embedding_model.encode(
        small_chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    small_embeddings = small_embeddings / np.linalg.norm(
        small_embeddings,
        axis=1,
        keepdims=True
    )

    small_index = faiss.IndexFlatIP(
        small_embeddings.shape[1]
    )

    small_index.add(
        small_embeddings.astype("float32")
    )

    print("Small index created:", small_index.ntotal)

    print("\nComparing 500 vs 300 character chunks...")

    comparison_results = []

    for item in evaluation_data:
        question = item["question"]
        relevant_pages = item["relevant_pages"]

        original_results = get_dense_results(question)
        small_results = get_small_results(question)

        original_pages = list(dict.fromkeys(
            [c["start_page"] for c in original_results]
        ))

        small_pages = list(dict.fromkeys(
            [c["start_page"] for c in small_results]
        ))

        comparison_results.append({
            "Question": question,

            "Recall@3 (500 chars)": calculate_recall(
                original_pages, relevant_pages
            ),
            "Recall@3 (300 chars)": calculate_recall(
                small_pages, relevant_pages
            ),

            "MRR (500 chars)": calculate_mrr(
                original_pages, relevant_pages
            ),
            "MRR (300 chars)": calculate_mrr(
                small_pages, relevant_pages
            ),

            "nDCG@3 (500 chars)": calculate_ndcg(
                original_pages, relevant_pages
            ),
            "nDCG@3 (300 chars)": calculate_ndcg(
                small_pages, relevant_pages
            )
        })

    comparison_df = pd.DataFrame(comparison_results)

    print("\nChunk Comparison:")
    print(comparison_df.to_string(index=False))

    print("\nAverage Chunk Comparison:")
    print(comparison_df.iloc[:, 1:].mean())

    print("\nEvaluation completed!")
