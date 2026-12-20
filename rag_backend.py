
import os
import pickle
import re
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

# Load saved artifacts
with open(PROJECT_DIR / "rag_artifacts.pkl", "rb") as f:
    artifacts = pickle.load(f)

vectorizer = artifacts["vectorizer"]
classifier = artifacts["classifier"]
bm25 = artifacts["bm25"]
chunks = artifacts["chunks"]

# Load FAISS index
index = faiss.read_index(str(PROJECT_DIR / "faiss_index.bin"))

# Load configuration
with open(PROJECT_DIR / "config.pkl", "rb") as f:
    config = pickle.load(f)

# Load embedding model
embedding_model = SentenceTransformer(config["embedding_model"])

# Initialize Groq
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. Please add it to your .env file."
    )

client = Groq(api_key=api_key)

# Cache
answer_cache = {}
SEMANTIC_CACHE_THRESHOLD = 0.85
def find_semantic_cache(question):
    if not answer_cache:
        return None

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    for cached_question, cached_result in answer_cache.items():
        cached_embedding = embedding_model.encode(
            [cached_question],
            normalize_embeddings=True
        )[0]

        similarity = float(question_embedding @ cached_embedding)

        if similarity >= SEMANTIC_CACHE_THRESHOLD:
            return cached_result

    return None


# Tokenization
def tokenize(text):
    return re.findall(r"\b[a-z0-9_]+\b", text.lower())

# Question classifier
def classify_question(question):
    question_vector = vectorizer.transform([question])
    prediction = classifier.predict(question_vector)[0]
    return prediction == 1

# Hybrid retrieval
def hybrid_retrieve(query, top_k=3, rrf_k=60):

    query_embedding = embedding_model.encode(
        [query], convert_to_numpy=True
    )

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding, axis=1, keepdims=True
    )

    dense_scores, dense_indices = index.search(
        query_embedding.astype("float32"), len(chunks)
    )

    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_indices = np.argsort(bm25_scores)[::-1]

    rrf_scores = {}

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

# Main RAG function
def generate_answer(question):

    # Exact-match cache
    if question in answer_cache:
        return answer_cache[question]

    # Semantic cache
    semantic_result = find_semantic_cache(question)
    if semantic_result is not None:
        return semantic_result

    if not classify_question(question):
        result = {
            "answer": "Sorry, this question is outside the scope of the available documents.",
            "sources": []
        }
        answer_cache[question] = result
        return result

    retrieved_chunks = hybrid_retrieve(question, top_k=3)

    context = ""
    sources = []

    for chunk in retrieved_chunks:
        context += chunk["text"] + "\n\n"

        sources.append({
            "source": chunk["source"],
            "start_page": chunk["start_page"],
            "end_page": chunk["end_page"]
        })

    prompt = f"""
    You are a helpful technical documentation assistant.
    Answer using ONLY the provided context.
    Keep the answer beginner-friendly.
    Include an example if useful.
    If the answer is unavailable, say so.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.chat.completions.create(
        model=config["llm_model"],
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=800
    )

    answer = response.choices[0].message.content or ""

    result = {
        "answer": answer,
        "sources": sources
    }

    answer_cache[question] = result

    return result
