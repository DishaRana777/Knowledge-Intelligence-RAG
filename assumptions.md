
# Assumptions and Design Decisions

## 1. Problem Understanding

The project aims to develop a Retrieval-Augmented Generation (RAG) system that answers questions using technical documentation.

The system uses Think Python as its initial knowledge source.

## 2. Assumptions

1. The uploaded PDF is the primary source of technical information.
2. Questions are expected to relate to the content of the available documentation.
3. The system should avoid generating answers when relevant information is unavailable.
4. Retrieved document chunks provide the context for answer generation.
5. Source document names and page numbers are used for basic source attribution.

## 3. Technology Choices

| Component | Technology | Reason |
|---|---|---|
| Programming language | Python | Implementation |
| PDF processing | Existing PDF extraction pipeline | Extract document text |
| Embeddings | all-MiniLM-L6-v2 | Convert text into vectors |
| Vector database | FAISS | Dense similarity search |
| Keyword retrieval | BM25 | Keyword-based matching |
| Hybrid retrieval | Reciprocal Rank Fusion | Combine retrieval rankings |
| Classifier | TF-IDF + Logistic Regression | Identify in-scope questions |
| LLM | Groq API | Generate contextual answers |
| Interface | Streamlit | Simple web interface |

## 4. Design Decisions

- Text is divided into overlapping chunks to preserve context.
- Dense and keyword retrieval are combined using Reciprocal Rank Fusion.
- A classifier checks whether questions belong to the supported domain.
- The LLM receives retrieved context instead of answering solely from general knowledge.
- An exact-match cache avoids repeating identical API requests during a session.

## 5. Limitations

- The initial knowledge base contains one technical PDF.
- The classifier was trained using a small dataset of 30 examples.
- Retrieval evaluation initially used five labelled questions.
- Semantic caching has not yet been implemented.
- Answer faithfulness and citation correctness require further systematic evaluation.

## 6. Future Improvements

- Expand the knowledge base and labelled evaluation dataset.
- Improve retrieval for questions with weak matching context.
- Implement semantic caching.
- Add automated unit and integration tests.
- Evaluate answer quality using human assessment and automated metrics.


## Classifier Dataset

- Total labelled examples: 30
- In-scope examples: 15
- Out-of-scope examples: 15
- Training examples: 24 (80%)
- Testing examples: 6 (20%)
- Train-test split: Stratified
- Random state: 42

The dataset was used to train and evaluate a TF-IDF and Logistic Regression-based question classifier.

The dataset is relatively small and the initial results should not be considered evidence of production-level generalization.


## Caching Strategy

The RAG application implements two caching mechanisms:

1. Exact-match caching: Stores answers for previously asked questions and reuses them when the exact same question is asked again.
2. Semantic caching: Uses SentenceTransformer embeddings and cosine similarity to identify semantically similar questions.

- Embedding model: Configured SentenceTransformer model
- Similarity threshold: 0.85
- Cache storage: In-memory Python dictionary

Initial tests verified exact-match reuse, similar-question reuse, and correct rejection of an unrelated out-of-scope question.

Limitation: The cache is in-memory and resets when the application restarts. The similarity threshold requires further evaluation to reduce false matches.

## Classifier Training Dataset

The question classifier was trained using 30 labelled questions.

- In-scope questions: 15
- Out-of-scope questions: 15
- Training samples: 24
- Testing samples: 6
- Split method: Stratified train-test split
- Random state: 42

The dataset is stored in `classifier_dataset.csv`.

The dataset is relatively small, so the classifier's performance may vary on questions that were not included during training.
