
# RAG System - Evaluation Report

## 1. Objective

The objective of this experiment was to compare different document retrieval methods for the Knowledge Intelligence RAG system.

The evaluation focused on retrieving relevant document chunks for questions related to Python technical documentation.

## 2. Experimental Setup

- **Knowledge source:** Think Python PDF
- **Embedding model:** all-MiniLM-L6-v2
- **Vector database:** FAISS
- **Keyword retrieval:** BM25
- **Hybrid retrieval:** Reciprocal Rank Fusion (RRF)
- **Initial chunk size:** 500 characters
- **Initial chunk overlap:** 100 characters
- **Evaluation questions:** 5
- **Evaluation metric cutoff:** Top 3 retrieved chunks

## 3. Retrieval Method Comparison

| Retrieval Method | Recall@3 | MRR | nDCG |
|---|---:|---:|---:|
| Dense Retrieval | 0.90 | 0.5333 | 0.6262 |
| BM25 Retrieval | 0.50 | 0.4000 | 0.4036 |
| Hybrid Retrieval | 0.60 | 0.5000 | 0.5262 |

## 4. Chunk Size Experiment

Two chunking configurations were compared.

| Configuration | Recall@3 | MRR | nDCG |
|---|---:|---:|---:|
| 500 characters, 100 overlap | 0.90 | 0.5333 | 0.6262 |
| 300 characters, 50 overlap | 0.40 | 0.5000 | 0.4000 |

The 500-character configuration achieved better retrieval results in this initial experiment.

Therefore, the 500-character chunk size with 100-character overlap was selected for the current implementation.

## 5. Observations

- Dense retrieval achieved the highest Recall@3 and nDCG among the tested retrieval methods.
- BM25 provided keyword-based retrieval but achieved lower scores in this experiment.
- Hybrid retrieval combined dense and keyword retrieval using Reciprocal Rank Fusion.
- The larger chunk configuration performed better on the five-question evaluation set.

## 6. Limitations

- The evaluation dataset contains only five questions.
- The relevant-page labels were manually assigned.
- Results may change with a larger and more diverse evaluation dataset.
- Retrieval metrics alone do not measure answer correctness or faithfulness.

## 7. Conclusion

The initial experiments indicate that chunk size and retrieval strategy influence document retrieval performance.

The 500-character chunk configuration was selected for the current system based on the observed results.

Further evaluation using a larger labelled dataset and answer-quality metrics is required before drawing broader conclusions.

## Question Classifier Evaluation

The question classifier was trained using 30 labelled questions, with 24 used for training and 6 used for testing. A stratified train-test split was used.

### Test Results

| Metric | Score |
|---|---:|
| Accuracy | 1.00 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1-score | 1.00 |

### Confusion Matrix

| Actual / Predicted | In-scope | Out-of-scope |
|---|---:|---:|
| In-scope | 3 | 0 |
| Out-of-scope | 0 | 3 |

All six test questions were classified correctly.

**Limitation:** The test set contains only six questions. These results show that the classifier performed correctly on this small test set, but they do not establish that it will perform equally well on new or more varied questions.