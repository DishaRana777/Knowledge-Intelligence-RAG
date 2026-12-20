# RAG Experiment Report

## Objective
The aim of this experiment was to check how well different retrieval methods find relevant information from the Think Python document and decide which chunking configuration works better for the project.

## Dataset and Setup
- Document: Think Python
- Extracted text: Approximately 473,902 characters
- Embedding model: all-MiniLM-L6-v2
- Vector search: FAISS
- Keyword search: BM25
- Hybrid search: Reciprocal Rank Fusion (RRF)
- Evaluation questions: 5
- Metrics used: Recall@3, MRR and nDCG

## Retrieval Results

| Retrieval Method | Recall@3 | MRR | nDCG |
|---|---:|---:|---:|
| Dense | 0.90 | 0.5333 | 0.6262 |
| BM25 | 0.50 | 0.4000 | 0.4036 |
| Hybrid | 0.60 | 0.5000 | 0.5262 |

Dense retrieval performed better than BM25 and hybrid retrieval in this experiment, especially in terms of Recall@3.

## Chunk Size Results

| Chunk Size | Overlap | Recall@3 | MRR | nDCG |
|---|---:|---:|---:|---:|
| 500 | 100 | 0.90 | 0.5333 | 0.6262 |
| 300 | 50 | 0.40 | 0.5000 | 0.4000 |

The 500-character chunk size with 100-character overlap gave better results. It may be helping by keeping more of the surrounding explanation together when retrieving information.

## Conclusion

Based on these results, I selected dense retrieval with 500-character chunks and 100-character overlap for the current implementation.

The evaluation was performed using only five questions, so the results are limited. More questions and additional testing would be needed to confirm whether the same configuration performs well in other cases.

## Limitations
- Only five questions were used for retrieval evaluation.
- Relevant pages were labelled manually.
- More question types and different document sections need to be tested.
