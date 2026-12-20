
# Knowledge Intelligence RAG System

## 1. Project Overview

Knowledge Intelligence is a Retrieval-Augmented Generation (RAG) application designed to answer questions using technical documentation.

The system uses the Think Python book as its knowledge source. It retrieves relevant information from the document and generates context-based answers with source references.

The application also identifies out-of-scope questions and supports exact-match and semantic caching to reduce repeated processing.

## 2. Key Features

- PDF document processing and text extraction.
- Text cleaning and chunking with overlap.
- Semantic embeddings using Sentence Transformers.
- Dense retrieval using FAISS.
- Keyword-based retrieval using BM25.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- In-scope and out-of-scope question classification.
- Answer generation using the Groq API.
- Source references in generated answers.
- Exact-match and semantic caching.
- Streamlit-based user interface.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database / Search | FAISS |
| Keyword Retrieval | BM25 |
| Classifier | TF-IDF + Logistic Regression |
| LLM API | Groq |
| Interface | Streamlit |
| Testing | Pytest |

## 4. System Architecture

The application follows this workflow:

1. User submits a question.
2. The system checks the exact-match and semantic caches.
3. The question classifier checks whether the question is in scope.
4. Relevant document chunks are retrieved.
5. Hybrid retrieval combines dense and keyword-based results.
6. Retrieved context is passed to the Groq language model.
7. The generated answer and source references are displayed.

## 5. Project Structure

- `app.py` - Streamlit application interface.
- `rag_backend.py` - RAG backend and answer generation.
- `rag_artifacts.pkl` - Saved model and retrieval artifacts.
- `faiss_index.bin` - Saved FAISS index.
- `config.pkl` - Model and configuration settings.
- `test_rag.py` - Unit tests.
- `testing_results.md` - Testing documentation.
- `evaluation_report.md` - Retrieval evaluation results.
- `answer_quality_report.md` - Answer quality assessment.
- `assumptions.md` - Design decisions and assumptions.
- `architecture.md` - System architecture.
- `submission_checklist.md` - Submission checklist.
- `.env` - Environment variables and API key (not committed).
- `.gitignore` - Files excluded from version control.

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or above.
- pip.
- Groq API key.

### Install Dependencies

Install the required packages:

`pip install numpy faiss-cpu sentence-transformers groq rank-bm25 streamlit python-dotenv scikit-learn==1.6.1 pytest`

### Configure Environment Variables

Create a `.env` file in the project root:

`GROQ_API_KEY=your_groq_api_key`

Replace the placeholder with your own API key.

Do not upload the `.env` file to GitHub.

## 7. Running the Application

Run the following command from the project directory:

`streamlit run app.py`

Open the local URL displayed in the terminal to access the application.

## 8. Running Unit Tests

Execute:

`python -m pytest test_rag.py -v`

The current test suite contains four tests covering question classification and semantic caching.

## 9. Evaluation

Initial retrieval experiments compared:

- Dense retrieval using FAISS.
- Keyword retrieval using BM25.
- Hybrid retrieval using Reciprocal Rank Fusion.

The initial evaluation used five manually labelled questions.

Dense retrieval achieved:
- Recall@3: 0.90
- MRR: 0.5333
- nDCG: 0.6262

These results are preliminary because the evaluation dataset is small.

## 10. Limitations

- The initial retrieval evaluation uses only five questions.
- The classifier is trained on a small dataset of 30 labelled examples.
- Semantic caching uses an experimental similarity threshold of 0.85.
- The cache is stored in memory and resets when the application restarts.
- Answer quality has been evaluated using a small set of manual tests.
- More extensive evaluation is required before production use.

## 11. Future Improvements

- Expand the labelled question dataset.
- Improve retrieval accuracy through further experimentation.
- Perform larger-scale answer quality evaluation.
- Add persistent semantic caching.
- Improve handling of ambiguous and out-of-scope questions.

## 12. Conclusion

The project demonstrates an end-to-end RAG workflow involving document processing, embedding generation, information retrieval, question classification, LLM-based answer generation, caching, and testing.
