
# Knowledge Intelligence - System Architecture

## 1. High-Level Architecture

```text
          TECHNICAL PDF
                |
                v
       PDF Text Extraction
                |
                v
        Text Preprocessing
                |
                v
        Text Chunking
                |
                v
       Embedding Generation
                |
                v
          FAISS Index
                |
                |
USER QUESTION
      |
      v
Question Classifier
      |
      v
In-Scope Question?
      |
      +------ No ------> Out-of-Scope Response
      |
     Yes
      |
      v
   Hybrid Retrieval
      |
      +------ Dense Retrieval (FAISS)
      |
      +------ Keyword Retrieval (BM25)
      |
      v
 Reciprocal Rank Fusion
      |
      v
 Relevant Document Chunks
      |
      v
 Context Construction
      |
      v
     Groq LLM
      |
      v
 Generated Answer
      |
      v
 Answer + Source Pages
      |
      v
  Streamlit Interface
```

## 2. Main Components

### Document Processing
Extracts text from the technical PDF, cleans the content and divides it into overlapping chunks.

### Embedding Generation
Uses all-MiniLM-L6-v2 to convert document chunks into numerical vector representations.

### Vector Database
FAISS stores the document embeddings and performs similarity search.

### Keyword Retrieval
BM25 retrieves document chunks based on keyword relevance.

### Hybrid Retrieval
Reciprocal Rank Fusion combines the dense and keyword retrieval rankings.

### Question Classification
A TF-IDF vectorizer and Logistic Regression classifier identify whether a question belongs to the supported domain.

### Answer Generation
The retrieved context is passed to the Groq LLM to generate a beginner-friendly answer.

### User Interface
Streamlit allows users to submit questions and view generated answers with source information.

## 3. Data Flow

1. The PDF is processed during the ingestion stage.
2. Extracted text is cleaned and divided into chunks.
3. Embeddings are generated and stored in FAISS.
4. The user submits a question through Streamlit.
5. The classifier checks the question's domain.
6. Hybrid retrieval finds relevant chunks.
7. Retrieved context is sent to the LLM.
8. The generated answer and source pages are displayed.
