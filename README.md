# RAG Fundamentals

## Overview

This project contains my learning notes and practice code for understanding the core concepts of **Retrieval-Augmented Generation (RAG)** before building a complete PDF Question Answering application.

## RAG Workflow

```text
Text
  ↓
Chunking
  ↓
Embeddings
  ↓
Vector Database (ChromaDB)
  ↓
User Question
  ↓
Question Embedding
  ↓
Similarity Search
  ↓
Retrieved Chunks
  ↓
LLM
  ↓
Final Answer
```

## Concepts Learned

- RAG (Retrieval-Augmented Generation)
- Chunking & Chunk Overlap
- Embeddings
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Cosine Similarity
- Euclidean Distance
- Vector Databases
- ChromaDB
- HNSW Indexing
- Retrieval & Generation
- Prompt Engineering

## Technologies

- Python
- Sentence Transformers
- NumPy
- ChromaDB
- LangChain Text Splitters
- Groq API
- python-dotenv

## Learning Outcome

After completing this project, I gained a solid understanding of the RAG pipeline, including chunking, embedding generation, vector storage, similarity search, retrieval, and answer generation using an LLM. This foundation prepared me to build a complete PDF Question Answering RAG application. 
