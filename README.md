# Company Knowledge Search Assistant (RAG)

A Retrieval-Augmented Generation (RAG) system that lets employees ask questions 
in plain English and get accurate answers pulled from internal documents — 
no manual searching needed.

## What it does
- Ingests and indexes internal company documents automatically
- Handles the full pipeline: document ingestion, chunking, embedding, and LLM connection
- Returns grounded responses with source references in every answer
- Tested across 50 queries with iterative improvements to reduce incorrect answers

## Tech Stack
- Python, LangChain, Vector Embeddings
- HuggingFace Sentence Transformers (all-MiniLM-L6-v2)
- FAISS vector store
- OpenAI GPT-3.5

## How to run
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add your OpenAI API key to `.env`
4. Add documents to `data/sample_docs/`
5. Run: `python main.py`
