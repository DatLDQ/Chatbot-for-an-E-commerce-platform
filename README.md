# RAG Chatbot for E-commerce Platform

<p align="center">
  <img src="banner.png" width="800" alt="E-commerce RAG Chatbot Banner" />
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-green" />
  <img src="https://img.shields.io/badge/Gemini-2.5_Flash-orange" />
  <img src="https://img.shields.io/badge/LlamaIndex-RAG-red" />
  <img src="https://img.shields.io/badge/SQLite-Database-lightblue" />
</p>

A Retrieval-Augmented Generation (RAG) chatbot designed for an E-commerce platform, capable of answering customer queries regarding products, pricing, stock, and store policies.

The system integrates Google Gemini, LlamaIndex, Hybrid Retrieval (Vector Search + BM25), and Cross-Encoder Reranking to provide accurate and context-aware responses based on provided product data and company information.

---
## Architecture

<p align="center">
  <img src="assets/architecture.png" width="1000"/>
</p>

## Features

* JSON (Product Data) and Markdown (Company Info) document ingestion
* Document chunking and indexing
* Multiple LLM Provider Support (Gemini, OpenAI, Groq)
* Google & OpenAI Embedding Models
* Hybrid Retrieval (Vector Search + BM25 with custom Vietnamese tokenization)
* Cross-Encoder Reranking (BAAI/bge-reranker-v2-m3)
* Relative Score Filtering for context optimization
* Conversational Memory with SQLite Persistence
* Structured Query Routing (for counting and filtering products by price/stock)
* FastAPI Backend with SSE (Server-Sent Events) for streaming responses
* Admin API for live index reloading

---

## System Architecture

```text
Product JSON & Company MD
        │
        ▼
 Text Normalization
        │
        ▼
 Document Splitting (SentenceSplitter & Markdown Sections)
        │
        ▼
 Embedding Generation (Gemini/OpenAI)
        │
        ▼
 Vector Index Storage (LlamaIndex Local)
        │
        ▼
───────────────────────────
        │
User Question
        │
        ├──► (Intent Detection) ──► Structured Query (Pandas DataFrame)
        │                                 │
        ▼                                 ▼
 Hybrid Retrieval (Vector + ViBM25)       │
        │                                 │
        ▼                                 │
 Cross-Encoder Reranker                   │
        │                                 │
        ▼                                 │
 LLM Generation (ContextChatEngine) ◄─────┘
        │
        ▼
 Generated Response (Streamed via SSE)
        │
        ▼
 SQLite Chat History
```

---

## Project Structure

```text
RAG-system-for-an-E-commerce-platform/
│
├── hathyo_products.json    # Original Product Data
├── ThongTinHathyo.md       # Original Company Information
├── static/                 # Frontend resources
│
├── ingest.py               # Build vector index
├── backend_rag.py          # FastAPI backend and RAG pipeline
├── db.py                   # SQLite database operations
├── llm_providers.py        # LLM and Embedding provider configuration
├── vi_bm25.py              # Custom BM25 retriever for Vietnamese
├── text_utils.py           # Text normalization and tokenization utils
│
├── requirements.txt
├── README.md
└── .env
```

---

## Technologies

| Category        | Technology           |
| --------------- | -------------------- |
| Language        | Python 3.12+         |
| Framework       | FastAPI              |
| LLM             | Gemini, OpenAI, Groq |
| RAG Framework   | LlamaIndex           |
| Embedding Model | Gemini, OpenAI       |
| Retrieval       | Vector Search + BM25 |
| Reranking       | bge-reranker-v2-m3   |
| Database        | SQLite (aiosqlite)   |

---

## Installation

Clone repository:

```bash
git clone https://github.com/DatLDQ/RAG-system-for-an-E-commerce-platform.git
cd RAG-system-for-an-E-commerce-platform
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create environment file (`.env`):

```env
# Define your LLM Providers in order of fallback priority
LLM_PROVIDERS=gemini,openai,groq

# Google Gemini Configuration
GEMINI_API_KEYS=your_gemini_key_1,your_gemini_key_2
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBED_MODEL=text-embedding-004

# OpenAI Configuration
OPENAI_API_KEYS=your_openai_key
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-small

# Groq Configuration (LLM only)
GROQ_API_KEYS=your_groq_key
GROQ_MODEL=llama-3.3-70b-versatile

# Admin Key for protected endpoints
ADMIN_API_KEY=your_admin_secret

# CORS
ALLOWED_ORIGINS=*
```

---

## Build Knowledge Base

Generate embeddings and create vector index from the JSON and MD files:

```bash
python ingest.py
```
*(The ingestion script supports checkpointing and will resume from the last successful batch if interrupted).*

---

## Run Application

```bash
uvicorn backend_rag:app --host 0.0.0.0 --port 8000 --reload
```

Open your frontend or test the API at:

```text
http://127.0.0.1:8000
```

---

## Retrieval Pipeline

1. User submits a question.
2. The system checks for structured intents (e.g., counting products, filtering by price/stock). If matched, it queries the Pandas DataFrame directly.
3. If no structured intent, the Query Fusion Retriever is triggered.
4. Vector Search retrieves semantic matches.
5. ViBM25 (customized for Vietnamese) retrieves keyword matches.
6. Results are merged and reranked using a Cross-Encoder (`bge-reranker-v2-m3`).
7. A Relative Score Filter removes irrelevant chunks.
8. The selected LLM (with fallback support) generates the final answer based on the context and conversation history.
9. Chat memory and sources are stored in the SQLite database.

---

## Future Improvements

* Vector Database Integration (ChromaDB / Qdrant / Milvus)
* Semantic Chunking for Markdown files
* More advanced Query Rewriting
* Multi-document Collections
* User Authentication
* Docker Deployment

---

## Author

DatLDQ
