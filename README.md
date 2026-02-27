# 🥽 Meta Quest 3 Manual — RAG Chat

A Retrieval-Augmented Generation (RAG) chatbot that lets you ask questions about the **Meta Quest 3** using its official manual as a knowledge base.

Built with **LangChain**, **LangGraph**, **ChromaDB**, and **OpenRouter**.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│  PDF Manual  │────▶│  ingest.py   │────▶│  ChromaDB    │
│  (docs/)     │     │  chunk+embed │     │  (vectors)   │
└─────────────┘     └──────────────┘     └──────┬───────┘
                                                │
┌─────────────┐     ┌──────────────┐            │
│   chat.py   │────▶│ rag_chain.py │◀───────────┘
│  (CLI chat) │     │  (LangGraph) │────▶ OpenRouter LLM
└─────────────┘     └──────────────┘
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env
# Edit .env and add your OpenRouter API key
```

### 3. Add your manual

Place your Meta Quest 3 manual PDF in the `docs/` folder.

### 4. Ingest the document

```bash
python ingest.py
```

### 5. Start chatting!

```bash
python chat.py
```

## Chat Commands

| Command | Description |
|---------|-------------|
| `exit` / `quit` | End the session |
| `clear` | Reset conversation history |
| `sources` | Toggle showing source chunks |

## Configuration (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | — | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `google/gemini-2.0-flash-001` | LLM model to use |
| `RETRIEVAL_K` | `5` | Number of chunks to retrieve |

## How It Works

1. **Ingest** — `ingest.py` reads your PDF, splits it into ~800-char chunks, embeds each chunk using `sentence-transformers`, and stores the vectors in ChromaDB.
2. **Retrieve** — When you ask a question, LangGraph's `retrieve` node finds the top-k most similar chunks via vector similarity search.
3. **Generate** — The `generate` node sends the retrieved context + your question to the LLM via OpenRouter, which produces a grounded answer.
4. **Chat** — `chat.py` wraps this in a conversational loop with memory, so follow-up questions work naturally.

## Learning Notes

This project teaches these RAG fundamentals:

- 📄 **Document Loading** — Parsing PDFs with PyMuPDF
- ✂️ **Text Splitting** — Chunking strategies and why overlap matters
- 🧠 **Embeddings** — Converting text to vectors for semantic search
- 📦 **Vector Stores** — Storing and querying embeddings with ChromaDB
- 🔗 **LangGraph** — Building stateful AI workflows as graphs
- 💬 **Prompt Engineering** — Crafting prompts that ground LLM responses in context
