"""
Document Ingestion Pipeline
================================
Loads a PDF from the docs/ folder, chunks it, embeds it,
and stores the vectors in a local ChromaDB database.

Usage:
    python ingest.py
"""

import os
import sys
import glob
import io
from pathlib import Path

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- Configuration ---

load_dotenv()

DOCS_DIR = Path(__file__).parent / "docs"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "meta_quest_manual"

# Chunking parameters - tweak these to experiment!
CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 200    # overlap between chunks

# Embedding model (runs locally, no API key needed)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def find_pdfs() -> list[str]:
    """Find all PDF files in the docs/ directory."""
    pdf_files = glob.glob(str(DOCS_DIR / "*.pdf"))
    if not pdf_files:
        print("[ERROR] No PDF files found in the docs/ folder!")
        print(f"   Please place your Meta Quest 3 manual PDF in:\n   {DOCS_DIR}")
        sys.exit(1)
    return pdf_files


def load_documents(pdf_paths: list[str]):
    """Load all PDFs and return a list of LangChain Document objects."""
    all_docs = []
    for pdf_path in pdf_paths:
        print(f"[LOAD] Loading: {os.path.basename(pdf_path)}")
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        all_docs.extend(docs)
        print(f"   -> {len(docs)} pages loaded")
    return all_docs


def chunk_documents(documents):
    """Split documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[CHUNK] Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def create_vector_store(chunks):
    """Embed chunks and store them in ChromaDB."""
    print(f"[EMBED] Loading embedding model: {EMBEDDING_MODEL}")
    print("   (This may take a moment on first run as it downloads the model...)")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    # Remove existing DB to do a fresh ingest
    if CHROMA_DIR.exists():
        import shutil
        shutil.rmtree(CHROMA_DIR)
        print("[CLEAN] Cleared existing vector store")

    print("[STORE] Creating vector store in ChromaDB...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    print(f"[DONE] Vector store created with {vector_store._collection.count()} vectors")
    print(f"   Stored at: {CHROMA_DIR}")
    return vector_store


def main():
    """Run the full ingestion pipeline."""
    print("=" * 60)
    print("Meta Quest 3 Manual - Document Ingestion")
    print("=" * 60)
    print()

    # Step 1: Find PDFs
    pdf_files = find_pdfs()
    print(f"[FIND] Found {len(pdf_files)} PDF file(s) in docs/\n")

    # Step 2: Load documents
    documents = load_documents(pdf_files)
    print(f"\n[INFO] Total pages loaded: {len(documents)}\n")

    # Step 3: Chunk documents
    chunks = chunk_documents(documents)
    print()

    # Step 4: Embed and store
    create_vector_store(chunks)

    print()
    print("=" * 60)
    print("[SUCCESS] Ingestion complete! You can now run: python chat.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
