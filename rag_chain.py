"""
🔗 RAG Chain with LangGraph
============================
Builds a stateful RAG workflow using LangGraph:
  1. retrieve  → query ChromaDB for relevant chunks
  2. generate  → pass context + question to the LLM via OpenRouter

Usage:
    from rag_chain import build_rag_graph
    graph = build_rag_graph()
    result = graph.invoke({"question": "How do I set up Quest 3?"})
"""

import os
from typing import TypedDict, Annotated, Sequence
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, END

# ─── Configuration ────────────────────────────────────────────────────────────

load_dotenv()

CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "meta_quest_manual"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))

# ─── RAG State ────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    """State object that flows through the LangGraph nodes."""
    question: str
    chat_history: list[BaseMessage]
    context: list[Document]
    answer: str


# ─── Build Components ────────────────────────────────────────────────────────

def get_vector_store() -> Chroma:
    """Load the existing ChromaDB vector store."""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "❌ Vector store not found! Run `python ingest.py` first to ingest your documents."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )


def get_llm() -> ChatOpenAI:
    """Create an LLM client pointing to OpenRouter."""
    if not OPENROUTER_API_KEY:
        raise ValueError(
            "❌ OPENROUTER_API_KEY not set! Copy .env.example to .env and add your key."
        )

    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
        max_tokens=1024,
    )


# ─── RAG Prompt ───────────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a helpful assistant specialized in the Meta Quest 3 headset.
Answer the user's question based ONLY on the provided context from the Meta Quest 3 manual.

Rules:
- If the context contains the answer, provide a clear and detailed response.
- If the context does NOT contain enough information, say so honestly — do not make up information.
- Reference specific sections or page numbers when available.
- Be conversational and helpful, like a friendly tech support agent.

Context from the Meta Quest 3 manual:
{context}"""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
])


# ─── LangGraph Nodes ─────────────────────────────────────────────────────────

def retrieve_node(state: RAGState) -> dict:
    """Retrieve relevant document chunks from ChromaDB."""
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVAL_K},
    )

    # Use the question to retrieve relevant chunks
    docs = retriever.invoke(state["question"])
    return {"context": docs}


def generate_node(state: RAGState) -> dict:
    """Generate an answer using the LLM with retrieved context."""
    llm = get_llm()

    # Format the context from retrieved documents
    context_text = "\n\n---\n\n".join([
        f"[Page {doc.metadata.get('page', '?')} | Source: {os.path.basename(doc.metadata.get('source', 'unknown'))}]\n{doc.page_content}"
        for doc in state["context"]
    ])

    # Build the prompt
    chain = RAG_PROMPT | llm

    # Get the response
    response = chain.invoke({
        "context": context_text,
        "chat_history": state.get("chat_history", []),
        "question": state["question"],
    })

    return {"answer": response.content}


# ─── Build the Graph ──────────────────────────────────────────────────────────

def build_rag_graph() -> StateGraph:
    """
    Build and compile the RAG workflow as a LangGraph StateGraph.

    Flow:  START → retrieve → generate → END
    """
    workflow = StateGraph(RAGState)

    # Add nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)

    # Define the flow
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)

    # Compile
    graph = workflow.compile()
    return graph


# ─── Convenience Function ────────────────────────────────────────────────────

def ask(question: str, chat_history: list[BaseMessage] | None = None) -> dict:
    """
    Ask a question and get a RAG-powered answer.

    Args:
        question: The user's question about Meta Quest 3
        chat_history: Optional conversation history for follow-up questions

    Returns:
        dict with 'answer' (str) and 'context' (list of Documents)
    """
    graph = build_rag_graph()
    result = graph.invoke({
        "question": question,
        "chat_history": chat_history or [],
        "context": [],
        "answer": "",
    })
    return {
        "answer": result["answer"],
        "context": result["context"],
    }


if __name__ == "__main__":
    # Quick test
    print("🧪 Testing RAG chain...")
    result = ask("What is the Meta Quest 3?")
    print(f"\n💬 Answer: {result['answer']}")
    print(f"\n📄 Sources: {len(result['context'])} chunks retrieved")
