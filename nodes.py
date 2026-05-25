"""All LangGraph node functions — pure state-in / state-out."""

import re
import time
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from state import RAGState
from clients import get_llm, get_parser, get_store
import config

# ── Prompt chains (built once, reused) ────────────────────────────────────────

_classify_chain = (
    PromptTemplate.from_template(
        "Classify the query into exactly one word — text, image, or hybrid.\n"
        "Query: {query}\n"
        "Answer (one word only):"
    )
    | get_llm()
    | get_parser()
)

_grade_chain = (
    PromptTemplate.from_template(
        "Read the text:\n{context}\n\n"
        "Does it mention anything about: {query}? "
        "Reply yes or no only."
    )
    | get_llm()
    | get_parser()
)

_rewrite_chain = (
    PromptTemplate.from_template(
        "Rewrite the query to be simpler and more specific. "
        "One sentence only, no explanation.\n"
        "Original query: {query}\n"
        "Rewritten:"
    )
    | get_llm()
    | get_parser()
)

_generate_chain = (
    PromptTemplate.from_template(
        "Answer the query using only the context below. Be concise (2-4 sentences).\n\n"
        "Context:\n{context}\n\n"
        "Query: {query}\n"
        "Answer:"
    )
    | get_llm()
    | get_parser()
)


# ── Helpers ────────────────────────────────────────────────────────────────────

_STOPWORDS = {
    "how", "do", "i", "what", "is", "are", "can", "to", "show", "me",
    "explain", "describe", "tell", "about", "a", "an", "the", "for",
    "in", "of", "and", "or", "with", "best", "give", "get", "set", "up",
}

def _keywords(query: str) -> List[str]:
    """Extract meaningful words from query for keyword-based relevance check."""
    words = re.findall(r"[a-z0-9]+", query.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 2]


def _dedupe(docs: List[Document], max_k: int = 5) -> List[Document]:
    seen, unique = set(), []
    for doc in docs:
        key = doc.page_content[:80]
        if key not in seen:
            seen.add(key)
            unique.append(doc)
        if len(unique) >= max_k:
            break
    return unique


def _context(docs: List[Document], max_chars: int) -> str:
    return "\n---\n".join(d.page_content[:max_chars] for d in docs)


# ── Nodes ──────────────────────────────────────────────────────────────────────

def query_classifier(state: RAGState) -> RAGState:
    """Classify query as text / image / hybrid using llama3.2:3b."""
    raw = _classify_chain.invoke({"query": state["query"]}).strip().lower()
    query_type = raw if raw in ("text", "image", "hybrid") else "text"
    return {
        **state,
        "query_type": query_type,
        "retrieved_docs": [],
        "attempt": 0,
        "start_time": time.time(),
    }


def text_retriever(state: RAGState) -> RAGState:
    """Retrieve top-k text docs filtered by metadata type=text."""
    docs = get_store().similarity_search(
        state["query"], k=config.TOP_K_TEXT, filter=config.TEXT_FILTER
    )
    existing = state.get("retrieved_docs") or []
    return {**state, "retrieved_docs": existing + docs}


def image_retriever(state: RAGState) -> RAGState:
    """Retrieve top-k image docs filtered by metadata type=image."""
    docs = get_store().similarity_search(
        state["query"], k=config.TOP_K_IMAGE, filter=config.IMAGE_FILTER
    )
    existing = state.get("retrieved_docs") or []
    return {**state, "retrieved_docs": existing + docs}


def merge_docs(state: RAGState) -> RAGState:
    """Deduplicate and cap retrieved docs to top 5."""
    return {**state, "retrieved_docs": _dedupe(state["retrieved_docs"])}


def relevance_grader(state: RAGState) -> RAGState:
    """Keyword-based relevance check — reliable on small models and synthetic data."""
    keys = _keywords(state["query"])
    combined = " ".join(d.page_content.lower() for d in state["retrieved_docs"])
    matched = [k for k in keys if k in combined]
    relevance = "yes" if matched else "no"
    return {**state, "relevance": relevance, "attempt": state["attempt"] + 1}


def query_rewriter(state: RAGState) -> RAGState:
    """Simplify the query before a retry retrieval pass."""
    new_query = _rewrite_chain.invoke({"query": state["query"]}).strip()
    print(f"  [rewrite] '{state['query']}' → '{new_query}'")
    return {**state, "query": new_query, "retrieved_docs": []}


def generator(state: RAGState) -> RAGState:
    """Generate a concise answer from retrieved context."""
    context = _context(state["retrieved_docs"], config.MAX_CONTEXT_CHARS)
    answer = _generate_chain.invoke({"query": state["query"], "context": context})
    sources = [
        d.metadata.get("source") or d.metadata.get("topic") or d.metadata.get("title") or "unknown"
        for d in state["retrieved_docs"]
    ]
    return {**state, "answer": answer.strip(), "sources": sources}


def fallback(state: RAGState) -> RAGState:
    """Return raw top docs when grader never passes after MAX_RETRY attempts."""
    snippets = "\n".join(
        f"  [{i+1}] {d.page_content[:200]}"
        for i, d in enumerate(state["retrieved_docs"])
    )
    sources = [
        d.metadata.get("source") or d.metadata.get("topic") or d.metadata.get("title") or "unknown"
        for d in state["retrieved_docs"]
    ]
    return {
        **state,
        "answer": f"No confident answer found. Top retrieved results:\n{snippets}",
        "sources": sources,
    }


def benchmark_logger(state: RAGState) -> RAGState:
    """Log latency and pipeline metadata, then pass state through."""
    latency = round((time.time() - state["start_time"]) * 1000, 2)
    print(
        f"\n[BENCH] latency={latency}ms | type={state.get('query_type')} | "
        f"attempts={state.get('attempt')} | relevant={state.get('relevance')}"
    )
    return {**state, "latency_ms": latency}
