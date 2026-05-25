"""LangGraph graph assembly — wires all nodes and edges."""

from typing import List, Literal

from langgraph.graph import StateGraph, END

from state import RAGState
from nodes import (
    query_classifier,
    text_retriever,
    image_retriever,
    merge_docs,
    relevance_grader,
    query_rewriter,
    generator,
    fallback,
    benchmark_logger,
)
import config


# ── Routing functions ──────────────────────────────────────────────────────────

def _route_by_type(state: RAGState) -> List[str]:
    """Fan-out to text, image, or both based on classifier output."""
    qt = state["query_type"]
    if qt == "text":
        return ["text_retriever"]
    if qt == "image":
        return ["image_retriever"]
    return ["text_retriever", "image_retriever"]   # hybrid → parallel


def _route_grader(
    state: RAGState,
) -> Literal["generator", "query_rewriter", "fallback"]:
    """Decide next step based on grader result and retry count."""
    if state["relevance"] == "yes":
        return "generator"
    if state["attempt"] < config.MAX_RETRY:
        return "query_rewriter"
    return "fallback"


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph():
    """Assemble and compile the LangGraph RAG agent."""
    g = StateGraph(RAGState)

    # Register nodes
    g.add_node("query_classifier",  query_classifier)
    g.add_node("text_retriever",    text_retriever)
    g.add_node("image_retriever",   image_retriever)
    g.add_node("merge_docs",        merge_docs)
    g.add_node("relevance_grader",  relevance_grader)
    g.add_node("query_rewriter",    query_rewriter)
    g.add_node("generator",         generator)
    g.add_node("fallback",          fallback)
    g.add_node("benchmark_logger",  benchmark_logger)

    # Entry point
    g.set_entry_point("query_classifier")

    # Classifier → retriever(s)
    g.add_conditional_edges(
        "query_classifier",
        _route_by_type,
        {
            "text_retriever":  "text_retriever",
            "image_retriever": "image_retriever",
        },
    )

    # Both retriever paths converge at merge_docs
    g.add_edge("text_retriever",  "merge_docs")
    g.add_edge("image_retriever", "merge_docs")
    g.add_edge("merge_docs",      "relevance_grader")

    # Grader branches
    g.add_conditional_edges(
        "relevance_grader",
        _route_grader,
        {
            "generator":      "generator",
            "query_rewriter": "query_rewriter",
            "fallback":       "fallback",
        },
    )

    # Retry loop: rewriter sends back to text_retriever
    g.add_edge("query_rewriter", "text_retriever")

    # Both terminal nodes flow to benchmark logger then END
    g.add_edge("generator",        "benchmark_logger")
    g.add_edge("fallback",         "benchmark_logger")
    g.add_edge("benchmark_logger", END)

    return g.compile()


def run_query(query: str) -> dict:
    """Convenience wrapper — builds graph and runs a single query."""
    app = build_graph()
    return app.invoke({"query": query})
