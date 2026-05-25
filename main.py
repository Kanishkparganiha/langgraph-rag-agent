"""CLI entry point for the LangGraph RAG agent."""

import argparse
import json

from graph import build_graph


DEMO_QUERIES = [
    "How do I configure Kubernetes for high availability?",
    "What are best practices for API security?",
    "Show me architecture diagrams for microservices",
]


def run_single(query: str, verbose: bool = False) -> None:
    app = build_graph()
    print(f"\nQuery: {query}")
    print("-" * 60)

    result = app.invoke({"query": query})

    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources: {result['sources']}")
    print(f"Latency: {result['latency_ms']} ms")

    if verbose:
        print("\nFull state:")
        safe = {k: v for k, v in result.items() if k != "retrieved_docs"}
        print(json.dumps(safe, indent=2, default=str))


def run_demo() -> None:
    app = build_graph()
    results = []

    print("\n" + "=" * 60)
    print("LangGraph RAG Agent — Demo Run")
    print("=" * 60)

    for query in DEMO_QUERIES:
        print(f"\nQuery: {query}")
        print("-" * 60)
        result = app.invoke({"query": query})
        print(f"Answer: {result['answer'][:300]}")
        print(f"Sources: {result['sources']}")
        results.append({
            "query":    query,
            "type":     result.get("query_type"),
            "attempts": result.get("attempt"),
            "latency":  result.get("latency_ms"),
        })

    print("\n" + "=" * 60)
    print("Benchmark Summary")
    print("=" * 60)
    for r in results:
        print(
            f"  [{r['type']:7s}] {r['latency']:>7.1f}ms  "
            f"attempts={r['attempts']}  {r['query'][:50]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangGraph RAG agent backed by Ollama llama3.2:3b + Pinecone"
    )
    parser.add_argument("query", nargs="?", help="Query to run (omit for demo mode)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print full state")
    parser.add_argument("--demo", action="store_true", help="Run built-in demo queries")
    args = parser.parse_args()

    if args.demo or not args.query:
        run_demo()
    else:
        run_single(args.query, verbose=args.verbose)


if __name__ == "__main__":
    main()
