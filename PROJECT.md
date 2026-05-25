# Project: LangGraph RAG Agent

## What This Project Does

This project upgrades a standard RAG (Retrieval-Augmented Generation) pipeline into an
**intelligent, self-correcting agent** that thinks before retrieving, evaluates what it
finds, and retries with a better strategy if the results are not useful.

The original system (`rag-vector-benchmark`) was a straight line:
query → embed → retrieve → generate. It had no ability to judge whether the retrieved
documents were relevant, no way to recover from a bad retrieval, and no routing logic
between text and image content.

This project replaces that linear pipeline with a **graph of reasoning steps** — each
step is a small, focused decision made by a local LLM (`llama3.2:3b`), with retrieval
and merging handled by deterministic code. The result is a system that produces better
answers and degrades gracefully when it cannot find a confident one.

---

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────────┐
│ query_classifier│  ← llama3.2:3b decides: text / image / hybrid
└────────┬────────┘
         │
    ┌────┴─────┐
    ▼          ▼
┌───────┐  ┌────────┐
│ text  │  │ image  │  ← Pinecone similarity search (separate namespaces)
│retriev│  │retriev │     embeddings: all-MiniLM-L6-v2 (384-dim)
└───┬───┘  └────┬───┘
    └─────┬─────┘
          ▼
    ┌───────────┐
    │ merge_docs│  ← deduplicate, cap to top 5
    └─────┬─────┘
          ▼
    ┌─────────────────┐
    │relevance_grader │  ← keyword match (pure Python): query terms in docs?
    └────────┬────────┘
             │
     ┌───────┼──────────────┐
     ▼       ▼              ▼
  [yes]  [no, attempt<2] [no, attempt=2]
     │       │              │
     ▼       ▼              ▼
┌─────────┐ ┌──────────┐ ┌──────────┐
│generator│ │query_    │ │ fallback │
│         │ │rewriter  │ └────┬─────┘
└────┬────┘ └────┬─────┘      │
     │           │            │
     │      (loops back       │
     │       to retriever)    │
     └───────────┬────────────┘
                 ▼
         ┌───────────────┐
         │benchmark_logger│  ← logs latency, type, attempt count
         └───────┬───────┘
                 ▼
            Final Answer
```

---

## Key Concepts Explained

### RAG — Retrieval-Augmented Generation

A technique where the LLM does not rely on its training data alone. Instead, at query
time, relevant documents are **fetched from a vector database** and injected into the
prompt as context. This gives the model up-to-date, specific information it was not
trained on.

Without RAG: LLM answers from memory → hallucinations, stale data.
With RAG: LLM answers from retrieved facts → grounded, accurate responses.

### Vector Embeddings

Text is converted into a list of numbers (a vector) that captures its **semantic
meaning**. Sentences with similar meaning produce vectors that are close together in
space, regardless of exact wording. This allows the database to find documents that are
conceptually related to a query, not just keyword matches.

This project uses `all-MiniLM-L6-v2` from SentenceTransformers — a lightweight model
that produces 384-dimensional vectors. The same model that embedded documents during
ingestion must be used at query time, otherwise the vectors live in incompatible spaces
and retrieval breaks.

### Pinecone

A cloud-hosted vector database. Instead of storing rows and columns, it stores millions
of vectors and can find the top-k most similar ones to a query vector in milliseconds.
Metadata (text content, source, type) is stored alongside each vector so the full
document can be returned after a match.

This project uses a single Pinecone index (`rag-benchmark`) with the **default namespace**.
Content types are distinguished via metadata filtering at query time:
- `type=document_chunk` — multi-paragraph text chunks (ArXiv, SQuAD, StackOverflow, etc.)
- `type=image` — synthetic diagram descriptions embedded alongside text

This matches the ingestion convention used by `rag-vector-benchmark`, which stores everything
in the default namespace and tags each vector with a `type` field in its metadata.

### LangChain

A framework that provides standardised building blocks for LLM applications:

| LangChain Component | Role in This Project |
|---|---|
| `ChatOllama` | Connects to local llama3.2:3b over Ollama's HTTP API |
| `HuggingFaceEmbeddings` | Wraps all-MiniLM-L6-v2 for query embedding |
| `PineconeVectorStore` | Wraps the Pinecone index with a `.similarity_search()` API |
| `PromptTemplate` | Structures the input to the LLM for each reasoning task |
| `StrOutputParser` | Extracts plain text from the LLM's response object |

LangChain's value is that it standardises how these pieces connect. Swapping the LLM
from Ollama to OpenAI, or the vector store from Pinecone to ChromaDB, requires changing
one line — the rest of the code stays the same.

### LangGraph

LangGraph is a library built on top of LangChain for defining **stateful, cyclical
workflows** as graphs. A normal LangChain pipeline is a straight chain (A → B → C).
LangGraph allows loops, branches, and conditional routing — which is what makes
self-correcting behaviour possible.

**Core concepts:**

- **StateGraph** — the graph itself. Holds nodes and edges.
- **State (TypedDict)** — a shared Python dictionary that every node reads from and
  writes to. It is the single source of truth for the entire run. Nodes never pass data
  to each other directly — they only modify the state.
- **Node** — a Python function that takes the state, does one job, and returns an
  updated state. Nodes are pure and isolated.
- **Edge** — a fixed connection between two nodes (always goes A → B).
- **Conditional Edge** — a connection where a routing function inspects the state and
  decides which node to go to next. This is where branching and loops live.
- **END** — a special terminal node. When the graph reaches END, execution stops.
- **compile()** — turns the graph definition into a runnable object. After compilation
  you call `.invoke()` or `.stream()` on it.

### Why LangGraph Instead of a Plain Chain

A plain LangChain chain cannot loop. Once retrieval runs, there is no way to go back
and retry with a different query if the results were poor. LangGraph makes the retry
loop a first-class construct — the `relevance_grader` node either advances forward or
routes back to the retriever. This is impossible in a linear chain without manually
writing a while-loop around the whole thing.

LangGraph also makes the flow **inspectable**. Every node transition is logged, the
state at each step can be observed, and LangGraph Studio can replay any run
step-by-step. This is critical for debugging a system where the LLM's decisions affect
the path taken.

---

## The Nodes — What Each Agent Step Does

### 1. `query_classifier`
**LLM task:** classify the query into `text`, `image`, or `hybrid`.

The LLM reads the query and outputs a single word. This decides which Pinecone
namespace(s) to search. A query like "show me diagrams of microservices" routes to the
image namespace; "explain the attention mechanism" routes to the text namespace.

Routing to the wrong namespace wastes a retrieval call and returns useless documents.
A 3B model can do this reliably because it is a trivial classification — no reasoning
chain needed.

### 2. `text_retriever` / `image_retriever`
**No LLM — pure code.**

The query is embedded using `all-MiniLM-L6-v2` and sent to Pinecone's
`.similarity_search()`. Pinecone returns the top-k vectors closest to the query vector
by cosine similarity, along with their metadata (original text, source, title).

For hybrid queries both nodes run and their results are merged downstream.

### 3. `merge_docs`
**No LLM — pure code.**

When both retrievers run, they may return overlapping documents (same chunk from
different search paths). This node deduplicates by comparing the first 80 characters of
each document's content, then caps the list at 5 documents. Keeping the list short is
critical for a 3B model — long contexts degrade generation quality.

### 4. `relevance_grader`
**No LLM — pure Python keyword matching.**

This is the most important node. Without it, the system would blindly generate an answer
from whatever Pinecone returned, even if those documents were only superficially related.

The grader extracts meaningful keywords from the query (stripping common stopwords), then
checks whether any of those keywords appear anywhere in the combined text of all retrieved
documents. If at least one keyword matches, relevance is `yes`; otherwise `no`.

**Why not the LLM?** `llama3.2:3b` was tried first but proved too strict — it would
frequently say "no" even when retrieved documents clearly addressed the query. Keyword
matching is faster, deterministic, and far more reliable at 3B model scale.

If the result is `no` and the retry limit has not been reached, the workflow loops back
to `query_rewriter`. If the limit is reached, it falls back gracefully.

### 5. `query_rewriter`
**LLM task:** rephrase the query to be simpler and more specific.

If the grader rejects the retrieved documents, the original query was likely too vague,
too broad, or used phrasing that does not match the indexed content. The rewriter
produces a shorter, more targeted version of the query. The rewritten query then goes
back to the text retriever for a second attempt.

Example: "How does the brain learn?" → "What is synaptic plasticity?"

### 6. `generator`
**LLM task:** produce a 2-4 sentence answer from the retrieved context.

The top retrieved documents (capped at 400 characters each) are concatenated into a
context block and passed to the LLM with the query. The model synthesises the context
into a concise answer. It is instructed to use only the provided context — this prevents
hallucination by anchoring the response to retrieved facts.

### 7. `fallback`
**No LLM — pure code.**

If the grader rejects results twice, this node returns the raw top retrieved documents
as snippets rather than generating a potentially wrong answer. This is the safe path —
it is always better to admit uncertainty than to confabulate.

### 8. `benchmark_logger`
**No LLM — pure code.**

Records end-to-end latency (in milliseconds), query type, number of grader attempts, and
relevance outcome. Runs after every terminal node (generator or fallback) before END.

---

## How Retrieval Actually Works — Step by Step

1. User submits: `"What is the attention mechanism in transformers?"`
2. `query_classifier` labels it `text`.
3. `text_retriever` runs `all-MiniLM-L6-v2` on the query → 384-dim vector.
4. That vector is sent to Pinecone with `filter={"type": "document_chunk"}`.
5. Pinecone computes cosine similarity between the query vector and all matching vectors.
6. Top 3 closest documents are returned with their metadata (`content`, `source`, `topic`, etc.).
7. `merge_docs` deduplicates by first-80-chars fingerprint and keeps top 5.
8. `relevance_grader` extracts keywords from query, checks if any appear in doc text → `yes`.
9. `generator` builds: `"Context: [doc1] [doc2] [doc3]\nQuery: ...\nAnswer:"` → sends to llama3.2:3b.
10. Answer is returned along with source metadata and latency.

---

## Why llama3.2:3b as the Brain

llama3.2:3b is a 3-billion-parameter model that runs fully locally via Ollama. It is
used for three tasks in this system — all of which require only short or single-sentence
outputs:

| Task | Output type | Why 3B is sufficient |
|---|---|---|
| Query classification | One word | Trivial classification |
| Query rewriting | One sentence | Short output |
| Answer generation | 2-4 sentences | Bounded context (≤400 chars/doc) |

**Relevance grading is intentionally NOT handled by the LLM.** At 3B scale, the model
consistently rejects relevant documents as irrelevant when asked "do these docs answer the
query?" — it is too conservative. Keyword matching replaced LLM grading and works
reliably across all query types in testing.

Heavy reasoning, long context summarisation, or complex multi-step tasks would require a
larger model. This system is designed so the LLM only handles tasks it can do reliably
at 3B scale. Retrieval, merging, deduplication, relevance grading, and logging are all
handled by Python — not the model.

---

## Relationship to the Original Project

This agent is the intelligent query layer on top of `rag-vector-benchmark`. It does not
replace the ingestion pipeline — it depends on it.

```
rag-vector-benchmark         langgraph-rag-agent
────────────────────         ───────────────────
Loads datasets               ← does not touch data
Generates embeddings         ← reuses same embedding model
Pushes vectors to Pinecone   ← reads from Pinecone
Runs stress tests            ← benchmark_logger node replaces this
```

The Pinecone index (`rag-benchmark`) is the shared interface between the two projects.
The embedding model (`all-MiniLM-L6-v2`) must be the same in both — the vectors in
Pinecone were created with it, so queries must use it too or similarity scores become
meaningless.
