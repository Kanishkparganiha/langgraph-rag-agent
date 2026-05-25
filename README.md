# LangGraph RAG Agent

An intelligent, self-correcting RAG agent built on top of the
[rag-vector-benchmark](../Project/rag-vector-benchmark/) ingestion pipeline.

Uses **LangGraph** for stateful graph orchestration, **LangChain** for retriever
and LLM wrappers, **llama3.2:3b via Ollama** as the local reasoning brain, and
**Pinecone** as the vector store.

---

## Architecture

```mermaid
flowchart TD
    START([User Query]) --> QC

    subgraph GRAPH ["LangGraph StateGraph"]
        QC["query_classifier\nllama3.2:3b → text / image / hybrid"]
        TR["text_retriever\nPineconeVectorStore\nfilter: type=document_chunk"]
        IR["image_retriever\nPineconeVectorStore\nfilter: type=image"]
        MR["merge_docs\ndedupe + top-5  (pure Python)"]
        RG["relevance_grader\nkeyword match  (pure Python)"]
        QR["query_rewriter\nllama3.2:3b → simpler query"]
        GEN["generator\nllama3.2:3b → 2-4 sentence answer"]
        FALL["fallback\nreturn raw top docs"]
        BM["benchmark_logger\nlatency · type · attempts"]
    end

    QC -->|text| TR
    QC -->|image| IR
    QC -->|hybrid| TR
    QC -->|hybrid| IR
    TR --> MR
    IR --> MR
    MR --> RG
    RG -->|yes| GEN
    RG -->|"no, attempt<2"| QR
    RG -->|"no, attempt=2"| FALL
    QR --> TR
    GEN --> BM
    FALL --> BM
    BM --> END([Output])
```

---

## Project Structure

```
langgraph-rag-agent/
├── config.py          # env-driven settings (Pinecone, Ollama, filters, top-k)
├── state.py           # RAGState TypedDict — shared across all nodes
├── clients.py         # singleton LLM, HuggingFace embedder, PineconeVectorStore
├── nodes.py           # all node functions
├── graph.py           # StateGraph assembly + routing logic
├── main.py            # CLI entry point
├── check_pinecone.py  # utility — verify index has vectors before querying
├── visualize.ipynb    # Jupyter notebook — draw graph + stream node-by-node
├── langgraph.json     # LangGraph Studio config
├── requirements.txt   # dependencies
├── PROJECT.md         # deep-dive: concepts, node explanations, design decisions
└── README.md          # this file
```

---

## Prerequisites

| Requirement | Detail |
|---|---|
| Python | 3.10+ |
| Ollama | Running at `http://localhost:11434` — `ollama serve` |
| llama3.2:3b | `ollama pull llama3.2:3b` |
| Pinecone index | Populated by `rag-vector-benchmark` — index name `rag-benchmark` |

---

## Setup

**Step 1 — populate Pinecone** (do this once from the ingestion project):
```bash
cd ../Project/rag-vector-benchmark
pip install -r requirements.txt
python main.py --ingest-only --synthetic   # fast, no HuggingFace token needed
```

**Step 2 — install agent dependencies:**
```bash
cd /path/to/langgraph-rag-agent
pip install -r requirements.txt
```

**Step 3 — create `.env`:**
```
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_NAME=rag-benchmark
PINECONE_ENVIRONMENT=us-east-1
```

**Step 4 — start Ollama:**
```bash
ollama serve
ollama pull llama3.2:3b
```

---

## Usage

### CLI

```bash
cd /path/to/langgraph-rag-agent

# Single query
python main.py "What is federated learning?"

# Single query with full state output
python main.py "How does Kubernetes handle pod scheduling?" --verbose

# Run built-in demo queries with benchmark summary
python main.py --demo
```

### Python API

```python
from graph import build_graph

app = build_graph()
result = app.invoke({"query": "What are best practices for API security?"})

print(result["answer"])
print(result["sources"])
print(result["latency_ms"])
```

### Stream node-by-node

```python
from graph import build_graph

app = build_graph()
for step in app.stream({"query": "explain vector embeddings"}):
    node_name = list(step.keys())[0]
    print(f"[{node_name}] done")
```

### Verify index before querying

```bash
python check_pinecone.py
```

---

## LangGraph Studio

Visualise and debug the graph live in a browser UI:

```bash
# Install CLI
pip install langgraph-cli

# Start Studio (reads langgraph.json automatically)
langgraph dev
# Opens at http://localhost:8123
```

Studio lets you run queries and watch state flow node-by-node with colour
highlighting, inspect the full state dict at each step, and replay past runs.

### Notebook visualisation (no Studio)

```python
# In visualize.ipynb
from IPython.display import Image, display
from graph import build_graph

app = build_graph()
display(Image(app.get_graph().draw_mermaid_png()))
```

---

## Node Reference

| Node | Powered by | Task | Output |
|---|---|---|---|
| `query_classifier` | llama3.2:3b | Classify query type | `text` / `image` / `hybrid` |
| `text_retriever` | Pinecone + all-MiniLM-L6-v2 | Similarity search, `type=document_chunk` | top-3 docs |
| `image_retriever` | Pinecone + all-MiniLM-L6-v2 | Similarity search, `type=image` | top-2 docs |
| `merge_docs` | Pure Python | Deduplicate, cap at 5 | cleaned doc list |
| `relevance_grader` | Pure Python (keyword match) | Check if query keywords appear in docs | `yes` / `no` |
| `query_rewriter` | llama3.2:3b | Rephrase query for retry | one sentence |
| `generator` | llama3.2:3b | Answer from retrieved context | 2-4 sentences |
| `fallback` | Pure Python | Return raw snippets when grader fails twice | doc snippets |
| `benchmark_logger` | Pure Python | Log latency + pipeline stats | pass-through |

> **Why keyword grading instead of LLM grading?**
> llama3.2:3b is too strict when asked "do these documents answer the query?" — it
> says No even when docs are clearly on-topic. Keyword matching (do query terms appear
> in retrieved text?) is faster, deterministic, and more reliable at 3B scale.

---

## Config Reference

| Key | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model tag |
| `PINECONE_INDEX` | `rag-benchmark` | Must match ingestion index name |
| `PINECONE_NAMESPACE` | `""` | Default namespace — matches ingestion |
| `TEXT_FILTER` | `{"type": "document_chunk"}` | Metadata filter for text retrieval |
| `IMAGE_FILTER` | `{"type": "image"}` | Metadata filter for image retrieval |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Must match model used during ingestion |
| `TOP_K_TEXT` | `3` | Docs to retrieve from text filter |
| `TOP_K_IMAGE` | `2` | Docs to retrieve from image filter |
| `MAX_CONTEXT_CHARS` | `400` | Characters per doc fed to generator |
| `MAX_RETRY` | `2` | Max grader retry attempts before fallback |

---

## Relation to rag-vector-benchmark

| Concern | Owner |
|---|---|
| Embedding model (`all-MiniLM-L6-v2`) | `rag-vector-benchmark` |
| Data ingestion (HuggingFace / synthetic) | `rag-vector-benchmark` |
| Vector storage (Pinecone upsert) | `rag-vector-benchmark` |
| Query routing (text / image / hybrid) | `langgraph-rag-agent` |
| Retrieval (Pinecone similarity search) | `langgraph-rag-agent` |
| Relevance check + retry loop | `langgraph-rag-agent` |
| Answer generation (llama3.2:3b) | `langgraph-rag-agent` |

Both projects share the same Pinecone index (`rag-benchmark`). The embedding model
**must be identical** in both — vectors ingested with `all-MiniLM-L6-v2` can only be
meaningfully searched with the same model.
