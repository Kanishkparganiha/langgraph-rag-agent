"""Configuration for LangGraph RAG agent."""

import os
from dotenv import load_dotenv

load_dotenv()

# Pinecone
PINECONE_API_KEY   = os.getenv("PINECONE_API_KEY", "your-pinecone-key")
PINECONE_INDEX     = os.getenv("PINECONE_INDEX_NAME", "rag-benchmark")
PINECONE_REGION    = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")

# Ollama
OLLAMA_MODEL       = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Retrieval — original ingestion uses default namespace + metadata type filter
PINECONE_NAMESPACE = ""               # default namespace used by rag-vector-benchmark
TEXT_FILTER        = {"type": "document_chunk"}   # ingestion stores text as document_chunk
IMAGE_FILTER       = {"type": "image"}
TOP_K_TEXT         = 3
TOP_K_IMAGE        = 2
MAX_CONTEXT_CHARS  = 400   # per doc, fed to generator
MAX_GRADE_CHARS    = 300   # per doc, fed to grader
MAX_RETRY          = 2     # relevance-grader retry limit

# Must match the model used in rag-vector-benchmark ingestion
EMBEDDING_MODEL     = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
