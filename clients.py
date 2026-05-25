"""Singleton clients for LLM, embeddings, and Pinecone vector stores."""

from functools import lru_cache

from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

import config


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    """LLM brain — llama3.2:3b via Ollama for all reasoning tasks."""
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0,
    )


@lru_cache(maxsize=1)
def get_embedder() -> HuggingFaceEmbeddings:
    """Retrieval embedder — must match the model used during ingestion."""
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_parser() -> StrOutputParser:
    return StrOutputParser()


def _get_or_create_index():
    """Connect to existing Pinecone index or create it if absent."""
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    existing = [idx.name for idx in pc.list_indexes()]

    if config.PINECONE_INDEX not in existing:
        pc.create_index(
            name=config.PINECONE_INDEX,
            dimension=config.EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=config.PINECONE_REGION),
        )
        import time
        while not pc.describe_index(config.PINECONE_INDEX).status.ready:
            time.sleep(2)

    return pc.Index(config.PINECONE_INDEX)


@lru_cache(maxsize=1)
def get_store() -> PineconeVectorStore:
    """Single store using the default namespace — matches rag-vector-benchmark ingestion.
    text_key='content' matches the metadata field used during ingestion (not 'text')."""
    return PineconeVectorStore(
        index=_get_or_create_index(),
        embedding=get_embedder(),
        namespace=config.PINECONE_NAMESPACE,
        text_key="content",
    )
