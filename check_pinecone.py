"""Quick check — how many vectors are in the Pinecone index."""

from dotenv import load_dotenv
load_dotenv()

import config
from pinecone import Pinecone

pc = Pinecone(api_key=config.PINECONE_API_KEY)

indexes = [i.name for i in pc.list_indexes()]
print(f"Indexes found: {indexes}")

if config.PINECONE_INDEX not in indexes:
    print(f"\n  Index '{config.PINECONE_INDEX}' does NOT exist yet.")
    print("  → Run the ingestion pipeline first (see below).")
else:
    idx   = pc.Index(config.PINECONE_INDEX)
    stats = idx.describe_index_stats()
    total = stats.total_vector_count
    print(f"\n  Index : {config.PINECONE_INDEX}")
    print(f"  Vectors: {total}")
    print(f"  Namespaces: {dict(stats.namespaces) if stats.namespaces else 'none'}")

    if total == 0:
        print("\n  Index exists but is EMPTY — run ingestion first.")
    else:
        print("\n  Ready — you can run queries.")
