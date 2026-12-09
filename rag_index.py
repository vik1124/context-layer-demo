"""RAG baseline index - chunk the raw documents and embed them into a local Chroma store.

Embeddings run on this machine (all-MiniLM-L6-v2 via ONNX, Chroma's default); no API key needed.
Run: uv run rag_index.py   (once, and again whenever data/raw changes)
"""
import json
import chromadb
from chromadb.config import Settings
from sources import DATA, RAW

CHUNK_CHARS = 600  # the embedding model only reads the first 256 tokens; 600 chars of JSON is ~190
CLIENT = chromadb.PersistentClient(path=str(DATA / "chroma"), settings=Settings(anonymized_telemetry=False))
NAME = "semaglutide_docs"


def chunks(size: int = CHUNK_CHARS) -> list[tuple[str, str]]:
    out = []
    for f in sorted(RAW.glob("*.json")):
        text = f.read_text(encoding="utf-8")  # registry JSON as-is, papers as title + abstract
        if f.stem.startswith("PMID"):
            p = json.loads(text); text = f"{p['title']} ({p['journal']} {p['year']})\n{p['abstract']}"
        out += [(f.stem, text[i:i + size]) for i in range(0, len(text), size)]
    return out


def load():
    """The finished collection, or None if it is missing or only partly built."""
    if NAME not in [c.name for c in CLIENT.list_collections()]:
        return None
    col = CLIENT.get_collection(NAME)
    return col if col.count() == len(chunks()) else None


def build(batch: int = 256) -> None:
    docs = chunks()
    if NAME in [c.name for c in CLIENT.list_collections()]:
        CLIENT.delete_collection(NAME)
    col = CLIENT.create_collection(NAME, configuration={"hnsw": {"space": "cosine"}})
    for i in range(0, len(docs), batch):
        part = docs[i:i + batch]
        col.add(ids=[str(i + j) for j in range(len(part))], documents=[t for _, t in part],
                metadatas=[{"source": s} for s, _ in part])
        print(f"  embedded {i + len(part):,}/{len(docs):,} chunks", flush=True)


if __name__ == "__main__":
    build()
