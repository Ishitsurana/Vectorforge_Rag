from pathlib import Path
import re
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

HANDBOOK_PATH = Path(__file__).parent / "campus_handbook.txt"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_and_chunk(path: Path = HANDBOOK_PATH, chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    return [{"id": f"chunk_{i}", "text": chunk} for i, chunk in enumerate(raw_chunks)]


class HandbookRetriever:
    def __init__(self, handbook_path: Path = HANDBOOK_PATH):
        self.chunks = load_and_chunk(handbook_path)
        self.chunk_map = {c["id"]: c["text"] for c in self.chunks}

        # Keyword index (BM25)
        tokenized_corpus = [_tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Semantic index (ChromaDB + Hugging Face embeddings)
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        embeddings = self.embedder.encode([c["text"] for c in self.chunks], show_progress_bar=False).tolist()

        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(name="campus_handbook")
        if self.collection.count() == 0:
            self.collection.add(
                ids=[c["id"] for c in self.chunks],
                documents=[c["text"] for c in self.chunks],
                embeddings=embeddings,
            )

    def keyword_search(self, query: str, k: int = 3) -> list[dict]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in ranked_indices]

    def semantic_search(self, query: str, k: int = 3) -> list[dict]:
        query_emb = self.embedder.encode([query], show_progress_bar=False).tolist()
        results = self.collection.query(query_embeddings=query_emb, n_results=min(k, len(self.chunks)))
        ids = results["ids"][0]
        docs = results["documents"][0]
        return [{"id": cid, "text": doc} for cid, doc in zip(ids, docs)]

    def hybrid_search(self, query: str, k: int = 3, rrf_k: int = 60) -> list[dict]:
        pool_size = min(len(self.chunks), max(k * 4, 10))
        kw_results = self.keyword_search(query, k=pool_size)
        sem_results = self.semantic_search(query, k=pool_size)

        rrf_scores: dict[str, float] = {}
        for rank, item in enumerate(kw_results, start=1):
            rrf_scores[item["id"]] = rrf_scores.get(item["id"], 0.0) + 1.0 / (rrf_k + rank)
        for rank, item in enumerate(sem_results, start=1):
            rrf_scores[item["id"]] = rrf_scores.get(item["id"], 0.0) + 1.0 / (rrf_k + rank)

        top_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:k]
        return [{"id": cid, "text": self.chunk_map[cid]} for cid in top_ids]


from typing import Optional

_retriever: Optional[HandbookRetriever] = None


def get_retriever() -> HandbookRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HandbookRetriever()
    return _retriever


def keyword_search(query: str, k: int = 3) -> list[dict]:
    return get_retriever().keyword_search(query, k=k)


def semantic_search(query: str, k: int = 3) -> list[dict]:
    return get_retriever().semantic_search(query, k=k)


def hybrid_search(query: str, k: int = 3) -> list[dict]:
    return get_retriever().hybrid_search(query, k=k)


if __name__ == "__main__":
    r = get_retriever()
    print(f"Total chunks created: {len(r.chunks)}\n")
    for sample in r.chunks[:2]:
        print(f"[{sample['id']}] {sample['text'][:180]}...\n")

    test_queries = [
        ("Q1 (Exact-match)", "What is Form F1.3 used for?"),
        ("Q2 (Conceptual)", "What happens if I miss my final exam because I am sick?"),
        ("Q3 (Mixed)", "What happens if I get an FA grade in a course and how do I clear it?"),
        ("Q4 (Standard factual)", "What is the hostel curfew time?"),
    ]
    for label, q in test_queries:
        print("=" * 60)
        print(f"{label}: {q}")
        for mode_name, fn in [("Keyword", keyword_search), ("Semantic", semantic_search), ("Hybrid", hybrid_search)]:
            hits = fn(q, k=3)
            hit_ids = [h["id"] for h in hits]
            preview = hits[0]["text"].replace("\n", " ")[:120]
            print(f"  {mode_name:8s} -> {hit_ids} | Top: {preview}...")
