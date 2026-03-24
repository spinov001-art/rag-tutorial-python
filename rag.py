"""Minimal RAG (Retrieval-Augmented Generation) in pure Python — no LangChain."""
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Chunk:
    text: str
    source: str
    index: int

def load_documents(doc_dir: str) -> list[tuple[str, str]]:
    """Load .txt and .md files from directory."""
    docs = []
    for path in Path(doc_dir).rglob("*"):
        if path.suffix in (".txt", ".md"):
            docs.append((path.read_text(encoding="utf-8", errors="replace"), str(path)))
    return docs

def chunk_text(text: str, source: str, chunk_size: int = 400, overlap: int = 80) -> list[Chunk]:
    """Split text into overlapping chunks by character count."""
    words = text.split()
    chunks = []
    start = 0
    idx = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        if chunk_text.strip():
            chunks.append(Chunk(text=chunk_text, source=source, index=idx))
            idx += 1
        start += chunk_size - overlap
    return chunks

def tfidf_embed(texts: list[str]) -> tuple[list[dict], dict]:
    """Compute TF-IDF vectors for a list of texts."""
    tokenize = lambda t: re.findall(r"\w+", t.lower())
    doc_freq = Counter()
    tf_vectors = []
    for text in texts:
        tokens = tokenize(text)
        tf = Counter(tokens)
        total = len(tokens) or 1
        tf_vectors.append({t: c / total for t, c in tf.items()})
        doc_freq.update(set(tokens))
    n = len(texts)
    idf = {t: math.log(n / (1 + df)) for t, df in doc_freq.items()}
    tfidf_vectors = []
    for tf in tf_vectors:
        tfidf_vectors.append({t: v * idf.get(t, 0) for t, v in tf.items()})
    return tfidf_vectors, idf

def cosine_sim(a: dict, b: dict) -> float:
    """Cosine similarity between two sparse vectors."""
    common = set(a) & set(b)
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v ** 2 for v in a.values())) or 1
    norm_b = math.sqrt(sum(v ** 2 for v in b.values())) or 1
    return dot / (norm_a * norm_b)

class SimpleRAG:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.vectors, self.idf = tfidf_embed(texts)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Find most relevant chunks for a query."""
        tokens = re.findall(r"\w+", query.lower())
        tf = Counter(tokens)
        total = len(tokens) or 1
        q_vec = {t: (c / total) * self.idf.get(t, 0) for t, c in tf.items()}
        scores = [(self.chunks[i], cosine_sim(q_vec, v)) for i, v in enumerate(self.vectors)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def build_prompt(self, query: str, top_k: int = 5) -> str:
        """Build a prompt with retrieved context."""
        results = self.search(query, top_k)
        context = "\n\n".join(f"[Source: {r[0].source}]\n{r[0].text}" for r in results if r[1] > 0)
        return f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say "I don't have enough information."

Context:
{context}

Question: {query}
Answer:"""

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Simple RAG system")
    parser.add_argument("--docs", default="./docs", help="Document directory")
    parser.add_argument("--query", default="How does this work?", help="Query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    args = parser.parse_args()

    if os.path.isdir(args.docs):
        docs = load_documents(args.docs)
        all_chunks = []
        for text, source in docs:
            all_chunks.extend(chunk_text(text, source))
        print(f"Loaded {len(docs)} documents, {len(all_chunks)} chunks")
        rag = SimpleRAG(all_chunks)
        prompt = rag.build_prompt(args.query, args.top_k)
        print("\n--- Generated Prompt ---")
        print(prompt)
        print("\n--- Send this prompt to any LLM API (OpenAI, Claude, etc.) ---")
    else:
        # Demo with sample data
        sample_chunks = [
            Chunk("Python web scraping uses libraries like requests and BeautifulSoup.", "demo.txt", 0),
            Chunk("Error handling in scrapers should use retry with exponential backoff.", "demo.txt", 1),
            Chunk("Rate limiting prevents your IP from being blocked by target websites.", "demo.txt", 2),
        ]
        rag = SimpleRAG(sample_chunks)
        print("Demo mode — no docs directory found")
        prompt = rag.build_prompt(args.query)
        print(prompt)
