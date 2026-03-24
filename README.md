# Build RAG from Scratch in Python (No LangChain)

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Build a Retrieval-Augmented Generation system in 100 lines of Python. No frameworks. Just understand how RAG actually works.

## Why No LangChain?

LangChain abstracts away the parts you need to understand. When your RAG pipeline returns garbage answers, you need to know where the problem is — retrieval, chunking, embedding, or generation.

**I debug RAG pipelines for a living.** 90% of problems come from chunking and retrieval, not the LLM.

## How RAG Works (30 seconds)

```
Documents → Chunk → Embed → Store in Vector DB
                                    ↓
User Query → Embed → Search Vector DB → Top K chunks
                                              ↓
                            Prompt: "Answer using these chunks: {chunks}\n\nQuestion: {query}"
                                              ↓
                                          LLM → Answer
```

## Quick Start

```bash
pip install -r requirements.txt
python rag.py --docs ./sample_docs/ --query "How does error handling work?"
```

## The Code (100 Lines)

See `rag.py` — a complete RAG implementation with:
- Document loading (PDF, TXT, MD)
- Chunking with overlap
- TF-IDF embeddings (no API needed — works offline)
- Cosine similarity search
- Context-aware prompting

## Key Lessons from Production RAG

1. **Chunk size matters more than model choice** — 200-500 tokens per chunk works best
2. **Overlap your chunks** — 10-20% overlap prevents losing context at boundaries
3. **Hybrid search wins** — combine keyword (BM25) + semantic (embedding) search
4. **Reranking is crucial** — retrieve 20, rerank to top 5, send to LLM
5. **Source attribution** — always return which chunks were used (users need to verify)

## Related

- [llm-prompt-engineering](https://github.com/spinov001-art/llm-prompt-engineering) — 15 prompt patterns
- [llm-cost-calculator](https://github.com/spinov001-art/llm-cost-calculator) — Compare API costs
- [youtube-rag-knowledge-base](https://github.com/spinov001-art/youtube-rag-knowledge-base) — RAG from YouTube videos

## Need RAG Help?

I build production RAG systems. **Email: Spinov001@gmail.com**

## License

MIT
