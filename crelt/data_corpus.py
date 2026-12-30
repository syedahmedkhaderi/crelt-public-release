"""WikiText-103 load, chunk, embed and index.

WikiText-103 only. ChatDoctor is not part of this study, so its loader is
deliberately absent.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .config import (CHUNK_WORDS, EMBED_BATCH_SIZE, EMBED_MAX_SEQ_LENGTH,
                     EMBEDDING_MODEL, EMBEDDING_REVISION, MAX_CHUNKS)
from .determinism import CORPUS_SEED, sha256_jsonable


def load_wikitext(path: Path) -> list[str]:
    """Keep lines longer than 100 characters after stripping."""
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"WikiText file not found: {path}")
    texts: list[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            t = line.strip()
            if len(t) > 100:
                texts.append(t)
    return texts


def chunk_texts(texts, chunk_words: int = CHUNK_WORDS) -> list[str]:
    """120-word chunks with 50 percent overlap."""
    chunks: list[str] = []
    for t in texts:
        words = t.split()
        for i in range(0, max(1, len(words) - chunk_words // 2), chunk_words // 2):
            piece = " ".join(words[i: i + chunk_words])
            if len(piece) > 80:
                chunks.append(piece)
    return chunks


def build_corpus_chunks(wikitext_path: Path,
                        max_chunks: int = MAX_CHUNKS) -> list[str]:
    """Deterministic chunk list.

    Chunk order is file-deterministic, and the subsample uses its own fixed
    seed (CORPUS_SEED) rather than the global one. The result is hashed.
    """
    texts = load_wikitext(wikitext_path)
    chunks = chunk_texts(texts, chunk_words=CHUNK_WORDS)
    if max_chunks is not None and len(chunks) > max_chunks:
        chunks = random.Random(CORPUS_SEED).sample(chunks, max_chunks)
    return chunks


def corpus_sha256(chunks) -> str:
    return sha256_jsonable(list(chunks))


def embed_chunks(chunks, cache_path: Path, device: str = "cpu",
                 verbose: bool = True) -> np.ndarray:
    """Embed with BGE, caching to a hash-keyed file.

    The cache filename carries the chunk hash, not just the count, because
    the count alone cannot distinguish two different 200,000-chunk
    subsamples.
    """
    cache_path = Path(cache_path)
    if cache_path.exists():
        if verbose:
            print(f"[corpus] loading cached embeddings: {cache_path}")
        return np.load(cache_path).astype("float32")

    from sentence_transformers import SentenceTransformer
    if verbose:
        print(f"[corpus] encoding {len(chunks):,} chunks on {device}")
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=device,
                                   revision=EMBEDDING_REVISION)
    embedder.max_seq_length = EMBED_MAX_SEQ_LENGTH
    emb = embedder.encode(list(chunks), batch_size=EMBED_BATCH_SIZE,
                          normalize_embeddings=True,
                          show_progress_bar=verbose,
                          convert_to_numpy=True).astype("float32")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    return emb


def build_index(embeddings: np.ndarray):
    """faiss.IndexFlatIP kept on CPU.

    The index is cheap relative to generation, and keeping it off the GPU
    frees VRAM for the KV cache, which is the binding constraint once
    generation is batched.
    """
    import faiss
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


class Retriever:
    """FAISS-backed retriever. Batch-first: order is preserved exactly."""

    def __init__(self, index, chunks: list[str], embedder, top_k: int = 2):
        self.index = index
        self.chunks = chunks
        self.emb = embedder
        self.top_k = top_k

    def encode_batch(self, queries: list[str]) -> np.ndarray:
        return self.emb.encode(list(queries), batch_size=max(len(queries), 1),
                               normalize_embeddings=True,
                               convert_to_numpy=True,
                               show_progress_bar=False).astype("float32")

    def topk_batch(self, queries: list[str], k: int | None = None):
        """One encode call, one FAISS search. Input order preserved exactly.

        Does not sort, group or deduplicate the queries. Batch composition fixes
        the RNG stream elsewhere, so no batch path reorders its inputs.
        """
        k = self.top_k if k is None else k
        if not queries:
            return [], []
        vecs = self.encode_batch(queries)
        sims, idxs = self.index.search(vecs, k)
        docs = [[self.chunks[i] for i in row] for row in idxs]
        return docs, sims.tolist()

    def topk(self, query: str, k: int | None = None):
        docs, sims = self.topk_batch([query], k=k)
        return docs[0], sims[0]
