"""Hybrid semantic and BM25 retrieval with reciprocal-rank fusion."""

import re
from collections import Counter

from src.retrieval.dense import dense_search


def _tokens(text):
    return re.findall(r"\w+", text.lower())


def _bm25_scores(query, documents, k1=1.5, b=0.75):
    query_terms = set(_tokens(query))
    tokenized = [_tokens(doc.page_content) for doc in documents]
    if not tokenized or not query_terms:
        return [0.0] * len(documents)
    lengths = [len(tokens) for tokens in tokenized]
    avg_len = sum(lengths) / len(lengths) or 1.0
    frequencies = [Counter(tokens) for tokens in tokenized]
    df = {term: sum(term in counts for counts in frequencies) for term in query_terms}
    scores = []
    for counts, length in zip(frequencies, lengths):
        score = 0.0
        for term in query_terms:
            freq = counts[term]
            if freq:
                idf = max(0.0, __import__("math").log(1 + (len(documents) - df[term] + 0.5) / (df[term] + 0.5)))
                score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * length / avg_len))
        scores.append(score)
    return scores


def hybrid_search(query, k=4, allowed_levels=None, persist_directory=None, embedding_function=None, collection_name=None, candidate_multiplier=4, rrf_constant=60):
    """Retrieve dense candidates, score BM25 over the same filtered corpus, fuse ranks."""
    candidate_k = max(k, k * candidate_multiplier)
    store, semantic_hits = dense_search(query, k=candidate_k, allowed_levels=allowed_levels, persist_directory=persist_directory, embedding_function=embedding_function, collection_name=collection_name)
    if store is None or not semantic_hits:
        return store, []

    docs = [doc for doc, _ in semantic_hits]
    lexical_scores = _bm25_scores(query, docs)
    lexical_order = sorted(range(len(docs)), key=lambda i: lexical_scores[i], reverse=True)
    lexical_ranks = {index: rank for rank, index in enumerate(lexical_order, 1)}
    fused = []
    for semantic_rank, (doc, semantic_score) in enumerate(semantic_hits, 1):
        index = semantic_rank - 1
        score = 1 / (rrf_constant + semantic_rank) + 1 / (rrf_constant + lexical_ranks[index])
        fused.append((doc, score, semantic_score))
    fused.sort(key=lambda item: item[1], reverse=True)
    return store, [(doc, fused_score) for doc, fused_score, _ in fused[:k]]
