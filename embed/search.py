"""Scoring a retrieval method, and the word-counting methods the learned embeddings are compared with.

Every method here gives a table of scores, one row per query and one column per passage; query k's right passage
is passage k. What is reported is where the right passage comes in the ranking.
"""

from __future__ import annotations

import collections

import numpy as np
from scipy import sparse


def places(scores):
    """For each query, how many passages score strictly higher than its own (0 means it came first)."""
    scores = np.asarray(scores)
    own = scores[np.arange(len(scores)), np.arange(len(scores))]
    return (scores > own[:, None]).sum(1)


def summary(place):
    place = np.asarray(place)
    return {"first": float((place == 0).mean()), "in_first_ten": float((place < 10).mean()), "mean_reciprocal_rank": float((1.0 / (place + 1)).mean()),
            "median_place": float(np.median(place) + 1)}


def dense_places(queries, passages, rows=1000):
    """Places by cosine similarity of vectors of length 1, a block of queries at a time."""
    out = []
    for start in range(0, len(queries), rows):
        table = queries[start:start + rows] @ passages.T
        own = table[np.arange(len(table)), start + np.arange(len(table))]
        out.append((table > own[:, None]).sum(1))
    return np.concatenate(out)


class Counts:
    """Word counts of the passages, and of the queries over the same words."""

    def __init__(self, passages):
        self.number = {}
        for tokens in passages:
            for token in tokens:
                self.number.setdefault(token, len(self.number))
        self.passages = self.matrix(passages)
        self.lengths = np.asarray(self.passages.sum(1)).ravel()
        seen_in = np.asarray((self.passages > 0).sum(0)).ravel()
        self.rarity = np.log(1 + (len(passages) - seen_in + 0.5) / (seen_in + 0.5))          # the usual BM25 weight of a word

    def matrix(self, texts):
        rows, cols, values = [], [], []
        for row, tokens in enumerate(texts):
            for token, count in collections.Counter(tokens).items():
                if token in self.number:
                    rows.append(row)
                    cols.append(self.number[token])
                    values.append(count)
        return sparse.csr_matrix((values, (rows, cols)), shape=(len(texts), len(self.number)), dtype=np.float32)

    def bm25(self, queries, k1=1.2, b=0.75, rows=1000):
        """BM25 scores (Robertson and Zaragoza, 2009): rare words count for more, repeats count for less and less,
        and long passages are not favoured for being long. Returns the table of scores in blocks of `rows` queries."""
        counts = self.passages.tocoo()
        length = 1 - b + b * self.lengths[counts.row] / self.lengths.mean()
        weight = self.rarity[counts.col] * counts.data * (k1 + 1) / (counts.data + k1 * length)
        weighted = sparse.csr_matrix((weight, (counts.row, counts.col)), shape=self.passages.shape, dtype=np.float32).T.tocsr()
        asked = (self.matrix(queries) > 0).astype(np.float32)
        return [np.asarray((asked[start:start + rows] @ weighted).todense()) for start in range(0, asked.shape[0], rows)]

    def tfidf(self, queries, rows=1000):
        """Cosine similarity of count vectors weighted by the rarity of each word."""
        def weighted(matrix):
            scaled = matrix.multiply(self.rarity[None, :]).tocsr()
            norm = np.sqrt(np.asarray(scaled.multiply(scaled).sum(1)).ravel())
            return sparse.diags(1.0 / np.maximum(norm, 1e-9)) @ scaled
        passages, asked = weighted(self.passages).T.tocsr(), weighted(self.matrix(queries))
        return [np.asarray((asked[start:start + rows] @ passages).todense()) for start in range(0, asked.shape[0], rows)]


def blocks_places(blocks):
    """Places from a table of scores that comes in blocks of rows."""
    out, start = [], 0
    for table in blocks:
        own = table[np.arange(len(table)), start + np.arange(len(table))]
        out.append((table > own[:, None]).sum(1))
        start += len(table)
    return np.concatenate(out)


def fused_places(blocks, queries, passages, weight=60.0):
    """Reciprocal rank fusion (Cormack et al., 2009) of a word-counting method and an embedding: each passage
    scores 1 / (weight + its rank) under each method, and the two are added."""
    out, start = [], 0
    for table in blocks:
        dense = queries[start:start + len(table)] @ passages.T
        ranks = [np.argsort(np.argsort(-scores, axis=1), axis=1) for scores in (table, dense)]
        fused = 1.0 / (weight + ranks[0] + 1) + 1.0 / (weight + ranks[1] + 1)
        own = fused[np.arange(len(table)), start + np.arange(len(table))]
        out.append((fused > own[:, None]).sum(1))
        start += len(table)
    return np.concatenate(out)
