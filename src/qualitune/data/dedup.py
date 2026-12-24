"""Exact and near-duplicate detection with MinHash and LSH banding."""

import re
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import xxhash

from qualitune.parallel import map_chunks

BANDS, ROWS, SHINGLE = 25, 5, 5  # at Jaccard 0.8 a pair is a candidate with p > 0.999
_MAX_ALL_PAIRS = 40
_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def shingles(text: str) -> npt.NDArray[np.uint64]:
    """Unique 32-bit hashes of word 5-grams (the whole text when it is shorter)."""
    w = words(text)
    grams = [" ".join(w[i : i + SHINGLE]) for i in range(max(1, len(w) - SHINGLE + 1))]
    return np.unique(np.array([xxhash.xxh32_intdigest(g.encode()) for g in grams], dtype=np.uint64))


def signatures(texts: Sequence[str], seed: int = 13) -> npt.NDArray[np.uint32]:
    rng = np.random.default_rng(seed)
    n = BANDS * ROWS
    a = rng.integers(1, 2**63, size=(n, 1), dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63, size=(n, 1), dtype=np.uint64)
    out = np.empty((len(texts), n), dtype=np.uint32)
    for i, text in enumerate(texts):
        out[i] = ((a * shingles(text)[None, :] + b) >> np.uint64(32)).min(axis=1)
    return out


def duplicate_clusters(texts: Sequence[str], threshold: float = 0.8) -> npt.NDArray[np.int64]:
    """Cluster id per text: the index of the earliest member, so order texts by date first."""
    if not texts:
        return np.empty(0, dtype=np.int64)
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        i, j = find(i), find(j)
        parent[max(i, j)] = min(i, j)

    exact: dict[str, int] = {}
    unique: list[int] = []
    for i, text in enumerate(texts):
        first = exact.setdefault(" ".join(words(text)), i)
        if first == i:
            unique.append(i)
        else:
            union(first, i)

    sig = np.concatenate(map_chunks(signatures, [texts[i] for i in unique]))
    for band in range(BANDS):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for k, row in enumerate(sig[:, band * ROWS : (band + 1) * ROWS]):
            buckets[row.tobytes()].append(k)
        for members in buckets.values():
            # Very large buckets are compared with their earliest member only.
            heads = members[:-1] if len(members) <= _MAX_ALL_PAIRS else members[:1]
            for pos, k in enumerate(heads):
                rest = np.array(members[pos + 1 :], dtype=np.int64)
                if rest.size == 0:
                    continue
                similar = (sig[rest] == sig[k]).mean(axis=1) >= threshold
                for other in rest[similar]:
                    union(unique[k], unique[int(other)])
    return np.array([find(i) for i in range(len(texts))], dtype=np.int64)
