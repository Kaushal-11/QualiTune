"""Chunked process-pool map for CPU-bound text work."""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

T = TypeVar("T")
WORKERS = 4


def map_chunks(
    fn: Callable[[Sequence[str]], T], items: Sequence[str], chunk: int = 10_000
) -> list[T]:
    """Apply `fn` to consecutive chunks, in order. Small inputs stay in this process."""
    chunks = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    if len(chunks) <= 1:
        return [fn(c) for c in chunks]
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(fn, chunks))
