"""Byte-level BPE -- your implementation goes here.

Spec (shared with naive_bpe.py, enforced by scripts/check_against_naive.py):
  * Tokens are `bytes` objects. A merge is a pair (left: bytes, right: bytes).
  * Text is split with `pretokenize`; merges never cross chunk boundaries.
  * Each step merges the most frequent adjacent pair; ties -> smallest pair
    (Python tuple comparison of the two bytes objects).
  * Stop after `num_merges`, or when the best pair occurs fewer than 2 times.
"""
import re

Merge = tuple[bytes, bytes]


def pretokenize(text: str) -> list[str]:
    """Given helper (not part of the exercise): split into word-ish chunks."""
    return re.findall(r" ?\S+|\s+", text)


def train(text: str, num_merges: int) -> list[tuple[Merge, int]]:
    """Return [((left, right), count), ...] in the order the merges were learned.

    Goal: be faster than naive_train -- don't recount every pair from scratch
    after every merge.
    """
    raise NotImplementedError


def encode(text: str, merges: list[Merge]) -> list[bytes]:
    """Split text into byte-level tokens by applying `merges` (rank = list index)."""
    raise NotImplementedError


def decode(tokens: list[bytes]) -> str:
    """Inverse of encode."""
    raise NotImplementedError
