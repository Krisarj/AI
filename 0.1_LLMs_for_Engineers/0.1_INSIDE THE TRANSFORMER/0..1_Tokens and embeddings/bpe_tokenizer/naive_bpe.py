"""Textbook BPE trainer: slow on purpose, kept simple so it's obviously correct.

After every merge it recounts every adjacent pair in the whole corpus.
This is the reference that scripts/check_against_naive.py compares you to.
"""
from collections import Counter

from bpe import pretokenize


def _merge_word(word: list[bytes], pair: tuple[bytes, bytes]) -> list[bytes]:
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def naive_train(text: str, num_merges: int):
    words = [[bytes([b]) for b in chunk.encode("utf-8")] for chunk in pretokenize(text)]
    merges = []
    for _ in range(num_merges):
        counts = Counter()
        for w in words:
            for pair in zip(w, w[1:]):
                counts[pair] += 1
        if not counts:
            break
        pair, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if count < 2:
            break
        merges.append((pair, count))
        words = [_merge_word(w, pair) for w in words]
    return merges
