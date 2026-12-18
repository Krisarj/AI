"""Run from bpe_tokenizer/:  python scripts/check_against_naive.py"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bpe import train, encode, decode  # noqa: E402
from naive_bpe import naive_train  # noqa: E402

CORPUS = (ROOT / "data" / "corpus.txt").read_text(encoding="utf-8")
NUM_MERGES = 200
results = []


def check(name):
    def wrap(fn):
        try:
            fn()
            print(f"ok    {name}")
            results.append(True)
        except NotImplementedError:
            print(f"FAIL  {name}  (not implemented yet)")
            results.append(False)
        except AssertionError as e:
            print(f"FAIL  {name}\n      {e}")
            results.append(False)
        except Exception:
            print(f"FAIL  {name}  (crashed)")
            traceback.print_exc(limit=3)
            results.append(False)
    return wrap


@check("same merges as naive_train on corpus")
def _():
    mine, ref = train(CORPUS, NUM_MERGES), naive_train(CORPUS, NUM_MERGES)
    for i, (m, r) in enumerate(zip(mine, ref)):
        assert m == r, f"merge #{i}: yours {m!r}, naive {r!r}"
    assert len(mine) == len(ref), f"yours learned {len(mine)} merges, naive {len(ref)}"


@check("merge counts never increase")
def _():
    counts = [c for _, c in train(CORPUS, NUM_MERGES)]
    for i in range(1, len(counts)):
        assert counts[i] <= counts[i - 1], (
            f"merge #{i} has count {counts[i]} > previous {counts[i - 1]}")


@check("worked example: 'e s' then 'es t'")
def _():
    text = " ".join(["low"] * 5 + ["lower"] * 2 + ["newest"] * 6 + ["widest"] * 3)
    got = [p for p, _ in train(text, 2)]
    assert got == [(b"e", b"s"), (b"es", b"t")], f"got {got!r}"


ROUNDTRIP = {
    "ascii": "Hello, world! It's 3:45pm -- tabs\tand\nnewlines.",
    "emoji": "Ship it 🚀🔥 👩‍💻 ok?",
    "chinese": "我们正在学习分词器的工作原理。",
}
for label, s in ROUNDTRIP.items():
    @check(f"decode(encode(s)) == s  [{label}]")
    def _(s=s):
        merges = [p for p, _ in train(CORPUS, NUM_MERGES)]
        toks = encode(s, merges)
        assert all(isinstance(t, bytes) for t in toks), "encode must return list[bytes]"
        out = decode(toks)
        assert out == s, f"{s!r} came back as {out!r}"


@check("merges [(b,c),(a,b)]: 'abcab' -> a · bc · ab")
def _():
    got = encode("abcab", [(b"b", b"c"), (b"a", b"b")])
    assert got == [b"a", b"bc", b"ab"], f"got {' · '.join(t.decode() for t in got)}"


print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
