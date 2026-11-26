"""Certify the integer binary64 square root of `root.rs` (`root.md`).

The words are read from `tables/root.rs`.

1. ROOT_RECIPROCALS: word i is the integer nearest 2^17/(sqrt(a) + sqrt(b))
   on its cell [a, b) of m in [1, 4).
2. The iteration: on each of 8 equal pieces of each cell, the deficit
   t = 1 - g of the exact Goldschmidt sequence g' = g(3 - g^2)/2 from
   g_0 = r_0 sqrt(m), and the perturbations alpha (of r sqrt(m)) and beta (of
   s/sqrt(m)) that the truncated high products add, as balls. Every reciprocal
   stays below the bound of its fixed-point format.
3. The estimate: 2^58 (s - sqrt(m)) lies in [-2, 1], so (S - 1) >> 6 is at
   most sqrt(N) and above sqrt(N) - 1.5, with N = m 2^104.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I root.py
"""

import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 200
HERE = Path(__file__).parent
SOURCE = (HERE.parent / "tables" / "shared" / "root.rs").read_text(encoding="utf-8")
PIECES = 8
# Truncation of a high product: floor(x) = x - theta, theta in [0, 1].
THETA = arb(0).union(arb(1))
TWO = arb(2)
# The left shifts after the two full steps. A value v with format f is held as
# the integer v 2^f: r_0 has format 64 and m format 62.
SHIFTS = (1, 0)
# Format of the estimate of sqrt(m), and the offset subtracted before >> 6.
FINAL = 58
OFFSET = 1


def words() -> list[int]:
    """The words of ROOT_RECIPROCALS, in order."""
    body = re.search(r"static WORDS: \[u16; 128\] = \[(.*?)\];", SOURCE, re.S)
    assert body is not None
    return [int(word, 16) for word in re.findall(r"0x([0-9a-f]+)", body.group(1))]


def cell(index: int) -> tuple[arb, arb]:
    """The cell [a, b) of m with table index `index`."""
    scale = 1 if index >> 6 else 2
    j = index & 63
    return arb(scale * (64 + j)) / 64, arb(scale * (65 + j)) / 64


def deficit(low: arb, high: arb) -> tuple[arb, arb]:
    """The range of t' = t^2 (3 - t)/2 = 1 - g' over t in [low, high], |t| < 2;
    it decreases below 0 and increases above."""
    values = [t * t * (3 - t) / 2 for t in (low, high)]
    upper = max(value.upper() for value in values)
    lower = arb(0) if low.lower() <= 0 <= high.upper() else min(value.lower() for value in values)
    return arb(lower), arb(upper)


def piece(r0: arb, a: arb, b: arb) -> tuple[arb, arb]:
    """2^58 (s - sqrt(m)) over m in [a, b], and the greatest reciprocal r of
    each step relative to its format bound."""
    root_a, root_b = a.sqrt(), b.sqrt()
    root = root_a.union(root_b)
    low, high = 1 - r0 * root_b, 1 - r0 * root_a
    # rho_0 = r_0 sqrt(m) exactly; s_0 = m r_0 - theta 2^-62.
    alpha = arb(0)
    beta = -THETA * TWO ** -62 / root
    fr, fs = 64, 62
    for step_idx, shift in enumerate(SHIFTS):
        fd = fs + fr - 64
        g = (1 - high).union(1 - low)
        # Step 0 forms d_0 = H(m, r_0^2) directly in parallel with s_0; later
        # steps form d = H(s, r).
        if step_idx == 0:
            delta = -THETA * TWO ** -fd
        else:
            delta = g * (alpha + beta) + alpha * beta - THETA * TWO ** -fd
        alpha, beta = (
            (alpha * (3 - g * g) - (g + alpha) * delta) / 2 - THETA * TWO ** -(fr + fd - 63) * root,
            (beta * (3 - g * g) - (g + beta) * delta) / 2 - THETA * TWO ** -(fs + fd - 63) / root,
        )
        low, high = deficit(low, high)
        fr, fs = fr + fd - 63 + shift, fs + fd - 63 + shift
        # r = rho/sqrt(m) < 2^(64 - fr), and s < 2^(64 - fs).
        assert ((1 - low + alpha) / root_a).upper() < TWO ** (64 - fr)
        assert ((1 - low + beta) * root_b).upper() < TWO ** (64 - fs)
    fd = fs + fr - 64
    assert fd == 60 and fs + fd - 63 == FINAL
    g = (1 - high).union(1 - low)
    delta = g * (alpha + beta) + alpha * beta - THETA * TWO ** -fd
    beta = (beta * (3 - g * g) - (g + beta) * delta) / 2 - THETA * TWO ** -FINAL / root
    low, high = deficit(low, high)
    # s/sqrt(m) = 1 - t + beta.
    return root * ((-high).union(-low) + beta) * TWO ** FINAL


def main() -> None:
    table = words()
    assert len(table) == 128
    error = None
    for index, word in enumerate(table):
        a, b = cell(index)
        nearest = TWO ** 17 / (a.sqrt() + b.sqrt())
        assert abs(nearest - word) < arb(1) / 2 and word < 1 << 16, index
        r0 = arb(word) / 65536
        for k in range(PIECES):
            step = (b - a) / PIECES
            bound = piece(r0, a + k * step, a + (k + 1) * step)
            error = bound if error is None else error.union(bound)
    # (S - 1) >> 6 <= sqrt(N) needs 2^58 (s - sqrt(m)) <= 1; sqrt(N) is below
    # the estimate plus 1.5 when 2^58 (sqrt(m) - s) + 1 < 2^5.
    assert error.upper() <= OFFSET
    assert -error.lower() + OFFSET < 32
    print(f"2^58 (s - sqrt(m)) in [{float(error.lower()):.4f}, {float(error.upper()):.4f}]")


if __name__ == "__main__":
    main()
