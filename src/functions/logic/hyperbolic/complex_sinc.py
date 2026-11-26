"""Certify the coefficients and the error sums of the complex cardinal sine in
`complex_sinc.rs` (`complex_sinc.md`).

The words are read from `tables/sinc.rs`.

1. SINC_LEADING: the double words of c_1 = -1/6, c_2 = 1/120, and
   c_3 = -1/5040; SINC_SERIES: the nearest binary64 values of c_4, ..., c_10,
   with c_k = (-1)^k/(2k + 1)!.
2. The disk |z|^2 <= W = 1 + 2^-51: the least real part (on the boundary
   circle, Re sinc being harmonic) and the least |J|, J = Im sinc z/(2ab);
   the error of `Series::disk` operation by operation for both multipliers,
   with the truncation after c_10 and the rounded coefficients.
3. Outside the disk: the terms |a| sin|a| cosh|b|, ... from the factors of
   `complex.md` and `sinh.md`, their sums, and the quotient by |z|^2,
   relative to the magnitude S of the terms; the rounding lemma of
   `minus_one.md` gives 0.5 ULP + 1.5 eta/u ULP(S).
4. The cold path: the same factors with `Wide` arithmetic and the
   approximations below 2^-500, from 1400, and in dropped sums.
5. Binary32: the disk series to c_8 in binary64 and the outer formula with
   the binary32 factors, narrowed.

Every quantity is a ball of python-flint `arb`, which rounds outward; each
rounding adds u times the bound on its operand magnitude plus the propagated
error (`Dekker`: once more for each product of a fused operation).

Run: .venv/bin/python -I complex_sinc.py
"""

import math
import re
from fractions import Fraction
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
SOURCE = (Path(__file__).parent.parent / "tables" / "hyperbolic" / "sinc.rs").read_text(encoding="utf-8")
# The disk |z|^2 <= W: RN(a^2) + RN(b^2) <= 1 bounds a^2 + b^2 by (1 + u)^2 / (1 - u).
W = (1 + U) ** 2 / (1 - U)


def words(name: str) -> list[int]:
    body = re.search(rf"const {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def exact(word: int) -> Fraction:
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    return sign * Fraction((1 << 52) | fraction) * Fraction(2) ** (field - 1075)


def nearest(word: int, target: Fraction) -> None:
    field = (word >> 52) & 0x7FF
    assert abs(exact(word) - target) < Fraction(2) ** (field - 1076), hex(word)


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def coefficient(k: int) -> Fraction:
    return Fraction((-1) ** k, math.factorial(2 * k + 1))


def tables() -> None:
    leading = words("SINC_LEADING")
    assert len(leading) == 6 and len(words("SINC_SERIES")) == 7
    for k in (1, 2, 3):
        high, low = leading[2 * k - 2 : 2 * k]
        nearest(high, coefficient(k))
        nearest(low, coefficient(k) - exact(high))
    for k, word in zip(range(4, 11), words("SINC_SERIES")):
        nearest(word, coefficient(k))
    print("SINC_LEADING, SINC_SERIES: nearest words of (-1)^k/(2k + 1)!")


class Q:
    """A computed quantity: bounds on the magnitude of its ideal value and on
    the distance of the computed value from it."""

    def __init__(self, magnitude, error=0) -> None:
        self.m = upper(magnitude)
        self.e = upper(error)


def rounded(magnitude: arb, error: arb) -> Q:
    return Q(magnitude, error + U * (magnitude + error))


def mul(a: Q, b: Q) -> Q:
    return rounded(a.m * b.m, a.e * b.m + a.m * b.e + a.e * b.e)


def add(a: Q, b: Q) -> Q:
    return rounded(a.m + b.m, a.e + b.e)


def fma(a: Q, b: Q, c: Q, dekker: bool) -> Q:
    error = a.e * b.m + a.m * b.e + a.e * b.e + c.e
    if dekker:
        error += U * (a.m + a.e) * (b.m + b.e)
    return rounded(a.m * b.m + c.m, error)


def disk_extremes() -> tuple[arb, arb]:
    """The least real part of sinc on |z| <= sqrt(W), on its boundary circle
    by the minimum principle, over 2000 cells of the quarter circle (the real
    part is even and conjugate symmetric); and a lower bound on |J|."""
    radius = arb(1).union(W.sqrt())
    least = arb(10)
    cells = 2000
    for j in range(cells):
        theta = (arb(j) / cells).union(arb(j + 1) / cells) * arb.pi() / 2
        z = acb(radius * theta.cos(), radius * theta.sin())
        least = min(least, arb((z.sin() / z).real.lower()))
    tail = sum(abs(arb(coefficient(k).numerator) / coefficient(k).denominator) * k * W ** (k - 1)
               for k in range(2, 30))
    smallest = arb(1) / 6 - tail
    assert least > arb("0.84") and smallest > arb("0.149")
    return least, smallest


def disk(dekker: bool, least: arb, smallest: arb) -> tuple[arb, arb]:
    """Relative errors of the real part and of J before their last roundings,
    for |z|^2 <= W, from the operations of `Series::disk`. Magnitudes use
    |Re w^k| <= |w|^k and |Im w^k/s| <= k|w|^(k-1)."""
    c = [abs(arb(coefficient(k).numerator) / coefficient(k).denominator) for k in range(31)]
    word = 2 ** -55  # a low coefficient word, relative to its high word
    # real exact (|real| <= W), rest = RN(e_r + RN(e_a - e_b)) within 3u^2 W and
    # at most 2.01u W; r = RN(real + rest).
    real = Q(W)
    rest = Q(arb("2.01") * U * W, 3 * U * U * W)
    r = Q(W * (1 + arb("2.01") * U), rest.e + U * W * (1 + 3 * U))
    # s + s_l = 2ab exactly; sigma + sigma_l = s^2 within 4u^2 W^2.
    sigma = Q(W * W, 4 * U * U * W * W)
    # Re w^2 = quartic + quartic_l within 30u^2 W^2 (the roundings of the low
    # terms, the error of rest through 2 real, and of sigma), |Re w^2| <= W^2.
    quartic = Q(W * W, 30 * U * U * W * W)
    # Im w^3/s = 3 Re w^2 + 2 s^2: exact high terms, low terms within
    # 3 x 30 + 2 x 4 + 12 u^2 W^2; |Im w^3/s| <= 3W^2.
    rise = Q(3 * W * W, 110 * U * U * W * W)
    along, across = Q(c[10], U * c[10]), Q(0)
    for k in range(9, 3, -1):
        along, across = (
            fma(r, along, fma(sigma, across, Q(c[k], U * c[k]), dekker), dekker),
            fma(r, across, along, dekker),
        )
    # Re w^3 = r(Re w^2 - 2 s^2), Re w^4, and Im w^4/s = 4 r Re w^2.
    inner = fma(Q(2), sigma, quartic, dekker)
    cube = Q(W ** 3, r.e * inner.m + r.m * inner.e + U * (W ** 3 + r.m * inner.e) + U * W ** 3)
    square = mul(r, r)
    four = mul(Q(4), mul(square, sigma))
    fourth = Q(W ** 4, fma(quartic, quartic, four, dekker).e)
    lift = Q(4 * W ** 3, mul(Q(4), mul(r, quartic)).e)
    tail = fma(Q(c[3]), cube, fma(fourth, along, mul(sigma, mul(lift, across)), dekker), dekker)
    chain = fma(Q(c[2] * word), quartic, tail, dekker)
    chain = fma(Q(c[2]), Q(30 * U * U * W * W), chain, dekker)
    chain = fma(Q(c[1] * word), real, chain, dekker)
    chain = fma(Q(c[1]), rest, chain, dekker)
    for bound in (U * c[2] * W * W, U * c[1] * W):
        chain = add(Q(bound), chain)
    total = 1 + c[1] * W + c[2] * W * W
    for bound in (U * total, U * total):
        chain = add(Q(bound), chain)
    # The double words of c_1, c_2 within 2^-106 of them, c_3 within u, and
    # the truncation after c_10.
    re_error = (chain.e + 2 ** -106 * (c[1] * W + c[2] * W * W) + U * c[3] * W ** 3
                + sum(c[k] * W ** k for k in range(11, 31)))
    # J = c_1 + 2 c_2 r + c_3 Im w^3/s + Im(w^4 V)/s with two Fast2Sums.
    tail_across = fma(fourth, across, mul(lift, along), dekker)
    chain = fma(Q(2 * c[2] * word), real, tail_across, dekker)
    chain = fma(Q(2 * c[2]), rest, chain, dekker)
    chain = fma(Q(c[3] * word), Q(rise.m), chain, dekker)
    chain = fma(Q(c[3]), Q(rise.e), chain, dekker)
    for bound in (U * c[3] * rise.m, U * 2 * c[2] * W, c[1] * word, U * c[1], U * c[1]):
        chain = add(Q(bound), chain)
    j_error = (chain.e + 2 ** -106 * (c[1] + 2 * c[2] * W + c[3] * rise.m)
               + sum(c[k] * k * W ** (k - 1) for k in range(11, 31)))
    # Im = RN(s (head + head_low)): two more roundings below 2u^2 |s J|.
    return upper(re_error / least), upper(j_error / smallest + 3 * U * U)


def outside(dekker: bool) -> arb:
    """eta of the outer formula: |N - N*| <= eta S |z|^2 before the division,
    and the division of `quotient.md`, relative to S."""
    trig = arb("0.00665") if dekker else arb("0.00535")
    low = arb("0.000703")
    lam = arb("0.000011")
    worst = arb(0)
    # `HyperbolicPair::binary64` (`sinh.md`): sinh and cosh per multiplier.
    pair = (arb("0.000128556"), arb("0.0000420018")) if dekker else (arb("0.000118700"), arb("0.0000382927"))
    for factor in pair:
        # `multiply`: RN(x y' + RN(x' RN(y + y') + e)) kept beside the exact
        # product, as in `complex_hyperbolic.py`.
        sum_word = lam * (1 + trig * U)
        inner = lam * (1 + trig * U) * (1 + U) + arb("1.0011") * U
        outer = arb("1.0011") * low + inner * (1 + U)
        roundings = sum_word + inner + outer
        if dekker:
            roundings += lam * (1 + trig * U) + arb("1.0011") * low
        worst = max(worst, upper(factor + trig + factor * trig * U + roundings))
    # `combine`: two rounded tails below (0.00072 + u) of each term, the rest
    # of the sum and its rounding, against the sum of the magnitudes.
    terms = worst * U + 4 * U * (arb("0.00072") + U) * U
    # Division (`quotient.md`): within 3.2u^2 for |z|^2 and 9u^2 for the step.
    return upper(terms + arb("12.2") * U * U)


def cold() -> arb:
    """eta of the cold path: the factors with `Dekker`; per component two
    products (3u^2 each), the sum of the terms (2u^2 of their magnitudes), the
    norm (two products and a sum, 8u^2), and the quotient (20u^2) in `Wide`
    (`scaled.md`); and the approximations (2^-1000 below 2^-500, 3e^-1400 and
    the squared cosh pair from 1400, 2^-899 in dropped sums)."""
    factor = outside(True)
    square = 2 * arb("0.0000420018") * U + 3 * U * U
    return upper(factor + square + 40 * U * U + arb(2) ** -899)


def binary32(dekker: bool) -> tuple[arb, arb]:
    """Relative error of the binary64 disk series to c_8, and eta of the
    outer formula with the binary32 factors, before the narrowing."""
    c = [abs(arb(coefficient(k).numerator) / coefficient(k).denominator) for k in range(31)]
    r = rounded(W, 0)
    sigma = rounded(W * W, 0)
    along, across = Q(c[8], U * c[8]), Q(0)
    for k in range(7, -1, -1):
        along, across = (
            fma(r, along, fma(sigma, across, Q(c[k], U * c[k]), dekker), dekker),
            fma(r, across, along, dekker),
        )
    least, smallest = disk_extremes()
    real = upper((along.e + sum(c[k] * W ** k for k in range(9, 31))) / least)
    j = upper((across.e + sum(c[k] * k * W ** (k - 1) for k in range(9, 31))) / smallest + U)
    # sin, cos within 2^-45.06, sinh, cosh within 2^-45.14, a product, the
    # fused sum, and the division.
    factors = (1 + arb(2) ** arb("-45.06")) * (1 + arb(2) ** arb("-45.14")) * (1 + U) ** 2 - 1
    return max(real, j), upper(factors * (1 + U) + 2 * U)


def main() -> None:
    tables()
    least, smallest = disk_extremes()
    print(f"disk: Re sinc >= {least.str(6, radius=False)}, |J| >= {smallest.str(6, radius=False)}")
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        real, j = disk(dekker, least, smallest)
        for name, delta in (("disk re", real), ("disk im", j)):
            excess = delta / U
            assert excess < arb(2) ** -7, (name, label, log2(excess))
            print(f"binary64 {name:>8} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-7")
        eta = outside(dekker)
        mixed = 3 * eta / (2 * U)
        assert mixed < arb(2) ** -6, (label, log2(mixed))
        print(f"binary64  outside {label:>6}: eta <= {(eta / U).str(5, radius=False)}u,"
              f" bound 0.5 ULP + 2^{log2(mixed)} ULP(S) < 0.5 ULP + 2^-6 ULP(S)")
    eta = cold()
    mixed = 3 * eta / (2 * U)
    assert mixed < arb(2) ** -6
    print(f"binary64     cold: eta <= {(eta / U).str(5, radius=False)}u, bound 0.5 ULP + 2^{log2(mixed)} ULP(S)")
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        series, eta = binary32(dekker)
        relative = series * 2 ** 24
        mixed = 3 * (eta + U) * (1 + U) * 2 ** 23
        assert relative < arb(2) ** -21 and mixed < arb(2) ** -19, (label, log2(relative), log2(mixed))
        print(f"binary32 {label:>6}: disk delta <= 2^{log2(series)}, 0.5 + 2^{log2(relative)};"
              f" outside 0.5 ULP + 2^{log2(mixed)} ULP(S)")


if __name__ == "__main__":
    main()
