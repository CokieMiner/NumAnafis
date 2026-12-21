"""Generate the tables of `polygamma.rs` and certify them with the thresholds
and the error sums of `polygamma.md` and `polygamma_reflection.md` (digamma,
trigamma, and tetragamma: psi^(m) for m = 0, 1, 2).

The words are read from `tables/eulerian/polygamma.rs`, `polygamma.rs`, and
`polygamma_reflection.rs`; the helpers and the error model are those of
`gamma.py`, loaded by path.

1. The tables equal the generated rows. Row j of POLYGAMMA_DIGAMMA,
   POLYGAMMA_TRIGAMMA, and POLYGAMMA_TETRAGAMMA holds the interpolant of
   F_m(c + t) of degree 11 at the Chebyshev nodes of [-h, h], where the
   interval [2^e(1 + i/16), 2^e(1 + (i + 1)/16)) has j = 16(e + 1) + i,
   half-width h = 2^(e - 5), and middle c, for j = 0, ..., 79; a_0 and a_1
   are double words. F_0(x) = psi(x)/(x - x_0) with x_0 the positive zero of
   psi (bisection to the working precision, the signs at both ends checked),
   F_1 = psi', F_2 = psi''. POLYGAMMA_ZERO holds x_0 in three words,
   POLYGAMMA_SERIES the coefficients of the asymptotic series from 16, and
   POLYGAMMA_PI the double words of pi, pi^2, and pi^3.
2. The approximation errors. Each F_m is expanded at the middle of a row to
   TERMS terms (from the series of ln Gamma), with the Cauchy bound of the
   rest on a circle covered by complex balls, away from 0 and from x_0. The
   difference is bounded on PIECES pieces by its expansion at their middles,
   and the binary32 truncations the same way. The rest of the asymptotic
   series after SERIES terms is at most its first omitted term.
3. The thresholds and the error sums of the proofs, for both multipliers.

Every certified quantity is a ball of python-flint `arb`, which rounds
outward.

Run: .venv/bin/python -I polygamma.py            (certify)
     .venv/bin/python -I polygamma.py --write    (rewrite `tables/eulerian/polygamma.rs`)
"""

import contextlib
import importlib.util
import io
import math
import sys
from pathlib import Path

from flint import arb, arb_series, fmpq

HERE = Path(__file__).parent
TABLES = HERE.parent.parent / "tables" / "eulerian" / "polygamma.rs"
SPEC = importlib.util.spec_from_file_location("gamma", HERE.parent / "gamma" / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
G.ctx.cap = 40
U, U32, PI, LN2 = G.U, G.U32, G.PI, G.LN2
Q, add, mul, fma, pair = G.Q, G.add, G.mul, G.fma, G.pair
upper, lower, log2, value, nearest, expansion = G.upper, G.lower, G.log2, G.value, G.nearest, G.expansion
TERMS = G.TERMS
ROWS = 80
DEGREE = 11
SERIES = 9
SERIES_FULL = 14
NAMES = ("POLYGAMMA_DIGAMMA", "POLYGAMMA_TRIGAMMA", "POLYGAMMA_TETRAGAMMA")
HALF_TURNS = G.HALF_TURNS
NARROW_LOG = G.NARROW_LOG
NARROW_TRIG = arb(2) ** arb("-45.06")


def bernoulli(n: int) -> arb:
    b = fmpq.bernoulli(n)
    return arb(b.p) / arb(b.q)


def zero() -> arb:
    """The zero of psi in (1, 2)."""
    return G.bisect(lambda x: x.digamma(), arb(1), arb(2))


X0 = zero()


def polygamma(m: int, x):
    """psi^(m) of a real or complex ball."""
    if m == 0:
        return x.digamma()
    return (-1) ** (m + 1) * arb.fac_ui(m) * type(x).zeta(type(x)(m + 1), x)


def function(m: int, x):
    """F_m of a real or complex ball."""
    return polygamma(0, x) / (x - X0) if m == 0 else polygamma(m, x)


def taylor(m: int, c: arb, count: int) -> list[arb]:
    """The first `count` Taylor coefficients of F_m at c, from the series of
    ln Gamma (psi^(m)(c + t) is its derivative of order m + 1)."""
    logarithm = arb_series([c, 1], prec=count + m + 2).lgamma().coeffs()
    series = []
    for k in range(count + 1):
        factor = arb(1)
        for i in range(m + 1):
            factor *= k + m + 1 - i
        series.append(logarithm[k + m + 1] * factor)
    if m:
        return series[:count]
    quotient, d = [], c - X0
    for k in range(count):
        quotient.append((series[k] - (quotient[k - 1] if k else 0)) / d)
    return quotient


def coefficient(m: int, k: int) -> arb:
    """a_k of the asymptotic series of order m, k >= 1: psi = ln x - r/2 +
    sum a_k s^k, psi' = r(1 + r/2 + sum a_k s^k), psi'' = -r^2(1 + r +
    sum a_k s^k), r = 1/x, s = r^2."""
    b = bernoulli(2 * k)
    return -b / (2 * k) if m == 0 else b if m == 1 else (2 * k + 1) * b


def generate() -> dict[str, list[list[int]]]:
    tables = {}
    for m, name in enumerate(NAMES):
        rows = []
        for j in range(ROWS):
            c, h = G.row_interval(j)
            words = []
            for i, a in enumerate(G.interpolant(lambda t, c=c, m=m: function(m, c + t), -h, h, DEGREE)):
                words += expansion(a, 2 if i < 2 else 1)
            rows.append(words)
        tables[name] = rows
    tables["POLYGAMMA_ZERO"] = [expansion(X0, 3)]
    tables["POLYGAMMA_SERIES"] = [[nearest(coefficient(m, k)) for k in range(1, SERIES_FULL + 1)] for m in range(3)]
    tables["POLYGAMMA_PI"] = [expansion(PI ** (m + 1), 2) for m in range(3)]
    return tables


DOCS = {
    "POLYGAMMA_DIGAMMA": ["For the interval $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row",
                          "$16(e + 1) + i$ for $e = -1, \\dots, 3$: the interpolant of",
                          "$F_{0}(c + t)$, $F_{0}(x) = \\psi(x)/(x - x_{0})$, of degree 11 at the",
                          "Chebyshev nodes of $[-h, h]$, $c$ the middle and $h = 2^{e - 5}$:",
                          "$a_{0}$ and $a_{1}$ as double words, then $a_{2}, \\dots, a_{11}$."],
    "POLYGAMMA_TRIGAMMA": ["The rows of `POLYGAMMA_DIGAMMA` for $F_{1} = \\psi'$."],
    "POLYGAMMA_TETRAGAMMA": ["The rows of `POLYGAMMA_DIGAMMA` for $F_{2} = \\psi''$."],
    "POLYGAMMA_ZERO": ["The positive zero $x_{0}$ of $\\psi$ in three words."],
    "POLYGAMMA_SERIES": ["For $m = 0, 1, 2$, the coefficients $a_{1}, \\dots, a_{14}$ of the",
                         "asymptotic series of $\\psi^{(m)}$ in $s = x^{-2}$: $-B_{2k}/(2k)$, $B_{2k}$,",
                         "and $(2k + 1)B_{2k}$ (real kernels use the first 9)."],
    "POLYGAMMA_PI": ["$\\pi$, $\\pi^2$, and $\\pi^3$ as double words."],
}


def write() -> None:
    """Write `tables/eulerian/polygamma.rs` from the generated rows."""
    out = [
        "//! The tables of the polygamma kernels (`eulerian/polygamma.rs` and",
        "//! `polygamma_reflection.rs`), generated and certified by",
        "//! `eulerian/polygamma/polygamma.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
    ]
    for index, (name, values) in enumerate(generate().items()):
        if index:
            out.append("")
        out += [f"    /// {line}" for line in DOCS[name]]
        width = len(values[0])
        if len(values) == 1:
            out.append(f"    pub const {name}: [f64; {width}] = Self::f64_1d([")
            out += [f"        {G.hex_word(word)}," for word in values[0]]
            out.append("    ]);")
        elif len(values) <= 3:
            out.append("    #[rustfmt::skip]")
            out.append(f"    pub const {name}: [[f64; {width}]; {len(values)}] = Self::f64_2d([")
            out += ["        [" + ", ".join(G.hex_word(word) for word in row) + "]," for row in values]
            out.append("    ]);")
        else:
            out += [
                "    #[rustfmt::skip]",
                f"    pub const {name}: &[[f64; {width}]; {len(values)}] = {{",
                f"        static WORDS: [[f64; {width}]; {len(values)}] = Tables::f64_2d([",
            ]
            out += ["            [" + ", ".join(G.hex_word(word) for word in row) + "]," for row in values]
            out += ["        ]);", "        &WORDS", "    };"]
    out.append("}")
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tables/eulerian/polygamma.rs: {len(DOCS)} tables written")


ROW_ERRORS: list[list[tuple[arb, arb, arb]]] = [[], [], []]


def row_error(m: int, j: int, polynomial: list[arb]) -> tuple[arb, arb]:
    """max |p - F_m| over row j widened by 2^-40 h, and min |F_m| there."""
    c, h = G.row_interval(j)
    hw = h * (1 + arb(2) ** -40)
    series = taylor(m, c, TERMS)
    if m == 0:
        radius = next(c * f for f in (arb(1) / 2, arb(3) / 8, arb(5) / 8, arb(1) / 4)
                      if abs(abs(c - X0) - c * f) > c / 16)
    else:
        radius = c / 2
    q = hw / radius
    saved = G.ctx.prec
    G.ctx.prec = 32
    try:
        bound = G.circle(lambda z, m=m: function(m, z), c, radius, 256)
    finally:
        G.ctx.prec = saved
    rest = bound * q**TERMS / (1 - q)
    signed = [-s for s in series] if m == 2 else series
    return G.approximation(series, polynomial, -hw, hw, rest), G.least_value(signed, -hw, hw, rest)


def tables() -> None:
    generated = generate()
    for name, rows in generated.items():
        assert G.read(name) == rows, f"{name} differs from the generated rows: run --write"
    z0, z1, z2 = (value(w) for w in G.read("POLYGAMMA_ZERO")[0])
    assert abs(X0 - (z0 + z1 + z2)) < arb(2) ** -158 and abs(z2) <= U * abs(z1)
    for m, row in enumerate(G.read("POLYGAMMA_PI")):
        target = PI ** (m + 1)
        assert abs(target - (value(row[0]) + value(row[1]))) < arb(2) ** -105 * target
    for m, row in enumerate(G.read("POLYGAMMA_SERIES")):
        for k, word in enumerate(row, 1):
            c = coefficient(m, k)
            assert abs(c - value(word)) <= U * abs(c)
    for m, name in enumerate(NAMES):
        worst, worst32 = arb(0), arb(0)
        for j, row in enumerate(G.read(name)):
            error, least = row_error(m, j, G.coefficients(row, 2))
            error32, _ = row_error(m, j, [value(row[0]), value(row[2])] + [value(w) for w in row[4:12]])
            assert least > 0
            ROW_ERRORS[m].append((error, least, error32))
            worst = max(worst, upper(error / least))
            worst32 = max(worst32, upper(error32 / least))
        print(f"{name}: {ROWS} rows of degree {DEGREE}, relative <= 2^{log2(worst)}, binary32 degree 9 <= 2^{log2(worst32)}")
        assert worst < arb(2) ** -60 and worst32 < arb(2) ** -43


def thresholds() -> None:
    """Certify the domain split and exact-step invariants of `polygamma.md` and
    `polygamma_reflection.md`."""
    assert G.literal("ASYMPTOTIC", "16.0") == 16
    assert G.literal("NEGATIVE", "-0.25") == arb(-1) / 4
    assert G.constant("HALVES") == -arb(2) ** 51
    tiny = (G.constant("TINY"), G.constant("TINY_SQUARE"), G.constant("TINY_CUBE"))
    assert tiny == (arb(2) ** -995, arb(2) ** -484, arb(2) ** -323)
    large = (G.constant("LARGE"), G.constant("LARGE"), G.constant("LARGE_SQUARE"))
    assert large == (arb(2) ** 969, arb(2) ** 969, arb(2) ** 484)
    assert G.constant("VANISHING") == arb(2) ** 538
    assert G.constant("UP") == arb(2) ** 512 and G.constant("DOWN") == arb(2) ** -512
    assert G.constant("CUBE") == arb(2) ** -341
    # Below tiny[m]: |psi^(m)(1 + x)| / (m! / |x|^(m + 1)) < 2^-960.
    for m, t in enumerate(tiny):
        regular = upper(abs(polygamma(m, arb(1, t))))
        pole = arb.fac_ui(m) / t ** (m + 1)
        assert regular / pole < arb(2) ** -960
    # Overflow of cold tiny paths: |x| < 2^-512 => 1/x^2 > Omega; |x| < 2^-341 => 2/|x|^3 > Omega.
    assert arb(1) / (arb(2) ** -512) ** 2 > G.OMEGA
    assert arb(2) / (arb(2) ** -341) ** 3 > G.OMEGA
    # Above large[m]: omitted asymptotic terms are below 2^-968 of the leading term;
    # from VANISHING = 2^538, |psi''(x)| < 2^-1075 rounds to -0.
    assert (arb(1) / (2 * large[0])) / large[0].log() < arb(2) ** -968
    assert (arb(1) / (2 * large[1])) < arb(2) ** -968
    assert (arb(1) / large[2] + arb(1) / large[2] ** 2) < arb(2) ** -483
    assert abs(polygamma(2, arb(2) ** 538)) < arb(2) ** -1075
    # Sterbenz and grid distance around X0 on [1/2, 16) and s = 1 + x on [-1/4, 1/2).
    z0, z1, _ = (value(w) for w in G.read("POLYGAMMA_ZERO")[0])
    assert arb("0.75") >= z0 / 2 and arb("2.9") <= 2 * z0
    dist64 = G.nearest_point(X0, arb(1), arb(2), arb(2) ** -52)
    dist54 = G.nearest_point(X0, arb(1), arb(2), arb(2) ** -54)
    dist32 = G.nearest_point(X0, arb(1), arb(2), arb(2) ** -23)
    assert dist64 is not None and dist64 > arb(2) ** -54
    assert dist54 is not None and dist54 > arb(2) ** -56
    assert dist32 is not None and dist32 > arb(2) ** -27
    assert abs(z1) < arb(2) ** -53
    # Shifted [-1/4, 1/2): |pole(x)| > 1.5 |psi^(m)(1 + x)| pointwise, so Fast2Sum(pole, value) is exact.
    for m in range(3):
        for k in range(64):
            a = -arb(1) / 4 + arb(3) / 4 * k / 64
            b = -arb(1) / 4 + arb(3) / 4 * (k + 1) / 64
            x_max = max(abs(a), abs(b))
            min_pole = arb.fac_ui(m) / x_max ** (m + 1)
            max_reg = upper(abs(polygamma(m, 1 + arb((a + b) / 2, (b - a) / 2))))
            assert min_pole > arb("1.5") * max_reg
    # Trigamma reflection x < -1/4 (y = 1 - x > 5/4): pi^2 / sin^2(pi g) >= pi^2 > 8 psi'(5/4).
    assert PI * PI > 8 * polygamma(1, arb(5) / 4)
    print(f"thresholds: dist64(X0) >= 2^{log2(dist64)}, dist32(X0) >= 2^{log2(dist32)}, tiny/large/vanishing verified")


def row64(m: int, j: int, dekker: bool, sigma: arb) -> tuple[arb, arb, arb]:
    """`Polygamma::row` on row j of order m at |t| <= h, with |s_l| <= sigma:
    relative error of H + T against F_m(s + s_l), bound on |T|/|F_m|, and min |F_m|."""
    words = G.read(NAMES[m])[j]
    a = G.coefficients(words, 2)
    a0, a0_low, a1, a1_low = (abs(value(w)) for w in words[:4])
    k = [abs(value(w)) for w in words[4:]]
    _, h = G.row_interval(j)
    t = Q(h)
    square = mul(t, t)
    fourth = mul(square, square)
    series = fma(
        fourth,
        fma(fourth, pair(t, k[9], k[8], dekker),
            fma(square, pair(t, k[7], k[6], dekker), pair(t, k[5], k[4], dekker), dekker), dekker),
        fma(square, pair(t, k[3], k[2], dekker), pair(t, k[1], k[0], dekker), dekker),
        dekker,
    )
    product = a1 * h
    assert product < a0 / 4
    head = (a0 + product) * (1 + U)
    rest = add(Q(U * head), add(Q(U * product), Q(a0_low)))
    if sigma:
        slope = fma(Q(2 * k[0]), t, Q(a1), dekker)
        rest = fma(slope, Q(sigma), rest, dekker)
    low = fma(square, series, fma(Q(a1_low), t, rest, dekker), dekker)
    shift = sigma * (a1_low + sum(i * abs(a[i]) * h ** (i - 1) for i in range(3, len(a))))
    shift += sigma**2 * sum(arb(i * (i - 1)) / 2 * abs(a[i]) * (h + sigma) ** (i - 2) for i in range(2, len(a)))
    error, least, _ = ROW_ERRORS[m][j]
    return upper((error + low.e + shift) / least), upper((low.m + low.e) / least), least


def central64(m: int, dekker: bool) -> arb:
    """[1/2, 16): relative error of `Polygamma::value` before the final sum."""
    z0, z1, z2 = (value(w) for w in G.read("POLYGAMMA_ZERO")[0])
    rest_x0 = upper(abs(X0 - (z0 + z1 + z2)))
    dist64 = G.nearest_point(X0, arb(1), arb(2), arb(2) ** -52)
    worst = arb(0)
    for j in range(ROWS):
        relative, ratio_low, _ = row64(m, j, dekker, arb(0))
        if m > 0:
            # H + T rounded once: |T| <= ratio_low |H|, one addition adds U * ratio_low.
            worst = max(worst, upper(relative + U * ratio_low))
        else:
            c, h = G.row_interval(j)
            if abs(c - X0) <= h + arb("0.3"):
                # Sterbenz holds on [0.75, 2.9]: difference_error = 0, head_low = -z2,
                # |head_low| <= U |head|, factor_error = rest_x0 / dist64.
                factor_low = U
                factor_error = rest_x0 / dist64
            else:
                least_gap = lower(abs(arb(c, h) - X0))
                factor_low = (U * (c + h) + abs(z2)) / least_gap
                factor_error = (U * factor_low * least_gap + rest_x0) / least_gap
            worst = max(worst, G.assembly(relative, ratio_low, factor_low, factor_error, dekker))
    return worst


def value_with_low64(m: int, j: int, sigma: arb, dekker: bool) -> tuple[arb, arb, arb]:
    """Absolute error, |low| bound, and |value| upper bound of normalized
    `Polygamma::value` (`SUM = true`) on row j with |s_l| <= sigma."""
    c, h = G.row_interval(j)
    words = G.read(NAMES[m])[j]
    a = G.coefficients(words, 2)
    error, _, _ = ROW_ERRORS[m][j]
    assert sigma < h * arb(2) ** -40
    f_max = upper(sum(abs(a[i]) * (h + sigma) ** i for i in range(len(a))) + error)
    relative, ratio_low, _ = row64(m, j, dekker, sigma)
    assert ratio_low < arb(2) ** -5
    if m > 0:
        # Fast2Sum(ratio, ratio_low): exact sum, |low| <= U * (1 + ratio_low) * f_max.
        val_max = upper((1 + ratio_low) * f_max)
        return upper((relative + U * U) * f_max), upper(U * val_max), val_max
    z0, z1, z2 = (value(w) for w in G.read("POLYGAMMA_ZERO")[0])
    rest_x0 = upper(abs(X0 - (z0 + z1 + z2)))
    gap_max = upper(abs(c - X0) + h + sigma)
    if abs(c - X0) <= h + arb("0.3"):
        # Sterbenz holds on [0.75, 2.9], and s + s_l = 1 +- x lies on the 2^-54 grid,
        # at distance >= dist54 > 2^-56 from X0.
        dist54 = G.nearest_point(X0, arb(1), arb(2), arb(2) ** -54)
        factor_low = U + (U * (sigma + abs(z1)) + abs(z2)) / dist54
        factor_error = (U * factor_low * dist54 + rest_x0) / dist54
    else:
        least_gap = lower(abs(c - X0) - h - sigma)
        assert least_gap > 0
        factor_low = U + (U * (c + h) + U * (sigma + abs(z1)) + abs(z2)) / least_gap
        factor_error = (2 * U * factor_low * least_gap + rest_x0) / least_gap
    assert ratio_low + factor_low < arb(2) ** -5
    rel = G.assembly(relative, ratio_low, factor_low, factor_error, dekker)
    val_max = upper(gap_max * f_max * (1 + U))
    return upper((rel + U * U) * val_max), upper(U * val_max), val_max


def shifted64(m: int, dekker: bool) -> arb:
    """[-1/4, 1/2): relative error of `Polygamma::shifted` before the final rounding."""
    # Regular part psi^(m)(1 + x) on s = 1 + x in [3/4, 3/2] (rows 8..24).
    reg_err, reg_low = arb(0), arb(0)
    for j in range(8, 25):
        sigma = arb(2) ** (j // 16 - 54)
        e, l, _ = value_with_low64(m, j, sigma, dekker)
        reg_err, reg_low = max(reg_err, e), max(reg_low, l)
    # Pole term (-1)^(m+1) m! / x^(m+1): relative error of (pole, pole_low) and |pole_low|/|pole|.
    pole_rel = (arb("2.01") * U * U if m == 0 else arb("5.5") * U * U if m == 1 else arb("9.5") * U * U) * (2 if dekker else 1)
    pole_low_rel = (U if m == 0 else 2 * U if m == 1 else 3 * U) * (1 + 4 * U)
    # Check across 64 subintervals of [-1/4, -2^-20] and [2^-20, 1/2), plus |x| <= 2^-20.
    worst = arb(0)
    intervals = [(-arb(1) / 4 + (arb(1) / 4 - arb(1) / 64) * k / 32,
                  -arb(1) / 4 + (arb(1) / 4 - arb(1) / 64) * (k + 1) / 32) for k in range(32)]
    intervals += [(arb(1) / 64 + (arb(1) / 2 - arb(1) / 64) * k / 32,
                   arb(1) / 64 + (arb(1) / 2 - arb(1) / 64) * (k + 1) / 32) for k in range(32)]
    def exact_at(x: arb) -> arb:
        power = x if m == 0 else x * x if m == 1 else x * x * x
        return (-1) ** (m + 1) * arb.fac_ui(m) / power + polygamma(m, 1 + x)

    # Monotonicity and constant sign of psi^(m) on [-1/4, 0) and (0, 1/2]:
    # psi' > 0 on both, psi''(-1/4) > 0 and psi'' < 0 on (0, 1/2], psi''' > 0 on both.
    assert exact_at(-arb(1) / 4) > 0 and (exact_at(arb(1) / 2) > 0 if m == 1 else exact_at(arb(1) / 2) < 0)
    for a, b in intervals:
        ball = arb((a + b) / 2, (b - a) / 2)
        x_min = min(abs(a), abs(b))
        pole_max = arb.fac_ui(m) / x_min ** (m + 1)
        least = min(lower(abs(exact_at(a))), lower(abs(exact_at(b))))
        assert least > 0
        val_max = upper(abs(polygamma(m, 1 + ball)))
        # Fast2Sum(pole, value): sum = pole + value, tail = ((pole - sum) + value) + (pole_low + value_low)
        sum_err = U * (pole_low_rel * pole_max + reg_low) + U * (U * (pole_max + val_max) + pole_low_rel * pole_max + reg_low)
        total_err = pole_rel * pole_max + reg_err + sum_err
        worst = max(worst, upper(total_err / least))
    # Tiny |x| <= 1/64: |pole| >= 64^(m+1) m! >> |value|, relative error dominated by pole_rel + 2 U * pole_low_rel.
    worst = max(worst, upper(pole_rel + 3 * U * pole_low_rel + (reg_err + U * reg_low) / (arb.fac_ui(m) * 64 ** (m + 1) - 12)))
    return worst


def asymptotic64(m: int, a: arb, dekker: bool, summed: bool) -> tuple[arb, arb]:
    """`Polygamma::asymptotic` for x >= a >= 16: relative error and |low|/|high|."""
    inv = Q(1 / a, arb("2.01") * U / a)
    inv_pair_rel = arb("9.1") * U * U * (2 if dekker else 1)
    sq = mul(inv, inv)
    fourth = mul(sq, sq)
    eighth = mul(fourth, fourth)
    c = [abs(value(w)) for w in G.read("POLYGAMMA_SERIES")[m]]
    series = fma(
        mul(eighth, eighth),
        Q(c[8]),
        fma(eighth, fma(fourth, pair(sq, c[7], c[6], dekker), pair(sq, c[5], c[4], dekker), dekker),
            fma(fourth, pair(sq, c[3], c[2], dekker), pair(sq, c[1], c[0], dekker), dekker), dekker),
        dekker,
    )
    coeff_err = sum(abs(coefficient(m, k) - value(G.read("POLYGAMMA_SERIES")[m][k - 1])) * a ** (-2 * k) for k in range(1, SERIES + 1))
    trunc_err = abs(coefficient(m, SERIES + 1)) * a ** (-2 * (SERIES + 1))
    poly_val = fma(sq, series, Q(arb("0.5" if m < 2 else "1.0") * U / a), dekker)
    poly_err = poly_val.e + coeff_err + trunc_err + inv_pair_rel / (2 * a)
    if m == 0:
        log_rel = G.EXTENDED_SUM[dekker] if summed else G.EXTENDED[dekker]
        lnx = a.log()
        least = lower(polygamma(0, a))
        # high = logarithm - half (Fast2Sum), low = ((logarithm - high) - half) + (logarithm_low + sq*series - 0.5*inv_low)
        low_mag = U * lnx + poly_val.m
        err = log_rel * lnx + poly_err + 3 * U * low_mag
        return upper(err / least), upper(low_mag / least)
    if m == 1:
        # head = 1 + 0.5*inv (Fast2Sum), product = two_product(inv, head)
        head_low = U * (1 + 1 / (2 * a)) + poly_val.m
        head_err = poly_err + 2 * U * head_low
        rel = G.assembly(head_err, head_low, U, inv_pair_rel, dekker)
        return rel, upper(head_low + 2 * U)
    # m == 2: power = two_product(inv, inv), head = 1 + inv, product = two_product(power, head)
    head_low = U * (1 + 1 / a) + poly_val.m
    head_err = poly_err + 2 * U * head_low
    power_err = 2 * inv_pair_rel + 3 * U * U * (2 if dekker else 1)
    rel = G.assembly(head_err, head_low, 3 * U, power_err, dekker)
    return rel, upper(head_low + 4 * U)


def reflection64(m: int, dekker: bool) -> arb:
    """x < -1/4: error of `Polygamma::reflection` before the last rounding,
    relative for m = 1 and relative to S = |psi^(m)(1 - x)| + |T_m(g)| for m = 0, 2."""
    # Use the magnitude of psi^(m)(1 - x), except near the digamma zero where
    # the sum of the reflected magnitudes supplies a positive lower bound.
    val_rel = asymptotic64(m, arb(16), dekker, True)[0]
    val_low_rel = asymptotic64(m, arb(16), dekker, True)[1]
    for j in range(20, ROWS):
        sigma = arb(2) ** (j // 16 - 54)
        e, l, vmax = value_with_low64(m, j, sigma, dekker)
        c, h = G.row_interval(j)
        if m == 0 and abs(c - X0) <= h + arb("0.05"):
            # Near y = X0, S(1 - y) = |psi(y)| + |pi cos(pi y)/sin(pi y)| > 0.02 on [1.375, 1.5625].
            def s_piece(k: int) -> arb:
                yb = arb(c - h + 2 * h * (2 * k + 1) / 128, h / 64)
                return lower(abs(polygamma(0, yb)) + PI * abs(yb.cos_pi() / yb.sin_pi()))

            s_min = min(s_piece(k) for k in range(64))
            assert s_min > arb("0.02"), f"j={j}, s_min={s_min}"
            val_rel = max(val_rel, upper(e / s_min))
            val_low_rel = max(val_low_rel, upper(l / s_min))
        else:
            # psi^(m) is monotone and nonzero on [c - h, c + h] away from X0.
            least = min(lower(abs(polygamma(m, c - h))), lower(abs(polygamma(m, c + h))))
            assert least > 0
            val_rel = max(val_rel, upper(e / least))
            val_low_rel = max(val_low_rel, upper(l / least))
    # Reflected trig term T_m(g): Angle::half_turns gives sin, cos within HALF_TURNS[dekker] * U,
    # |cos_low| <= 0.000703 |cos|, sine renormalized so |sine_low| <= U |sine|.
    trig = HALF_TURNS[dekker] * U
    pi_err = arb(2) ** -105
    cos_low = arb("0.000703")
    if m == 0:
        num_err = trig + pi_err + U * (cos_low + 2 * U) * (2 if dekker else 1)
        den_err = trig + U * U
    elif m == 1:
        num_err = pi_err
        den_err = 2 * trig + 4 * U * U * (2 if dekker else 1)
    else:
        num_err = trig + pi_err + U * (cos_low + 2 * U) * (2 if dekker else 1)
        den_err = 3 * trig + 8 * U * U * (2 if dekker else 1)
    # Quotient with exact remainder: adds 6 u^2 (8 u^2 Dekker), |estimate_low| <= 2 u |estimate|.
    quot_rel = upper((1 + num_err) / (1 - den_err) - 1 + (8 if dekker else 6) * U * U)
    # TwoSum of value and -estimate + low words:
    comb_err = max(val_rel, quot_rel) + 2 * U * (val_low_rel + 2 * U)
    if m == 1:
        # Non-cancelling: psi'(x) = T_1 - psi'(y) >= (1 - psi'(5/4)/pi^2) (T_1 + psi'(y)) > 0.80 (T_1 + psi'(y)).
        ratio_min = lower((PI * PI - polygamma(1, arb(5) / 4)) / (PI * PI + polygamma(1, arb(5) / 4)))
        return upper(comb_err / ratio_min)
    return upper(comb_err)


def binary32() -> dict[int, tuple[arb, arb]]:
    """Worst binary64 error of `Binary32Polygamma` across both multipliers:
    (above -1/4, full domain with reflection)."""
    out = {}
    dist32 = G.nearest_point(X0, arb(1), arb(2), arb(2) ** -23)
    z0, z1, z2 = (value(w) for w in G.read("POLYGAMMA_ZERO")[0])
    for m in range(3):
        pos_worst, full_worst = arb(0), arb(0)
        for dekker in (False, True):
            # [1/2, 16): Estrin degree 9 in single words.
            central = arb(0)
            for j, row in enumerate(G.read(NAMES[m])):
                _, h = G.row_interval(j)
                _, least, error32 = ROW_ERRORS[m][j]
                a = [abs(value(row[i])) for i in (0, 2, 4, 5, 6, 7, 8, 9, 10, 11)]
                t = Q(h)
                sq = mul(t, t)
                fourth = mul(sq, sq)
                est = fma(fourth, fma(fourth, pair(t, a[9], a[8], dekker),
                                      fma(sq, pair(t, a[7], a[6], dekker), pair(t, a[5], a[4], dekker), dekker), dekker),
                          fma(sq, pair(t, a[3], a[2], dekker), pair(t, a[1], a[0], dekker), dekker), dekker)
                rel = (error32 + est.e) / least
                if m == 0:
                    c, _ = G.row_interval(j)
                    if abs(c - X0) <= h + arb("0.3"):
                        rel += (abs(z2) + arb(2) ** -158) / dist32 + U
                    else:
                        gap = lower(abs(arb(c, h) - X0))
                        rel += (2 * U * (c + h) + abs(z2) + arb(2) ** -158) / gap + U
                central = max(central, upper(rel))
            # Shifted [-1/4, 1/2): pole + value32(1 + wide), 1 + wide exact for |wide| >= 2^-52.
            shifted = upper(central * 3 + 4 * U)
            # Asymptotic >= 16 to degree 4 (`w1..w4`), with NARROW_LOG for m = 0.
            trunc32 = abs(coefficient(m, 5)) * arb(16) ** -10
            asym = upper(trunc32 + 12 * U + (NARROW_LOG * arb(16).log() / lower(polygamma(0, arb(16))) if m == 0 else 0))
            pos = max(central, shifted, asym)
            pos_worst = max(pos_worst, pos)
            # Reflection x < -1/4: 1 - wide exact for wide > -2^23, sine_cosine_binary32 within NARROW_TRIG.
            trig_rel = (m + 2) * NARROW_TRIG + 6 * U
            comb32 = max(central, asym, trig_rel) + U
            if m == 1:
                ratio_min = lower((PI * PI - polygamma(1, arb(5) / 4)) / (PI * PI + polygamma(1, arb(5) / 4)))
                comb32 = comb32 / ratio_min
            full_worst = max(full_worst, pos, upper(comb32))
        out[m] = (pos_worst, full_worst)
    return out


def main() -> None:
    if "--write" in sys.argv:
        write()
        return
    G.SOURCE = TABLES.read_text(encoding="utf-8") + "".join(
        (HERE / name).read_text(encoding="utf-8") for name in ("polygamma.rs", "polygamma_reflection.rs"))
    with contextlib.redirect_stdout(io.StringIO()):
        G.extended_errors()
    tables()
    thresholds()
    wide_pos = {0: arb(0), 1: arb(0), 2: arb(0)}
    wide_worst = {0: arb(0), 1: arb(0), 2: arb(0)}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        parts = []
        for m in range(3):
            c_err = central64(m, dekker)
            s_err = shifted64(m, dekker)
            a_err = asymptotic64(m, arb(16), dekker, False)[0]
            r_err = reflection64(m, dekker)
            wide_pos[m] = max(wide_pos[m], c_err, s_err, a_err)
            wide_worst[m] = max(wide_worst[m], c_err, s_err, a_err, r_err)
            parts.append(f"m={m}: central 2^{log2(c_err)}, shifted 2^{log2(s_err)}, asym 2^{log2(a_err)}, refl 2^{log2(r_err)}")
        print(f"binary64 {label}: " + "; ".join(parts))
    narrow = binary32()
    for m in range(3):
        limit64 = arb(2) ** (-5 if m < 2 else -4)
        assert wide_worst[m] / U < limit64
        assert narrow[m][1] / U32 < arb(2) ** -15
        if m != 1:
            # Fast reflection gate |V - Q| > 0.5 max(|V|, |Q|) gives S / |V - Q| < 3.01.
            assert arb("3.01") * wide_worst[m] / U < arb(2) ** (-3 if m == 0 else -2)
            assert arb("3.01") * narrow[m][1] / U32 < arb(2) ** (-17 if m == 0 else -14)
        if m == 0:
            # Tier-2 `digamma_cancelled`: `sine_cosine_double` (<= 2^-72) gives
            # |Q_err| <= 2^-71 |Q|. For y < 2, `Self::value` (<= 2^-60.26) with gate 1/8
            # (S / |V - Q| < 15.01) keeps error < 2^-3 u. For y >= 2, double-word
            # shift + `Reduction::extended_sum` (<= 2^-68.7) + `GAMMA_STIRLING[0..2]`
            # + `POLYGAMMA_SERIES[0][1..13]` (tail <= |a_14|/16^28 < 2^-85) has
            # |V_err| <= (2^-68.7 * ln(16) + 2^-75) / psi(2) < 2^-64.4; with gate 2^-7
            # (S / |V - Q| < 255.01), error < 2^-3 u.
            t2_small = arb("15.01") * (wide_pos[0] + arb(2) ** -71) / U
            t2_val_err = (arb(2) ** arb("-68.7") * arb(16).log() + arb(2) ** -75) / lower(polygamma(0, arb(2)))
            t2_large = arb("255.01") * (t2_val_err + arb(2) ** -71) / U
            assert t2_small < arb(2) ** -3 and t2_large < arb(2) ** -3
        pos32, full32 = narrow[m]
        print(
            f"order {m}: x >= -1/4 binary64 <= 0.5 + 2^{log2(wide_pos[m] / U)} ULP, "
            f"binary32 <= 0.5 + 2^{log2(pos32 / U32)} ULP (2^{log2(pos32)}); "
            f"full binary64 <= 0.5 + 2^{log2(wide_worst[m] / U)} ULP, "
            f"binary32 <= 0.5 + 2^{log2(full32 / U32)} ULP (2^{log2(full32)})"
        )
    certify_digamma_roots()


def has_mod_hit(a: int, b: int, m: int, w: int, n: int) -> bool:
    """Exact decision procedure: True iff some j in [0, n) satisfies (a + b*j) % m <= w."""
    while True:
        a %= m
        if a <= w:
            return True
        if n <= 1 or b == 0:
            return False
        if b <= w:
            return a + b * (n - 1) >= m
        k_max = (a + b * (n - 1)) // m
        if k_max == 0:
            return False
        a = (a - m) % b
        b, m, n = (-m) % b, b, k_max


def certify_digamma_roots() -> None:
    """Certify |psi(x)| > 2^-60 S_0(x) over all binary64 x < -1/4 off the poles."""
    saved_prec = G.ctx.prec
    try:
        G.ctx.prec = 160
        pi160 = arb.pi()
        G.ctx.prec = 96
        pi96 = arb.pi()
        floor = arb(2) ** -60
        m_mod = 1 << 64

        # For x <= -2^48 off integers and half-integers, |g| >= 1/16, so |pi cot(pi g)| < psi(1 - x) / 2.
        assert (arb(2) ** 48 + 1).digamma() > 2 * pi96 / (pi96 / 16).tan()

        def derivs(y: arb) -> tuple[arb, arb, arb]:
            inv = 1 / y
            inv2 = inv * inv
            inv3 = inv2 * inv
            inv4 = inv2 * inv2
            inv5 = inv4 * inv
            inv6 = inv4 * inv2
            inv7 = inv6 * inv
            inv8 = inv4 * inv4
            return (
                y.log() - inv / 2 - inv2 / 12 + inv4 / 120 - inv6 / 252 + arb(0, inv8 / 240),
                inv + inv2 / 2 + inv3 / 6 - inv5 / 30 + arb(0, inv7 / 42),
                -inv2 - inv3 - inv4 / 2 + arb(0, inv6 / 6),
            )

        def floor_int(val: arb) -> int:
            return int(val.mid().floor().unique_fmpz())

        def g_star(mv: arb) -> arb:
            g = (pi96 / (mv + 2).log()).atan() / pi96
            for _ in range(3):
                p, p1, _ = derivs(mv + 2 - g)
                s, c = (g * pi96).sin_cos()
                g = g - (p - pi96 * c / s) / ((pi96 / s) ** 2 - p1)
            eps = arb(2) ** -72
            gm = arb(g.mid())
            pl, _, _ = derivs(mv + 2 - (gm - eps))
            ph, _, _ = derivs(mv + 2 - (gm + eps))
            sl, cl = ((gm - eps) * pi96).sin_cos()
            sh, ch = ((gm + eps) * pi96).sin_cos()
            assert pl - pi96 * cl / sl < 0 and ph - pi96 * ch / sh > 0
            return arb(gm, eps)

        def y_star(gv: arb) -> arb:
            s, c = (gv * pi96).sin_cos()
            target = pi96 * c / s
            y = target.exp() + arb("0.5")
            for _ in range(3):
                p, p1, _ = derivs(y)
                y = y - (p - target) / p1
            eps = arb(2) ** -72 * y
            ym = arb(y.mid())
            assert derivs(ym - eps)[0] < target and derivs(ym + eps)[0] > target
            return arb(ym, eps)

        def check_point(x: float) -> None:
            g = x - round(x)
            y = arb(1) - arb(x)
            if y > 512:
                pos, _, _ = derivs(y)
                s, c = (arb(g) * pi96).sin_cos()
                cot = pi96 * c / s
                ratio = abs(pos - cot) / (abs(pos) + abs(cot))
                if ratio > floor:
                    return
            G.ctx.prec = 160
            try:
                pos = (arb(1) - arb(x)).digamma()
                s, c = (arb(g) * pi160).sin_cos()
                cot = pi160 * c / s
                ratio = abs(pos - cot) / (abs(pos) + abs(cot))
                assert ratio > floor, (x, ratio)
            finally:
                G.ctx.prec = 96

        # Intervals (-m - 1, -m - 1/2) for 0 <= m < 512.
        assert arb("1.5").digamma() > arb("0.03")
        assert abs(arb("1.25").digamma()) + pi96 < 4
        for m in range(512):
            lo, hi = -m - 1.0, -m - 0.5
            while math.nextafter(lo, hi) < hi:
                mid = (lo + hi) * 0.5
                residual = arb(mid).digamma()
                if residual < 0:
                    lo = mid
                else:
                    assert residual > 0, (m, mid)
                    hi = mid
            bound = 3 * arb(m + 2).digamma() * floor
            assert arb(lo).digamma() < -bound, (m, lo)
            assert arb(hi).digamma() > bound, (m, hi)

        # Binades k = 9..=21: midpoint linear Taylor enclosure of g*(m)/delta_k + Euclidean mod-hit.
        def scan_m(m0: int, length: int, delta_val: float, delta_a: arb, tau_a: arb) -> None:
            if length <= 2:
                for m in range(m0, m0 + length):
                    u_val = g_star(arb(m)) / delta_a
                    p_lo = int(u_val.lower().floor().unique_fmpz())
                    p_hi = int(u_val.upper().ceil().unique_fmpz())
                    for p in range(p_lo, p_hi + 1):
                        check_point(-float(m + 1) + p * delta_val)
                return
            half = arb(length - 1) / 2
            mc = arb(m0) + half
            gc = g_star(mc)
            _, psi1_c, _ = derivs(mc + 2 - gc)
            sc, _ = (gc * pi96).sin_cos()
            g1 = -psi1_c / ((pi96 / sc) ** 2 - psi1_c)
            m_ball = arb(mc, half)
            g_lo = (pi96 / arb(m0 + length + 1).log()).atan() / pi96
            g_hi = (pi96 / (arb(m0) + arb("0.5")).log()).atan() / pi96
            g_ball = arb((g_lo.lower() + g_hi.upper()) / 2, (g_hi.upper() - g_lo.lower()) / 2)
            _, psi1_b, psi2_b = derivs(m_ball + 2 - g_ball)
            sb, cb = (g_ball * pi96).sin_cos()
            db = (pi96 / sb) ** 2 - psi1_b
            gp_b = -psi1_b / db
            g2_b = (-psi2_b * (1 - gp_b) ** 2 + 2 * pi96**3 * cb / (sb**3) * gp_b**2) / db
            u1 = g1 / delta_a
            u0 = (gc - half * g1) / delta_a
            err = arb("0.5") * upper(abs(g2_b)) / delta_a * (half * half) + arb(u0.rad()) + arb(u1.rad()) * (length - 1)
            tol = tau_a + err + arb(length + 2) / m_mod
            if tol >= arb("0.25"):
                mid = length // 2
                scan_m(m0, mid, delta_val, delta_a, tau_a)
                scan_m(m0 + mid, length - mid, delta_val, delta_a, tau_a)
                return
            a_int = floor_int((u0.mid() - u0.mid().floor()) * m_mod) % m_mod
            b_int = floor_int((u1.mid() - u1.mid().floor()) * m_mod) % m_mod
            w_int = int((tol * m_mod).upper().ceil().unique_fmpz())
            if has_mod_hit((a_int + w_int) % m_mod, b_int, m_mod, 2 * w_int, length):
                mid = length // 2
                scan_m(m0, mid, delta_val, delta_a, tau_a)
                scan_m(m0 + mid, length - mid, delta_val, delta_a, tau_a)

        for k in range(9, 22):
            delta_val = math.ldexp(1.0, k - 52)
            delta_a = arb(2) ** (k - 52)
            psi_lo = (arb(2) ** k + 1).digamma()
            psi_hi = (arb(2) ** (k + 1) + 2).digamma()
            tau_a = (arb("2.01") * floor * psi_hi) / ((1 - 4 * floor) * psi_lo * psi_lo * delta_a)
            u2_est = math.ldexp(1.0, 52 - 3 * k) / ((k * 0.693) ** 2)
            step = max(1, min(2048, int((0.5 / max(u2_est, 1e-30)) ** (1.0 / 3.0))))
            m, m_end = 1 << k, 1 << (k + 1)
            while m < m_end:
                cur = min(step, m_end - m)
                scan_m(m, cur, delta_val, delta_a, tau_a)
                m += cur

        # Binades k = 22..=47: midpoint linear Taylor enclosure of m*(p*delta_k) + Euclidean mod-hit.
        def scan_g(k: int, p0: int, length: int, delta_val: float, delta_a: arb, tau_m: arb) -> None:
            if length <= 2:
                for p in range(p0, p0 + length):
                    g = p * delta_val
                    ga = arb(p) * delta_a
                    mv = y_star(ga) + ga - 2
                    m_lo = int(mv.lower().floor().unique_fmpz())
                    m_hi = int(mv.upper().ceil().unique_fmpz())
                    for m in range(m_lo, m_hi + 1):
                        if (1 << k) <= m < (1 << (k + 1)):
                            check_point(-float(m + 1) + g)
                return
            half = arb(length - 1) / 2
            gc = (arb(p0) + half) * delta_a
            yc = y_star(gc)
            mc = yc + gc - 2
            _, psi1_c, _ = derivs(yc)
            sc, _ = (gc * pi96).sin_cos()
            m1 = (1 - (pi96 / sc) ** 2 / psi1_c) * delta_a
            sl, cl = (arb(p0) * delta_a * pi96).sin_cos()
            sh, ch = (arb(p0 + length - 1) * delta_a * pi96).sin_cos()
            y_hi = (pi96 * cl / sl).exp() + 1
            y_lo = (pi96 * ch / sh).exp()
            y_ball = arb((y_lo.lower() + y_hi.upper()) / 2, (y_hi.upper() - y_lo.lower()) / 2)
            g_ball = arb(gc, half * delta_a)
            _, psi1_b, psi2_b = derivs(y_ball)
            sb, cb = (g_ball * pi96).sin_cos()
            cp_b = -(pi96 / sb) ** 2
            cpp_b = 2 * pi96**3 * cb / (sb**3)
            m2_b = (cpp_b - psi2_b * (cp_b / psi1_b) ** 2) / psi1_b * (delta_a * delta_a)
            m0 = mc - half * m1
            err = arb("0.5") * upper(abs(m2_b)) * (half * half) + arb(m0.rad()) + arb(m1.rad()) * (length - 1)
            tol = tau_m + err + arb(length + 2) / m_mod
            if tol >= arb("0.25"):
                mid = length // 2
                scan_g(k, p0, mid, delta_val, delta_a, tau_m)
                scan_g(k, p0 + mid, length - mid, delta_val, delta_a, tau_m)
                return
            a_int = floor_int((m0.mid() - m0.mid().floor()) * m_mod) % m_mod
            b_int = floor_int((m1.mid() - m1.mid().floor()) * m_mod) % m_mod
            w_int = int((tol * m_mod).upper().ceil().unique_fmpz())
            if has_mod_hit((a_int + w_int) % m_mod, b_int, m_mod, 2 * w_int, length):
                mid = length // 2
                scan_g(k, p0, mid, delta_val, delta_a, tau_m)
                scan_g(k, p0 + mid, length - mid, delta_val, delta_a, tau_m)

        for k in range(22, 48):
            delta_val = math.ldexp(1.0, k - 52)
            delta_a = arb(2) ** (k - 52)
            psi_lo_e = (arb(2) ** k + 1).digamma()
            psi_hi_e = (arb(2) ** (k + 1) + 2).digamma()
            psi_lo = psi_lo_e * (1 - floor) / (1 + floor)
            psi_hi = psi_hi_e * (1 + floor) / (1 - floor)
            g_min = (pi96 / psi_hi).atan() / pi96
            g_max = (pi96 / psi_lo).atan() / pi96
            p_min = max(1, int((g_min / delta_a).lower().floor().unique_fmpz()))
            p_max = min((1 << (51 - k)) - 1, int((g_max / delta_a).upper().ceil().unique_fmpz()))
            if p_min > p_max:
                continue
            tau_m = arb("2.01") * floor * psi_hi_e * (psi_hi.exp() + 2)
            m2_est = ((k * 0.693) ** 4) * math.ldexp(1.0, 3 * k - 104)
            step = max(1, min(2048, int((0.5 / max(m2_est, 1e-30)) ** (1.0 / 3.0))))
            p = p_min
            while p <= p_max:
                cur = min(step, p_max - p + 1)
                scan_g(k, p, cur, delta_val, delta_a, tau_m)
                p += cur

        print("digamma global root separation: |psi|/S_0 > 2^-60")
    finally:
        G.ctx.prec = saved_prec


if __name__ == "__main__":
    main()
