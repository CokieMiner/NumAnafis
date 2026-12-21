"""Generate the tables of `gamma.rs` and certify them with the thresholds and
the error sums of `gamma.md` (Gamma and the logarithm of its magnitude).

The words are read from `tables/gamma.rs`, `gamma.rs`, and
`gamma_reflection.rs`.

1. The tables equal the generated rows. Row j of GAMMA_TABLE holds the
   interpolant of R(c + t), R(x) = ln Gamma(x)/((x - 1)(x - 2)), of degree 10
   at the Chebyshev nodes of [-h, h], where the interval
   [2^e(1 + i/16), 2^e(1 + (i + 1)/16)) has j = 16(e + 1) + i, half-width
   h = 2^(e - 5), and middle c, for j = 0, ..., 63; a_0 and a_1 are double
   words. GAMMA_STIRLING holds c_k = B_(2k+2)/((2k + 2)(2k + 1)) for
   k = 0, ..., 11, c_0 as a double word; LOG_ROOT_TWO_PI (`tables/constants.rs`) the double
   word of ln sqrt(2 pi). For the zeros x0 = P + q of ln|Gamma| in
   (-n - 1, -n), 3 <= n <= 17 (bisection to the working precision, the signs
   at both ends checked), GAMMA_ZEROS holds q in three words, the window of
   e = x - P bounded by binary64 values beyond |ln Gamma| = 1/8, and the
   interpolant of degree 10 of S(d) = (ln|Gamma(x0 + d)| + ln(1 + d/q))/d at
   its Chebyshev nodes, computed at 1200 bits (the windows are as narrow as
   2^-55); GAMMA_TWO the zeros in (-3, -2) plus 3 and GAMMA_TWO_ROWS the
   interpolants of degree 13 of R_2(t) = ln|Gamma(t - 3)|/((t - t_l)(t - t_r))
   on 14 rows of width 1/32.
2. The approximation errors. Each function is expanded at the middle (S at
   d = 0, as the Taylor coefficients of G(e) = ln Gamma(1 + e) -
   sum ln(j - e) = ln|e Gamma(P + e)| at q) to TERMS terms, with the Cauchy
   bound of the rest on a circle covered by complex balls: R on Re z > 0 away
   from 1 and 2, S on |d| = 2/5, R_2 by ln pi - ln(-sin pi x) -
   ln Gamma(1 - x) away from the poles and zeros. The difference is bounded on
   PIECES pieces by its expansion at their middles, and the binary32
   truncations the same way.
3. The thresholds of `gamma.md`: the overflow thresholds with their margins,
   LIMIT, the bound |ln Gamma| >= 2.673 below -18, |ln Gamma| >= 1/8 at the
   window ends, the row ends of (-3, -2), and the least values on (-1, -1/2]
   and (-2, -1), and Sterbenz's lemma on the windows.
4. The error sums of `gamma.md` for both multipliers: every rounded operation
   adds u times the bound on its operand magnitude plus the propagated error;
   the extended logarithm comes from the model of `pow.py`, loaded by path.
   The correction mu alone (`Gamma::correction`) is bounded as eps/x.

Every certified quantity is a ball of python-flint `arb`, which rounds
outward.

Run: .venv/bin/python -I gamma.py            (certify)
     .venv/bin/python -I gamma.py --write    (rewrite `tables/gamma.rs`)
"""

import contextlib
import importlib.util
import io
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import acb, arb, arb_poly, arb_series, ctx, fmpq

ctx.prec = 320
ctx.cap = 32
HERE = Path(__file__).parent
TABLES = HERE.parent.parent / "tables" / "eulerian" / "gamma.rs"
U = arb(2) ** -53
U32 = arb(2) ** -24
OMEGA = (2 - U) * arb(2) ** 1023
OMEGA32 = (2 - U32) * arb(2) ** 127
PI = arb.pi()
LN2 = arb(2).log()
TERMS = 30
PIECES = 32
ROWS = 64
DEGREE = 10
STIRLING = 12
# The negative zeros of ln|Gamma|: two in (-n - 1, -n) for 2 <= n <= 17;
# windows where |ln Gamma| < 1/8, interpolants of degree ZERO_DEGREE, and for
# n = 2 rows of width 1/32 on t = x + 3 in [3/16, 5/8) of degree TWO_DEGREE.
WINDOW = arb(1) / 8
ZERO_DEGREE = 10
TWO_ROWS = 14
TWO_DEGREE = 13
# From the other proofs, in units of u: the exponential of a double word
# (`pow.md`), the half-turn sine (`sine.md`), `evaluate` and `ln_1p` of base e
# (`log.md`); |t| of `exp.md`; relative errors of the binary32 logarithm and
# exponential (`log.md`, `exp.md`).
EXPONENTIAL = {False: arb("0.005665"), True: arb("0.008403")}
HALF_TURNS = {False: arb("0.00613"), True: arb("0.00743")}
LOGARITHM = {False: arb("0.006015"), True: arb("0.006020")}
LN_1P = {False: arb("0.006030"), True: arb("0.006036")}
TAIL = arb("0.0027113")
NARROW_LOG = arb(2) ** arb("-43.06")
NARROW_EXP = arb(2) ** arb("-42.1")


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def lower(x) -> arb:
    return arb(abs(arb(x)).lower())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def nearest(x: arb) -> int:
    """The word of the binary64 value nearest the midpoint of x (Python
    rounds the quotient of two integers correctly)."""
    mantissa, exponent = x.mid().man_exp()
    exact = Fraction(int(mantissa)) * Fraction(2) ** int(exponent)
    return int.from_bytes(struct.pack(">d", exact.numerator / exact.denominator), "big")


def ratio(x):
    """R(x) = ln Gamma(x)/((x - 1)(x - 2)) for a ball, a complex ball, or a
    series."""
    return x.lgamma() / ((x - 1) * (x - 2))


def row_interval(j: int) -> tuple[arb, arb]:
    """The middle c and half-width h of row j."""
    e, i = j // 16 - 1, j % 16
    h = arb(2) ** e / 32
    return arb(2) ** e * (1 + arb(i) / 16) + h, h


def interpolant(function, lo: arb, hi: arb, degree: int) -> list[arb]:
    count = degree + 1
    nodes = [(lo + hi) / 2 + (hi - lo) / 2 * (arb(2 * i + 1) / (2 * count)).cos_pi() for i in range(count)]
    coefficients = arb_poly.interpolate(nodes, [function(x) for x in nodes]).coeffs()
    assert len(coefficients) == count
    return coefficients


def log_gamma(x: arb) -> arb:
    """ln|Gamma(x)| for a negative noninteger ball, by reflection."""
    return (arb.pi() / abs(x.sin_pi())).log() - (1 - x).lgamma()


def bisect(function, a: arb, b: arb) -> arb:
    """The root of function in (a, b), where it changes sign once, to about
    the working precision; the signs at the ends are checked."""
    sign = function(a) > 0
    for _ in range(ctx.prec - 64):
        middle = (a + b) / 2
        if (function(middle) > 0) == sign:
            a = middle
        else:
            b = middle
    assert (function(a) > 0) == sign and (function(b) < 0) == sign
    return arb((a + b) / 2, (b - a))


def zeros() -> list[tuple[int, int, arb, arb]]:
    """(n, pole, x0, q = x0 - pole) for the zeros of ln|Gamma| in (-n - 1, -n),
    2 <= n <= 17, the left one first."""
    out = []
    # Exact at this precision, and below every q (q > 1/18! > 2^-53).
    tiny = arb(2) ** -100
    for n in range(2, 18):
        middle = arb(-n) - arb(1) / 2
        for pole, a, b in ((-n - 1, arb(-n - 1) + tiny, middle), (-n, middle, arb(-n) - tiny)):
            x0 = bisect(log_gamma, a, b)
            out.append((n, pole, x0, x0 - pole))
    return out


def expansion(x: arb, count: int) -> list[int]:
    """The leading `count` binary64 words of x, each the nearest to the rest."""
    out = []
    for _ in range(count):
        word = nearest(x)
        out.append(word)
        x = x - value(word)
    return out


def least_above(x: arb) -> int:
    """The word of the least binary64 value >= x."""
    word = nearest(x)
    while value(word) < x:
        word = word + 1 if value(word) >= 0 else word - 1
    while True:
        below = word - 1 if value(word) > 0 else word + 1
        if value(word) == 0 or value(below) < x:
            return word
        word = below


def greatest_below(x: arb) -> int:
    """The word of the greatest binary64 value <= x."""
    word = nearest(x)
    while value(word) > x:
        word = word - 1 if value(word) > 0 else word + 1
    while True:
        above = word + 1 if value(word) >= 0 else word - 1
        if value(above) > x:
            return word
        word = above


def window(n: int, pole: int, x0: arb) -> tuple[arb, arb]:
    """The interval about x0 where |ln Gamma| < 1/8, in e = x - pole."""
    middle = arb(-n) - arb(1) / 2
    ends = []
    for end in (arb(-n - 1) + arb(2) ** -100 if pole == -n - 1 else middle,
                middle if pole == -n - 1 else arb(-n) - arb(2) ** -100):
        if abs(log_gamma(end)) < WINDOW:
            ends.append(end)
        else:
            ends.append(bisect(lambda x: abs(log_gamma(x)) - WINDOW, x0 + (end - x0) * arb(2) ** -200, end))
    return ends[0] - pole, ends[1] - pole


def stirling_coefficient(k: int) -> arb:
    """c_k = B_(2k+2)/((2k + 2)(2k + 1)), exactly."""
    b = fmpq.bernoulli(2 * k + 2)
    return arb(b.p) / arb(b.q) / ((2 * k + 2) * (2 * k + 1))


def generate() -> dict[str, list[list[int]]]:
    rows = []
    for j in range(ROWS):
        c, h = row_interval(j)
        words = []
        for i, coefficient in enumerate(interpolant(lambda t, c=c: ratio(c + t), -h, h, DEGREE)):
            high = nearest(coefficient)
            words.append(high)
            if i < 2:
                words.append(nearest(coefficient - value(high)))
        rows.append(words)
    stirling = []
    for k in range(STIRLING):
        coefficient = stirling_coefficient(k)
        high = nearest(coefficient)
        stirling.append(high)
        if k == 0:
            stirling.append(nearest(coefficient - value(high)))
    constant = (2 * PI).log() / 2
    high = nearest(constant)
    entries, two = [], []
    # The windows of large n are about 2^-55 wide: their interpolants of degree
    # 10 need the values of S far beyond 320 bits.
    ctx.prec = 1200
    for n, pole, x0, q in zeros():
        if n == 2:
            two += expansion(x0 + 3, 3)
            continue
        e_lo, e_hi = window(n, pole, x0)
        lo, hi = greatest_below(e_lo), least_above(e_hi)
        d_lo, d_hi = value(lo) - q, value(hi) - q
        smooth = lambda d, x0=x0, q=q: (log_gamma(x0 + d) + (1 + d / q).log()) / d
        interpolated = interpolant(smooth, d_lo, d_hi, ZERO_DEGREE)
        head = expansion(interpolated[0], 2) + expansion(interpolated[1], 2)
        entries.append(expansion(q, 3) + [lo, hi] + head + [nearest(c) for c in interpolated[2:]])
    x_left, x_right = (value(two[0]) + value(two[1]) + value(two[2])), (value(two[3]) + value(two[4]) + value(two[5]))
    two_rows = []
    for k in range(TWO_ROWS):
        c = (arb(k) + arb(13) / 2) / 32
        function = lambda v, c=c: log_gamma(c + v / 32 - 3) / ((c + v / 32 - x_left) * (c + v / 32 - x_right))
        row = []
        for i, coefficient in enumerate(interpolant(function, -arb(1) / 2, arb(1) / 2, TWO_DEGREE)):
            row += expansion(coefficient, 2 if i < 3 else 1)
        two_rows.append(row)
    ctx.prec = 320
    return {
        "GAMMA_NEAR_ZERO32": [[nearest(c) for c in arb_series([1, 1], prec=9).gamma().coeffs()[1:]]],
        "GAMMA_TABLE": rows,
        "GAMMA_STIRLING": [stirling],
        "GAMMA_ZEROS": entries,
        "GAMMA_TWO": [two],
        "GAMMA_TWO_ROWS": two_rows,
    }


DOCS = {
    "GAMMA_NEAR_ZERO32": ["The coefficients of $x^{1}, \\dots, x^{8}$ in $\\Gamma(1 + x)$ for binary32."],
    "GAMMA_TABLE": ["For the interval $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row",
                    "$16(e + 1) + i$ for $e = -1, \\dots, 2$: the interpolant of",
                    "$R(c + t)$, $R(x) = \\ln\\Gamma(x)/((x - 1)(x - 2))$, of degree 10 at the",
                    "Chebyshev nodes of $[-h, h]$, $c$ the middle and $h = 2^{e - 5}$:",
                    "$a_{0}$ and $a_{1}$ as double words, then $a_{2}, \\dots, a_{10}$."],
    "GAMMA_STIRLING": ["$c_{k} = B_{2k + 2}/((2k + 2)(2k + 1))$ for $k = 0, \\dots, 11$, the",
                       "coefficients of Stirling's series $\\mu(x) = \\sum c_{k}x^{-2k - 1}$:",
                       "$c_{0} = 1/12$ as a double word, then $c_{1}, \\dots, c_{11}$."],
    "GAMMA_ZEROS": ["For the zeros $x_{0}$ of $\\ln|\\Gamma|$ in $(-n - 1, -n)$, $3 \\le n \\le 17$,",
                    "the left one first: $q = x_{0} - P$ for the nearer pole $P$ in three",
                    "words, the window $[e_{l}, e_{h}]$ of $e = x - P$ outside which",
                    "$|\\ln\\Gamma| \\ge 1/8$, and the interpolant of degree 10 of",
                    "$S(d) = (\\ln|\\Gamma(x_{0} + d)| + \\ln(1 + d/q))/d$ at the Chebyshev nodes",
                    "of the window in $d = e - q$: $s_{0}$ and $s_{1}$ as double words,",
                    "then $s_{2}, \\dots, s_{10}$."],
    "GAMMA_TWO": ["The zeros of $\\ln|\\Gamma|$ in $(-3, -2)$ plus 3, $t_{l}$ and $t_{r}$, in",
                  "three words each."],
    "GAMMA_TWO_ROWS": ["For $k = 0, \\dots, 13$: the interpolant of",
                       "$R_{2}(c + v/32) = \\ln|\\Gamma(c + v/32 - 3)|/((t - t_{l})(t - t_{r}))$,",
                       "$c = (k + 13/2)/32$, of degree 13 at the Chebyshev nodes of",
                       "$[-1/2, 1/2]$: $a_{0}$, $a_{1}$ and $a_{2}$ as double words, then",
                       "$a_{3}, \\dots, a_{13}$."],
}


def hex_word(word: int) -> str:
    return "0x" + "_".join(f"{word:016x}"[k : k + 4] for k in range(0, 16, 4))


def write() -> None:
    """Write `tables/gamma.rs` from the generated rows."""
    out = [
        "//! The tables of the gamma function kernels (`eulerian/gamma.rs`), generated",
        "//! and certified by `eulerian/gamma/gamma.py`.",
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
            out += [f"        {hex_word(word)}," for word in values[0]]
            out.append("    ]);")
        else:
            out += [
                "    #[rustfmt::skip]",
                f"    pub const {name}: &[[f64; {width}]; {len(values)}] = {{",
                f"        static WORDS: [[f64; {width}]; {len(values)}] = Tables::f64_2d([",
            ]
            out += ["            [" + ", ".join(hex_word(word) for word in row) + "]," for row in values]
            out += ["        ]);", "        &WORDS", "    };"]
    out.append("}")
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tables/gamma.rs: {len(DOCS)} tables written")


SOURCE = ""


def read(name: str) -> list[list[int]]:
    """The rows of the constant or static `name`."""
    body = re.search(rf"const {name}\b.*?= (.*?);\n", SOURCE, re.S)
    assert body is not None, name
    rows = re.findall(r"\[(0x[^\[\]]*)\]", body.group(1)) or [body.group(1)]
    return [[int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", row)] for row in rows]


def constant(name: str) -> arb:
    """The value of the binary64 constant `name` of the kernels."""
    body = re.search(rf"const {name}: f64 = f64::from_bits\((0x[0-9a-f_]+)\);", SOURCE)
    assert body is not None, name
    return value(int(body.group(1).replace("_", ""), 16))


def literal(name: str, number: str) -> arb:
    """The binary64 constant `name` of the kernels, written as `number`."""
    assert f"const {name}: f64 = {number};" in SOURCE, name
    return arb(number)


def coefficients(row: list[int], doubles: int = 2) -> list[arb]:
    """The values of the coefficients of a row, the first `doubles` double
    words summed."""
    return [value(row[2 * i]) + value(row[2 * i + 1]) for i in range(doubles)] + [value(w) for w in row[2 * doubles :]]


def deviation(difference: list[arb], lo: arb, hi: arb) -> arb:
    """max |sum d_k x^k| over [lo, hi]: on each piece the expansion at its
    middle, bounded term by term."""
    polynomial = arb_poly(difference)
    worst = arb(0)
    for i in range(PIECES):
        a, b = lo + (hi - lo) * i / PIECES, lo + (hi - lo) * (i + 1) / PIECES
        shifted = polynomial(arb_poly([(a + b) / 2, 1])).coeffs()
        radius = (b - a) / 2
        worst = max(worst, upper(shifted[0]) + sum(upper(c) * radius**j for j, c in enumerate(shifted) if j))
    return worst


def circle(function, c: arb, rho: arb, count: int = 96) -> arb:
    """max |function| on the circle |z - c| = rho, from balls covering it."""
    worst = arb(0)
    spread = rho * PI / count * arb("1.05")
    for k in range(count):
        theta = 2 * PI * (k + arb(1) / 2) / count
        ball = acb(arb((c + rho * theta.cos()).mid(), spread), arb((rho * theta.sin()).mid(), spread))
        bound = abs(function(ball))
        assert bound.is_finite(), (c, rho)
        worst = max(worst, upper(bound))
    return worst


def approximation(series: list[arb], polynomial: list[arb], lo: arb, hi: arb, rest: arb) -> arb:
    """max |p - f| over [lo, hi] for the expansion of f with the bound `rest`
    of its remainder."""
    difference = [(polynomial[i] if i < len(polynomial) else 0) - series[i] for i in range(TERMS)]
    return deviation(difference, lo, hi) + rest


def least_value(series: list[arb], lo: arb, hi: arb, rest: arb) -> arb:
    """A lower bound of f over [lo, hi] from its expansion, on 8 pieces."""
    taylor = arb_poly(series)
    return min(lower(taylor(arb((lo + hi) / 2 + (hi - lo) * (2 * k - 7) / 16, (hi - lo) / 16))) for k in range(8)) - rest


def row_error(j: int, polynomial: list[arb]) -> tuple[arb, arb]:
    """max |p - R| over row j, widened by 2^-40 h for the low word of the
    operand, and the least R there."""
    c, h = row_interval(j)
    h = h * (1 + arb(2) ** -40)
    series = ratio(arb_series([c, 1], prec=TERMS)).coeffs()
    radius = next(c * f for f in (arb(1) / 2, arb(3) / 8, arb(5) / 8, arb(1) / 4)
                  if min(abs(abs(c - 1) - c * f), abs(abs(c - 2) - c * f)) > c / 16)
    q = h / radius
    rest = circle(ratio, c, radius) * q**TERMS / (1 - q)
    return approximation(series, polynomial, -h, h, rest), least_value(series, -h, h, rest)


def smooth(order: int, e):
    """G(e) = ln Gamma(1 + e) - sum_(j=1)^m ln(j - e) = ln|e Gamma(e - m)|,
    analytic in |e| < 1, for a ball, a complex ball, or a series."""
    total = (1 + e).lgamma()
    for j in range(1, order + 1):
        total = total - (j - e).log()
    return total


def zero_error(row: list[int], pole: int, q: arb, polynomial: list[arb]) -> tuple[arb, arb, arb]:
    """max |p - S| over the window of a row of GAMMA_ZEROS, and the bounds of
    |S| there: S(d) = (G(q + d) - G(q))/d, expanded at d = 0, with the Cauchy
    bound on |d| = 2/5."""
    order = -pole
    d_lo, d_hi = value(row[3]) - q, value(row[4]) - q
    width = max(upper(d_lo), upper(d_hi))
    series = smooth(order, arb_series([q, 1], prec=TERMS + 1)).coeffs()[1 : TERMS + 1]
    radius = arb(2) / 5
    base = smooth(order, acb(q))
    bound = circle(lambda d: (smooth(order, q + d) - base) / d, arb(0), radius)
    ratio_ = width / radius
    rest = bound * ratio_**TERMS / (1 - ratio_)
    error = approximation(series, polynomial, d_lo, d_hi, rest)
    span = arb_poly(series)(d_lo.union(d_hi))
    return error, upper(abs(span)) + rest, lower(span) - rest


def two_error(k: int, left: arb, right: arb, polynomial: list[arb]) -> tuple[arb, arb]:
    """max |p - R_2| over row k of GAMMA_TWO_ROWS, in v, and the least R_2:
    ln|Gamma(x)| = ln pi - ln(-sin pi x) - ln Gamma(1 - x) is analytic about
    (-3, -2), R_2 too (the zeros removable); the circle about c in t keeps
    away from 0, 1, and the zeros."""
    c = (arb(k) + arb(13) / 2) / 32
    t = arb_series([c, arb(1) / 32], prec=TERMS)
    x = t - 3
    series = (((PI / (-x.sin_pi())).log() - (1 - x).lgamma()) / ((t - left) * (t - right))).coeffs()
    near = min(c, 1 - c)
    radius = next(near * f for f in (arb(1) / 2, arb(3) / 8, arb(5) / 8, arb(1) / 4)
                  if min(abs(abs(c - left) - near * f), abs(abs(c - right) - near * f)) > arb(1) / 64)

    def function(v):
        z = c + v / 32
        x = z - 3
        return (PI.log() - (-x.sin_pi()).log() - (1 - x).lgamma()) / ((z - left) * (z - right))

    q = arb(1) / 2 / (32 * radius)
    rest = circle(function, arb(0), 32 * radius) * q**TERMS / (1 - q)
    half = arb(1) / 2
    return approximation(series, polynomial, -half, half, rest), least_value(series, -half, half, rest)


# The approximation errors, set by `tables()`: per row of GAMMA_TABLE,
# (error, least R) for binary64 and for the binary32 truncation; per entry of
# GAMMA_ZEROS, (n, pole, q, error, max |S|, min S, error32); per row of
# GAMMA_TWO_ROWS, (error, least, error32).
ROW_ERRORS: list[tuple[arb, arb, arb]] = []
ZERO_ERRORS: list[tuple] = []
TWO_ERRORS: list[tuple[arb, arb, arb]] = []
ROOTS: dict = {}


def tables() -> None:
    generated = generate()
    for name, rows in generated.items():
        assert read(name) == rows, f"{name} differs from the generated rows: run --write"
    worst, worst32 = arb(0), arb(0)
    for j, row in enumerate(read("GAMMA_TABLE")):
        error, least = row_error(j, coefficients(row))
        error32, _ = row_error(j, [value(row[0]), value(row[2])] + [value(w) for w in row[4:10]])
        ROW_ERRORS.append((error, least, error32))
        worst, worst32 = max(worst, upper(error / least)), max(worst32, upper(error32 / least))
    assert worst < arb(2) ** -65 and worst32 < arb(2) ** -43
    print(f"GAMMA_TABLE: {ROWS} rows of degree {DEGREE}, relative error <= 2^{log2(worst)};"
          f" binary32 degree 7 <= 2^{log2(worst32)}")
    found = zeros()
    rows = read("GAMMA_ZEROS")
    entries = [(n, pole, x0, q) for n, pole, x0, q in found if n > 2]
    for row, (n, pole, x0, q) in zip(rows, entries, strict=True):
        assert abs(value(row[0]) + value(row[1]) + value(row[2]) - q) < arb(2) ** -150 * abs(q)
        error, largest, least = zero_error(row, pole, q, coefficients(row[5:]))
        error32, _, _ = zero_error(row, pole, q, [value(row[5]), value(row[7])] + [value(w) for w in row[9:13]])
        assert least > 0
        ZERO_ERRORS.append((n, pole, q, error, largest, least, error32))
    print(f"GAMMA_ZEROS: {len(rows)} windows, |p - S|/S <= 2^{log2(max(upper(e[3] / e[5]) for e in ZERO_ERRORS))},"
          f" binary32 degree 5 <= 2^{log2(max(upper(e[6] / e[5]) for e in ZERO_ERRORS))}")
    left, right = [x0 + 3 for n, _, x0, _ in found if n == 2]
    two = read("GAMMA_TWO")[0]
    for root, words in ((left, two[:3]), (right, two[3:])):
        assert abs(value(words[0]) + value(words[1]) + value(words[2]) - root) < arb(2) ** -150
    ROOTS.update(left=left, right=right, zeros=found)
    worst, worst32 = arb(0), arb(0)
    for k, row in enumerate(read("GAMMA_TWO_ROWS")):
        error, least = two_error(k, left, right, coefficients(row, 3))
        error32, _ = two_error(k, left, right, [value(row[0]), value(row[2]), value(row[4])] + [value(w) for w in row[6:13]])
        assert least > 0
        TWO_ERRORS.append((error, least, error32))
        worst, worst32 = max(worst, upper(error / least)), max(worst32, upper(error32 / least))
    print(f"GAMMA_TWO_ROWS: {TWO_ROWS} rows, |p - R_2|/R_2 <= 2^{log2(worst)}, binary32 degree 9 <= 2^{log2(worst32)}")
    # Stirling's coefficients: exact rationals against their words.
    stirling = read("GAMMA_STIRLING")[0]
    assert abs(value(stirling[0]) + value(stirling[1]) - stirling_coefficient(0)) < arb(2) ** -106 / 12
    log_root = read("LOG_ROOT_TWO_PI")[0]
    log_two = read("LOG_TWO_PI")[0]
    assert log_root == expansion((2 * PI).log() / 2, 2)
    assert log_two == expansion((2 * PI).log(), 2)


def grid(x: arb, narrow: bool) -> arb:
    """The ulp of the binary64 (binary32) values near x."""
    exponent = int(abs(x).log().__truediv__(LN2).floor().unique_fmpz())
    return arb(2) ** (exponent - (23 if narrow else 52))


def nearest_point(q: arb, lo: arb, hi: arb, step: arb) -> arb | None:
    """The least distance from q to a multiple of `step` in [lo, hi], or None
    when [lo, hi] holds none."""
    first = int((lo / step).ceil().unique_fmpz())
    last = int((hi / step).floor().unique_fmpz())
    if first > last:
        return None
    k = min(max(int((q / step).floor().unique_fmpz()), first), last)
    return min(abs(j * step - q) for j in (k, min(k + 1, last)))


def thresholds() -> None:
    """The constants of the kernels and the ranges of `gamma.md`."""
    # Overflow: the least binary64 and binary32 values whose Gamma or
    # ln Gamma reaches the overflow threshold; their neighbours keep the
    # functions farther than a relative 2^-56 (2^-40) from it.
    for name, function, narrow, margin in (("OVERFLOW", "gamma", False, 56), ("LOG_OVERFLOW", "lgamma", False, 56),
                                           ("OVERFLOW32", "gamma", True, 40), ("LOG_OVERFLOW32", "lgamma", True, 40)):
        point = constant(name)
        omega = OMEGA32 if narrow else OMEGA
        step = grid(point, narrow)
        below = point - step
        assert getattr(point, function)() >= omega * (1 + arb(2) ** -margin), name
        assert getattr(below, function)() <= omega * (1 - arb(2) ** -margin), name
    # Gamma below 169 (and 1 - x below 165) keeps ln Gamma below 700 (680);
    # OVERFLOW keeps it below 709.8.
    assert literal("LIMIT", "169.0").lgamma() < 700 - arb(2) ** -30
    assert (1 - literal("LIMIT", "-164.0")).lgamma() < 680
    assert constant("OVERFLOW").lgamma() < arb("709.8")
    # Near zero (binary64): |Gamma(x) - 1/x| < 10 for 0 < |x| < 2^-960,
    # adjacent magnitudes at overflow bracket OMEGA, -ln|x| is within 2^-964
    # relative of ln|Gamma(x)|, and the compensated quotient stays below 2^961.
    near_zero = constant("NEAR_ZERO")
    assert near_zero == arb(2) ** -960 and constant("TINY") == arb(2) ** -1021
    assert arb(2) ** 1024 - 10 > OMEGA
    assert 1 / (arb(2) ** -1024 + arb(2) ** -1074) + 10 < OMEGA
    assert arb(10) / arb(2) ** (959 - 52) < arb(2) ** -903
    assert 20 * near_zero / (960 * LN2 - 1) < arb(2) ** -964
    assert upper(arb("0.5").lgamma()) * 128 / LN2 < 127
    assert arb(2) ** 961 * (arb(2) ** 27 + 1) < OMEGA
    # Below -18: |Gamma(x)| <= pi/(2 n! ulp) <= 0.07 for every binary64 x in
    # (-n - 1, -n), n >= 18 (ulp >= 2^-48, |sin pi x| >= 2 dist(x, Z)).
    largest = PI / (2 * arb(19).gamma() * 2 ** -arb(48))
    assert largest < arb("0.07")
    ROOTS["far"] = -largest.log()
    # The recurrence: on (-1, -1/2] and (-2, -1), ln|Gamma| is convex with its
    # least value where the digamma function vanishes; on (-3, -2) the rows
    # cover [3/16, 5/8) in t = x + 3, and ln|Gamma| >= 1/8 at both ends.
    for lo in (-1, -2):
        root = bisect(lambda x: x.digamma(), arb(lo) + arb(2) ** -20, arb(lo) + 1 - arb(2) ** -20)
        assert log_gamma(root) > WINDOW
    assert literal("TWO_LOW", "-2.8125") == arb(-45) / 16 and literal("TWO_HIGH", "-2.375") == arb(-19) / 8
    assert log_gamma(arb(-45) / 16) > WINDOW and log_gamma(arb(-19) / 8) > WINDOW
    # The windows: |ln Gamma| >= 1/8 at both ends (so beyond them, ln|Gamma|
    # being convex on (-n - 1, -n) and below -1/8 at its least value), the
    # interval of each pole, and Sterbenz's lemma for e - q_h.
    for row, (n, pole, q, *_rest) in zip(read("GAMMA_ZEROS"), ZERO_ERRORS, strict=True):
        lo, hi, high = value(row[3]), value(row[4]), value(row[0])
        assert abs(log_gamma(pole + lo)) >= WINDOW and abs(log_gamma(pole + hi)) >= WINDOW
        middle = bisect(lambda x: x.digamma(), arb(-n - 1) + arb(2) ** -20, arb(-n) - arb(2) ** -20)
        assert log_gamma(middle) < -WINDOW
        assert lo < q < hi and lo / high >= arb(1) / 2 and hi / high <= 2 and abs(hi) < arb(1) / 2
    # The least value of ln Gamma(1 + x), |x| <= 1/2, at the zero of the
    # digamma function in (1.4, 1.5).
    root = bisect(lambda x: x.digamma(), arb("1.4"), arb("1.5"))
    ROOTS["least"] = lower(root.lgamma())
    assert ROOTS["least"] > arb("-0.1216")
    print(f"thresholds: OVERFLOW, LOG_OVERFLOW, OVERFLOW32, LOG_OVERFLOW32 with margins 2^-56, 2^-40;"
          f" |ln Gamma| >= {ROOTS['far'].str(4, radius=False)} below -18")


class Q:
    """A computed quantity: a bound on the magnitude of its ideal value and on
    the distance of the computed value from it."""

    def __init__(self, magnitude, error=0) -> None:
        self.m = upper(magnitude)
        self.e = upper(error)


def rounded(magnitude: arb, error: arb) -> Q:
    return Q(magnitude, error + U * (magnitude + error))


def add(a: Q, b: Q) -> Q:
    return rounded(a.m + b.m, a.e + b.e)


def mul(a: Q, b: Q) -> Q:
    return rounded(a.m * b.m, a.e * b.m + a.m * b.e + a.e * b.e)


def fma(a: Q, b: Q, c: Q, dekker: bool) -> Q:
    """M::mul_add(a, b, c); `Dekker` rounds the product first."""
    error = a.e * b.m + a.m * b.e + a.e * b.e + c.e
    if dekker:
        error += U * (a.m + a.e) * (b.m + b.e)
    return rounded(a.m * b.m + c.m, error)


def pair(x: Q, high: arb, low: arb, dekker: bool) -> Q:
    """M::mul_add(x, high, low) for exact coefficients."""
    return fma(x, Q(abs(high)), Q(abs(low)), dekker)


def exponential(eta: arb, dekker: bool) -> arb:
    """The relative error of e^(H + T) by `Power::reduce_sum` before the last
    rounding, for H + T within eta of the exponent (`pow.md`)."""
    return upper((eta.exp() - 1) * (1 + EXPONENTIAL[dekker] * U) + EXPONENTIAL[dekker] * U)


def row64(j: int, dekker: bool, sigma: arb) -> tuple[arb, arb, arb]:
    """`Gamma::row` on row j at |t| <= h, with a low word |s_l| <= sigma of the
    operand (`SUM`) or none: the relative error of H + T against R(s + s_l),
    the bound on |T|/R, and the least R."""
    words = read("GAMMA_TABLE")[j]
    a = coefficients(words)
    a0, a0_low, a1, a1_low = (abs(value(w)) for w in words[:4])
    k = [abs(value(w)) for w in words[4:]]
    _, h = row_interval(j)
    t = Q(h)
    square = mul(t, t)
    fourth = mul(square, square)
    series = fma(
        fourth,
        fma(fourth, Q(k[8]), fma(square, pair(t, k[7], k[6], dekker), pair(t, k[5], k[4], dekker), dekker), dekker),
        fma(square, pair(t, k[3], k[2], dekker), pair(t, k[1], k[0], dekker), dekker),
        dekker,
    )
    product = a1 * h
    assert product < a0 / 16
    head = (a0 + product) * (1 + U)
    rest = add(Q(U * head), add(Q(U * product), Q(a0_low)))
    if sigma:
        slope = fma(Q(2 * k[0]), t, Q(a1), dekker)
        rest = fma(slope, Q(sigma), rest, dekker)
    low = fma(square, series, fma(Q(a1_low), t, rest, dekker), dekker)
    # Against the polynomial at t + s_l: the terms of p'(t) s_l left out
    # (a_1 l and 3a_3 t^2 on) and the second-order rest.
    shift = sigma * (a1_low + sum(i * abs(a[i]) * h ** (i - 1) for i in range(3, len(a))))
    shift += sigma**2 * sum(arb(i * (i - 1)) / 2 * abs(a[i]) * (h + sigma) ** (i - 2) for i in range(2, len(a)))
    error, least, _ = ROW_ERRORS[j]
    return upper((error + low.e + shift) / least), upper((low.m + low.e) / least), least


def assembly(relative: arb, ratio_low: arb, factor_low: arb, factor_error: arb, dekker: bool) -> arb:
    """The relative error of P + RN(F_h R_l + RN(F_l R_h + e)), P + e = F_h R_h,
    against F R: R_h + R_l within `relative` of R, |R_l| <= ratio_low R,
    F_h + F_l within factor_error of F, |F_l| <= factor_low |F|."""
    inner = factor_low + U
    outer = ratio_low + inner
    total = relative + factor_error + factor_low * ratio_low + U * inner + U * outer
    if dekker:
        total += U * (factor_low + ratio_low)
    return upper(total * (1 + 4 * U))


def central64(dekker: bool) -> tuple[arb, arb]:
    """[1/2, 8): the relative errors of ln Gamma and of Gamma."""
    log_worst, exp_worst = arb(0), arb(0)
    phi = 2 * U * (1 + U)
    for j in range(ROWS):
        relative, ratio_low, _ = row64(j, dekker, arb(0))
        error = assembly(relative, ratio_low, phi, U * phi + (U * U if dekker else 0), dekker)
        c, h = row_interval(j)
        largest = upper(abs(arb(c, h).lgamma()))
        log_worst = max(log_worst, error)
        exp_worst = max(exp_worst, exponential(error * largest, dekker))
    return log_worst, exp_worst


def shifted64(dekker: bool) -> tuple[arb, arb, arb]:
    """|x| < 1/2: the absolute error of ln Gamma(1 + x), and the relative
    errors of ln|Gamma(x)| and Gamma(x)."""
    phi = 2 * U * (1 + U)
    absolute, low = arb(0), arb(0)
    for j in range(25):
        sigma = arb(2) ** (j // 16 - 54)
        relative, ratio_low, _ = row64(j, dekker, sigma)
        error = assembly(relative, ratio_low, phi, U * phi + (U * U if dekker else 0), dekker)
        c, h = row_interval(j)
        largest = upper(abs(arb(c, h).lgamma()))
        absolute = max(absolute, error * largest)
        low = max(low, largest * (ratio_low + phi + 2 * U))
    largest = upper(arb("0.5").lgamma())
    # ln|Gamma(x)| = L - ln|x|, |ln|x|| = l >= ln 2: the error over the least
    # value l - 0.1216 decreases with l.
    ell = LN2
    rounding = U * (low + U * ell) + U * (U * (largest + ell) + low + U * ell)
    logarithm = upper((absolute + EXTENDED[dekker] * ell + rounding) / (ell + ROOTS["least"]))
    # Gamma(x) = e^L/x: the quotient of the scale (`gamma.md`).
    quotient = upper((TAIL + arb("2.01") * U) * ((2 + (2 if dekker else 0)) * U + U * U) / (1 - TAIL) + 3 * U * U)
    gamma = upper((1 + exponential(absolute, dekker)) * (1 + quotient) - 1)
    return absolute, logarithm, gamma


def correction64(a: arb, dekker: bool) -> tuple[arb, arb]:
    """`Gamma::correction` for x >= a >= 8 with a low word |x_l| <= u x: the
    bound on |mu + mu_l - mu(x + x_l)| and on |mu_l|. Each term of both,
    times x, is nonincreasing in x, so x times either is largest at a."""
    # mu = (c_0 + s Q(s))/X, X = x + x_l; inverse within 2.01u/X of 1/X, the
    # pair inverse + inverse_low within 9.1u^2/X.
    inverse = Q(1 / a, arb("2.01") * U / a)
    square = mul(inverse, inverse)
    fourth = mul(square, square)
    eighth = mul(fourth, fourth)
    words = read("GAMMA_STIRLING")[0]
    c = [abs(value(words[0]))] + [abs(value(w)) for w in words[2:]]
    c0_low = abs(value(words[1]))
    series = fma(
        eighth,
        fma(eighth, fma(fourth, Q(c[11]), pair(square, c[10], c[9], dekker), dekker),
            fma(fourth, pair(square, c[8], c[7], dekker), pair(square, c[6], c[5], dekker), dekker), dekker),
        fma(fourth, pair(square, c[4], c[3], dekker), pair(square, c[2], c[1], dekker), dekker),
        dekker,
    )
    inner_mu = fma(square, series, Q(c0_low), dekker)
    error_mu = arb("2.01") * U * c[0] / a + U * c[0] / a
    linear_mu = Q(error_mu, U * error_mu + (U * arb("2.01") * U * c[0] / a if dekker else 0))
    mu_low = fma(inverse, inner_mu, linear_mu, dekker)
    # The coefficients against B_(2k+2)/((2k + 2)(2k + 1)), and the first
    # omitted term of the series (DLMF 5.11.ii).
    rounding = sum(abs(stirling_coefficient(k) - value(words[0] if k == 0 else words[k + 1])
                       - (value(words[1]) if k == 0 else 0)) * a ** (-2 * k - 1) for k in range(STIRLING))
    truncation = abs(stirling_coefficient(STIRLING)) * a ** (-2 * STIRLING - 1)
    return c[0] * arb("9.1") * U * U / a + mu_low.e + rounding + truncation, mu_low.m


def stirling64(a: arb, b: arb, dekker: bool, summed: bool, logarithm: arb) -> tuple[arb, arb]:
    """`Gamma::stirling` for x in [a, b], a >= 8, with a low word |x_l| <= u x
    (`SUM`) or none, and ln x within the relative error `logarithm`: the
    bound on |H + T - ln Gamma(x + x_l)| and on |T|."""
    x = b
    x_low = U * x if summed or b > arb(2) ** 52 else arb(0)
    lnx = x.log()
    lam = lnx * (1 + logarithm)
    half = x - arb(1) / 2
    product = half * lam * (1 + U)
    assert lower((a - arb(1) / 2) * a.log() * (1 - logarithm) * (1 - U)) > b  # Fast2Sum
    inner = fma(Q(x_low), Q(lam), Q(U * product), dekker)
    product_low = fma(Q(half), Q(U * lam), inner, dekker)
    # (x - 1/2 + x_l)(Lambda + Lambda_l) - x_l Lambda_l + product_low against
    # (x - 1/2 + x_l) ln(x + x_l).
    head_error = (half + x_low) * logarithm * lnx + x_low * U * lam + product_low.e
    difference = product
    difference_low = add(Q(U * difference), add(Q(product_low.m), Q(x_low)))
    mu_error, mu_low_bound = correction64(a, dekker)
    c0 = abs(value(read("GAMMA_STIRLING")[0][0]))
    mu = c0 / a * (1 + arb("0.01"))
    constant_value = (2 * PI).log() / 2
    constant_words = read("LOG_ROOT_TWO_PI")[0]
    constant_error = abs(constant_value - value(constant_words[0]) - value(constant_words[1]))
    total = (constant_value + mu) * (1 + U)
    sum_low = add(add(Q(U * total), Q(abs(value(constant_words[1])))), Q(mu_low_bound))
    high = (difference + total) * (1 + U)
    low = add(Q(U * high), add(difference_low, sum_low))
    error = head_error + difference_low.e + mu_error + constant_error + sum_low.e + low.e
    return upper(error), upper(low.m + low.e)


def stirling_grid(start: arb, stop: arb) -> list[tuple[arb, arb]]:
    """Intervals [a, b] covering [start, stop]: ratio 2^(1/64) up to 2^20,
    2^(1/8) above."""
    out, a = [], start
    while a < stop:
        b = min(a * (arb(2) ** (arb(1) / (64 if a < 2**20 else 8))), stop)
        out.append((a, b))
        a = b
    return out


def large64() -> arb:
    """x >= 2^900 (`Dekker`): x(ln x - 1) - (ln x)/2 at x 2^-64, scaled back;
    the rest of Stirling's series, ln sqrt(2 pi) + mu(x) < 1, is below
    2^-900 of the result."""
    lnx = 900 * LN2
    error = EXTENDED[True] * lnx / (lnx - 1) + 6 * U * U + arb(2) ** -900
    return upper(error)


def reflection_gamma(dekker: bool, terms: list[tuple[arb, arb]]) -> arb:
    """Gamma(x) = pi e^(-L)/sin(pi x) for the absolute errors and magnitudes
    of L in `terms`: the exponential, the sine, the numerator pi 2^m T_h(1 + t)
    (its low word rounds at |t| <= 0.0027113), and the double-word quotient."""
    sine = HALF_TURNS[dekker] * U
    numerator = TAIL * U * (2 if dekker else 1) + 4 * U * U
    quotient = 6 * U * U
    worst = arb(0)
    for eta, _ in terms:
        exp = exponential(eta, dekker)
        worst = max(worst, upper((1 + exp) * (1 + numerator) * (1 + quotient) / (1 - sine) - 1))
    return worst


def complement_terms(dekker: bool, stop: arb, logarithm: arb) -> list[tuple[arb, arb, arb]]:
    """(a, absolute error of L, |T|) for ln Gamma(y), y = 1 - x in [3/2, stop):
    the rows from 3/2 with the low word of y, then Stirling with it."""
    out = []
    for j in range(24, ROWS):
        c, h = row_interval(j)
        sigma = arb(2) ** (j // 16 - 54)
        relative, ratio_low, _ = row64(j, dekker, sigma)
        error = assembly(relative, ratio_low, U, arb(0), dekker)
        largest = upper(abs(arb(c, h).lgamma()))
        out.append((c - h, error * largest, largest * (ratio_low + 2 * U)))
    for a, b in stirling_grid(arb(8), stop):
        error, low = stirling64(a, b, dekker, True, logarithm)
        out.append((a, error, low))
    return out


def binary64() -> dict:
    """The relative errors of the binary64 paths before the last rounding."""
    out = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        central_log, central_exp = central64(dekker)
        shifted_abs, shifted_log, shifted_exp = shifted64(dekker)
        # x >= 8: ln Gamma to 2^900 against ln Gamma(a); Gamma below 169 (and
        # with `Dekker` to OVERFLOW), the low word within 2^-42.
        stirling_log, stirling_exp = arb(0), arb(0)
        for a, b in stirling_grid(arb(8), arb(2) ** 900):
            error, low = stirling64(a, b, dekker, False, EXTENDED[dekker])
            stirling_log = max(stirling_log, upper(error / a.lgamma()))
        for a, b in stirling_grid(arb(8), constant("OVERFLOW")):
            error, _ = stirling64(a, b, dekker or a >= 169, False, EXTENDED[dekker or a >= 169])
            stirling_exp = max(stirling_exp, exponential(error, dekker or a >= 169))
        # Reflection, Gamma: 1 - x up to 165 on the fast path; the cold path
        # (`Dekker`) to 1 - x = 190, beyond which e^(-L) pi/|sin| < 2^-1076.
        terms = complement_terms(dekker, arb(165), EXTENDED_SUM[dekker])
        reflection = reflection_gamma(dekker, [(eta, low) for _, eta, low in terms])
        # The cold path, x <= -164 (`Dekker`): e^(ln(pi/|sin|) - L), with
        # ln(pi/|sin pi x|) <= ln(pi 2^52/163); a nonzero result needs
        # ln Gamma(y) < 746 + 32, y < 190.
        cold = arb(0)
        largest = (PI * arb(2) ** 52 / 163).log()
        assert arb(190).lgamma() > 746 + largest
        for a, b in stirling_grid(arb(165), arb(190)):
            error, low = stirling64(a, b, True, True, EXTENDED_SUM[True])
            absolute = (-(1 - HALF_TURNS[True] * U).log() + 4 * U * U + EXTENDED_SUM[True] * largest + error
                        + U * (U * largest + low) * 2)
            cold = max(cold, exponential(absolute, True))
        reflection = max(reflection, cold)
        out_subnormal = upper(arb(3) / 4 + cold / U / 2)
        # Reflection, ln|Gamma|, x <= -18: y = 1 - x >= 19, |sin pi x| >=
        # |x| 2^-52, so ln(pi/|sin pi x|) <= ln(pi 2^52/|x|); |ln Gamma(x)|
        # >= max(far, ln Gamma(y) - that).
        sine = -(1 - HALF_TURNS[dekker] * U).log()
        far = arb(0)
        for a, b in stirling_grid(arb(19), arb(2) ** 52):
            error, low = stirling64(a, b, dekker, True, EXTENDED_SUM[dekker])
            largest = (PI * arb(2) ** 52 / (a - 1)).log()
            absolute = sine + 4 * U * U + EXTENDED_SUM[dekker] * largest + error + U * (U * largest + low) * 2
            least = max(ROOTS["far"], lower(a.lgamma() - largest))
            far = max(far, upper(absolute / least))
        recurrence = recurrence64(dekker, shifted_abs)
        windows = windows64(dekker)
        two = two64(dekker)
        out[label] = {"central": central_log, "shifted": shifted_log, "stirling": stirling_log,
                      "far": far, "recurrence": recurrence, "windows": windows, "two": two,
                      "large": large64(), "central exp": central_exp, "shifted exp": shifted_exp,
                      "stirling exp": stirling_exp, "reflection exp": reflection, "subnormal": out_subnormal}
        print(f"binary64 {label}: " + ", ".join(f"{key} 2^{log2(v)}" for key, v in out[label].items() if key != "subnormal"))
    return out


def recurrence64(dekker: bool, shifted_abs: arb) -> arb:
    """-18 < x <= -1/2 outside the windows and the rows: ln Gamma(1 + f) -
    ln P against |ln Gamma(x)| >= 1/8, on 64 pieces of f per pole r."""
    worst = arb(0)
    pieces = 64
    for r in range(0, -19, -1):
        count = 1 - r
        chain = 2 * count * count * U * U
        for i in range(pieces):
            lo, hi = arb(-1) / 2 + arb(i) / pieces, arb(-1) / 2 + arb(i + 1) / pieces
            # Not reached: x = -1/2 alone for r = 0, x > -18, and the rows of
            # (-3, -2), [-45/16, -19/8).
            if r == 0 and i > 0 or r == -18 and hi <= 0 or r == -3 and i >= 44 or r == -2 and i < 8:
                continue
            f = lo.union(hi)
            shift = upper(abs((1 + f).lgamma()))
            x = r + f
            value_ = abs(log_gamma(x)) if not (lo <= 0 <= hi) else arb(0)
            least = max(WINDOW, lower(value_)) if value_.is_finite() else WINDOW
            # |ln P| <= |ln Gamma(x)| + |ln Gamma(1 + f)|; the ratio falls as
            # |ln Gamma(x)| grows, so it is largest at the least value.
            absolute = (shifted_abs * shift / upper(arb("0.5").lgamma()) + EXTENDED_SUM[dekker] * (least + shift)
                        + EXTENDED_SUM[dekker] * arb(2) ** -30 + chain * (least + shift + 1)
                        + U * (U * (least + shift) * 2 + 4 * U * shift))
            worst = max(worst, upper(absolute / least))
    return worst


def windows64(dekker: bool) -> arb:
    """The windows of the zeros: d S(d) - ln(1 + rho) against |ln Gamma(x)| >=
    (1 - kappa)|ln(1 + rho)|."""
    worst = arb(0)
    for row, (n, pole, q, error, largest, least, _) in zip(read("GAMMA_ZEROS"), ZERO_ERRORS, strict=True):
        lo, hi = value(row[3]), value(row[4])
        step = grid(pole + q, False)
        assert grid(pole + lo, False) == step == grid(pole + hi, False)
        nearest_ = nearest_point(q, lo, hi, step)
        if nearest_ is None:
            continue
        q_low = abs(value(row[2]))
        width = max(upper(lo - q), upper(hi - q))
        rho = width / abs(q)
        kappa = abs(q) * largest / (1 - rho / 2)
        assert kappa < arb("0.15")
        # d within u(u|d| + |q_l|) + u|q_l| (the rest of q), relative to the
        # least |d| on the grid; rho = d/q within 3u^2 more and the roundings
        # of its low word.
        d_error = (U * q_low * 2) / nearest_ + U * U
        rho_error = d_error + 10 * U * U
        series = rho * 0 + (arb(2) ** -20) ** 4 / 5 / (1 - arb(2) ** -21) + 2 * U * arb(2) ** -20 + 2 * U * U
        logarithm = max(series, EXTENDED_ONE[dekker] * (1 + arb(2) ** -31)) + rho_error / (1 - rho)
        # d S(d): the double words of s_1 + d(...), s_0 + d(...), and d S, at
        # |d| = width (every error term carries the factor |d|).
        s = [abs(value(w)) for w in row[9:18]]
        d = Q(width, U * width)
        square = mul(d, d)
        fourth = mul(square, square)
        rest = fma(fourth, fma(fourth, Q(s[8]), fma(square, pair(d, s[7], s[6], dekker), pair(d, s[5], s[4], dekker), dekker), dekker),
                   fma(square, pair(d, s[3], s[2], dekker), pair(d, s[1], s[0], dekker), dekker), dekker)
        tail = mul(d, rest)
        s0, s0_low, s1, s1_low = (abs(value(w)) for w in row[5:9])
        assert tail.m + tail.e < s1 / 16
        linear = s1 + tail.m
        linear_low = add(Q(U * linear), Q(s1_low))
        step_ = width * linear
        assert step_ < s0 / 8
        step_low = fma(Q(width), Q(linear_low.m), Q(U * width * linear + U * step_, U * (U * width * linear + U * step_)), dekker)
        smooth_ = (s0 + step_) * (1 + U)
        smooth_low = add(Q(U * smooth_), add(Q(s0_low), Q(step_low.m)))
        product = width * smooth_
        product_low = fma(Q(width), Q(smooth_low.m), Q(U * width * smooth_ + U * product), dekker)
        absolute = (width * (tail.e + linear_low.e) + step_low.e + width * smooth_low.e + product_low.e
                    + width * error + width * least * rho_error)
        product_relative = absolute / (width * least)
        roundings = U * (U * (1 + kappa) + 2 * U * kappa) + 2 * U * U
        worst = max(worst, upper((logarithm + kappa * product_relative + roundings) / (1 - kappa)))
    return worst


def two64(dekker: bool) -> arb:
    """(-3, -2): (t - t_l)(t - t_r) R_2 with the rows of GAMMA_TWO_ROWS."""
    two = read("GAMMA_TWO")[0]
    step = arb(2) ** -51
    distances = []
    for root, words, end in ((ROOTS["left"], two[:3], arb(-45) / 16 + 3), (ROOTS["right"], two[3:], arb(-19) / 8 + 3)):
        nearest_ = nearest_point(root, arb(3) / 16, arb(5) / 8, step)
        distances.append((nearest_, abs(value(words[2]))))
    worst = arb(0)
    for k, row in enumerate(read("GAMMA_TWO_ROWS")):
        error, least, _ = TWO_ERRORS[k]
        a0, a0_low, a1, a1_low, a2, a2_low = (abs(value(w)) for w in row[:6])
        a = [abs(value(w)) for w in row[6:]]
        v = Q(arb(1) / 2)
        square = Q(arb(1) / 4)
        fourth = mul(square, square)
        eighth = mul(fourth, fourth)
        series = fma(eighth, fma(square, Q(a[10]), pair(v, a[9], a[8], dekker), dekker),
                     fma(fourth, fma(square, pair(v, a[7], a[6], dekker), pair(v, a[5], a[4], dekker), dekker),
                         fma(square, pair(v, a[3], a[2], dekker), pair(v, a[1], a[0], dekker), dekker), dekker), dekker)
        linear, quadratic = a1 / 2, a2 / 4
        assert linear < a0 / 16 and quadratic < a0 / 128
        partial = (a0 + linear) * (1 + U)
        ratio_ = (partial + quadratic) * (1 + U)
        errors = add(add(Q(U * partial), Q(U * ratio_)), add(Q(U * linear), Q(U * quadratic)))
        small = fma(Q(a2), Q(U / 4), fma(Q(a2_low), square, fma(Q(a1_low), v, Q(a0_low), dekker), dekker), dekker)
        cube = mul(square, v)
        low = fma(cube, series, add(errors, small), dekker)
        relative = upper((error + low.e + a2_low * U / 4) / least)
        ratio_low = upper((low.m + low.e) / least)
        # The factors: t - t_h exact, the low words within u(u|D| + |t_ll|)
        # plus the rest of the root (u|t_ll|), relative to the least |D|.
        factor_error = sum(2 * U * low_word / nearest_ + U * U for nearest_, low_word in distances)
        factor_low = 3 * U
        worst = max(worst, assembly(relative, ratio_low, factor_low, factor_error + 3 * U * U, dekker))
    return worst


def binary32() -> dict:
    """The relative errors of the binary64 values of the binary32 paths."""
    out = {}
    largest_central = upper(arb(8).lgamma())
    words = read("GAMMA_STIRLING")[0]
    constant_value = (2 * PI).log() / 2
    constant_error = abs(constant_value - value(read("LOG_ROOT_TWO_PI")[0][0]))
    h = literal("NEAR_ZERO32", "0.03125")
    rho = arb(7) / 8
    assert (1 - rho).gamma() < 8 and (1 + rho).gamma() < 8
    gamma_coeff = arb_series([1, 1], prec=9).gamma().coeffs()[1:]
    direct_words = read("GAMMA_NEAR_ZERO32")[0]
    assert direct_words == [nearest(c) for c in gamma_coeff]
    direct_error = 8 * (h / rho)**9 / (1 - h / rho) + sum(
        abs(c - value(w)) * h**k for k, (c, w) in enumerate(zip(gamma_coeff, direct_words, strict=True), 1)
    )
    assert 8 / (rho - h) < 10
    least_gamma = (-h).exp()
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        c1, c2, c3, c4, c5, c6, c7, c8 = [abs(value(w)) for w in direct_words]
        x = Q(h)
        square = Q(h * h)  # A binary32 significand square is exact in binary64.
        low = fma(square, pair(x, c3, c2, dekker), pair(x, c1, 1, dekker), dekker)
        high = fma(square, fma(square, Q(c8), pair(x, c7, c6, dekker), dekker), pair(x, c5, c4, dekker), dekker)
        polynomial = fma(mul(square, square), high, low, dekker)
        direct = (direct_error + polynomial.e) / least_gamma
        direct = upper(direct + U * (1 + direct))
        assert direct < arb(2)**-40
        # The consecutive binary32 magnitudes around reciprocal overflow bracket its midpoint.
        midpoint = arb(2)**128 - arb(2)**103
        assert (arb(2)**128 - 10) * (1 - direct) > midpoint
        assert (1 / (arb(2)**-128 + arb(2)**-149) + 10) * (1 + direct) < midpoint
        # Rows to degree 7: the truncation, the Estrin roundings, and the
        # product with the exact (x - 1)(x - 2) or x(x - 1).
        row = arb(0)
        for j in range(ROWS):
            k = [abs(value(read("GAMMA_TABLE")[j][i])) for i in (0, 2, 4, 5, 6, 7, 8, 9)]
            _, h = row_interval(j)
            t = Q(h)
            square = mul(t, t)
            value_ = fma(mul(square, square), fma(square, pair(t, k[7], k[6], dekker), pair(t, k[5], k[4], dekker), dekker),
                         fma(square, pair(t, k[3], k[2], dekker), pair(t, k[1], k[0], dekker), dekker), dekker)
            _, least, error32 = ROW_ERRORS[j]
            row = max(row, upper((error32 + value_.e) / least))
        central = row + 2 * U
        central_exp = upper(((central * largest_central * (1 + U)).exp() - 1) * (1 + NARROW_EXP) + NARROW_EXP)
        # |x| < 1/2: RN(1 + x) for |x| < 2^-29 moves R by at most a relative
        # 2^-52 (|R'/R| < 2 on the rows of [1/2, 3/2]); then L - ln|x|.
        shifted_abs = (row + 4 * U + arb(2) ** -52) * upper(arb("0.5").lgamma())
        shifted = upper((shifted_abs + NARROW_LOG * LN2 + 2 * U) / (LN2 + ROOTS["least"]))
        shifted_exp = upper(((shifted_abs * (1 + U)).exp() - 1) * (1 + NARROW_EXP) + NARROW_EXP + 2 * U)
        # Stirling to c_4: ln x from `evaluate`, rounded; the series in s; the
        # absolute error per interval.
        stirling_terms = []
        for a, b in stirling_grid(arb(8), constant("LOG_OVERFLOW32")):
            lnx = b.log()
            logarithm = Q(lnx * (1 + U), (LOGARITHM[dekker] + 1) * U * lnx)
            inverse = Q(1 / a, U / a)
            square = mul(inverse, inverse)
            fourth = mul(square, square)
            c = [abs(value(words[i])) for i in (0, 2, 3, 4, 5)]
            series = fma(fourth, fma(fourth, Q(c[4]), pair(square, c[3], c[2], dekker), dekker),
                         pair(square, c[1], c[0], dekker), dekker)
            mu = mul(inverse, series)
            truncation = abs(stirling_coefficient(5)) * a**-11 + sum(
                abs(stirling_coefficient(i) - value(words[0] if i == 0 else words[i + 1])) * a ** (-2 * i - 1)
                for i in range(5))
            inner = add(Q(constant_value, constant_error), mu)
            difference = add(inner, Q(b))
            # x - 1/2 is exact below 2^52 and within u x above.
            total = fma(Q(b, U * b if b > arb(2) ** 52 else 0), logarithm, difference, dekker)
            stirling_terms.append((a, b, upper(total.e + truncation)))
        stirling = max(upper(error / a.lgamma()) for a, b, error in stirling_terms if a < constant("LOG_OVERFLOW32"))
        stirling_exp = max(upper(((error * (1 + U)).exp() - 1) * (1 + NARROW_EXP) + NARROW_EXP)
                           for a, b, error in stirling_terms if a < constant("OVERFLOW32"))
        # Reflection, L = ln Gamma(y), y = 1 - x: below 8 within central |L|,
        # above within the Stirling terms. The sine is RN(h + l).
        sine = (HALF_TURNS[dekker] + 1) * U * (1 + U)
        terms = [(arb(3) / 2, arb(8), central * largest_central)] + [term for term in stirling_terms if term[0] < 2**23]
        # Gamma: only ln Gamma(y) <= 122 matters, since |sin pi x| >= |x| 2^-23
        # gives pi/|sin pi x| <= 2^24.6 and e^(-122) 2^24.6 < 2^-151, below
        # half the least subnormal, where the value, within 2^-30, rounds to 0.
        reflection_exp = max(upper(((eta * (1 + U)).exp() - 1) * (1 + EXPONENTIAL[dekker] * U)
                                   + EXPONENTIAL[dekker] * U + U + sine + 3 * U)
                             for a, b, eta in terms if a.lgamma() <= 122)
        # ln|Gamma| by reflection: ln(pi/|sin pi x|) from `evaluate` of the
        # rounded quotient, at most ln(pi 2^23/|x|); against 1/8 for x > -18,
        # and below -18 against max(far, ln Gamma(y) - that).
        reflection = arb(0)
        for a, b, eta in terms:
            largest = (PI * arb(2) ** 23 / max(a - 1, arb(1) / 2)).log()
            size = upper(b.lgamma())
            absolute = sine + 3 * U + LOGARITHM[dekker] * U * largest + eta + U * (size + U * largest) + U * U
            least = WINDOW if a < 19 else max(ROOTS["far"], lower(a.lgamma() - largest))
            reflection = max(reflection, upper(absolute / least))
        windows = windows32(dekker, row)
        out[label] = {"central": central, "shifted": shifted, "stirling": stirling, "reflection": reflection,
                      "direct gamma": direct,
                      "windows": windows, "central exp": central_exp, "shifted exp": shifted_exp,
                      "stirling exp": stirling_exp, "reflection exp": reflection_exp}
        print(f"binary32 {label}: " + ", ".join(f"{key} 2^{log2(v)}" for key, v in out[label].items()))
    return out


def windows32(dekker: bool, row_error32: arb) -> arb:
    """The windows and the rows of (-3, -2) in binary64 single words."""
    worst = arb(0)
    for row, (n, pole, q, _, largest, least, error32) in zip(read("GAMMA_ZEROS"), ZERO_ERRORS, strict=True):
        lo, hi = value(row[3]), value(row[4])
        nearest_ = nearest_point(q, lo, hi, grid(pole + q, True))
        if nearest_ is None:
            continue
        width = max(upper(lo - q), upper(hi - q))
        rho = width / abs(q)
        kappa = abs(q) * largest / (1 - rho / 2)
        d_error = U + (abs(value(row[2])) + U * abs(value(row[2]))) / nearest_
        rho_error = d_error + 2 * U * (1 + U)
        logarithm = (LN_1P[dekker] + 1) * U + rho_error / (1 - rho)
        s = [abs(value(row[i])) for i in (5, 7, 9, 10, 11, 12)]
        d = Q(width)
        horner = pair(d, s[5], s[4], dekker)
        for coefficient in (s[3], s[2], s[1], s[0]):
            horner = fma(d, horner, Q(coefficient), dekker)
        smooth_relative = (horner.e + error32) / least + d_error
        worst = max(worst, upper((logarithm + kappa * smooth_relative + U * (1 + kappa)) / (1 - kappa)))
    for k, row in enumerate(read("GAMMA_TWO_ROWS")):
        _, least, error32 = TWO_ERRORS[k]
        a = [abs(value(row[i])) for i in (0, 2, 4, 6, 7, 8, 9, 10, 11, 12)]
        v = Q(arb(1) / 2)
        square = mul(v, v)
        fourth = mul(square, square)
        value_ = fma(mul(fourth, fourth), pair(v, a[9], a[8], dekker),
                     fma(fourth, fma(square, pair(v, a[7], a[6], dekker), pair(v, a[5], a[4], dekker), dekker),
                         fma(square, pair(v, a[3], a[2], dekker), pair(v, a[1], a[0], dekker), dekker), dekker), dekker)
        two = read("GAMMA_TWO")[0]
        factors = sum((U + (abs(value(words[1])) * U + abs(value(words[2]))) / nearest_point(root, arb(3) / 16, arb(5) / 8, arb(2) ** -22))
                      for root, words in ((ROOTS["left"], two[:3]), (ROOTS["right"], two[3:])))
        worst = max(worst, upper((error32 + value_.e) / least + factors + 2 * U))
    return worst


def main() -> None:
    global SOURCE
    if "--write" in sys.argv:
        write()
        return
    SOURCE = (
        (HERE.parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + TABLES.read_text(encoding="utf-8")
        + "".join((HERE / name).read_text(encoding="utf-8") for name in ("gamma.rs", "gamma_reflection.rs"))
    )
    tables()
    thresholds()
    extended_errors()
    wide = binary64()
    narrow = binary32()
    gamma = max(max(v[k] for k in ("central exp", "shifted exp", "stirling exp", "reflection exp")) for v in wide.values())
    lgamma = max(max(v[k] for k in ("central", "shifted", "stirling", "far", "recurrence", "windows", "two", "large"))
                 for v in wide.values())
    gamma32 = max(max(v[k] for k in ("direct gamma", "central exp", "shifted exp", "stirling exp", "reflection exp"))
                  for v in narrow.values())
    lgamma32 = max(max(v[k] for k in ("central", "shifted", "stirling", "reflection", "windows")) for v in narrow.values())
    subnormal = max(v["subnormal"] for v in wide.values())
    assert gamma / U < arb(2) ** arb("-4.5") and lgamma / U < arb(2) ** -7
    assert (EXTENDED[True] + arb(2) ** -964) / U < arb(2) ** arb("-15.35")
    assert subnormal < arb(3) / 4 + arb(2) ** -5
    assert gamma32 / U32 < arb(2) ** -15 and lgamma32 / U32 < arb(2) ** -13
    print(f"binary64: gamma <= 0.5 + 2^{log2(gamma / U)} < 0.5 + 2^-4.5 ULP (subnormal"
          f" {subnormal.str(5, radius=False)} < 0.75 + 2^-5), lgamma <= 0.5 + 2^{log2(lgamma / U)} < 0.5 + 2^-7 ULP")
    print(f"binary32: gamma <= 0.5 + 2^{log2(gamma32 / U32)} < 0.5 + 2^-15 ULP,"
          f" lgamma <= 0.5 + 2^{log2(lgamma32 / U32)} < 0.5 + 2^-13 ULP")
    correction = max(8 * correction64(arb(8), dekker)[0] for dekker in (False, True))
    assert correction < arb(2) ** arb("-60.6")
    print(f"correction: mu within 2^{log2(correction)}/x < 2^-60.6/x for x >= 8")


def extended_errors() -> None:
    """The relative errors of `Reduction::extended` and `extended_sum` from
    `pow.py`: plain, with a low word |t| <= 2.02u s from |r| >= 2^-30, and
    from |r| >= 2^-20 for ln(1 + rho)."""
    path = HERE.parent.parent / "exponential" / "pow.py"
    spec = importlib.util.spec_from_file_location("pow", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with contextlib.redirect_stdout(io.StringIO()):
        poly = module.polynomial()
        log, const, _ = module.load_log()

    def addend(t: arb) -> tuple[arb, arb]:
        ell = arb("2.02") * U * (1 + t) * (1 + U)
        size = ell * (1 + t + t * t)
        error = U * U * (1 + t) + 5 * U * size + ell * t**4 / (1 - t) + ell * ell / 2
        return upper(size), upper(error)

    for dekker in (False, True):
        EXTENDED[dekker] = module.extended(log, const, poly, dekker)
        EXTENDED_SUM[dekker] = upper(max(EXTENDED[dekker], module.extended(
            log, const, poly, dekker, addend, arb(2) ** -30 * (1 - arb(2) ** -50)) * (1 + arb(2) ** -20)))
        EXTENDED_ONE[dekker] = module.extended(log, const, poly, dekker, addend, arb(2) ** -20 * (1 - arb(2) ** -30))
    print(f"extended: 2^{log2(EXTENDED[False])}, with a low word 2^{log2(EXTENDED_SUM[False])},"
          f" from 2^-20: 2^{log2(EXTENDED_ONE[False])} (Fma)")


EXTENDED: dict = {}
EXTENDED_SUM: dict = {}
EXTENDED_ONE: dict = {}


if __name__ == "__main__":
    main()
