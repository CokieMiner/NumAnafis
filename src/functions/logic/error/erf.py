"""Generate the tables of `erf.rs` and certify them with the thresholds and
the error sums of `erf.md` (erf, erfc, erfcx).

The words are read from `tables/erf.rs` and `erf.rs`.

1. The tables equal the generated rows. ERF_ODD holds the interpolant of
   g(s) = erf(sqrt s)/sqrt s of degree 7 at the Chebyshev nodes of [0, 1/16];
   row k of ERF_TABLE the interpolant of erf(c + v/16), c = (k + 9/2)/16, of
   degree 9 at the Chebyshev nodes of [-1/2, 1/2], for k = 0, ..., 90; row j
   of ERFC_TABLE the interpolant of F(c + t), F(x) = e^(x^2) erfc x, of
   degree 10 at the Chebyshev nodes of [-h, h], where the interval
   [2^e(1 + i/16), 2^e(1 + (i + 1)/16)) has j = 16(e + 1) + i, half-width
   h = 2^(e - 5), and middle c, for j = 0, ..., 95. Each coefficient is the
   nearest binary64 value of the interpolant's, and the first two are double
   words (with the nearest binary64 value of the rest). ERF_ODD32 and
   ERF_TABLE32 (rows 0 to 58) hold the interpolants of degrees 5 and 6 on the
   same intervals, and ERFC_TABLE32 those of degree 8 on eight intervals per
   binade (j = 8(e + 1) + i, h = 2^(e - 4), rows 0 to 47), single words.
   Row k + 8 of ERFCX_TABLE holds the interpolant of F(k/16 + t) of degree 10
   at the Chebyshev nodes of [-1/32, 1/32], k = -8, ..., 8, the first two
   coefficients as double words; row k + 4 of ERFCX_TABLE32 that of
   F(k/8 + t) of degree 8 on [-1/16, 1/16], k = -4, ..., 4, single words.
2. The approximation errors: max |p - f|/min f over each interval. The
   function is expanded at the middle of the interval to 24 terms, with the
   Cauchy bound of the rest: |erf z| <= (2/sqrt pi)|z| e^((Im z)^2), and
   |F(z)| <= F(Re z) <= 1 for Re z >= 0, so |F(z)| <= 2e^(|z|^2) + 1
   elsewhere; g has an alternating series. The
   difference is bounded on 64 pieces by its expansion at their middles.
3. The thresholds: SATURATION, DOUBLED, and UNDERFLOW are the least binary64
   values w with erfc w <= 2^-54, 2^-53, and 2^-1075, the binary32 ones the
   least binary32 values with erfc w <= 2^-25, 2^-24, and 2^-150, OVERFLOW
   the least binary64 value with erfcx(-w) above the overflow threshold, and
   the tables have a row for every operand below them. Next to the overflow
   threshold of each format, erfcx(-w) stays farther from it than the
   relative errors of the kernels. The ranges of `erf.md`:
   the Fast2Sum conditions, and the normal range of the binary64 complement
   below 25.
4. The error sums of `erf.md` for both multipliers: every rounded operation
   adds u times the bound on its operand magnitude plus the propagated error,
   on every row (for the binary64 complement, on 8 pieces of each row).

Every certified quantity is a ball of python-flint `arb`, which rounds
outward.

Run: .venv/bin/python -I erf.py            (certify)
     .venv/bin/python -I erf.py --write    (rewrite `tables/erf.rs`)
"""

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import arb, arb_poly, arb_series, ctx

ctx.prec = 320
ctx.cap = 32
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "error" / "erf.rs"
U = arb(2) ** -53
U32 = arb(2) ** -24
PI = arb.pi()
LN2 = arb(2).log()
TERMS = 24
PIECES = 64
# exp.md and pow.md: e^(-x^2) = s(1 + T*) with |t| <= 0.0027113 and
# |t - T*| <= 0.00567u for `Power::reduce_sum`, both multipliers; the binary32
# reduction gives a binary64 value within 2^-42.1 of the exponential.
TAIL = arb("0.0027113")
TAIL_ERROR = arb("0.00567") * U
EXP32 = arb(2) ** arb("-42.1")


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


def widen(word: int) -> int:
    """The binary64 word of the binary32 value of a word."""
    return int.from_bytes(struct.pack(">d", struct.unpack(">f", word.to_bytes(4, "big"))[0]), "big")


def erf_middle(k: int) -> arb:
    return arb(2 * k + 9) / 32


def erfc_interval(j: int, count: int) -> tuple[arb, arb]:
    """The middle c and half-width h of row j of a table of the complement
    with `count` rows per binade."""
    e, i = j // count - 1, j % count
    h = arb(2) ** e / (2 * count)
    return arb(2) ** e * (1 + arb(i) / count) + h, h


def centered(name: str, row: int) -> tuple[arb, arb]:
    """The center k/n and half-width 1/(2n) of row k + n/2 of a table of F on
    (-1/2, 1/2): n = 16, or 8 for binary32."""
    count = 8 if name.endswith("32") else 16
    return arb(row - count // 2) / count, arb(1) / (2 * count)


def per_binade(name: str) -> int:
    return 8 if name.endswith("32") else 16


def scaled(x):
    """F(x) = e^(x^2) erfc x, for a ball or a series."""
    return (x * x).exp() * x.erfc()


def odd_function(s: arb) -> arb:
    root = s.sqrt()
    return root.erf() / root


# (name, degree, whether c0 and c1 are double words, rows); the variable is s,
# v, or t of `erf.md`.
LAYOUT = [
    ("ERF_ODD", 7, True, 1),
    ("ERF_ODD32", 5, False, 1),
    ("ERF_TABLE", 9, True, 91),
    ("ERF_TABLE32", 6, False, 59),
    ("ERFC_TABLE", 10, True, 96),
    ("ERFC_TABLE32", 8, False, 48),
    ("ERFCX_TABLE", 10, True, 17),
    ("ERFCX_TABLE32", 8, False, 9),
]


def interval(name: str, row: int):
    """The function of the variable, its interval, and the bounds of the
    function on it (the least value, then the largest)."""
    if name.startswith("ERF_ODD"):
        return odd_function, arb(0), arb(1) / 16, odd_function(arb(1) / 16), 2 / PI.sqrt()
    if name.startswith("ERF_TABLE"):
        c = erf_middle(row)
        return (lambda v: (c + v / 16).erf()), -arb(1) / 2, arb(1) / 2, (c - arb(1) / 32).erf(), (c + arb(1) / 32).erf()
    c, h = centered(name, row) if name.startswith("ERFCX") else erfc_interval(row, per_binade(name))
    return (lambda t: scaled(c + t)), -h, h, scaled(c + h), scaled(c - h)


def interpolant(function, lo: arb, hi: arb, degree: int) -> list[arb]:
    count = degree + 1
    nodes = [(lo + hi) / 2 + (hi - lo) / 2 * (PI * (2 * i + 1) / (2 * count)).cos() for i in range(count)]
    coefficients = arb_poly.interpolate(nodes, [function(x) for x in nodes]).coeffs()
    assert len(coefficients) == count
    return coefficients


def generate() -> dict[str, list[list[int]]]:
    tables = {}
    for name, degree, doubled, rows in LAYOUT:
        out = []
        for row in range(rows):
            function, lo, hi, _, _ = interval(name, row)
            words = []
            for i, coefficient in enumerate(interpolant(function, lo, hi, degree)):
                high = nearest(coefficient)
                words.append(high)
                if doubled and i < 2:
                    words.append(nearest(coefficient - value(high)))
            out.append(words)
        tables[name] = out
    return tables


DOCS = {
    "ERF_ODD": ["The interpolant of $\\operatorname{erf}(\\sqrt s)/\\sqrt s$ of degree 7 at the",
                "Chebyshev nodes of $[0, 1/16]$: $c_{0}$ and $c_{1}$ as double words (the",
                "nearest binary64 value and that of the rest), then $c_{2}, \\dots, c_{7}$."],
    "ERF_ODD32": ["The same interpolant of degree 5, in single words."],
    "ERF_TABLE": ["For $k = 0, \\dots, 90$: the interpolant of $\\operatorname{erf}(c + v/16)$,",
                  "$c = (k + 9/2)/16$, of degree 9 at the Chebyshev nodes of",
                  "$[-1/2, 1/2]$: $a_{0}$ and $a_{1}$ as double words, then",
                  "$a_{2}, \\dots, a_{9}$."],
    "ERF_TABLE32": ["The same interpolants of degree 6 for $k = 0, \\dots, 58$, in single",
                    "words."],
    "ERFC_TABLE": ["For the interval $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row",
                   "$16(e + 1) + i$ for $e = -1, \\dots, 4$: the interpolant of",
                   "$F(c + t) = e^{(c + t)^2}\\operatorname{erfc}(c + t)$ of degree 10 at the",
                   "Chebyshev nodes of $[-h, h]$, $c$ the middle and $h = 2^{e - 5}$:",
                   "$b_{0}$ and $b_{1}$ as double words, then $b_{2}, \\dots, b_{10}$."],
    "ERFC_TABLE32": ["For the interval $[2^e(1 + i/8), 2^e(1 + (i + 1)/8))$, row $8(e + 1) + i$",
                     "for $e = -1, \\dots, 4$: the interpolant of $F(c + t)$ of degree 8 at the",
                     "Chebyshev nodes of $[-h, h]$, $h = 2^{e - 4}$, in single words."],
    "ERFCX_TABLE": ["For $k = -8, \\dots, 8$, row $k + 8$: the interpolant of $F(k/16 + t)$ of",
                    "degree 10 at the Chebyshev nodes of $[-1/32, 1/32]$: $b_{0}$ and $b_{1}$ as",
                    "double words, then $b_{2}, \\dots, b_{10}$."],
    "ERFCX_TABLE32": ["For $k = -4, \\dots, 4$, row $k + 4$: the interpolant of $F(k/8 + t)$ of",
                      "degree 8 at the Chebyshev nodes of $[-1/16, 1/16]$, in single words."],
}


def hex_word(word: int) -> str:
    return "0x" + "_".join(f"{word:016x}"[k : k + 4] for k in range(0, 16, 4))


def write() -> None:
    """Write `tables/erf.rs` from the generated rows."""
    out = [
        "//! The tables of the error function kernels (`error/erf.rs`), generated",
        "//! and certified by `error/erf.py`.",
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
    print(f"tables/erf.rs: {len(LAYOUT)} tables written")


SOURCE = ""
OMEGA = (2 - U) * arb(2) ** 1023
OMEGA32 = (2 - U32) * arb(2) ** 127
# pow.md: the value 2^m T_h (1 + t) of `Power::reduce_sum` before its last
# rounding, with `Dekker`.
EXPONENTIAL = arb("0.008403") * U


def read(name: str) -> list[list[int]]:
    """The rows of the constant or static `name`."""
    body = re.search(rf"const {name}\b.*?= (.*?);\n", SOURCE, re.S)
    assert body is not None, name
    rows = re.findall(r"\[(0x[^\[\]]*)\]", body.group(1)) or [body.group(1)]
    return [[int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", row)] for row in rows]


def constant(name: str) -> int:
    body = re.search(rf"const {name}: f64 = f64::from_bits\(0x([0-9a-f_]+)\);", SOURCE)
    assert body is not None, name
    return int(body.group(1).replace("_", ""), 16)


def coefficients(row: list[int], doubled: bool) -> list[arb]:
    """The values of the coefficients of a row, double words summed."""
    out, i = [], 0
    while i < len(row):
        if len(out) < 2 and doubled:
            out.append(value(row[i]) + value(row[i + 1]))
            i += 2
        else:
            out.append(value(row[i]))
            i += 1
    return out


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


def taylor(name: str, row: int, hi: arb) -> tuple[list[arb], arb]:
    """The first TERMS coefficients of the function in the variable at the
    middle of the interval, and the bound of the rest on the interval."""
    if name.startswith("ERF_ODD"):
        series = [2 / PI.sqrt() * (-1) ** k / (arb(k).fac() * (2 * k + 1)) for k in range(TERMS + 1)]
        return series[:TERMS], upper(series[TERMS]) * hi**TERMS
    if name.startswith("ERF_TABLE"):
        c = erf_middle(row)
        series = arb_series([c, arb(1) / 16], prec=TERMS).erf().coeffs()
        # Cauchy on the disk of radius 1 in x (16 in v); |v| <= 1/2.
        bound = 2 / PI.sqrt() * (c + 1) * arb(1).exp()
        return series, upper(bound * (arb(1) / 32) ** TERMS * 32 / 31)
    if name.startswith("ERFCX"):
        c, h = centered(name, row)
        series = scaled(arb_series([c, 1], prec=TERMS)).coeffs()
        # Cauchy on the disk of radius 1, where |z| <= 3/2 and
        # |F(z)| <= 2e^(|z|^2) + 1.
        return series, upper((2 * (arb(9) / 4).exp() + 1) * h**TERMS / (1 - h))
    c, h = erfc_interval(row, per_binade(name))
    series = scaled(arb_series([c, 1], prec=TERMS)).coeffs()
    # Cauchy on the disk of radius c, inside Re z >= 0 where |F| <= 1.
    ratio = h / c
    return series, upper(ratio**TERMS / (1 - ratio))


def approximation(name: str, row: int, polynomial: list[arb]) -> arb:
    """max |p - f| over the interval of the row."""
    _, lo, hi, _, _ = interval(name, row)
    series, rest = taylor(name, row, hi)
    difference = [(polynomial[i] if i < len(polynomial) else 0) - series[i] for i in range(TERMS)]
    return deviation(difference, lo, hi) + rest


class Q:
    """A computed quantity: a bound on the magnitude of its ideal value and on
    the distance of the computed value from it."""

    def __init__(self, magnitude, error=0) -> None:
        self.m = upper(magnitude)
        self.e = upper(error)


def rounded(magnitude: arb, error: arb, unit: arb = U) -> Q:
    return Q(magnitude, error + unit * (magnitude + error))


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


def estrin(x: Q, square: Q, fourth: Q, c: list[arb], dekker: bool) -> Q:
    """The series of the kernel over c (2 to 13 coefficients), in the order of
    `erf.rs`: pairs c_i + c_(i+1) x, joined by x^2, then by x^4."""
    pairs = [pair(x, c[i + 1], c[i], dekker) if i + 1 < len(c) else Q(abs(c[i])) for i in range(0, len(c), 2)]
    if len(pairs) == 1:
        return pairs[0]
    if len(c) == 6:  # odd: P0 + s^2 (P1 + s^2 P2)
        return fma(square, fma(square, pairs[2], pairs[1], dekker), pairs[0], dekker)
    if len(c) == 7:  # table32: P0 + v^2 P1 + v^4 (P2 + v^2 a6)
        return fma(fourth, fma(square, pairs[3], pairs[2], dekker), fma(square, pairs[1], pairs[0], dekker), dekker)
    if len(c) == 8:  # table: Q0 + v^4 Q1
        return fma(fourth, fma(square, pairs[3], pairs[2], dekker), fma(square, pairs[1], pairs[0], dekker), dekker)
    if len(c) == 9:  # scaled: P0 + t^2 P1 + t^4 (P2 + t^2 P3 + t^4 c8)
        inner = fma(fourth, pairs[4], fma(square, pairs[3], pairs[2], dekker), dekker)
        return fma(fourth, inner, fma(square, pairs[1], pairs[0], dekker), dekker)
    raise AssertionError(len(c))


def powers(x: arb) -> tuple[Q, Q, Q]:
    """The exact variable, its square, and its fourth power."""
    variable = Q(x)
    square = mul(variable, variable)
    return variable, square, mul(square, square)


def head_low(c: list[arb], variable: Q, square: Q, fourth: Q, dekker: bool, words: list[int]) -> tuple[Q, Q]:
    """head + low of the binary64 kernels: c0 + c1 x as a double word
    (Fast2Sum) and low = RN(x^2 series + RN(c1_l x + rest)); for ERF_ODD the
    caller adds c1 s_l. Returns head and low with the error of head + low
    against the polynomial at x (all in `low`)."""
    c0, c0_low, c1, c1_low = value(words[0]), value(words[1]), value(words[2]), value(words[3])
    x = variable.m
    assert upper(c1) * x < lower(c0)  # Fast2Sum
    product = abs(c1) * x
    head = Q((abs(c0) + product) * (1 + U))
    split = U * head.m  # c0 + c1 x - head, exact
    product_error = U * product
    inner = add(Q(product_error), Q(abs(c0_low)))
    rest = add(Q(split), inner)
    linear = fma(variable, Q(abs(c1_low)), rest, dekker)
    series = estrin(variable, square, fourth, c[2:], dekker)
    return head, fma(square, series, linear, dekker)


def odd64(dekker: bool) -> tuple[arb, arb]:
    """Relative error of h + l against erf a, a in [2^-900, 1/4), and the
    bound on |l|/a."""
    words = read("ERF_ODD")[0]
    c = coefficients(words, True)
    least = odd_function(arb(1) / 16)
    s = arb(1) / 16
    variable, square, fourth = powers(s)
    # With s_l = a^2 - s, |s_l| <= u s: c1 s_l joins `rest` first.
    c1 = value(words[2])
    assert upper(c1) * s < lower(value(words[0]))  # Fast2Sum
    product = abs(c1) * s
    head = Q((abs(value(words[0])) + product) * (1 + U))
    rest = add(Q(U * head.m), add(Q(U * product), Q(abs(value(words[1])))))
    rest = fma(Q(abs(c1)), Q(U * s), rest, dekker)
    linear = fma(variable, Q(abs(value(words[3]))), rest, dekker)
    series = estrin(variable, square, fourth, c[2:], dekker)
    low = fma(square, series, linear, dekker)
    # The polynomial at s + s_l, against the computed one at s: c1_l s_l and the
    # change of s^2 q(s), |d/ds s^2 q| <= sum k |c_k| s^(k-1).
    slope = sum(k * abs(c[k]) * s ** (k - 1) for k in range(2, len(c)))
    shift = U * s * (abs(value(words[3])) + slope * (1 + U))
    # l = M::mul_add(a, low, error), |error| <= u a |head|, over a.
    final = rounded(low.m + U * head.m, low.e + (U * (low.m + low.e) if dekker else 0))
    # Below 2^-485 operations on values under 2^-970 round within 2^-1075
    # each and enter h + l with factors below 2; fewer than 32 of them.
    underflow = arb(2) ** -1069
    error = (final.e + shift + underflow + APPROXIMATION["ERF_ODD"][0]) / lower(least)
    return upper(error), upper(final.m + final.e)


def table64(dekker: bool, row: int) -> tuple[arb, arb]:
    """Relative error of h + l against erf a on row k, and the bound on |l|."""
    words = read("ERF_TABLE")[row]
    c = coefficients(words, True)
    variable, square, fourth = powers(arb(1) / 2)
    _, low = head_low(c, variable, square, fourth, dekker, words)
    _, _, _, least, _ = interval("ERF_TABLE", row)
    return upper((low.e + APPROXIMATION["ERF_TABLE"][row]) / lower(least)), upper(low.m + low.e)


def scaled64(dekker: bool, row: int) -> arb:
    """Relative error of the binary64 complement on row j before the last
    rounding: the scaled complement h + l, then the assembly of `erf.md` in
    units of the scale s, on 8 pieces of [-h, h] (F decreases)."""
    words = read("ERFC_TABLE")[row]
    c = coefficients(words, True)
    middle, h = erfc_interval(row, 16)
    worst = arb(0)
    for piece in range(8):
        start, end = -h + h * piece / 4, -h + h * (piece + 1) / 4
        variable, square, fourth = powers(max(abs(start), abs(end)))
        head, low = head_low(c, variable, square, fourth, dekker, words)
        least, largest = scaled(middle + end), scaled(middle + start)
        # |h + l - F| <= relative F, |h + l| <= total, |l| <= small.
        relative = (low.e + APPROXIMATION["ERFC_TABLE"][row]) / lower(least)
        total = largest * (1 + relative)
        small = low.m + low.e
        sigma = total * (1 + U)
        # inner = M::mul_add(t, RN(h + l), l) against t (h + l) + l.
        product = TAIL * sigma * (1 + U) if dekker else TAIL * sigma
        inner = (product + small) * (1 + U)
        inner_error = TAIL * U * total + U * (product + small) + (U * TAIL * sigma if dekker else 0)
        # corr = M::mul_add(s, inner, error) with |error| <= u |h| s.
        scaled_inner = inner * (1 + U) if dekker else inner
        corr_error = U * (scaled_inner + U * head.m) + (U * inner if dekker else 0)
        absolute = largest * (relative * (1 + TAIL) + TAIL_ERROR) + inner_error + corr_error
        worst = max(worst, upper(absolute / (lower(least) * (1 - TAIL - TAIL_ERROR))))
    return worst


def binary64() -> dict:
    """The relative errors of the binary64 paths and their bounds in ULP."""
    out = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        odd, odd_low = odd64(dekker)
        rows = [table64(dekker, k) for k in range(91)]
        table = max(error for error, _ in rows)
        scaled_error = max(scaled64(dekker, j) for j in range(92))
        # 1 - erf x: RN(e - l) adds u (|e| + |l|) with |e| <= 2u; relative to
        # erfc x: 1 - erf a for 0 < x < 1/2, 1 + erf a for x < 0.
        quarter = arb(1) / 4
        odd_absolute = odd * quarter.erf() + U * (2 * U + quarter * odd_low)
        odd_one = odd_absolute / (1 - quarter.erf())
        minus = []
        for k, (error, low) in enumerate(rows):
            _, _, _, least, largest = interval("ERF_TABLE", k)
            absolute = error * largest + U * (2 * U + low)
            negative = absolute / (1 + least)
            positive = absolute / (1 - largest) if k <= 3 else arb(0)
            minus.append(max(upper(negative), upper(positive)))
        one = max(upper(odd_one), max(minus))
        x = scaled_x64(dekker)
        out[label] = {"odd": odd, "table": table, "scaled": scaled_error, "one": one, "x": x}
        print(f"binary64 {label}: erf odd 2^{log2(odd)}, table 2^{log2(table)}; erfc 1 - erf 2^{log2(one)},"
              f" scaled 2^{log2(scaled_error)}; erfcx table 2^{log2(x['table'])}, asymptotic"
              f" 2^{log2(x['asymptotic'])}, below 1/2 2^{log2(x['centered'])}, negative 2^{log2(x['negative'])}")
    erf = max(max(v["odd"], v["table"]) for v in out.values())
    erfc = max(max(v["one"], v["scaled"]) for v in out.values())
    erfcx = max(max(v["x"].values()) for v in out.values())
    # From -25 to OVERFLOW: the exponential of pow.md with Dekker, F below
    # 2^-900 of the value.
    erfcx = max(erfcx, EXPONENTIAL)
    print(f"binary64: erf <= 0.5 + 2^{log2(2**53 * erf)} ULP, erfc <= 0.5 + 2^{log2(2**53 * erfc)} ULP,"
          f" erfcx <= 0.5 + 2^{log2(2**53 * erfcx)} ULP")
    return {"erf": erf, "erfc": erfc, "erfcx": erfcx}


def binary32() -> dict:
    """The relative errors of the binary64 values of the binary32 paths."""
    out = {}
    for dekker in (False, True):
        c = [value(w) for w in read("ERF_ODD32")[0]]
        s = arb(1) / 16
        # s = a^2 is exact: 24 bits squared.
        variable, square, fourth = powers(s)
        polynomial = estrin(variable, square, fourth, c, dekker)
        least = odd_function(s)
        odd = (polynomial.e + APPROXIMATION["ERF_ODD32"][0]) / lower(least)
        odd = upper(odd * (1 + U) + U)  # times a
        variable, square, fourth = powers(arb(1) / 2)
        table = arb(0)
        minus = arb(0)
        for k in range(59):
            c = [value(w) for w in read("ERF_TABLE32")[k]]
            p = estrin(variable, square, fourth, c, dekker)
            _, _, _, least, largest = interval("ERF_TABLE32", k)
            error = upper((p.e + APPROXIMATION["ERF_TABLE32"][k]) / lower(least))
            table = max(table, error)
            negative = (error * largest) * (1 + U) / (1 + least) + U
            positive = (error * largest) * (1 + U) / (1 - largest) + U if k <= 3 else arb(0)
            minus = max(minus, upper(negative), upper(positive))
        quarter = arb(1) / 4
        minus = max(minus, upper(odd * quarter.erf() * (1 + U) / (1 - quarter.erf()) + U))
        scaled_error = arb(0)
        rows = arb(0)
        negative = arb(0)
        for j in range(48):
            c = [value(w) for w in read("ERFC_TABLE32")[j]]
            middle, h = erfc_interval(j, 8)
            variable_t, square_t, fourth_t = powers(h)
            p = estrin(variable_t, square_t, fourth_t, c, dekker)
            _, _, _, least, _ = interval("ERFC_TABLE32", j)
            error = upper((p.e + APPROXIMATION["ERFC_TABLE32"][j]) / lower(least))
            rows = max(rows, error)
            if j <= 34:
                scaled_error = max(scaled_error, upper((1 + EXP32) * (1 + error) * (1 + U) - 1))
            if middle - h < 10:
                start = middle - h
                e, f = (start * start).exp(), scaled(start)
                absolute = 2 * e * (EXP32 + U) + error * f * (1 + U)
                negative = max(negative, upper(absolute / (2 * e - f) + U))
        # erfcx: the rows; the asymptotic series from 32 (terms to n = 4, the
        # first omitted 945/32 r^5, r <= 2^-10, and a few roundings of the
        # small terms); the centered rows below 1/2; 2e^(x^2) - F(-x) to -10.
        asymptotic = arb(945) / 32 * arb(2) ** -50 + 6 * U
        centered_error = arb(0)
        for k in range(9):
            c = [value(w) for w in read("ERFCX_TABLE32")[k]]
            _, _, h, least, _ = interval("ERFCX_TABLE32", k)
            variable_t, square_t, fourth_t = powers(h)
            p = estrin(variable_t, square_t, fourth_t, c, dekker)
            centered_error = max(centered_error, upper((p.e + APPROXIMATION["ERFCX_TABLE32"][k]) / lower(least)))
        erfcx = max(rows, asymptotic, centered_error, negative)
        label = "Dekker" if dekker else "Fma"
        out[label] = {"erf": max(odd, table), "erfc": max(minus, scaled_error), "erfcx": erfcx}
        print(f"binary32 {label}: erf odd 2^{log2(odd)}, table 2^{log2(table)}; erfc 1 - erf 2^{log2(minus)},"
              f" scaled 2^{log2(scaled_error)}; erfcx 2^{log2(erfcx)}")
    erf = max(v["erf"] for v in out.values())
    erfc = max(v["erfc"] for v in out.values())
    erfcx = max(v["erfcx"] for v in out.values())
    print(f"binary32: erf <= 0.5 + 2^{log2(2**24 * erf)} ULP, erfc <= 0.5 + 2^{log2(2**24 * erfc)} ULP,"
          f" erfcx <= 0.5 + 2^{log2(2**24 * erfcx)} ULP")
    return {"erf": erf, "erfc": erfc, "erfcx": erfcx}


def scaled_rows64(name: str, dekker: bool, row: int) -> tuple[arb, arb, arb]:
    """The relative error of h + l against F on a row of ERFC_TABLE or
    ERFCX_TABLE, and bounds on |h| and |l|."""
    words = read(name)[row]
    _, _, h, least, _ = interval(name, row)
    variable, square, fourth = powers(h)
    head, low = head_low(coefficients(words, True), variable, square, fourth, dekker, words)
    return upper((low.e + APPROXIMATION[name][row]) / lower(least)), head.m, upper(low.m + low.e)


def assembly(relative: arb, total: arb, high: arb, small: arb, dekker: bool) -> arb:
    """The absolute error, in units of the scale s, of `Gaussian::product` on
    h + l with |h + l - G| <= relative G, |h + l| <= total, |h| <= high,
    |l| <= small: RN(h + l) times t, w = RN(t RN(h + l) + l), and
    RN(s w + P_e), without the error of t."""
    sigma = total * (1 + U)
    product = TAIL * sigma * (1 + U) if dekker else TAIL * sigma
    inner = (product + small) * (1 + U)
    inner_error = TAIL * U * total + U * (product + small) + (U * TAIL * sigma if dekker else 0)
    scaled_inner = inner * (1 + U) if dekker else inner
    return upper(inner_error + U * (scaled_inner + U * high) + (U * inner if dekker else 0))


def scaled_x64(dekker: bool) -> dict:
    """The relative errors of binary64 erfcx before the last rounding: the
    rows from 1/2 to 32, the asymptotic series from 32, the centered rows
    below 1/2, and 2 e^(x^2) - F(-x) to the left of -1/2."""
    rows = [scaled_rows64("ERFC_TABLE", dekker, j) for j in range(96)]
    table = max(error for error, _, _ in rows)
    # Asymptotic: r = RN(RN(1/x)^2) within 3.01u relative, r <= 2^-10;
    # Q(r) = sum (-1)^n (2n - 1)!!/2^n r^(n - 1), n = 1..7, by Horner in r^2
    # over the pairs; the truncation after n = 7 is at most the first omitted
    # term 2027025/256 r^8 (alternating series).
    r = arb(2) ** -10
    q = [(-1) ** n * arb(int(__import__("math").prod(range(1, 2 * n, 2)))) / 2**n for n in range(1, 8)]
    variable, square, _ = powers(r)
    pairs = [pair(variable, q[i + 1], q[i], dekker) for i in (0, 2, 4)] + [Q(abs(q[6]))]
    series = fma(square, fma(square, fma(square, pairs[3], pairs[2], dekker), pairs[1], dekker), pairs[0], dekker)
    rq = mul(Q(r, U * r * arb("3.01")), series)
    # In units of c = 1/sqrt(pi) (c_l <= u c): RN(c rq + c_l); with v = RN(1/x),
    # q = RN(c v) and rho = c - qx exact (|rho| <= 2.01u c), the correction
    # RN(RN(rho + that) v) in units of c/x (v adds u relative), and q + correction
    # equals (c + c_l)(1 + rq)/x up to c_l rq and the roundings.
    low = rounded(rq.m + U, rq.e + (U * rq.m if dekker else 0))
    correction = rounded(arb("2.01") * U + low.m, low.e)
    correction = rounded(correction.m, correction.e + U * (correction.m + correction.e))
    truncation = arb(2027025) / 256 * r**8
    asymptotic = upper((correction.e + U * rq.m + truncation * (1 + U)) / (1 - rq.m - correction.m))
    centered_error = max(scaled_rows64("ERFCX_TABLE", dekker, k)[0] for k in range(17))
    # Left of -1/2: V = 2s(1 + t) - (h + l) on the rows of a = |x| up to 25,
    # with E = e^(a^2) = s(1 + T*), 2s <= 2E/(1 - tau - eps_t).
    negative = arb(0)
    for j, (relative, high, low) in enumerate(rows):
        middle, h = erfc_interval(j, 16)
        if middle - h >= 25:
            break
        start = middle - h
        e = (start * start).exp()
        f = scaled(start)
        double = 2 * e / (1 - TAIL - TAIL_ERROR)
        inner = (double * TAIL + low) * (1 + U) + (U * double * TAIL if dekker else 0)
        absolute = double * TAIL_ERROR + relative * f + U * inner + (U * double * TAIL if dekker else 0) + \
            U * (U * double + inner) * (1 + U)
        negative = max(negative, upper(absolute / (2 * e - f)))
    return {"table": table, "asymptotic": asymptotic, "centered": centered_error, "negative": negative}


APPROXIMATION: dict[str, list[arb]] = {}


def tables() -> None:
    generated = generate()
    for name, degree, doubled, rows in LAYOUT:
        stored = read(name)
        assert stored == generated[name], f"tables/erf.rs: {name} differs from the generated rows"
        errors = [approximation(name, row, coefficients(words, doubled)) for row, words in enumerate(stored)]
        APPROXIMATION[name] = errors
        relative = max(error / lower(interval(name, row)[3]) for row, error in enumerate(errors))
        print(f"{name}: {len(stored)} rows of degree {degree}, |p - f| <= 2^{log2(relative)} f")


def least_word(limit: arb, narrow: bool) -> int:
    """The least positive binary64 (binary32) word w with erfc w <= limit."""
    low, high = (0x3F80_0000, 0x4130_0000) if narrow else (0x3FF0_0000_0000_0000, 0x4040_0000_0000_0000)

    def below(word: int) -> bool:
        x = value(widen(word) if narrow else word)
        result = x.erfc()
        assert not (result.lower() <= limit.upper() and result.upper() >= limit.lower()), hex(word)
        return result < limit

    assert not below(low) and below(high)
    while high - low > 1:
        middle = (low + high) // 2
        if below(middle):
            high = middle
        else:
            low = middle
    return widen(high) if narrow else high


def thresholds() -> None:
    for name, limit, narrow in (("SATURATION", 54, False), ("DOUBLED", 53, False), ("UNDERFLOW", 1075, False),
                                ("SATURATION32", 25, True), ("DOUBLED32", 24, True), ("UNDERFLOW32", 150, True)):
        word = least_word(arb(2) ** -limit, narrow)
        assert constant(name) == word, f"{name}: erf.rs has {constant(name):#x}, the least operand is {word:#x}"
        print(f"{name} = {value(word).str(10, radius=False)}: the least operand with erfc <= 2^-{limit}")
    # The rows: the operands below the thresholds reach rows 90, 58 of the
    # tables of erf, and rows 45, 34 of those of the complement.
    # The predecessor of a binary32 value is 2^29 binary64 words below it.
    for name, step, rows in (("SATURATION", 1, 91), ("SATURATION32", 1 << 29, 59)):
        position = 16 * value(constant(name) - step) - arb(9) / 2
        assert position - position.floor() != arb(1) / 2
        assert int((position + arb(1) / 2).floor().unique_fmpz()) == rows - 1, name
    for name, step, shift, last in (("UNDERFLOW", 1, 48, 91), ("UNDERFLOW32", 1 << 29, 49, 34)):
        assert ((constant(name) - step) >> shift) - (0x3FE0_0000_0000_0000 >> shift) == last, name
    assert value(constant("DOUBLED")) < value(constant("SATURATION"))
    assert value(constant("DOUBLED32")) < value(constant("SATURATION32"))
    # NORMAL = 25: x^2 < 625 gives k >= -625 * 128/ln 2 - 1 and m >= -902, and
    # F(25) > 2^-6, so the product of the scale and h and its error are
    # normal: the exponents sum to at least -908 > -970.
    assert -625 * 128 / LN2 - 1 > -902 * 128
    assert scaled(arb(25)) > arb(2) ** -6
    # x < 28: x^2 < 784, so |k| < 2^18 for `Power::reduce_sum`; the low word of
    # x^2 is at most 2^-43.
    assert 784 * 128 / LN2 + 1 < 2**18
    print("rows: erf to ERF_TABLE 90, ERF_TABLE32 58; erfc to ERFC_TABLE 91, ERFC_TABLE32 34;"
          " below 25 m >= -902 and F > 2^-6")
    # OVERFLOW: erfcx(-a) = 2e^(a^2) - F(a) increases; the least operand whose
    # value reaches Omega, and both neighbours of the crossing farther than
    # 2^-56 from it. Below it a^2 < 709.1, so m <= 1023 in `Power::limit`.
    negative = lambda a: 2 * (a * a).exp() - scaled(a)
    low, high = 0x403A_0000_0000_0000, 0x403B_0000_0000_0000
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if negative(value(middle)) >= OMEGA else (middle, high)
    assert constant("OVERFLOW") == high, f"OVERFLOW: erf.rs has {constant('OVERFLOW'):#x}, the least is {high:#x}"
    assert abs(negative(value(high)) / OMEGA - 1) > arb(2) ** -56 and abs(negative(value(low)) / OMEGA - 1) > arb(2) ** -56
    assert value(high) ** 2 * 128 / LN2 + 1 < 1024 * 128
    # Binary32: the operands around the crossing near 9.4 keep erfcx(-a)
    # farther than 2^-40 from Omega32; below 10, a^2 < 128.
    low, high = 0x4110_0000, 0x4120_0000
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if negative(value(widen(middle))) >= OMEGA32 else (middle, high)
    for word in (low, high):
        assert abs(negative(value(widen(word))) / OMEGA32 - 1) > arb(2) ** -40
    print(f"OVERFLOW = {value(constant('OVERFLOW')).str(10, radius=False)}; the binary32 crossing at"
          f" {value(widen(high)).str(8, radius=False)} keeps a margin of 2^-40")


def main() -> None:
    global SOURCE
    if "--write" in sys.argv[1:]:
        write()
    SOURCE = "".join(path.read_text(encoding="utf-8") for path in (TABLES, HERE / "erf.rs"))
    tables()
    thresholds()
    binary64()
    binary32()


if __name__ == "__main__":
    main()
