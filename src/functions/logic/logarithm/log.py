"""Generate the tables of `log.rs` and certify them with the constants, the
polynomials, and the error sums of `log.md`.

The words are read from `tables/log.rs` and `log.rs`.

1. The reduction: `OFFSET` puts 1 at the middle of subinterval 75, and the
   words of 1 and of the subinterval edges are as stated.
2. LOG_TABLE and LOG_BASES equal the generated rows. For each subinterval, v
   is the multiple of 2^-8 with the least rho = max |zv - 1| among those that
   make r = zv - 1 a binary64 value: rho < 2^-7, and rho < 2^-8 for an odd
   multiple of 2^-8 on a subinterval below 1. Each high part is the multiple
   of 2^-42 nearest log_b(1/v) and each low part the nearest binary64 value of
   the rest; v = 1 only on subinterval 75; the Fast2Sum condition
   |log_b(1/v)| >= max |r/ln b| holds where v != 1.
3. The constants: the splits of log_b 2 (high parts multiples of 2^-42 with
   |k| high < 2^10 for |k| <= 1074), the double words of 1/ln b, and the
   binary32 constants.
4. The polynomials: with Q(r) = (ln(1 + r) - r)/r^2, the error
   max |p(r) - Q(r)/ln b| over |r| <= rho, rho the largest |zv - 1|, summed
   to 60 terms with the alternating tail bound and evaluated on 512
   subintervals.
5. The error sums of `log.md` for both multipliers: every rounded operation
   adds u times the bound on its operand magnitude plus the propagated error,
   for every subinterval with k = 0, and for |k| = 1 and the largest |k|
   (the error is affine in |k| and the result grows linearly, so the ratio
   is monotone in |k|).

Every certified quantity is a ball of python-flint `arb`, which rounds
outward.

Run: .venv/bin/python -I log.py            (certify)
     .venv/bin/python -I log.py --write    (rewrite the rows of `tables/log.rs`)
"""

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
LN10 = arb(10).log()
# The kernel and its tables.
SOURCE = "".join(
    path.read_text(encoding="utf-8")
    for path in (
        Path(__file__).parent.parent / "tables" / "logarithm" / "log.rs",
        Path(__file__).with_name("log.rs"),
        Path(__file__).with_name("log_reduction.rs"),
    )
)
CENTER = 75


def words(name: str) -> list[int]:
    """The 64-bit words of the constant or static `name`, in order."""
    body = re.search(rf"(?:const|static) {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def floats(name: str) -> list[arb]:
    """The binary64 values of `name`, reading `1.0` and `0.0` literals as well."""
    body = re.search(rf"const {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    tokens = re.findall(r"0x[0-9a-f_]+|\b[01]\.0\b", body.group(1))
    return [value(int(t[2:].replace("_", ""), 16)) if t.startswith("0x") else arb(t) for t in tokens]


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def half_ulp(word: int) -> arb:
    return arb(2) ** (((word >> 52) & 0x7FF) - 1076)


def significant(word: int) -> int:
    """Significant bits of a nonzero binary64 word."""
    significand = (word & ((1 << 52) - 1)) | (1 << 52)
    return significand.bit_length() - (significand & -significand).bit_length() + 1


def multiple(word: int, exponent: int) -> bool:
    """Whether the value of `word` is an integer multiple of 2^exponent."""
    if word & 0x7FFF_FFFF_FFFF_FFFF == 0:
        return True
    significand = (word & ((1 << 52) - 1)) | (1 << 52)
    lowest = ((word >> 52) & 0x7FF) - 1075 + (significand & -significand).bit_length() - 1
    return lowest >= exponent


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def nearest(word: int, exact: arb) -> None:
    assert abs(value(word) - exact) < half_ulp(word), hex(word)


def upper(x: arb) -> arb:
    return arb(abs(arb(x)).upper())


def lower(x: arb) -> arb:
    return arb(abs(arb(x)).lower())


# Bases: (name, 1/ln b, log_b 2).
BASES = [("e", arb(1), LN2), ("2", 1 / LN2, arb(1)), ("10", 1 / LN10, LN2 / LN10)]
OFFSET = words("OFFSET")[0]
TABLE = [words("LOG_TABLE")[3 * i : 3 * i + 3] for i in range(128)]
OTHER = [words("LOG_BASES")[4 * i : 4 * i + 4] for i in range(128)]
EDGES = [value(OFFSET + i * 2**45) for i in range(129)]


def reduction() -> None:
    assert value(OFFSET) == arb(361) / 512
    assert OFFSET & (2**45 - 1) == 2**44
    assert (0x3FF0_0000_0000_0000 - OFFSET) >> 45 == CENTER
    assert EDGES[CENTER] == 1 - arb(2) ** -9 and EDGES[CENTER + 1] == 1 + arb(2) ** -8
    assert EDGES[128] == 2 * EDGES[0]
    assert words("SUBNORMAL_SCALE") == [0x4330_0000_0000_0000]
    print("reduction: z0 = 361/512, subinterval 75 = [1 - 2^-9, 1 + 2^-8)")


def exact(word: int) -> Fraction:
    """The binary64 value of a positive word, as a rational."""
    return Fraction((1 << 52) | (word & ((1 << 52) - 1))) * Fraction(2) ** (((word >> 52) & 0x7FF) - 1075)


def word_of(x: Fraction) -> int:
    """The word of the binary64 value nearest a nonzero rational (Python
    rounds the quotient of two integers correctly)."""
    return int.from_bytes(struct.pack(">d", x.numerator / x.denominator), "big")


def split(x: arb) -> tuple[int, int]:
    """The words of the multiple of 2^-42 nearest x and of the binary64 value
    nearest the rest; `table` certifies both."""
    scaled = (x * 2**42 + arb(1) / 2).floor().unique_fmpz()
    assert scaled is not None
    high = Fraction(int(scaled), 2**42)
    rest = (x - arb(int(scaled)) / 2**42).mid()
    low = Fraction(int(rest.man_exp()[0])) * Fraction(2) ** int(rest.man_exp()[1])
    return word_of(high), word_of(low)


def generate() -> list[list[int]]:
    """The rows [v, ln(1/v) parts, log2(1/v) parts, log10(1/v) parts]."""
    rows = []
    for i in range(128):
        a, b = exact(OFFSET + i * 2**45), exact(OFFSET + (i + 1) * 2**45)
        best = None
        centre = round(512 / (a + b))
        for j in range(centre - 4, centre + 5):
            v = Fraction(j, 256)
            rho = max(abs(a * v - 1), abs(b * v - 1))
            # r is a multiple of 2^-60, or of 2^-61 for odd j below 1.
            limit = Fraction(1, 256) if a < 1 and j % 2 else Fraction(1, 128)
            if rho < limit and (best is None or rho < best[0]):
                best = (rho, v)
        assert best is not None, i
        v = best[1]
        row = [word_of(v)]
        for _, inverse, _ in BASES:
            row += [0, 0] if v == 1 else split(-(arb(v.numerator) / v.denominator).log() * inverse)
        rows.append(row)
    return rows


def write() -> None:
    """Replace the rows of LOG_TABLE and LOG_BASES in `tables/log.rs` by the generated ones."""
    def row(words_: list[int]) -> str:
        cells = ", ".join("0x" + "_".join(f"{w:016x}"[k : k + 4] for k in range(0, 16, 4)) for w in words_)
        return f"            [{cells}],\n"

    path = Path(__file__).parent.parent / "tables" / "logarithm" / "log.rs"
    text = path.read_text(encoding="utf-8")
    rows = generate()
    for name, columns in (("LOG_TABLE", slice(0, 3)), ("LOG_BASES", slice(3, 7))):
        body = "".join(row(r[columns]) for r in rows)
        text, count = re.subn(rf"(const {name}\b[^=]*= \{{\n *static WORDS\b[^=]*= (?:Tables::f64_2d\()?\[\n).*?( *\](?:\))?;\n)",
                              rf"\g<1>{body}\g<2>", text, flags=re.S)
        assert count == 1, name
    path.write_text(text, encoding="utf-8")
    print("tables/log.rs: 128 rows written")


def table() -> dict:
    """Per-subinterval data: rho, mu (min |ln z| where v != 1), and per base
    the high part and the table error."""
    assert len(TABLE) == 128 and len(OTHER) == 128
    assert [TABLE[i] + OTHER[i] for i in range(128)] == generate(), "tables/log.rs differs from the generated rows"
    rows = []
    for i in range(128):
        a, b = EDGES[i], EDGES[i + 1]
        word = TABLE[i][0]
        v = value(word)
        assert multiple(word, -8), i
        rho = max(upper(a * v - 1), upper(b * v - 1))
        assert rho < arb(2) ** -7, i
        if a < 1 and not multiple(word, -7):
            assert rho < arb(2) ** -8, i
        assert (v == 1) == (i == CENTER), i
        mu = None
        if v != 1:
            assert (b <= 1) or (a > 1), i
            mu = min(lower(a.log()), lower(b.log()))
        parts = [TABLE[i][1:3], OTHER[i][0:2], OTHER[i][2:4]]
        bases = []
        for (name, inverse, _), (high, low) in zip(BASES, parts):
            exact_value = -v.log() * inverse
            assert multiple(high, -42), (i, name)
            assert abs(value(high) - exact_value) <= arb(2) ** -43, (i, name)
            if v == 1:
                assert high == 0 and low == 0
                error = arb(0)
            else:
                nearest(low, exact_value - value(high))
                error = upper(value(high) + value(low) - exact_value)
                # Fast2Sum with k = 0: |high| >= |RN(r RN(1/ln b))|.
                assert lower(value(high)) >= rho * inverse * (1 + 4 * U), (i, name)
            bases.append((upper(value(high)), upper(value(low)), error))
        rows.append({"rho": rho, "mu": mu, "v": v, "bases": bases})
    rho = max(row["rho"] for row in rows)
    ones = [i for i, row in enumerate(rows) if row["v"] == 1]
    print(f"LOG_TABLE, LOG_BASES: generated rows, |zv - 1| <= 2^{log2(rho)} < 2^-7, v = 1 on subintervals {ones}")
    for j, (name, _, _) in enumerate(BASES):
        worst = max(row["bases"][j][2] for row in rows)
        print(f"  base {name}: |high + low - log_b(1/v)| <= 2^{log2(worst)}")
    return {"rows": rows, "rho": rho, "ones": ones}


def constants() -> list[dict]:
    scales = floats("LOG_SCALES")
    reciprocals = floats("LOG_RECIPROCALS")
    scale_words = words("LOG_SCALES")
    narrow = floats("LOG_SCALES32")
    out = []
    for j, (name, inverse, kappa) in enumerate(BASES):
        high, low = scales[2 * j], scales[2 * j + 1]
        if name == "2":
            assert high == 1 and low == 0
        else:
            high_word, low_word = scale_words[2 * (j - (j > 1))], scale_words[2 * (j - (j > 1)) + 1]
            assert value(high_word) == high and multiple(high_word, -42)
            nearest(low_word, kappa - high)
        # |k| high < 2^10 and a multiple of 2^-42: k high and k high + lh exact.
        assert 1074 * high + arb(1) / 2 < 2**10 * (2 if name == "2" else 1)
        scale_error = upper(kappa - high - low)
        reciprocal, reciprocal_low = reciprocals[2 * j], reciprocals[2 * j + 1]
        if name == "e":
            assert reciprocal == 1 and reciprocal_low == 0
            reciprocal_error = arb(0)
        else:
            assert abs(reciprocal - inverse) < U * inverse
            assert abs(reciprocal_low - (inverse - reciprocal)) <= U * U * inverse
            reciprocal_error = upper(inverse - reciprocal - reciprocal_low)
        narrow_error = upper(narrow[j] - kappa)
        assert narrow_error <= U * kappa
        out.append(
            {
                "high": high,
                "low": upper(low),
                "scale_error": scale_error,
                "reciprocal": reciprocal,
                "reciprocal_low": upper(reciprocal_low),
                "reciprocal_error": reciprocal_error,
                "narrow": upper(narrow[j]),
                "narrow_error": narrow_error,
            }
        )
        print(
            f"base {name}: |log_b 2 - split| <= 2^{log2(scale_error) if scale_error != 0 else '-inf'},"
            f" |1/ln b - double word| <= 2^{log2(reciprocal_error) if reciprocal_error != 0 else '-inf'}"
        )
    return out


def polynomial_error(coefficients: list[arb], inverse: arb, radius: arb) -> arb:
    """max |p(r) - Q(r)/ln b| over |r| <= radius."""
    terms = 60
    # Q(r) = sum_{n >= 2} (-1)^(n+1) r^(n-2)/n.
    difference = [
        (coefficients[i] if i < len(coefficients) else arb(0)) - inverse * (-1) ** (i + 3) / (i + 2)
        for i in range(terms)
    ]
    tail = inverse * radius**terms / (terms + 2) / (1 - radius)
    worst = arb(0)
    pieces = 512
    for piece in range(pieces):
        ball = (-radius + 2 * radius * piece / pieces).union(-radius + 2 * radius * (piece + 1) / pieces)
        total = arb(0)
        for coefficient in reversed(difference):
            total = total * ball + coefficient
        worst = max(worst, upper(total) + tail)
    return worst


def polynomials(rho: arb) -> tuple[list[arb], list[arb]]:
    wide = floats("LOG_POLYNOMIALS")
    narrow = floats("LOG_POLYNOMIALS32")
    errors64, errors32 = [], []
    for j, (name, inverse, _) in enumerate(BASES):
        error64 = polynomial_error(wide[7 * j : 7 * j + 7], inverse, rho)
        error32 = polynomial_error(narrow[4 * j : 4 * j + 4], inverse, rho)
        errors64.append(error64)
        errors32.append(error32)
        print(f"base {name}: degree 6 error <= 2^{log2(error64)}, degree 3 error <= 2^{log2(error32)}")
    return errors64, errors32


class Q:
    """A computed quantity: a bound on the magnitude of its ideal value and on
    the distance of the computed value from it."""

    def __init__(self, magnitude: arb, error: arb = arb(0)) -> None:
        self.m = upper(magnitude)
        self.e = upper(error)


def rounded(magnitude: arb, error: arb, roundings: int = 1) -> Q:
    """Round a value of ideal magnitude <= `magnitude` carrying `error`."""
    return Q(magnitude, error + roundings * U * (magnitude + error))


def mul(a: Q, b: Q, round_: bool = True) -> Q:
    magnitude = a.m * b.m
    error = a.e * b.m + a.m * b.e + a.e * b.e
    return rounded(magnitude, error) if round_ else Q(magnitude, error)


def add(a: Q, b: Q) -> Q:
    return rounded(a.m + b.m, a.e + b.e)


def fma(a: Q, b: Q, c: Q, dekker: bool) -> Q:
    magnitude = a.m * b.m + c.m
    error = a.e * b.m + a.m * b.e + a.e * b.e + c.e
    if dekker:
        error += U * (a.m + a.e) * (b.m + b.e)
    return rounded(magnitude, error)


def series(r: Q, square: Q, coefficients: list[arb], dekker: bool) -> Q:
    """The Estrin evaluation of `Reduction::series`, the polynomial less its
    constant term over r (or the whole binary32 polynomial)."""
    c = [Q(x) for x in coefficients]
    if len(c) == 7:
        low = fma(r, c[2], c[1], dekker)
        middle = fma(r, c[4], c[3], dekker)
        high = fma(r, c[6], c[5], dekker)
        fourth = mul(square, square)
        return fma(fourth, high, fma(square, middle, low, dekker), dekker)
    return fma(square, fma(r, c[3], c[2], dekker), fma(r, c[1], c[0], dekker), dekker)


def leading(square: Q, addend: Q, base: int, dekker: bool) -> Q:
    """RN(c0 r^2 + addend); the product by c0 = -1/2 (base e) is exact."""
    c0 = POLY64[base][0]
    if base == 0:
        assert c0 == arb(-1) / 2
        return rounded(square.m / 2 + addend.m, square.e / 2 + addend.e)
    return fma(Q(c0), square, addend, dekker)


def shift(t: arb, v: arb, dekker: bool) -> tuple[Q, arb]:
    """The addend l(1 - r + r^2) of `evaluate_sum` for l = RN(t 2^-k v),
    |l| <= 2^-53 v, and the truncation |ln(1 + l/(1 + r)) - l(1 - r + r^2)|."""
    ell = Q(arb(2) ** -53 * v, U * arb(2) ** -53 * v)
    r = Q(t)
    addend = fma(ell, fma(r, r, Q(t), dekker), ell, dekker)
    truncation = ell.m * t**3 / (1 - t) + ell.m**2 / (2 * (1 - t) ** 2 * (1 - ell.m / (1 - t)))
    return addend, upper(truncation)


def binary64(t: arb, k: int, row: dict | None, base: int, const: dict, poly: list[arb],
             dekker: bool, addend: Q | None = None) -> tuple[arb, arb]:
    """Bounds on |V - (Lambda + addend)| for `evaluate` with |r| <= t, |k|,
    the table row (None: the largest over all rows), and the computed addend
    (None: -0); also a bound on |T|."""
    c = const[base]
    if row is None:
        lh = max(r["bases"][base][0] for r in TABLE_DATA["rows"])
        ll = max(r["bases"][base][1] for r in TABLE_DATA["rows"])
        table_error = max(r["bases"][base][2] for r in TABLE_DATA["rows"])
    else:
        lh, ll, table_error = row["bases"][base]
    inverse = BASES[base][1]
    r = Q(t)
    word = Q(abs(k) * c["high"] + lh)
    # m = r or RN(r I_h); mu its exact error.
    m = Q(t * c["reciprocal"] * (1 + U))
    mu = Q(U * m.m if base else arb(0))
    # H + S = w + m exactly; |S| <= u |w + m|.
    sum_error = Q(U * (word.m + m.m))
    if base == 1:
        constant = Q(ll)
    else:
        constant = fma(Q(abs(k)), Q(c["low"]), Q(ll), dekker)
    if base == 0:
        low = add(sum_error, constant)
    else:
        small = fma(r, Q(c["reciprocal_low"]), mu, dekker)
        low = add(sum_error, add(constant, small))
    if addend is not None:
        low = add(low, addend)
    square = mul(r, r)
    value_series = series(r, square, POLY64[base], dekker)
    tail = fma(mul(r, square), value_series, leading(square, low, base, dekker), dekker)
    error = tail.e + abs(k) * c["scale_error"] + table_error + t * c["reciprocal_error"] + t * t * poly[base]
    return upper(error), upper(tail.m + tail.e)


def errors64(const: list[dict], poly: list[arb]) -> dict:
    """The relative error before the last rounding, per base and multiplier,
    for ln/log2/log10 and for ln(1 + x)."""
    rows = TABLE_DATA["rows"]
    ones = TABLE_DATA["ones"]
    rho = TABLE_DATA["rho"]
    result = {}
    lmax = max(upper(EDGES[0].log()), upper(EDGES[128].log()))
    for dekker in (False, True):
        for base, (name, inverse, kappa) in enumerate(BASES):
            worst = arb(0)
            for i, row in enumerate(rows):
                if row["v"] == 1:
                    # k = 0, v = 1: L = 0 (base e) or ~u^2 r, so the error and
                    # |T| over t increase with t, |Lambda| >= I t (1 - t/2),
                    # and |H| = |RN(r I_h)| >= t I (1 - 2u).
                    t = row["rho"]
                    error, tail = binary64(t, 0, row, base, const, poly, dekker)
                    ratio = error / (inverse * t * (1 - t / 2))
                    assert tail <= t * inverse * (1 - 2 * U), (i, name)
                else:
                    error, tail = binary64(row["rho"], 0, row, base, const, poly, dekker)
                    least = inverse * row["mu"]
                    ratio = error / least
                    # |H| >= |Lambda| - |T| - error.
                    assert tail <= least - tail - error, (i, name)
                worst = max(worst, upper(ratio))
            largest = max(r["bases"][base][0] for r in rows)
            for k in (1, 1074):
                # Fast2Sum: |w| >= |k| K_h - max |lh| >= |m|.
                assert k * const[base]["high"] - largest >= rho * const[base]["reciprocal"] * (1 + U)
                error, tail = binary64(rho, k, None, base, const, poly, dekker)
                least = inverse * (k * LN2 - lmax)
                ratio = error / least
                assert tail <= least - tail - error
                worst = max(worst, upper(ratio))
            result[(name, dekker)] = worst
    # ln(1 + x): the general path (natural base).
    for dekker in (False, True):
        worst = arb(0)

        def shifted(t: arb, k: int, row: dict | None) -> arb:
            addend, truncation = shift(t, row["v"] if row is not None else arb("1.42"), dekker)
            return binary64(t, k, row, 0, const, poly, dekker, addend)[0] + truncation

        for i, row in enumerate(rows):
            if row["v"] == 1:
                # |x| >= 2^-9 gives |r| >= 2^-9; cells of t in [2^-9, rho_i].
                low_t = arb(2) ** -9
                cells = 64
                for j in range(cells):
                    t0 = low_t + (row["rho"] - low_t) * j / cells
                    t1 = low_t + (row["rho"] - low_t) * (j + 1) / cells
                    lam = t0 * (1 - t0 / 2) - arb(2) ** -52
                    worst = max(worst, upper(shifted(t1, 0, row) / lam))
            else:
                worst = max(worst, upper(shifted(row["rho"], 0, row) / (row["mu"] - arb(2) ** -52)))
        for k in (1, 1074):
            worst = max(worst, upper(shifted(rho, k, None) / (k * LN2 - lmax - arb(2) ** -52)))
        # The direct path |x| < 2^-9: V = x^2 q(x) + x, with no constant term.
        t = arb(2) ** -9
        r = Q(t)
        square = mul(r, r)
        whole = fma(r, series(r, square, POLY64[0], dekker), Q(POLY64[0][0]), dekker)
        product = mul(square, whole, round_=dekker)
        direct = (product.e + t * t * poly[0]) / (t * (1 - t / 2))
        worst = max(worst, upper(direct))
        result[("ln_1p", dekker)] = worst
    return result


def binary32(const: list[dict], poly: list[arb], top: int = 150) -> dict:
    """Relative errors of the binary64 values of the binary32 kernels, for
    reductions with |k| <= top. Each error sum is affine in k and its ratio to
    k ln 2 - max|ln z| is monotone, so k = 1 and k = top bound every k."""
    rows = TABLE_DATA["rows"]
    rho = TABLE_DATA["rho"]
    lmax = max(upper(EDGES[0].log()), upper(EDGES[128].log()))
    result = {}

    def value32(t: arb, k: int, row: dict | None, base: int, dekker: bool) -> arb:
        c = const[base]
        if row is None:
            lh = max(r["bases"][base][0] for r in rows)
            ll = max(r["bases"][base][1] for r in rows)
            table_error = max(r["bases"][base][2] for r in rows)
        else:
            lh, ll, table_error = row["bases"][base]
        r = Q(t)
        square = mul(r, r)
        value_series = series(r, square, POLY32[base], dekker)
        if base == 0:
            linear = add(r, Q(ll))
        else:
            linear = fma(r, Q(c["reciprocal"]), Q(ll), dekker)
        if base == 1:
            word = Q(abs(k) + lh)
        else:
            word = fma(Q(abs(k)), Q(c["narrow"]), Q(lh), dekker)
        total = add(word, fma(square, value_series, linear, dekker))
        reciprocal_error = arb(0) if base == 0 else U * BASES[base][1]
        return upper(total.e + abs(k) * c["narrow_error"] + table_error + t * reciprocal_error
                     + t * t * poly[base])

    for dekker in (False, True):
        for base, (name, inverse, _) in enumerate(BASES):
            worst = arb(0)
            for row in rows:
                if row["v"] == 1:
                    t = row["rho"]
                    worst = max(worst, value32(t, 0, row, base, dekker) / (inverse * t * (1 - t / 2)))
                else:
                    worst = max(worst, value32(row["rho"], 0, row, base, dekker) / (inverse * row["mu"]))
            for k in (1, top):
                worst = max(worst, value32(rho, k, None, base, dekker) / (inverse * (k * LN2 - lmax)))
            result[(name, dekker)] = upper(worst)
        # General binary64 operand entering `Reduction::new32`: under `Dekker`,
        # `RN(z * v) - 1` adds at most (1 + rho)u / (1 - rho) on rows with v != 1.
        extra_r = U * (1 + rho) / (1 - rho) if dekker else arb(0)
        worst_gen = result[("e", dekker)]
        for row in rows:
            if row["v"] != 1:
                worst_gen = max(worst_gen, upper((value32(row["rho"], 0, row, 0, dekker) + extra_r) / row["mu"]))
        for k in (1, top):
            worst_gen = max(worst_gen, upper((value32(rho, k, None, 0, dekker) + extra_r) / (k * LN2 - lmax)))
        result[("e_general", dekker)] = upper(worst_gen)
        # ln(1 + x): direct path, and the general path through RN(1 + x).
        # For |x| < 2^43, 1 + x has <= 44 significand bits so z * v is exact;
        # for k >= 43, `new32` adds at most extra_r / (43 ln 2 - lmax) < 2^-57.8.
        t = arb(2) ** -9
        r = Q(t)
        square = mul(r, r)
        direct = fma(square, series(r, square, POLY32[0], dekker), r, dekker)
        worst = upper((direct.e + t * t * poly[0]) / (t * (1 - t / 2)))
        natural = result[("e", dekker)]
        floor = (1 + arb(2) ** -9).log()
        general = natural * (1 + 2 * U / floor) + U * arb("1.01") / floor + extra_r / (43 * LN2 - lmax)
        result[("ln_1p", dekker)] = max(worst, upper(general))
    return result


def main() -> dict:
    """Certify everything and return the binary64 relative errors."""
    global TABLE_DATA, POLY64, POLY32
    reduction()
    TABLE_DATA = table()
    const = constants()
    POLY64 = [floats("LOG_POLYNOMIALS")[7 * j : 7 * j + 7] for j in range(3)]
    POLY32 = [floats("LOG_POLYNOMIALS32")[4 * j : 4 * j + 4] for j in range(3)]
    poly64, poly32 = polynomials(TABLE_DATA["rho"])
    wide = errors64(const, poly64)
    claims = {"e": 7, "2": 6, "10": 6, "ln_1p": 7}
    for (name, dekker), delta in sorted(wide.items()):
        excess = delta / U
        label = "Dekker" if dekker else "Fma"
        assert excess < arb(2) ** -claims[name], (name, label, log2(excess))
        print(f"binary64 {name:>5} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
              f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claims[name]}")
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        natural = wide[("e", dekker)]
        # The quotient step of `quotient.md`: 41u^2 (Dekker 48.5u^2).
        quotient = 2 * natural + (48.5 if dekker else 41) * U * U + 4 * natural * natural
        excess = quotient / U
        assert excess < arb(2) ** -6, ("log", label)
        print(f"binary64   log {label:>6}: delta <= {excess.str(5, radius=False)}u,"
              f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-6")
    narrow = binary32(const, poly32)
    for (name, dekker), delta in sorted(narrow.items()):
        if name == "e_general":
            continue
        excess = delta * 2**24
        label = "Dekker" if dekker else "Fma"
        claim = 18 if name == "ln_1p" else 19
        assert excess < arb(2) ** -claim, (name, label)
        print(f"binary32 {name:>5} {label:>6}: delta <= 2^{log2(delta)},"
              f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        natural = narrow[("e", dekker)]
        delta = 2 * natural + U + 4 * natural * natural
        excess = delta * 2**24
        assert excess < arb(2) ** -18
        print(f"binary32   log {label:>6}: delta <= 2^{log2(delta)},"
              f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-18")
    return wide


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
    else:
        main()
