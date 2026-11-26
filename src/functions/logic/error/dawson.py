"""Generate the tables of `dawson.rs` and certify them with the thresholds and
the error sums of `dawson.md` (Dawson's integral D and erfi).

The words are read from `tables/dawson.rs`, `tables/constants.rs`, and
`dawson.rs`; the shared steps (interpolants, bounds of polynomials, the error
sums of `gaussian.md`) come from `erf.py`.

1. The tables equal the generated rows. DAWSON_ODD and ERFI_ODD hold the
   interpolants of D(sqrt s)/sqrt s and erfi(sqrt s)/sqrt s of degree 7 at the
   Chebyshev nodes of [0, 1/16]; row j of DAWSON_TABLE, j = 0, ..., 111, the
   interpolant of D(c + t) of degree 10 at the Chebyshev nodes of [-h, h],
   where the interval [2^e(1 + i/16), 2^e(1 + (i + 1)/16)) has
   j = 16(e + 2) + i, half-width h = 2^(e - 5), and middle c. The first two
   coefficients are double words. DAWSON_ODD32 and ERFI_ODD32 hold the
   interpolants of degree 5, and DAWSON_TABLE32 those of degree 8 on eight
   intervals per binade (j = 8(e + 2) + i, h = 2^(e - 4), rows 0 to 55),
   single words.
2. The approximation errors: max |p - f|/min f over each interval, with f
   expanded at the middle to 40 terms and the Cauchy bound
   |D(z)| <= |z| e^((Im z)^2) on the disk of radius 3 (the odd series are
   alternating or of positive terms with explicit coefficients).
3. The thresholds: OVERFLOW is the least binary64 value with erfi above the
   overflow threshold, both neighbours of the crossing stay farther from it
   than 2^-56, and those of the binary32 crossing farther than 2^-40.
4. The error sums of `dawson.md` for both multipliers.

Every certified quantity is a ball of python-flint `arb`, which rounds
outward.

Run: .venv/bin/python -I dawson.py            (certify)
     .venv/bin/python -I dawson.py --write    (rewrite `tables/dawson.rs`)
"""

import importlib.util
import math
import re
import sys
from pathlib import Path

from flint import arb, arb_poly, arb_series, ctx

HERE = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location("erf", HERE / "erf.py")
E = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(E)
ctx.prec = 320
ctx.cap = 48
TABLES = HERE.parent / "tables" / "error" / "dawson.rs"
U, U32, PI, LN2 = E.U, E.U32, E.PI, E.LN2
TERMS = 40
KAPPA = 2 / PI.sqrt()
# x0 with 2 x0 D(x0) = 1 (the maximum of D), enclosed by one Newton step from
# 0.92413887 with the sign change checked below.
PEAK = arb("0.9241388730").union(arb("0.9241388731"))
SOURCE = ""


def dawson(x):
    """D(x) = (sqrt(pi)/2) e^(-x^2) erfi x, for a ball or a series."""
    return PI.sqrt() / 2 * (-(x * x)).exp() * x.erfi()


def odd_dawson(s: arb) -> arb:
    root = s.sqrt()
    return dawson(root) / root


def odd_erfi(s: arb) -> arb:
    root = s.sqrt()
    return root.erfi() / root


def extremes(lo: arb, hi: arb) -> tuple[arb, arb]:
    """The least and largest D on [lo, hi], 0 < lo: D increases to its maximum
    at the root x0 of 1 = 2x D(x) and decreases after it."""
    ends = [dawson(lo), dawson(hi)]
    least = min(E.lower(end) for end in ends)
    largest = max(E.upper(end) for end in ends)
    if lo < PEAK.upper() and hi > PEAK.lower():
        largest = max(largest, E.upper(dawson(PEAK)))
    return least, largest


def dawson_interval(j: int, count: int) -> tuple[arb, arb]:
    """The middle c and half-width h of row j with `count` rows per binade
    from 1/4."""
    e, i = j // count - 2, j % count
    h = arb(2) ** e / (2 * count)
    return arb(2) ** e * (1 + arb(i) / count) + h, h


LAYOUT = [
    ("DAWSON_ODD", 7, True, 1),
    ("DAWSON_ODD32", 5, False, 1),
    ("ERFI_ODD", 7, True, 1),
    ("ERFI_ODD32", 5, False, 1),
    ("DAWSON_TABLE", 10, True, 112),
    ("DAWSON_TABLE32", 8, False, 56),
]


def interval(name: str, row: int):
    """The function of the variable, its interval, and the least and largest
    values of the function on it."""
    if name.startswith("DAWSON_ODD"):
        return odd_dawson, arb(0), arb(1) / 16, odd_dawson(arb(1) / 16), arb(1)
    if name.startswith("ERFI_ODD"):
        return odd_erfi, arb(0), arb(1) / 16, KAPPA, odd_erfi(arb(1) / 16)
    c, h = dawson_interval(row, 16 if name == "DAWSON_TABLE" else 8)
    least, largest = extremes(c - h, c + h)
    return (lambda t: dawson(c + t)), -h, h, least, largest


def generate() -> dict[str, list[list[int]]]:
    tables = {}
    for name, degree, doubled, rows in LAYOUT:
        out = []
        for row in range(rows):
            function, lo, hi, _, _ = interval(name, row)
            words = []
            for i, coefficient in enumerate(E.interpolant(function, lo, hi, degree)):
                high = E.nearest(coefficient)
                words.append(high)
                if doubled and i < 2:
                    words.append(E.nearest(coefficient - E.value(high)))
            out.append(words)
        tables[name] = out
    return tables


DOCS = {
    "DAWSON_ODD": ["The interpolant of $D(\\sqrt s)/\\sqrt s$ of degree 7 at the Chebyshev nodes",
                   "of $[0, 1/16]$: $c_{0}$ and $c_{1}$ as double words (the nearest binary64",
                   "value and that of the rest), then $c_{2}, \\dots, c_{7}$."],
    "DAWSON_ODD32": ["The same interpolant of degree 5, in single words."],
    "ERFI_ODD": ["The interpolant of $\\operatorname{erfi}(\\sqrt s)/\\sqrt s$ of degree 7 at the",
                 "Chebyshev nodes of $[0, 1/16]$, as `DAWSON_ODD`."],
    "ERFI_ODD32": ["The same interpolant of degree 5, in single words."],
    "DAWSON_TABLE": ["For the interval $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row",
                     "$16(e + 2) + i$ for $e = -2, \\dots, 4$: the interpolant of $D(c + t)$ of",
                     "degree 10 at the Chebyshev nodes of $[-h, h]$, $c$ the middle and",
                     "$h = 2^{e - 5}$: $b_{0}$ and $b_{1}$ as double words, then",
                     "$b_{2}, \\dots, b_{10}$."],
    "DAWSON_TABLE32": ["For the interval $[2^e(1 + i/8), 2^e(1 + (i + 1)/8))$, row $8(e + 2) + i$",
                       "for $e = -2, \\dots, 4$: the interpolant of $D(c + t)$ of degree 8 at the",
                       "Chebyshev nodes of $[-h, h]$, $h = 2^{e - 4}$, in single words."],
}


def write() -> None:
    """Write `tables/dawson.rs` from the generated rows."""
    out = [
        "//! The tables of Dawson's integral and the imaginary error function",
        "//! (`error/dawson.rs`), generated and certified by `error/dawson.py`.",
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
            out += [f"        {E.hex_word(word)}," for word in values[0]]
            out.append("    ]);")
        else:
            out += [
                "    #[rustfmt::skip]",
                f"    pub const {name}: &[[f64; {width}]; {len(values)}] = {{",
                f"        static WORDS: [[f64; {width}]; {len(values)}] = Tables::f64_2d([",
            ]
            out += ["            [" + ", ".join(E.hex_word(word) for word in row) + "]," for row in values]
            out += ["        ]);", "        &WORDS", "    };"]
    out.append("}")
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tables/dawson.rs: {len(LAYOUT)} tables written")


def read(name: str) -> list[list[int]]:
    body = re.search(rf"const {name}\b.*?= (.*?);\n", SOURCE, re.S)
    assert body is not None, name
    rows = re.findall(r"\[(0x[^\[\]]*)\]", body.group(1)) or [body.group(1)]
    return [[int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", row)] for row in rows]


def constant(name: str) -> int:
    body = re.search(rf"const {name}: f64 = f64::from_bits\(0x([0-9a-f_]+)\);", SOURCE)
    assert body is not None, name
    return int(body.group(1).replace("_", ""), 16)


def taylor(name: str, row: int, hi: arb) -> tuple[list[arb], arb]:
    """The first TERMS coefficients of the function at the middle of the
    interval, and the bound of the rest on it."""
    if name.startswith("DAWSON_ODD"):
        # D(sqrt s)/sqrt s = sum (-2s)^n/(2n + 1)!!, alternating, decreasing.
        series = [arb(-2) ** k / math.prod(range(1, 2 * k + 2, 2)) for k in range(TERMS + 1)]
        return series[:TERMS], E.upper(series[TERMS]) * hi**TERMS
    if name.startswith("ERFI_ODD"):
        # erfi(sqrt s)/sqrt s = (2/sqrt pi) sum s^n/(n!(2n + 1)), positive terms
        # decreasing by more than 2 for s <= 1/16.
        series = [KAPPA / (arb(k).fac() * (2 * k + 1)) for k in range(TERMS + 1)]
        return series[:TERMS], 2 * E.upper(series[TERMS]) * hi**TERMS
    c, h = dawson_interval(row, 16 if name == "DAWSON_TABLE" else 8)
    series = dawson(arb_series([c, 1], prec=TERMS)).coeffs()
    bound = (c + 3) * arb(9).exp()
    ratio = h / 3
    return series, E.upper(bound * ratio**TERMS / (1 - ratio))


APPROXIMATION: dict[str, list[arb]] = {}


def tables() -> None:
    generated = generate()
    for name, degree, doubled, rows in LAYOUT:
        stored = read(name)
        assert stored == generated[name], f"tables/dawson.rs: {name} differs from the generated rows"
        errors = []
        for row, words in enumerate(stored):
            _, lo, hi, _, _ = interval(name, row)
            series, rest = taylor(name, row, hi)
            polynomial = E.coefficients(words, doubled)
            difference = [(polynomial[i] if i < len(polynomial) else 0) - series[i] for i in range(TERMS)]
            errors.append(E.deviation(difference, lo, hi) + rest)
        APPROXIMATION[name] = errors
        relative = max(error / E.lower(interval(name, row)[3]) for row, error in enumerate(errors))
        print(f"{name}: {len(stored)} rows of degree {degree}, |p - f| <= 2^{E.log2(relative)} f")


def thresholds() -> None:
    # The maximum of D: 1 - 2xD(x) changes sign across the enclosure PEAK.
    assert 1 - 2 * arb("0.9241388730") * dawson(arb("0.9241388730")) > 0
    assert 1 - 2 * arb("0.9241388731") * dawson(arb("0.9241388731")) < 0
    omega = (2 - U) * arb(2) ** 1023
    omega32 = (2 - U32) * arb(2) ** 127
    low, high = 0x403A_0000_0000_0000, 0x403B_0000_0000_0000
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if E.value(middle).erfi() >= omega else (middle, high)
    assert constant("OVERFLOW") == high, f"OVERFLOW: dawson.rs has {constant('OVERFLOW'):#x}, the least is {high:#x}"
    for word in (low, high):
        assert abs(E.value(word).erfi() / omega - 1) > arb(2) ** -56
    low, high = 0x4110_0000, 0x4120_0000
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if E.value(E.widen(middle)).erfi() >= omega32 else (middle, high)
    for word in (low, high):
        assert abs(E.value(E.widen(word)).erfi() / omega32 - 1) > arb(2) ** -40
    # Rows: below 32 the row of DAWSON_TABLE (DAWSON_TABLE32) is at most 111 (55).
    assert ((0x4040_0000_0000_0000 - 1) >> 48) - 0x3FD0 == 111
    assert ((0x4040_0000_0000_0000 - 1) >> 49) - 0x1FE8 == 55
    # erfi below 26 (OVERFLOW): x^2 < 676 (714), |k| < 2^18; the scale is
    # finite below 26: m <= 976.
    assert 676 * 128 / LN2 + 1 < 977 * 128 and 714 * 128 / LN2 + 1 < 2**18
    print(f"OVERFLOW = {E.value(constant('OVERFLOW')).str(10, radius=False)}; the binary32 crossing at"
          f" {E.value(E.widen(high)).str(8, radius=False)} keeps a margin of 2^-40")


def odd64(name: str, dekker: bool) -> tuple[arb, arb]:
    """Relative error of h + l from `Gaussian::odd` with the words of `name`
    (`gaussian.md`), and the bound on |h|."""
    words = read(name)[0]
    c = E.coefficients(words, True)
    s = arb(1) / 16
    assert E.upper(c[1]) * s < E.lower(c[0])  # Fast2Sum
    variable, square, fourth = E.powers(s)
    c1 = E.value(words[2])
    product = abs(c1) * s
    head = E.Q((abs(E.value(words[0])) + product) * (1 + U))
    rest = E.add(E.Q(U * head.m), E.add(E.Q(U * product), E.Q(abs(E.value(words[1])))))
    rest = E.fma(E.Q(abs(c1)), E.Q(U * s), rest, dekker)
    linear = E.fma(variable, E.Q(abs(E.value(words[3]))), rest, dekker)
    low = E.fma(square, E.estrin(variable, square, fourth, c[2:], dekker), linear, dekker)
    slope = sum(k * abs(c[k]) * s ** (k - 1) for k in range(2, len(c)))
    shift = U * s * (abs(E.value(words[3])) + slope * (1 + U))
    final = E.rounded(low.m + U * head.m, low.e + (U * (low.m + low.e) if dekker else 0))
    least = interval(name, 0)[3]
    error = (final.e + shift + arb(2) ** -1069 + APPROXIMATION[name][0]) / E.lower(least)
    return E.upper(error), head.m


def rows64(dekker: bool, row: int, start: arb, end: arb) -> tuple[arb, arb, arb, arb, arb]:
    """On the piece [c + start, c + end] of row j of DAWSON_TABLE: the
    relative error of h + l against D, bounds on |h| and |l|, and the least
    and largest D."""
    words = read("DAWSON_TABLE")[row]
    middle, _ = dawson_interval(row, 16)
    variable, square, fourth = E.powers(max(abs(start), abs(end)))
    head, low = E.head_low(E.coefficients(words, True), variable, square, fourth, dekker, words)
    least, largest = extremes(middle + start, middle + end)
    return E.upper((low.e + APPROXIMATION["DAWSON_TABLE"][row]) / least), head.m, E.upper(low.m + low.e), least, largest


def binary64() -> dict:
    out = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        odd, _ = odd64("DAWSON_ODD", dekker)
        imaginary_odd, _ = odd64("ERFI_ODD", dekker)
        table = arb(0)
        imaginary = arb(0)
        kappa, kappa_low = E.value(0x3FF2_0DD7_5042_9B6D), E.value(0x3C71_AE3A_914F_ED80)
        for row in range(112):
            middle, h = dawson_interval(row, 16)
            table = max(table, rows64(dekker, row, -h, h)[0])
            if middle - h >= 26:
                continue
            for piece in range(8):
                start, end = -h + h * piece / 4, -h + h * (piece + 1) / 4
                relative, high, low, least, largest = rows64(dekker, row, start, end)
                # g + g_l = kappa (h + l): the exact product of the high words,
                # then RN(kappa l + RN(kappa_l h + e)).
                cross = E.rounded(kappa_low * high + U * kappa * high, U * kappa_low * high if dekker else arb(0))
                cross = E.rounded(kappa * low + cross.m, cross.e + (U * kappa * low if dekker else 0))
                # kappa_l l is not formed: at most u kappa |l|.
                dropped = U * kappa * low + U * U * kappa * largest
                g_relative = relative + (cross.e + dropped) / (kappa * least)
                total = kappa * largest * (1 + g_relative)
                absolute = kappa * largest * (g_relative * (1 + E.TAIL) + E.TAIL_ERROR) + E.assembly(
                    g_relative, total, kappa * high * (1 + U), cross.m + cross.e, dekker)
                imaginary = max(imaginary, E.upper(absolute / (kappa * least * (1 - E.TAIL - E.TAIL_ERROR))))
        # The asymptotic series from 32 (r <= 2^-10): truncation after n = 7 as
        # bounded in `dawson.md` (integration by parts);
        # r within 3.01u; the series and 0.5 r exact or rounded once; then
        # RN(0.5 r Q + rho) and its quotient by a, in units of 1/(2a).
        r = arb(2) ** -10
        q = [arb(math.prod(range(1, 2 * n, 2))) / 2**n for n in range(1, 8)]
        variable, square, _ = E.powers(r)
        pairs = [E.pair(variable, q[i + 1], q[i], dekker) for i in (0, 2, 4)] + [E.Q(q[6])]
        series = E.fma(square, E.fma(square, E.fma(square, pairs[3], pairs[2], dekker), pairs[1], dekker),
                       pairs[0], dekker)
        # In units of 1/(2a): 0.5 r Q against r Q, |rho| <= u; multiplying by
        # RN(1/a) adds u (rq.m + rq.e) relative error from RN(1/a) vs 1/a.
        rq = E.fma(E.Q(r, U * r * arb("3.01")), series, E.Q(U), dekker)
        correction = E.rounded(rq.m, rq.e + U * (rq.m + rq.e))
        # (dawson.md: c_N x^(-2N)/(1 - 2(2N + 1)/x^2) and e^(-x^2/2), N = 8.)
        truncation = arb(2027025) / 256 * r**8 / (1 - 34 * r) + arb(2) ** -700
        asymptotic = E.upper((correction.e + truncation) / 1)
        out[label] = {"odd": odd, "table": table, "asymptotic": asymptotic,
                      "imaginary_odd": imaginary_odd, "imaginary": imaginary}
        print(f"binary64 {label}: dawson odd 2^{E.log2(odd)}, table 2^{E.log2(table)}, asymptotic"
              f" 2^{E.log2(asymptotic)}; erfi odd 2^{E.log2(imaginary_odd)}, rows 2^{E.log2(imaginary)}")
    dawson_error = max(max(v["odd"], v["table"], v["asymptotic"]) for v in out.values())
    erfi_error = max(max(v["imaginary_odd"], v["imaginary"]) for v in out.values())
    print(f"binary64: dawson <= 0.5 + 2^{E.log2(2**53 * dawson_error)} ULP,"
          f" erfi <= 0.5 + 2^{E.log2(2**53 * erfi_error)} ULP")
    return {"dawson": dawson_error, "erfi": erfi_error}


def binary32() -> dict:
    out = {}
    for dekker in (False, True):
        s = arb(1) / 16
        variable, square, fourth = E.powers(s)
        odds = []
        for name in ("DAWSON_ODD32", "ERFI_ODD32"):
            c = [E.value(w) for w in read(name)[0]]
            polynomial = E.estrin(variable, square, fourth, c, dekker)
            relative = (polynomial.e + APPROXIMATION[name][0]) / E.lower(interval(name, 0)[3])
            odds.append(E.upper(relative * (1 + U) + U))
        table = arb(0)
        imaginary = arb(0)
        for row in range(56):
            c = [E.value(w) for w in read("DAWSON_TABLE32")[row]]
            middle, h = dawson_interval(row, 8)
            variable_t, square_t, fourth_t = E.powers(h)
            p = E.estrin(variable_t, square_t, fourth_t, c, dekker)
            least = interval("DAWSON_TABLE32", row)[3]
            error = E.upper((p.e + APPROXIMATION["DAWSON_TABLE32"][row]) / least)
            table = max(table, error)
            if middle - h < 10:
                imaginary = max(imaginary, E.upper((1 + U) ** 3 * (1 + E.EXP32) * (1 + error) - 1))
        # Asymptotic from 32: terms to n = 4, the remainder of `dawson.md` with
        # N = 5, and a few roundings of the small terms.
        r = arb(2) ** -10
        asymptotic = arb(945) / 32 * r**5 / (1 - 22 * r) + arb(2) ** -700 + 6 * U
        label = "Dekker" if dekker else "Fma"
        out[label] = {"dawson": max(odds[0], table, asymptotic), "erfi": max(odds[1], imaginary)}
        print(f"binary32 {label}: dawson 2^{E.log2(out[label]['dawson'])}, erfi 2^{E.log2(out[label]['erfi'])}")
    dawson_error = max(v["dawson"] for v in out.values())
    erfi_error = max(v["erfi"] for v in out.values())
    print(f"binary32: dawson <= 0.5 + 2^{E.log2(2**24 * dawson_error)} ULP,"
          f" erfi <= 0.5 + 2^{E.log2(2**24 * erfi_error)} ULP")
    return {"dawson": dawson_error, "erfi": erfi_error}


def main() -> None:
    global SOURCE
    if "--write" in sys.argv[1:]:
        write()
    SOURCE = "".join(path.read_text(encoding="utf-8") for path in (TABLES, HERE / "dawson.rs"))
    E.SOURCE = SOURCE
    tables()
    thresholds()
    binary64()
    binary32()


if __name__ == "__main__":
    main()
