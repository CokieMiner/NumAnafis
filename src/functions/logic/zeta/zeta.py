"""Generate the tables of `zeta.rs` and certify them with the thresholds and
the error sums of `zeta.md` (the Riemann zeta function of real operands).

The words are read from `tables/zeta/zeta.rs` and `zeta.rs`; the helpers and
the error model of `gamma.py` are loaded by path.

1. The tables equal the generated rows.
   - `ZETA_DIRECT`: 41 rows centered at c_j = -1 + j/32 for j = 0, ..., 40 with
     half-width h = 1/64 covering [-1, 0.25), holding the degree-8 Chebyshev
     interpolant of zeta(c_j + t) directly (no division); a_0 and a_1 are
     double words.
   - `ZETA_POLE`: 29 rows centered at c_j = 0.25 + j/16 for j = 0, ..., 28 with
     half-width h = 1/32 covering [0.25, 2), holding the degree-6 Chebyshev
     interpolant of G(c_j + t) = (c_j + t - 1) zeta(c_j + t) (G(1) = 1); a_0
     and a_1 are double words.
   - `ZETA_TAIL`: 150 rows covering [2, 54) (32 rows per binade across
     e = 1, ..., 4 and 22 rows on [32, 54)), holding the degree-9 Chebyshev
     interpolant of H(c + t) = zeta(c + t) - 1; a_0 and a_1 are double words.
   - `ZETA_NEG`: 253 rows centered at c_j = -1 - j/4 for j = 0, ..., 252 with
     half-width h = 1/8 covering (-64, -1], holding the degree-12 Chebyshev
     interpolant of Q_j(c_j + t) = zeta(c_j + t) / (c_j + t - e_j), where
     e_j = -2 * (floor(j/8) + 1) is the unique negative even integer in each
     2-unit block; a_0, a_1, and a_2 are double words (16 words = 128 bytes).
   - `ZETA_LOG_TWO_PI` and `ZETA_LOG_PI`: double words of ln(2 pi) and ln pi.
2. The approximation errors of every row (binary64 full degree and binary32
   truncations) are certified by Taylor expansion to TERMS terms plus a Cauchy
   circle bound on the remainder.
3. The thresholds of `zeta.md`: unit rounding (54 / 25), negative overflow
   (-270 / -70), exactness of zeta(0) = -1/2, Fast2Sum preconditions, and
   absence of subnormal outputs.
4. The error sums of `zeta.md` for both multipliers (`Fma` and `Dekker`) in
   binary64 and binary32.

Every certified quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I zeta.py            (certify)
     .venv/bin/python -I zeta.py --write    (rewrite `tables/zeta/zeta.rs`)
"""

import contextlib
import importlib.util
import io
import math
import re
import struct
import sys
from pathlib import Path

from flint import acb, arb, arb_poly, arb_series

HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "zeta" / "zeta.rs"
SPEC = importlib.util.spec_from_file_location("gamma", HERE.parent / "eulerian" / "gamma" / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
G.ctx.prec = 320
G.ctx.cap = 40
U, U32, OMEGA, OMEGA32, PI, LN2 = G.U, G.U32, G.OMEGA, G.OMEGA32, G.PI, G.LN2
Q, add, mul, fma = G.Q, G.add, G.mul, G.fma
upper, lower, log2, value, expansion = G.upper, G.lower, G.log2, G.value, G.expansion
interpolant, coefficients, deviation, circle = G.interpolant, G.coefficients, G.deviation, G.circle
EXPONENTIAL, HALF_TURNS, TAIL, NARROW_EXP = G.EXPONENTIAL, G.HALF_TURNS, G.TAIL, G.NARROW_EXP

TERMS = 34
DIRECT_ROWS = 41
DIRECT_DEGREE = 8
DIRECT_DEGREE32 = 6
POLE_ROWS = 29
POLE_DEGREE = 6
POLE_DEGREE32 = 4
TAIL_ROWS = 150
TAIL_DEGREE = 9
TAIL_DEGREE32 = 6
NEG_ROWS = 253
NEG_DEGREE = 12
NEG_DEGREE32 = 9


def direct_interval(j: int) -> tuple[arb, arb]:
    """Center c and half-width h of row j of ZETA_DIRECT."""
    return arb(j - 32) / 32, arb(1) / 64


def pole_interval(j: int) -> tuple[arb, arb]:
    """Center c and half-width h of row j of ZETA_POLE."""
    return arb(j + 4) / 16, arb(1) / 32


def tail_interval(j: int) -> tuple[arb, arb]:
    """Center c and half-width h of row j of ZETA_TAIL (e = 1..5, 32/binade)."""
    e, i = j // 32 + 1, j % 32
    h = arb(2) ** e / 64
    return arb(2) ** e * (1 + arb(i) / 32) + h, h


def neg_interval(j: int) -> tuple[arb, arb, int]:
    """Center c (< 0), half-width h = 1/8, and deflated even zero e_j of ZETA_NEG."""
    return -1 - arb(j) / 4, arb(1) / 8, -2 * (j // 8 + 1)


def z_value(x):
    """zeta(x) away from x = 1."""
    return x.zeta()


def z_series(c: arb, count: int) -> list[arb]:
    """Taylor coefficients of zeta(c + t)."""
    return arb_series([c, 1], prec=count).zeta().coeffs()


def g_value(x):
    """G(x) = (x - 1) zeta(x), entire, with G(1) = 1."""
    if isinstance(x, arb) and x == 1:
        return arb(1)
    if isinstance(x, acb) and x == 1:
        return acb(1)
    return (x - 1) * x.zeta()


def g_series(c: arb, count: int) -> list[arb]:
    """Taylor coefficients of G(c + t) = 1 + (c - 1 + t)(zeta(c + t) - 1/(c + t - 1))."""
    deflated = arb_series([c, 1], prec=count).zeta(1, True)
    linear = arb_series([c - 1, 1], prec=count)
    return (1 + linear * deflated).coeffs()


def h_value(x):
    """H(x) = zeta(x) - 1 for Re x > 1."""
    return x.zeta() - 1


def h_series(c: arb, count: int) -> list[arb]:
    """Taylor coefficients of H(c + t) = zeta(c + t) - 1."""
    return (arb_series([c, 1], prec=count).zeta() - 1).coeffs()


def q_value(x, even2k: int):
    """Q(x) = zeta(x) / (x - even2k), entire and zero-free on [even2k - 9/8, even2k + 9/8]."""
    d = x - even2k
    if isinstance(x, arb) and d == 0:
        return arb_series([x, 1], prec=2).zeta().coeffs()[1]
    if isinstance(x, acb) and d == 0:
        return arb_series([x.real, 1], prec=2).zeta().coeffs()[1]
    return x.zeta() / d


def q_series(c: arb, even2k: int, count: int) -> list[arb]:
    """Taylor coefficients of Q(c + t) = zeta(c + t) / (c + t - even2k)."""
    zs = arb_series([c, 1], prec=count + 1).zeta().coeffs()
    if c == even2k:
        return zs[1 : count + 1]
    return (arb_series(zs[:count], prec=count) / arb_series([c - even2k, 1], prec=count)).coeffs()


def make_neg_rows() -> list[list[int]]:
    rows = []
    for j in range(NEG_ROWS):
        c, h, even2k = neg_interval(j)
        words = []
        for i, a in enumerate(interpolant(lambda t, c=c, e=even2k: q_value(c + t, e), -h, h, NEG_DEGREE)):
            words += expansion(a, 2 if i < 3 else 1)
        rows.append(words)
    return rows


def make_rows(count: int, interval_fn, val_fn, deg: int) -> list[list[int]]:
    rows = []
    for j in range(count):
        c, h = interval_fn(j)
        words = []
        for i, a in enumerate(interpolant(lambda t, c=c: val_fn(c + t), -h, h, deg)):
            words += expansion(a, 2 if i < 2 else 1)
        rows.append(words)
    return rows


def generate() -> dict[str, list[list[int]]]:
    return {
        "ZETA_DIRECT": make_rows(DIRECT_ROWS, direct_interval, z_value, DIRECT_DEGREE),
        "ZETA_POLE": make_rows(POLE_ROWS, pole_interval, g_value, POLE_DEGREE),
        "ZETA_TAIL": make_rows(TAIL_ROWS, tail_interval, h_value, TAIL_DEGREE),
        "ZETA_NEG": make_neg_rows(),
    }


DOCS = {
    "ZETA_DIRECT": [
        "For $c_{j} = (j - 32)/32$, $j = 0, \\dots, 40$, and $h = 1/64$ covering",
        "$[-1, 1/4)$: the degree-8 Chebyshev interpolant of $\\zeta(c_{j} + t)$",
        "directly (no pole division): $a_{0}$ and $a_{1}$ as double words, then",
        "$a_{2}, \\dots, a_{8}$.",
    ],
    "ZETA_POLE": [
        "For $c_{j} = (j + 4)/16$, $j = 0, \\dots, 28$, and $h = 1/32$ covering",
        "$[1/4, 2)$: the degree-6 Chebyshev interpolant of",
        "$G(c_{j} + t) = (c_{j} + t - 1)\\zeta(c_{j} + t)$: $a_{0}$ and $a_{1}$",
        "as double words, then $a_{2}, \\dots, a_{6}$.",
    ],
    "ZETA_TAIL": [
        "For $[2^{e}(1 + i/32), 2^{e}(1 + (i + 1)/32))$ covering $[2, 54)$, row",
        "$32(e - 1) + i$ for $e = 1, \\dots, 5$: the degree-9 Chebyshev",
        "interpolant of $H(c + t) = \\zeta(c + t) - 1$ on $[-h, h]$, $c$ the",
        "middle and $h = 2^{e - 6}$: $a_{0}$ and $a_{1}$ as double words, then",
        "$a_{2}, \\dots, a_{9}$.",
    ],
    "ZETA_NEG": [
        "For $c_{j} = -1 - j/4$, $j = 0, \\dots, 252$, and $h = 1/8$ covering",
        "$(-64, -1]$: the degree-12 Chebyshev interpolant of",
        "$Q_{j}(c_{j} + t) = \\zeta(c_{j} + t)/(c_{j} + t - e_{j})$ with",
        "$e_{j} = -2(\\lfloor j/8 \\rfloor + 1)$: $a_{0}, a_{1}, a_{2}$ as double",
        "words, then $a_{3}, \\dots, a_{12}$ (16 words = 128 bytes/row).",
    ],
}


def write() -> None:
    """Write `tables/zeta/zeta.rs` from the generated rows."""
    TABLES.parent.mkdir(parents=True, exist_ok=True)
    out = [
        "//! The tables of the real Riemann zeta kernel (`zeta/zeta.rs`), generated",
        "//! and certified by `zeta/zeta.py`.",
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
    print(f"tables/zeta/zeta.rs: {len(DOCS)} tables written")


SOURCE = ""


def read(name: str) -> list[list[int]]:
    body = re.search(rf"const {name}\b.*?= (.*?);\n", SOURCE, re.S)
    assert body is not None, name
    rows = re.findall(r"\[(0x[^\[\]]*)\]", body.group(1)) or [body.group(1)]
    return [[int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", row)] for row in rows]


def approximation_bound(series: list[arb], polynomial: list[arb], h: arb, rest: arb) -> arb:
    """max |p(t) - f(c + t)| on [-h, h]."""
    difference = [(polynomial[i] if i < len(polynomial) else arb(0)) - series[i] for i in range(TERMS)]
    return deviation(difference, -h, h) + rest


def least_abs(series: list[arb], h: arb, rest: arb) -> arb:
    """Lower bound on |f(c + t)| over [-h, h] on 8 subintervals."""
    taylor = arb_poly(series)
    return min(lower(taylor(arb(-h + 2 * h * (2 * k + 1) / 16, h / 8))) for k in range(8)) - rest


def estrin_deg8(t: arb, a: list[arb], dekker: bool) -> tuple[G.Q, G.Q]:
    """Estrin evaluation of (t^2, a_2 + ... + a_8 t^6)."""
    sq = mul(Q(t), Q(t))
    f4 = mul(sq, sq)
    p23 = fma(Q(t), Q(a[3]), Q(a[2]), dekker)
    p45 = fma(Q(t), Q(a[5]), Q(a[4]), dekker)
    p67 = fma(Q(t), Q(a[7]), Q(a[6]), dekker)
    return sq, fma(f4, fma(sq, Q(a[8]), p67, dekker), fma(sq, p45, p23, dekker), dekker)


def estrin_deg9(t: arb, a: list[arb], dekker: bool) -> tuple[G.Q, G.Q]:
    """Estrin evaluation of (t^2, a_2 + ... + a_9 t^7)."""
    sq = mul(Q(t), Q(t))
    f4 = mul(sq, sq)
    p23 = fma(Q(t), Q(a[3]), Q(a[2]), dekker)
    p45 = fma(Q(t), Q(a[5]), Q(a[4]), dekker)
    p67 = fma(Q(t), Q(a[7]), Q(a[6]), dekker)
    p89 = fma(Q(t), Q(a[9]), Q(a[8]), dekker)
    return sq, fma(f4, fma(sq, p89, p67, dekker), fma(sq, p45, p23, dekker), dekker)


def estrin_deg6(t: arb, a: list[arb], dekker: bool) -> tuple[G.Q, G.Q]:
    """Estrin evaluation of (t^2, a_2 + ... + a_6 t^4)."""
    sq = mul(Q(t), Q(t))
    f4 = mul(sq, sq)
    p23 = fma(Q(t), Q(a[3]), Q(a[2]), dekker)
    p45 = fma(Q(t), Q(a[5]), Q(a[4]), dekker)
    return sq, fma(f4, Q(a[6]), fma(sq, p45, p23, dekker), dekker)


def certify_direct(rows: list[list[int]]) -> tuple[dict[bool, arb], arb]:
    """Certify ZETA_DIRECT on [-1, 0.25) (exact zeta(0) = -1/2, Fast2Sum, errors)."""
    assert value(rows[32][0]) == -arb(1) / 2
    assert upper(value(rows[32][1])) < arb(2) ** -68
    worst64 = {False: arb(0), True: arb(0)}
    worst32 = arb(0)
    for j, row in enumerate(rows):
        c, h = direct_interval(j)
        poly = coefficients(row, 2)
        poly32 = [value(row[0]), value(row[2])] + [value(w) for w in row[4 : 4 + DIRECT_DEGREE32 - 1]]
        series = z_series(c, TERMS)
        radius = min(arb("0.85") * (1 - c), arb("1.25"))
        q = h / radius
        rest = circle(z_value, c, radius) * q**TERMS / (1 - q)
        approx64 = approximation_bound(series, poly, h, rest)
        approx32 = approximation_bound(series, poly32, h, rest)
        z_min = least_abs(series, h, rest)
        assert z_min > arb("0.08"), (j, z_min)
        a0, a0_lo = value(row[0]), value(row[1])
        a1, a1_lo = value(row[2]), value(row[3])
        rest_c = [arb(0), arb(0)] + [value(w) for w in row[4:]]
        assert lower(a0) > upper(a1) * h * (1 + 2 * U), j
        for dekker in (False, True):
            sq, ser = estrin_deg8(h, rest_c, dekker)
            prod_m = upper(a1) * h * (1 + U)
            prod_err = U * prod_m
            head_m = upper(a0) + prod_m
            fast_res = U * head_m
            rest_q = add(Q(fast_res), add(Q(prod_err), Q(a0_lo)))
            linear = fma(Q(a1_lo), Q(h), rest_q, dekker)
            low_q = fma(sq, ser, linear, dekker)
            worst64[dekker] = max(worst64[dekker], upper((approx64 + low_q.e) / z_min))
        poly_abs = sum(upper(c_i) * h**i for i, c_i in enumerate(poly32))
        worst32 = max(worst32, upper(approx32 / z_min + 12 * U * poly_abs / z_min))
    print(f"direct total: Fma 2^{log2(worst64[False])}, Dekker 2^{log2(worst64[True])}, f32 2^{log2(worst32)}")
    return worst64, worst32


def certify_pole(rows: list[list[int]]) -> tuple[dict[bool, arb], arb]:
    """Certify ZETA_POLE G(x)/(x - 1) on [0.25, 2)."""
    worst64 = {False: arb(0), True: arb(0)}
    worst32 = arb(0)
    for j, row in enumerate(rows):
        c, h = pole_interval(j)
        poly = coefficients(row, 2)
        poly32 = [value(row[0]), value(row[2])] + [value(w) for w in row[4 : 4 + POLE_DEGREE32 - 1]]
        series = g_series(c, TERMS)
        radius = next(r for r in (arb(1), arb(3) / 4, arb(5) / 4) if abs(abs(c - 1) - r) > arb(1) / 8)
        q = h / radius
        rest = circle(g_value, c, radius) * q**TERMS / (1 - q)
        approx64 = approximation_bound(series, poly, h, rest)
        approx32 = approximation_bound(series, poly32, h, rest)
        g_min = least_abs(series, h, rest)
        assert g_min > arb("0.55"), (j, g_min)
        a0, a0_lo = value(row[0]), value(row[1])
        a1, a1_lo = value(row[2]), value(row[3])
        rest_c = [arb(0), arb(0)] + [value(w) for w in row[4:]]
        assert lower(a0) > upper(a1) * h * (1 + 2 * U), j
        for dekker in (False, True):
            sq, ser = estrin_deg6(h, rest_c, dekker)
            prod_m = upper(a1) * h * (1 + U)
            prod_err = U * prod_m
            head_m = upper(a0) + prod_m
            fast_res = U * head_m
            rest_q = add(Q(fast_res), add(Q(prod_err), Q(a0_lo)))
            linear = fma(Q(a1_lo), Q(h), rest_q, dekker)
            low_q = fma(sq, ser, linear, dekker)
            assert lower(a0) - upper(a1) * h > upper(low_q.m + low_q.e) * (1 + 2 * U), j
            g_err = approx64 + low_q.e
            worst64[dekker] = max(worst64[dekker], upper(g_err / g_min + 10 * U * U))
        poly_abs = sum(upper(c_i) * h**i for i, c_i in enumerate(poly32))
        worst32 = max(worst32, upper(approx32 / g_min + 12 * U * poly_abs / g_min + 2 * U))
    print(f"pole total:   Fma 2^{log2(worst64[False])}, Dekker 2^{log2(worst64[True])}, f32 2^{log2(worst32)}")
    return worst64, worst32


def certify_tail(rows: list[list[int]]) -> tuple[dict[bool, arb], arb]:
    """Certify ZETA_TAIL on [2, 54) (32/binade, degree 9 / 6)."""
    worst64 = {False: arb(0), True: arb(0)}
    worst32 = arb(0)
    for j, row in enumerate(rows):
        c, h = tail_interval(j)
        poly = coefficients(row, 2)
        poly32 = [value(row[0]), value(row[2])] + [value(w) for w in row[4 : 4 + TAIL_DEGREE32 - 1]]
        series = h_series(c, TERMS)
        radius = min((c - 1) * arb(3) / 4, 16 * h)
        q = h / radius
        rest = circle(h_value, c, radius) * q**TERMS / (1 - q)
        approx64 = approximation_bound(series, poly, h, rest)
        approx32 = approximation_bound(series, poly32, h, rest)
        z_min = arb(1) + max(arb(0), least_abs(series, h, rest))
        a0, a0_lo = value(row[0]), value(row[1])
        a1, a1_lo = value(row[2]), value(row[3])
        rest_c = [arb(0), arb(0)] + [value(w) for w in row[4:]]
        assert lower(a0) > upper(a1) * h * (1 + 2 * U), j
        assert upper(a0) + upper(a1) * h * arb("1.2") < arb("0.7"), j
        for dekker in (False, True):
            sq, ser = estrin_deg9(h, rest_c, dekker)
            prod_m = upper(a1) * h * (1 + U)
            prod_err = U * prod_m
            head_m = upper(a0) + prod_m
            fast_res = U * head_m
            rest_q = add(Q(fast_res), add(Q(prod_err), Q(a0_lo)))
            linear = fma(Q(a1_lo), Q(h), rest_q, dekker)
            low_q = fma(sq, ser, linear, dekker)
            corr = add(Q(U * (1 + head_m)), low_q)
            worst64[dekker] = max(worst64[dekker], upper((approx64 + corr.e) / z_min))
        if c - h < 25:
            poly_abs = sum(upper(c_i) * h**i for i, c_i in enumerate(poly32))
            worst32 = max(worst32, upper(approx32 / z_min + 12 * U * poly_abs / z_min + U))
    print(f"tail total:   Fma 2^{log2(worst64[False])}, Dekker 2^{log2(worst64[True])}, f32 2^{log2(worst32)}")
    return worst64, worst32


def estrin_deg12_tail(t: arb, a: list[arb], dekker: bool) -> tuple[G.Q, G.Q]:
    """Estrin evaluation of (t^3, a_3 + ... + a_12 t^9)."""
    sq = mul(Q(t), Q(t))
    cube = mul(sq, Q(t))
    f4 = mul(sq, sq)
    f8 = mul(f4, f4)
    p34 = fma(Q(t), Q(a[4]), Q(a[3]), dekker)
    p56 = fma(Q(t), Q(a[6]), Q(a[5]), dekker)
    p78 = fma(Q(t), Q(a[8]), Q(a[7]), dekker)
    p910 = fma(Q(t), Q(a[10]), Q(a[9]), dekker)
    p1112 = fma(Q(t), Q(a[12]), Q(a[11]), dekker)
    mid = fma(f4, fma(sq, p910, p78, dekker), fma(sq, p56, p34, dekker), dekker)
    return cube, fma(f8, p1112, mid, dekker)


def certify_neg(rows: list[list[int]]) -> tuple[dict[bool, arb], arb]:
    """Certify ZETA_NEG on (-64, -1] (uniform width 1/4, degree 12 / 9, a_0..a_2 double words)."""
    worst64 = {False: arb(0), True: arb(0)}
    worst32 = arb(0)
    for j, row in enumerate(rows):
        c, h, even2k = neg_interval(j)
        poly = coefficients(row, 3)
        poly32 = [value(row[0]), value(row[2]), value(row[4])] + [
            value(w) for w in row[6 : 6 + NEG_DEGREE32 - 2]
        ]
        series = q_series(c, even2k, TERMS)
        radius = next(r for r in (arb("0.75"), arb("0.875"), arb("0.625")) if abs(abs(c - even2k) - r) > arb("0.1"))
        q = h / radius
        rest = circle(lambda x, e=even2k: q_value(x, e), c, radius) * q**TERMS / (1 - q)
        approx64 = approximation_bound(series, poly, h, rest)
        approx32 = approximation_bound(series, poly32, h, rest)
        q_min = least_abs(series, h, rest)
        a0, a0_lo = value(row[0]), value(row[1])
        a1, a1_lo = value(row[2]), value(row[3])
        a2, a2_lo = value(row[4]), value(row[5])
        rest_c = [arb(0), arb(0), arb(0)] + [value(w) for w in row[6:]]
        assert lower(a0) > upper(a1) * h * (1 + 2 * U), j
        for dekker in (False, True):
            cube, ser = estrin_deg12_tail(h, rest_c, dekker)
            # (p1, p1_err) = two_product(a1, t), Fast2Sum head1 = a0 + p1
            p1_m = upper(a1) * h * (1 + U)
            p1_err = U * p1_m
            head1_m = upper(a0) + p1_m
            fast1_res = U * head1_m
            # (sq, sq_err) = two_product(t, t), (p2, p2_err) = two_product(a2, sq), Fast2Sum head = head1 + p2
            sq_m = h * h * (1 + U)
            sq_err = U * sq_m
            p2_m = upper(a2) * sq_m * (1 + U)
            p2_err = U * p2_m
            assert lower(a0) - upper(a1) * h > p2_m * (1 + 2 * U), j
            head_m = head1_m + p2_m
            fast2_res = U * head_m
            # quad_tail = fma(a2, sq_err, fma(a2_lo, sq, p2_err))
            quad_tail = fma(Q(a2), Q(sq_err), fma(Q(a2_lo), Q(sq_m), Q(p2_err), dekker), dekker)
            res_sum = add(Q(fast1_res), Q(fast2_res))
            lin_tail = fma(Q(a1_lo), Q(h), add(Q(p1_err), Q(a0_lo)), dekker)
            rest_q = add(res_sum, add(lin_tail, quad_tail))
            low_q = fma(cube, ser, rest_q, dekker)
            assert lower(a0) - upper(a1) * h - p2_m > upper(low_q.m + low_q.e) * (1 + 2 * U), j
            # Exact Sterbenz d = x - even2k multiplied into renormalized (q_hi, q_lo) via TwoProduct.
            q_err = approx64 + low_q.e
            worst64[dekker] = max(worst64[dekker], upper(q_err / q_min + 6 * U * U))
        poly_abs = sum(upper(c_i) * h**i for i, c_i in enumerate(poly32))
        worst32 = max(worst32, upper(approx32 / q_min + 18 * U * poly_abs / q_min + U))
    print(f"neg total:    Fma 2^{log2(worst64[False])}, Dekker 2^{log2(worst64[True])}, f32 2^{log2(worst32)}")
    return worst64, worst32


def certify_cold() -> tuple[arb, arb]:
    """Certify cold paths: (-270, -64] in binary64 (`Dekker`), (-70, -64] in binary32."""
    assert upper(arb(54).zeta() - 1) < U
    assert upper(arb(25).zeta() - 1) < U32
    x270 = math.nextafter(-270.0, 0.0)
    assert lower(abs(arb(x270).zeta())) > OMEGA * arb(2) ** 10
    b70 = struct.unpack(">I", struct.pack(">f", -70.0))[0]
    x70 = struct.unpack(">f", struct.pack(">I", b70 - 1))[0]
    assert lower(abs(arb(x70).zeta())) > OMEGA32 * arb("1.5")
    for m in range(1, 15):
        xp = math.nextafter(float(-2 * m), 0.0)
        assert lower(abs(arb(xp).zeta())) > arb(2) ** -62
        bm = struct.unpack(">I", struct.pack(">f", float(-2 * m)))[0]
        xpf = struct.unpack(">f", struct.pack(">I", bm - 1))[0]
        assert lower(abs(arb(xpf).zeta())) > arb(2) ** -34

    with contextlib.redirect_stdout(io.StringIO()):
        gamma_source = (
            (HERE.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
            + (HERE.parent / "tables" / "eulerian" / "gamma.rs").read_text(encoding="utf-8")
            + (HERE.parent / "eulerian" / "gamma" / "gamma.rs").read_text(encoding="utf-8")
            + (HERE.parent / "eulerian" / "gamma" / "gamma_reflection.rs").read_text(encoding="utf-8")
        )
        G.SOURCE = gamma_source
        G.extended_errors()
        ext_sum_dekker = G.EXTENDED_SUM[True]

    l2p_words = read("LOG_TWO_PI")[0]
    lp_words = read("LOG_PI")[0]
    l2p_err = abs((2 * PI).log() - value(l2p_words[0]) - value(l2p_words[1]))
    lp_err = abs(PI.log() - value(lp_words[0]) - value(lp_words[1]))

    omitted_zeta = upper(arb(65).zeta().log())
    assert omitted_zeta < arb(2) ** -64
    max_ln_sin = arb(32)
    sine_ln_err = -(1 - HALF_TURNS[True] * U).log() + ext_sum_dekker * max_ln_sin
    worst_cold64 = arb(0)
    for a, b in G.stirling_grid(arb(65), arb(271)):
        stirling_err, stirling_low = G.stirling64(a, b, True, True, ext_sum_dekker)
        x_max = b - 1
        xl2p_m = x_max * (2 * PI).log()
        xl2p_err = x_max * l2p_err + 4 * U * U * xl2p_m
        lg_m = upper(b.lgamma())
        tail_m = U * (lg_m + xl2p_m + PI.log() + max_ln_sin) + stirling_low + U * xl2p_m + U * max_ln_sin
        sum_err = 8 * U * tail_m + lp_err
        abs_exp_err = stirling_err + xl2p_err + sine_ln_err + sum_err + omitted_zeta
        rel = EXPONENTIAL[True] * U + (1 + EXPONENTIAL[True] * U) * (abs_exp_err.exp() - 1)
        worst_cold64 = max(worst_cold64, upper(rel))

    y_hi = arb(71)
    stirling32_err = y_hi * G.NARROW_LOG * y_hi.log() + 16 * U * upper(y_hi.lgamma()) + arb(2) ** -64
    ln_f32_err = (
        stirling32_err
        + arb(70) * abs((2 * PI).log() - value(l2p_words[0]))
        + abs(PI.log() - value(lp_words[0]))
        + omitted_zeta
        + 8 * U * arb(150)
    )
    exp32_err = NARROW_EXP + (1 + NARROW_EXP) * (ln_f32_err.exp() - 1)
    worst_cold32 = upper((1 + exp32_err) * (1 + HALF_TURNS[True] * U + 2 * U) * (1 + U) - 1)
    print(f"cold total:   f64 2^{log2(worst_cold64)}, f32 2^{log2(worst_cold32)}")
    return worst_cold64, worst_cold32


def certify() -> None:
    global SOURCE
    if not TABLES.is_file():
        raise FileNotFoundError(f"{TABLES} not found; run with --write first")
    SOURCE = (
        (HERE.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + TABLES.read_text(encoding="utf-8")
    )
    generated = generate()
    for name, expected in generated.items():
        actual = read(name)
        assert actual == expected, f"table {name} does not match generated words"
    print(f"tables/zeta/zeta.rs: {len(generated)} tables match")

    direct64, direct32 = certify_direct(generated["ZETA_DIRECT"])
    pole64, pole32 = certify_pole(generated["ZETA_POLE"])
    tail64, tail32 = certify_tail(generated["ZETA_TAIL"])
    neg64, neg32 = certify_neg(generated["ZETA_NEG"])
    cold64, cold32 = certify_cold()

    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        worst = max(direct64[dekker], pole64[dekker], tail64[dekker], neg64[dekker], cold64)
        ulp_extra = upper(worst / U)
        print(f"binary64 {label}: worst pre-rounding 2^{log2(worst)} (0.5 + 2^{log2(ulp_extra)} ULP)")
        assert ulp_extra < arb(2) ** -3, (label, ulp_extra)
    worst32 = max(direct32, pole32, tail32, neg32, cold32)
    ulp32_extra = upper(worst32 / U32)
    print(f"binary32:        worst pre-rounding 2^{log2(worst32)} (0.5 + 2^{log2(ulp32_extra)} ULP)")
    assert ulp32_extra < arb(2) ** -9, ulp32_extra


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
    else:
        certify()
