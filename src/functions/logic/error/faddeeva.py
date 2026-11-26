"""Generate the tables of `faddeeva.rs` and certify them with the error sums
of `faddeeva.md` (the Faddeeva function w and Dawson's integral D in the
first quadrant).

The words are read from `tables/faddeeva.rs`, `tables/constants.rs`, and
`faddeeva.rs`; the shared steps (exact values of words, the error classes)
come from `erf.py`.

1. The tables equal the generated rows: the Taylor coefficients a_k, k = 0,
   ..., 31, of
   - FADDEEVA_ROWS: F(c + t), F(s) = e^(s^2) erfc s, at c = j/2, j = 0, ...,
     16 (real);
   - FADDEEVA_DAWSON: D(c + t), D(s) = e^(-s^2) int_0^s e^(r^2) dr, at
     c = j/2, j = 0, ..., 16 (real);
   - FADDEEVA_CELLS: w(c + t), w(s) = e^(-s^2) erfc(-is), at the centers
     c = (n + 1) + i(m + 1) of the cells [n + 1/2, n + 3/2] x
     [m + 1/2, m + 3/2] whose lower-left corner lies inside |s| < 8,
     column by column (complex);
   each split into a head, a_0 to a_6 as double words (the nearest binary64
   value of each component and that of the rest), and a tail, a_7 to a_31
   in single words (a cell evaluates its class: degree 31, 25, or 22 with 7,
   6, or 5 double words); and FADDEEVA_ASYMPTOTIC, the coefficients
   c_n = (2n - 1)!!/2^n, n = 1, ..., 31, of the asymptotic series.
2. The approximation errors per component, with the Taylor series to 60
   terms in ball arithmetic and the Cauchy bound of the rest on the disk of
   radius 2: |w(s)| <= 1 for Im s >= 0 and |w(s)| <= 2e^(-Re(s^2)) + 1
   otherwise, |D(s)| <= |s| e^((Im s)^2), F(s) = w(is).
3. The error sums of `faddeeva.md` for both multipliers.

Every certified quantity is a ball of python-flint `arb` or `acb`, which
rounds outward.

Run: .venv/bin/python -I faddeeva.py            (certify)
     .venv/bin/python -I faddeeva.py --write    (rewrite `tables/faddeeva.rs`)
"""

import importlib.util
import math
import re
import sys
from pathlib import Path

from flint import acb, arb, ctx

HERE = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location("erf", HERE / "erf.py")
E = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(E)
ctx.prec = 640
TABLES = HERE.parent / "tables" / "error" / "faddeeva.rs"
U, PI, LN2 = E.U, E.PI, E.LN2
KAPPA = 2 / PI.sqrt()
I = acb(0, 1)
HEAD = 7
DEGREE = 31
TERMS = 60
ROWS = 17
# The radius of the Cauchy bound, and the largest |t| of a row (t in
# [-1/4, 1/4] x [-1/2, 1/2]) and of a cell (t in [-1/2, 1/2]^2).
RADIUS = arb(2)
SOURCE = ""


def cells() -> list[tuple[int, int]]:
    """(n, m) of the cells, column by column."""
    return [(n, m) for n in range(8) for m in range(8) if (2 * n + 1) ** 2 + (2 * m + 1) ** 2 < 256]


def columns() -> list[int]:
    """The index of the first cell of each column."""
    out, total = [], 0
    for n in range(8):
        out.append(total)
        total += sum(1 for column, _ in cells() if column == n)
    return out


def taylor_rows(kind: str, c: arb) -> list[arb]:
    """The first TERMS Taylor coefficients of F or D at the real point c:
    (k + 1) a_(k+1) = 2c a_k + 2a_(k-1) with a_1 = 2c a_0 - kappa for F, and
    (k + 1) a_(k+1) = -2c a_k - 2a_(k-1) with a_1 = 1 - 2c a_0 for D."""
    if kind == "F":
        first = (c * c).exp() * c.erfc()
        out = [first, 2 * c * first - KAPPA]
        sign = 1
    else:
        first = PI.sqrt() / 2 * (-(c * c)).exp() * c.erfi()
        out = [first, 1 - 2 * c * first]
        sign = -1
    for k in range(1, TERMS - 1):
        out.append(sign * (2 * c * out[k] + 2 * out[k - 1]) / (k + 1))
    return out


def taylor_cell(c: acb) -> list[acb]:
    """The first TERMS Taylor coefficients of w at c:
    (k + 1) a_(k+1) = -2c a_k - 2a_(k-1), a_1 = -2c a_0 + i kappa."""
    first = (-(c * c)).exp() * (-I * c).erfc()
    out = [first, -2 * c * first + I * KAPPA]
    for k in range(1, TERMS - 1):
        out.append(-(2 * c * out[k] + 2 * out[k - 1]) / (k + 1))
    return out


def asymptotic() -> list[arb]:
    """c_n = (2n - 1)!!/2^n for n = 2, ..., 31 (c_1 = 1/2 is exact in the
    kernel)."""
    out, value = [], arb(1) / 2
    for n in range(2, DEGREE + 1):
        value = value * (2 * n - 1) / 2
        out.append(value)
    return out


def split(x: arb) -> tuple[int, int]:
    high = E.nearest(x)
    return high, E.nearest(x - E.value(high))


def generate() -> dict[str, list]:
    """The rows of every table: heads as lists of words per coefficient, tails
    as lists of words."""
    tables = {}
    for name, kind in (("FADDEEVA_ROWS", "F"), ("FADDEEVA_DAWSON", "D")):
        heads, tails = [], []
        for j in range(ROWS):
            series = taylor_rows(kind, arb(j) / 2)
            heads.append([list(split(a)) for a in series[:HEAD]])
            tails.append([E.nearest(a) for a in series[HEAD : DEGREE + 1]])
        tables[name + "_HEAD"], tables[name + "_TAIL"] = heads, tails
    heads, tails = [], []
    for n, m in cells():
        series = taylor_cell(acb(n + 1, m + 1))
        heads.append([[*split(a.real), *split(a.imag)] for a in series[:HEAD]])
        tails.append([[E.nearest(a.real), E.nearest(a.imag)] for a in series[HEAD : DEGREE + 1]])
    tables["FADDEEVA_CELLS_HEAD"], tables["FADDEEVA_CELLS_TAIL"] = heads, tails
    tables["FADDEEVA_ASYMPTOTIC"] = [E.nearest(c) for c in asymptotic()]
    root = PI.sqrt() / 2
    tables["FADDEEVA_HALF_ROOT_PI"] = list(split(root))
    tables["FADDEEVA_TURNS"] = turns()
    return tables


def turns() -> list[int]:
    """Two zero words, then the bits 1 to 2240 of 1/pi after the binary
    point, 64 per word."""
    saved = ctx.prec
    ctx.prec = 2600
    bits = int((arb(2) ** 2240 / arb.pi()).floor().unique_fmpz())
    ctx.prec = saved
    return [0, 0] + [(bits >> (64 * (34 - k))) & ((1 << 64) - 1) for k in range(35)]


DOCS = {
    "FADDEEVA_ROWS": ["For $j = 0, \\dots, 16$: the Taylor coefficients $a_{k}$ of",
                      "$F(j/2 + t)$, $F(s) = e^{s^2}\\operatorname{erfc} s$,"],
    "FADDEEVA_DAWSON": ["For $j = 0, \\dots, 16$: the Taylor coefficients $a_{k}$ of",
                        "$D(j/2 + t)$, $D(s) = e^{-s^2}\\int_{0}^{s} e^{r^2}dr$,"],
    "FADDEEVA_CELLS": ["For the cells $[n + 1/2, n + 3/2] \\times [m + 1/2, m + 3/2]$ whose",
                       "lower-left corner lies inside $|s| < 8$, column by column: the Taylor",
                       "coefficients $a_{k}$ of $w(n + 1 + i(m + 1) + t)$,",
                       "$w(s) = e^{-s^2}\\operatorname{erfc}(-is)$,"],
}
HEAD_DOC = {
    "FADDEEVA_ROWS": "$a_{0}, \\dots, a_{6}$ as double words.",
    "FADDEEVA_DAWSON": "$a_{0}, \\dots, a_{6}$ as double words.",
    "FADDEEVA_CELLS": "$a_{0}, \\dots, a_{6}$ with each component a double word.",
}
TAIL_DOC = {
    "FADDEEVA_ROWS": "$a_{7}, \\dots, a_{31}$.",
    "FADDEEVA_DAWSON": "$a_{7}, \\dots, a_{31}$.",
    "FADDEEVA_CELLS": "$a_{7}, \\dots, a_{31}$, real and imaginary parts.",
}


def text(tables: dict[str, list]) -> str:
    """The text of `tables/faddeeva.rs` for the generated rows."""
    out = [
        "//! The tables of the Faddeeva kernel (`error/faddeeva.rs`), generated and",
        "//! certified by `error/faddeeva.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
    ]
    hexes = E.hex_word
    for family in ("FADDEEVA_ROWS", "FADDEEVA_DAWSON", "FADDEEVA_CELLS"):
        heads, tails = tables[family + "_HEAD"], tables[family + "_TAIL"]
        width = len(heads[0][0])
        for suffix, rows, doc in (("_HEAD", heads, HEAD_DOC), ("_TAIL", tails, TAIL_DOC)):
            if suffix == "_TAIL":
                out.append("")
            out += [f"    /// {line}" for line in DOCS[family]]
            out.append(f"    /// {doc[family]}")
            if suffix == "_HEAD":
                kind = f"[[f64; {width}]; {HEAD}]"
                helper = "Tables::f64_3d"
                lines = ["            [" + ", ".join("[" + ", ".join(hexes(w) for w in c) + "]" for c in row) + "],"
                         for row in rows]
            elif width == 4:
                kind = f"[[f64; 2]; {DEGREE + 1 - HEAD}]"
                helper = "Tables::f64_3d"
                lines = ["            [" + ", ".join("[" + ", ".join(hexes(w) for w in c) + "]" for c in row) + "],"
                         for row in rows]
            else:
                kind = f"[f64; {DEGREE + 1 - HEAD}]"
                helper = "Tables::f64_2d"
                lines = ["            [" + ", ".join(hexes(w) for w in row) + "]," for row in rows]
            out += [
                "    #[rustfmt::skip]",
                f"    pub const {family}{suffix}: &[{kind}; {len(rows)}] = {{",
                f"        static WORDS: [{kind}; {len(rows)}] = {helper}([",
                *lines,
                "        ]);",
                "        &WORDS",
                "    };",
            ]
        out.append("")
    out += ["    /// $c_{n} = (2n - 1)!!/2^n$ for $n = 2, \\dots, 31$: the coefficients of the",
            "    /// asymptotic series $w(s) \\sim \\frac{i}{\\sqrt\\pi s}\\sum_{n} c_{n}s^{-2n}$",
            "    /// beyond $c_{0} = 1$ and $c_{1} = 1/2$.",
            f"    pub const FADDEEVA_ASYMPTOTIC: [f64; {DEGREE - 1}] = Self::f64_1d(["]
    out += [f"        {hexes(word)}," for word in tables["FADDEEVA_ASYMPTOTIC"]]
    out += ["    ]);", "",
            "    /// $\\sqrt\\pi/2$ as a double word.",
            "    pub const FADDEEVA_HALF_ROOT_PI: [f64; 2] =",
            "        Self::f64_1d(["
            + ", ".join(hexes(word) for word in tables["FADDEEVA_HALF_ROOT_PI"]) + "]);", "",
            "    /// The bits of $1/\\pi$ for the phase of `Faddeeva::turns`: words 0 and 1",
            "    /// are zero, and word $w \\ge 2$ holds bits $64w - 127$ to $64w - 64$",
            "    /// after the binary point.",
            "    #[rustfmt::skip]",
            "    pub const FADDEEVA_TURNS: &[u64; 37] = {",
            "        static WORDS: [u64; 37] = ["]
    out += [f"            {hexes(word)}," for word in tables["FADDEEVA_TURNS"]]
    out += ["        ];", "        &WORDS", "    };", "}"]
    return "\n".join(out) + "\n"



# The certificate.

U = E.U
ROW_RADIUS = (arb(1) / 16 + arb(1) / 4).sqrt()
CELL_RADIUS = arb(2).sqrt() / 2


def upper(x) -> arb:
    return arb(abs(x).upper())


def lower(x) -> arb:
    return arb(x.lower())


def log2(x) -> str:
    return E.log2(arb(x))


def bound_f(c: arb) -> arb:
    """|F| on the disk of radius 2 about c >= 0: at most 1 where Re s >= 0,
    and 2e^(Re(s^2)) + 1 <= 2e^((2 - c)^2) + 1 elsewhere."""
    reach = max(arb(0), 2 - c)
    return 2 * (reach * reach).exp() + 1


def bound_d(c: arb) -> arb:
    """|D(s)| <= |s| e^((Im s)^2) <= (c + 2) e^4 on the disk."""
    return (c + 2) * arb(4).exp()


def bound_w(m: int) -> arb:
    """|w| on the disk of radius 2 about a center with imaginary part m + 1:
    1 in the upper half plane, 2e^(-Re(s^2)) + 1 <= 2e + 1 below it."""
    return arb(1) if m >= 1 else 2 * arb(1).exp() + 1


def approximation(series: list, stored: list, r: arb, bound: arb) -> tuple[arb, arb]:
    """E0 >= |p(t) - f(c + t)| and E1 >= |p'(t) - f'(c + t)| for |t| <= r: the
    differences of the first TERMS coefficients, and the Cauchy bounds of the
    rest on the disk of radius RADIUS where |f| <= bound."""
    q = r / RADIUS
    e0, e1 = arb(0), arb(0)
    for k in range(TERMS):
        size = upper((stored[k] if k <= DEGREE else 0) - series[k])
        e0 += size * r**k
        if k:
            e1 += k * size * r ** (k - 1)
    e0 += bound * q**TERMS / (1 - q)
    e1 += bound / RADIUS * q ** (TERMS - 1) * (TERMS - (TERMS - 1) * q) / (1 - q) ** 2
    return upper(e0), upper(e1)


class Val:
    """A real component over a box of t = u + iv: the ball `x` holds its exact
    value divided by the factor u^i v^j of f = (i, j), and `e` bounds the
    distance of the computed value from the exact one in the same unit; f is
    None for an exact zero."""

    __slots__ = ("e", "f", "x")

    def __init__(self, f, x, e=0) -> None:
        self.f, self.x, self.e = f, arb(x), upper(arb(e))


ZERO = Val(None, 0)


class Box:
    """A box of t: the balls u and v, and the multiplier. Every rounded
    operation adds u times the magnitude of its computed result, and
    `Dekker` rounds the product of a fused operation first."""

    def __init__(self, u: arb, v: arb, dekker: bool) -> None:
        self.u, self.v, self.dekker = u, v, dekker

    def at(self, a: Val, f) -> Val:
        scale = self.u ** (a.f[0] - f[0]) * self.v ** (a.f[1] - f[1])
        return Val(f, a.x * scale, a.e * upper(scale))

    def add(self, a: Val, b: Val, sign: int = 1) -> Val:
        """a + sign b, exactly."""
        if b.f is None:
            return a
        if a.f is None:
            return Val(b.f, sign * b.x, b.e)
        f = (min(a.f[0], b.f[0]), min(a.f[1], b.f[1]))
        a, b = self.at(a, f), self.at(b, f)
        return Val(f, a.x + sign * b.x, a.e + b.e)

    @staticmethod
    def mul(a: Val, b: Val) -> Val:
        if a.f is None or b.f is None:
            return ZERO
        return Val((a.f[0] + b.f[0], a.f[1] + b.f[1]), a.x * b.x,
                   upper(a.x) * b.e + a.e * upper(b.x) + a.e * b.e)

    @staticmethod
    def rnd(a: Val) -> Val:
        return a if a.f is None else Val(a.f, a.x, a.e + U * (upper(a.x) + a.e))

    @staticmethod
    def residual(a: Val) -> Val:
        """The exact error of TwoProduct or TwoSum giving `a`: at most u times
        its computed value."""
        return a if a.f is None else Val(a.f, arb(0, upper(U * (upper(a.x) + a.e))))

    def fma(self, a: Val, b: Val, c: Val, sign: int = 1) -> Val:
        """M::mul_add(sign a, b, c); exact when the product is an exact zero."""
        product = self.mul(a, b)
        if product.f is None:
            return c
        if self.dekker:
            product = self.rnd(product)
        return self.rnd(self.add(c, product, sign))

    def merge(self, high: Val, low: Val) -> tuple[Val, Val]:
        """The double word with the errors of both words carried by the high
        one."""
        if low.f is None or low.e == 0:
            return high, low
        if high.f is None:
            return Val(low.f, 0, low.e), Val(low.f, low.x)
        f = (min(high.f[0], low.f[0]), min(high.f[1], low.f[1]))
        return Val(f, self.at(high, f).x, self.at(high, f).e + self.at(low, f).e), Val(low.f, low.x)


def square(box: Box, t):
    """complex_square: (re^2 - im^2, 2 re im), with re + re exact."""
    re, im = t
    twice = ZERO if re.f is None else Val(re.f, 2 * re.x, 2 * re.e)
    squared = box.rnd(box.mul(im, im))
    return box.fma(re, re, ZERO if squared.f is None else Val(squared.f, -squared.x, squared.e)), \
        box.rnd(box.mul(twice, im))


def fold(box: Box, values: list, t) -> list:
    """One level of Estrin's scheme in the order of `fold`:
    (mul_add(re, h, mul_add(-im, h', l)), mul_add(re, h', mul_add(im, h, l')))."""
    re, im = t
    out = []
    for index in range(0, len(values), 2):
        low = values[index]
        if index + 1 == len(values):
            out.append(low)
            continue
        high = values[index + 1]
        out.append((box.fma(re, high[0], box.fma(im, high[1], low[0], -1)),
                    box.fma(re, high[1], box.fma(im, high[0], low[1]))))
    return out


def head_step(box: Box, t, value, coefficient):
    """One step of the double-word Horner head of `taylor`: the products of
    the high words, their difference or sum, and its sum with the constant
    are exact; their errors, the constant's low word, and the products by the
    low words are summed in the order of the kernel."""
    re, im = t
    (part, part_low), (other, other_low) = value
    high, low, high_im, low_im = coefficient
    out = []
    for left, right, sign, constant_high, constant_low, inner, inner_sign, outer in (
            (box.mul(re, part), box.mul(im, other), -1, high, low, other_low, -1, part_low),
            (box.mul(re, other), box.mul(im, part), 1, high_im, low_im, part_low, 1, other_low)):
        combined = box.add(left, right, sign)
        word = box.add(constant_high, combined)
        errors = box.rnd(box.add(box.rnd(box.add(box.residual(left), box.residual(right), sign)),
                                 box.rnd(box.add(box.residual(combined), box.residual(word)))))
        errors = box.rnd(box.add(errors, constant_low))
        errors = box.fma(re, outer, box.fma(im, inner, errors, inner_sign))
        out.append(box.merge(word, errors))
    return out


def product(box: Box, first, second):
    """The exact complex product of two pairs of components."""
    re = box.add(box.mul(first[0], second[0]), box.mul(first[1], second[1]), -1)
    im = box.add(box.mul(first[0], second[1]), box.mul(first[1], second[0]))
    return re, im


def cmul_val(box: Box, first, second):
    """Single-word complex product (a + ib)(c + id)."""
    re = box.fma(first[0], second[0], Val(*_negated(box.rnd(box.mul(first[1], second[1])))))
    im = box.fma(first[0], second[1], box.rnd(box.mul(first[1], second[0])))
    return re, im


def cmul_add_val(box: Box, factor, high, low):
    """Single-word complex multiply-add: low + factor * high."""
    re = box.fma(factor[0], high[0], box.fma(Val(*_negated(factor[1])), high[1], low[0]))
    im = box.fma(factor[0], high[1], box.fma(factor[1], high[0], low[1]))
    return re, im


def real_block4_val(box: Box, coeffs: list, t1, t2, t3):
    """Single-word a_0 + a_1 t + a_2 t^2 + a_3 t^3 for real coefficients."""
    a0, a1, a2, a3 = coeffs
    re = box.fma(a3, t3[0], box.fma(a2, t2[0], box.fma(a1, t1[0], a0)))
    im = box.fma(a3, t3[1], box.fma(a2, t2[1], box.rnd(box.mul(a1, t1[1]))))
    return re, im


def dw_add_val(box: Box, first, second):
    """Double-word sum by TwoSum on the high words and rounded low sum."""
    s = box.add(first[0], second[0])
    lo = box.rnd(box.add(box.residual(s), box.rnd(box.add(first[1], second[1]))))
    return box.merge(s, lo)


def dw_scale_val(box: Box, factor, word):
    """Exact scalar `factor` times a double word."""
    p = box.mul(factor, word[0])
    lo = box.fma(factor, word[1], box.residual(p))
    return p, lo


def dw_mul_val(box: Box, first, second):
    """`double_product` of two double words."""
    p = box.mul(first[0], second[0])
    other_sum = box.rnd(box.add(second[0], second[1]))
    lo = box.fma(first[0], second[1], box.fma(first[1], other_sum, box.residual(p)))
    return p, lo


ROW_BRANCHES = (
    (arb(0), arb(1) / 256, 4, 16),
    (arb(1) / 256, arb(1) / 64, 5, 19),
    (arb(1) / 64, arb(1) / 16, 7, 23),
    (arb(1) / 16, arb(1), 9, 32),
)


def box_r2_bounds(u: arb, v: arb) -> tuple[arb, arb]:
    """Exact minimum and maximum of u^2 + v^2 on the box u x v."""
    u_lo, u_hi = arb(u.lower()), arb(u.upper())
    v_lo, v_hi = arb(v.lower()), arb(v.upper())
    min_u = arb(0) if u_lo <= 0 <= u_hi else min(abs(u_lo), abs(u_hi))
    max_u = max(abs(u_lo), abs(u_hi))
    min_v = arb(0) if v_lo <= 0 <= v_hi else min(abs(v_lo), abs(v_hi))
    max_v = max(abs(v_lo), abs(v_hi))
    return arb((min_u * min_u + min_v * min_v).lower()), arb((max_u * max_u + max_v * max_v).upper())


def real_taylor_error(box: Box, t, head: list, tail: list, h_terms: int, m_terms: int) -> tuple[Val, Val]:
    """`real_taylor`: adaptive real double-word Goertzel on a_0 .. a_(H-1)
    with reassociated (coeff + s * next) + r * current, plus t^H * Y where Y
    uses four-term real blocks combined in t^4 over a_H .. a_(M-1)."""
    u, v = t
    twice = Val(u.f, 2 * u.x, 0) if u.f is not None else ZERO
    u2 = box.mul(u, u)
    v2 = box.mul(v, v)
    norm_sq = box.add(u2, v2)
    norm_lo = box.rnd(box.add(box.residual(norm_sq), box.rnd(box.add(box.residual(u2), box.residual(v2)))))
    s_pos = box.merge(norm_sq, norm_lo)
    s = (Val(*_negated(s_pos[0])), Val(*_negated(s_pos[1])))
    real_head = [(h, l) for h, l, _, _ in head]
    real_tail = [r for r, _ in tail]
    all_dw = real_head + [(w, ZERO) for w in real_tail]
    all_sw = [h for h, _ in real_head] + real_tail
    nxt = all_dw[h_terms - 1]
    if h_terms == 9:
        prod0 = box.mul(twice, nxt[0])
        sum0 = box.add(all_dw[7][0], prod0)
        cur = box.merge(sum0, box.rnd(box.add(box.residual(sum0), box.residual(prod0))))
    else:
        cur = dw_add_val(box, all_dw[h_terms - 2], dw_scale_val(box, twice, nxt))
    for k in range(h_terms - 3, 0, -1):
        base = dw_add_val(box, all_dw[k], dw_mul_val(box, s, nxt))
        prod = box.mul(twice, cur[0])
        total = box.add(base[0], prod)
        err = box.rnd(box.add(box.rnd(box.add(box.residual(prod), box.residual(total))), base[1]))
        upd = box.merge(total, box.fma(twice, cur[1], err))
        nxt, cur = cur, upd
    base0 = dw_add_val(box, all_dw[0], dw_mul_val(box, s, nxt))
    prod_re = box.mul(u, cur[0])
    sum_re = box.add(base0[0], prod_re)
    err_re = box.rnd(box.add(box.rnd(box.add(box.residual(prod_re), box.residual(sum_re))), base0[1]))
    head_re = box.merge(sum_re, box.fma(u, cur[1], err_re))
    head_im = box.merge(*dw_scale_val(box, v, cur))
    # Tail t^H * Y in single words: t2 = [RN(u^2) - RN(v^2), 2uv].
    t2 = (box.rnd(box.add(box.rnd(u2), Val(*_negated(box.rnd(v2))))), box.rnd(box.mul(twice, v)))
    t3 = cmul_val(box, t, t2)
    t4 = square(box, t2)
    y = all_sw[h_terms:m_terms]
    if h_terms == 4:
        k0 = real_block4_val(box, y[0:4], t, t2, t3)
        k1 = real_block4_val(box, y[4:8], t, t2, t3)
        k2 = real_block4_val(box, y[8:12], t, t2, t3)
        rem = cmul_add_val(box, t4, cmul_add_val(box, t4, k2, k1), k0)
        th_y = cmul_val(box, t4, rem)
    elif h_terms == 5:
        t5 = cmul_val(box, t, t4)
        t8 = square(box, t4)
        k0 = real_block4_val(box, y[0:4], t, t2, t3)
        k1 = real_block4_val(box, y[4:8], t, t2, t3)
        k2 = real_block4_val(box, y[8:12], t, t2, t3)
        k3 = (box.fma(y[13], t[0], y[12]), box.rnd(box.mul(y[13], t[1])))
        c0 = cmul_add_val(box, t4, k1, k0)
        c1 = cmul_add_val(box, t4, k3, k2)
        th_y = cmul_val(box, t5, cmul_add_val(box, t8, c1, c0))
    elif h_terms == 7:
        t7 = cmul_val(box, t3, t4)
        t8 = square(box, t4)
        k0 = real_block4_val(box, y[0:4], t, t2, t3)
        k1 = real_block4_val(box, y[4:8], t, t2, t3)
        k2 = real_block4_val(box, y[8:12], t, t2, t3)
        k3 = real_block4_val(box, y[12:16], t, t2, t3)
        c0 = cmul_add_val(box, t4, k1, k0)
        c1 = cmul_add_val(box, t4, k3, k2)
        th_y = cmul_val(box, t7, cmul_add_val(box, t8, c1, c0))
    else:
        t8 = square(box, t4)
        t9 = cmul_val(box, t, t8)
        t16 = square(box, t8)
        k0 = real_block4_val(box, y[0:4], t, t2, t3)
        k1 = real_block4_val(box, y[4:8], t, t2, t3)
        k2 = real_block4_val(box, y[8:12], t, t2, t3)
        k3 = real_block4_val(box, y[12:16], t, t2, t3)
        k4 = real_block4_val(box, y[16:20], t, t2, t3)
        k5 = (box.fma(y[22], t2[0], box.fma(y[21], t[0], y[20])),
              box.fma(y[22], t2[1], box.rnd(box.mul(y[21], t[1]))))
        c0 = cmul_add_val(box, t4, k1, k0)
        c1 = cmul_add_val(box, t4, k3, k2)
        c2 = cmul_add_val(box, t4, k5, k4)
        th_y = cmul_val(box, t9, cmul_add_val(box, t16, c2, cmul_add_val(box, t8, c1, c0)))
    fin_re = dw_add_val(box, head_re, (th_y[0], ZERO))
    fin_im = dw_add_val(box, head_im, (th_y[1], ZERO))
    return box.add(fin_re[0], fin_re[1]), box.add(fin_im[0], fin_im[1])


# The classes of the cells (`faddeeva_series.rs`): the number h of double-word
# coefficients, the degree n, and whether the head runs beside the tail.
NEAR_CELLS = {(0, 0), (0, 1), (1, 0), (2, 0), (3, 0)}
MIDDLE_CELLS = {(0, 2), (0, 3), (1, 1), (1, 2), (2, 1), (3, 1), (4, 0), (5, 0)}


def cell_class(n: int, m: int) -> tuple[int, int, bool]:
    if (n, m) in NEAR_CELLS:
        return 7, 31, False
    if (n, m) in MIDDLE_CELLS:
        return 6, 25, True
    return 5, 22, True


def taylor_error(box: Box, t, head: list, tail: list, h: int, n: int, beside: bool) -> tuple[Val, Val]:
    """The exact values and the errors of `cell_taylor` over the box for the
    coefficient values: head entries (high, low, imaginary high, imaginary
    low), tail entries (re, im). Returns h + l for both components. The tail
    is V = (a_h + a_(h+1) t) + t^2 Y with Y = a_(h+2) .. a_n by Estrin's scheme
    (single words: the high words of the head below a_7). Without `beside`,
    the head a_(h-1) .. a_0 is Horner's rule on double words from V: linear in
    V, so the error of V reaches the result as t^h times it, one exact complex
    product, and the head adds its own roundings. With `beside`, the head
    a_0 + ... + a_(h-1) t^(h-1) starts from the double word a_(h-1), and
    RN(t^h V) (t^h = t t^4 or t^2 t^4) joins it by TwoSum."""
    words = [(c[0], c[2]) for c in head] + list(tail)
    single = words[h:n + 1]
    second = square(box, t)
    [low_pair] = fold(box, single[:2], t)
    level = fold(box, single[2:], t)
    power = second
    while len(level) > 1:
        level = fold(box, level, power)
        power = square(box, power)
    [start] = fold(box, [low_pair, level[0]], second)
    if beside:
        coefficient = head[h - 1]
        value = [(coefficient[0], coefficient[1]), (coefficient[2], coefficient[3])]
        for coefficient in reversed(head[:h - 1]):
            value = head_step(box, t, value, coefficient)
        fourth = square(box, second)
        lead = cmul_val(box, t, fourth) if h == 5 else cmul_val(box, second, fourth)
        extra = cmul_val(box, lead, start)
        out = []
        for part, term in zip(value, extra):
            high, low = dw_add_val(box, part, (term, ZERO))
            out.append(box.add(high, low))
        return tuple(out)
    value = [(Val(start[0].f, start[0].x), ZERO), (Val(start[1].f, start[1].x), ZERO)]
    for coefficient in reversed(head[:h]):
        value = head_step(box, t, value, coefficient)
    exact = [Val(part.f, part.x) for part in t]
    power = exact
    for _ in range(h - 1):
        power = product(box, power, exact)
    spread = product(box, power, [ZERO if part.f is None else Val(part.f, arb(0, part.e)) for part in start])
    out = []
    for (high, low), propagated in zip(value, spread):
        total = box.add(high, low)
        if propagated.f is not None:
            total = box.add(total, Val(propagated.f, 0, upper(propagated.x)))
        out.append(total)
    return tuple(out)


def constant(x) -> Val:
    x = arb(x)
    return ZERO if x == 0 else Val((0, 0), x)


def parts(heads: list, tails: list, complex_: bool) -> tuple[list, list]:
    """The coefficient parts of a row or cell, an exact zero for a zero word."""
    value = E.value
    if complex_:
        head = [tuple(constant(value(w)) for w in words) for words in heads]
        tail = [(constant(value(r)), constant(value(i))) for r, i in tails]
    else:
        head = [(constant(value(h)), constant(value(l)), ZERO, ZERO) for h, l in heads]
        tail = [(constant(value(w)), ZERO) for w in tails]
    return head, tail


def stored(heads: list, tails: list, complex_: bool) -> list:
    """The values of the coefficients of a row or cell."""
    value = E.value
    if complex_:
        return [acb(value(h) + value(l), value(ih) + value(il)) for h, l, ih, il in heads] + \
            [acb(value(r), value(i)) for r, i in tails]
    return [value(h) + value(l) for h, l in heads] + [value(w) for w in tails]


def interval(lo, hi) -> arb:
    lo, hi = arb(lo), arb(hi)
    return arb((lo + hi) / 2, upper((hi - lo) / 2))


def evaluate(series: list, t: acb, rest: arb) -> acb:
    """sum a_k t^k over the ball t, plus a ball of radius `rest` for the
    terms beyond the series."""
    value = acb(0)
    for a in reversed(series):
        value = value * t + a
    return value + acb(arb(0, rest), arb(0, rest))


def rests(bound: arb, r: arb) -> tuple[arb, arb]:
    """Cauchy bounds of the terms from TERMS on of f and f' for |t| <= r."""
    q = r / RADIUS
    return (upper(bound * q**TERMS / (1 - q)),
            upper(bound / RADIUS * q ** (TERMS - 1) * (TERMS - (TERMS - 1) * q) / (1 - q) ** 2))


def boxes(u_lo, u_hi, v_lo, v_hi, count: int):
    """count x count balls covering [u_lo, u_hi] x [v_lo, v_hi]."""
    for i in range(count):
        for k in range(count):
            u = interval(u_lo + (u_hi - u_lo) * arb(i) / count, u_lo + (u_hi - u_lo) * arb(i + 1) / count)
            v = interval(v_lo + (v_hi - v_lo) * arb(k) / count, v_lo + (v_hi - v_lo) * arb(k + 1) / count)
            yield u, v


GENERATED: dict = {}


def series_of(kind: str, index) -> list:
    key = (kind, index)
    if key not in GENERATED:
        if kind == "C":
            n, m = index
            GENERATED[key] = taylor_cell(acb(n + 1, m + 1))
        else:
            GENERATED[key] = taylor_rows(kind, arb(index) / 2)
    return GENERATED[key]


def deviations(box: Box, t, series: list, words: list, bound: arb) -> tuple[arb, arb]:
    """Bounds of the components of p - f over the box, in the units of the
    result (the real part divided by u for the odd row of D, the imaginary
    part by v for the rows): the differences d of the first TERMS
    coefficients times the ranges of the components of t^k (the lesser of
    their balls and of r^k, or k r^(k - 1) for a scaled component), with
    Re(d t^k) = d_r Re t^k - d_i Im t^k for the complex ones, and the Cauchy
    bound of the rest at r = max |t|, where a component scaled by u or v is
    at most k r^(k - 1) of the factor."""
    exact = [Val(part.f, part.x) for part in t]
    units = ((1, 0) if t[0].f == (1, 0) else (0, 0), (0, 1) if t[1].f == (0, 1) else (0, 0))
    power = (constant(1), ZERO)
    real, imaginary = arb(0), arb(0)
    for k in range(TERMS):
        if k:
            power = product(box, power, exact)
        difference = (words[k] if k <= DEGREE else 0) - series[k]
        if difference == 0:
            continue
        r = upper(abs(acb(box.u, box.v)))
        plain = [k * r ** (k - 1) if f != (0, 0) else r**k for f in units]
        re_part, im_part = (min(upper(box.at(part, f).x), limit) if part.f is not None else arb(0)
                            for part, f, limit in zip(power, units, plain))
        if isinstance(difference, acb):
            first, second = upper(difference.real), upper(difference.imag)
            real += first * re_part + second * im_part
            imaginary += first * im_part + second * re_part
        else:
            size = upper(difference)
            real += size * re_part
            imaginary += size * im_part
    rest, rest_derivative = rests(bound, upper(abs(acb(box.u, box.v))))
    return (upper(real + (rest_derivative if units[0] == (1, 0) else rest)),
            upper(imaginary + (rest_derivative if units[1] == (0, 1) else rest)))


def pieces(lo, hi, count: int) -> list[arb]:
    lo, hi = arb(lo), arb(hi)
    return [interval(lo + (hi - lo) * arb(i) / count, lo + (hi - lo) * arb(i + 1) / count) for i in range(count)]


def deviation(series: list, words: list, r: arb, bound: arb) -> tuple[arb, arb]:
    """`approximation` at the stored coefficients."""
    return approximation(series, words, r, bound)


def derivative(values: list) -> list:
    return [k * a for k, a in enumerate(values)][1:]


def rest_of(bound: arb, r: arb, order: int) -> arb:
    """Cauchy bound of the terms from TERMS on of the order-th derivative,
    sum k^order |a_k| r^(k - order) with |a_k| <= bound/RADIUS^k: the ratio
    of consecutive terms is below (61/60)^order q, q = r/RADIUS."""
    q = r / RADIUS
    return upper(bound / RADIUS**order * arb(TERMS) ** order * q ** (TERMS - order)
                 / (1 - (arb(61) / 60) ** order * q))


def centered(series: list, bound: arb, u: arb, v: arb, sign: int, scaled: tuple) -> tuple[arb, arb]:
    """Ranges over the box u + i sign v of the components of f(c + t), in the
    units of `scaled` (the real part divided by u, the imaginary part by v,
    when flagged): the value at the center plus the largest slope times the
    radii. An unscaled component has slope at most max |f'|. A scaled one is
    a mean of a component of f' over the segment from the axis,
    G(v) = (1/v) int_0^v Re f'(u + i sign s) ds, so
    |dG/dv| = |Re f'(u + i sign v) - G(v)|/v <= max |f''|/2 and
    |dG/du| <= max |f''|, the maxima over the box extended to the axis
    (likewise for Re f(u + iv)/u)."""

    def at(values: list, order: int, point: acb) -> acb:
        return evaluate(values, point, rest_of(bound, upper(abs(point)), order))

    first = derivative(series)
    second = derivative(first)
    middle = acb(u.mid(), sign * v.mid())
    value = at(series, 0, middle)
    whole = upper(abs(at(first, 1, acb(u, sign * v))))
    out = []
    for part, flag in (("re", scaled[0]), ("im", scaled[1])):
        if flag:
            extended = acb(interval(0, upper(u)), sign * v) if part == "re" else acb(u, sign * interval(0, upper(v)))
            curve = upper(abs(at(second, 2, extended)))
            if part == "re":
                out.append(arb(value.real / u.mid(), curve * (u.rad() / 2 + v.rad())))
            else:
                out.append(arb(value.imag / v.mid(), curve * (u.rad() + v.rad() / 2)))
        else:
            radius = upper(abs(acb(arb(0, u.rad()), arb(0, v.rad()))))
            out.append(arb(value.real if part == "re" else value.imag, whole * radius))
    return out[0], out[1]


def row_boxes(kind: str, j: int, dekker: bool, u_range, v_range, count: int, sign: int):
    """For each box of u in u_range and v in v_range, with t = u + i sign v,
    the exact ranges and the error bounds of both components of the adaptive
    row polynomial of `kind` before the last rounding, in the units of the
    result: the real part (divided by u for the odd row of D at 0) and the
    imaginary part divided by v. Boxes straddling an adaptive radius threshold
    are subdivided 4x4 so the boundary error stays tight. Yields
    (u, v, re, re_error, im, im_error)."""
    name = "ROWS" if kind == "F" else "DAWSON"
    heads, tails = TABLE[f"FADDEEVA_{name}_HEAD"][j], TABLE[f"FADDEEVA_{name}_TAIL"][j]
    c = arb(j) / 2
    series = series_of(kind, j)
    bound = bound_f(c) if kind == "F" else bound_d(c)
    head, tail = parts(heads, tails, False)
    value = E.value
    branch_words = {
        (h_terms, m_terms): [
            value(heads[k][0]) + value(heads[k][1]) if k < min(h_terms, HEAD)
            else (value(heads[k][0]) if k < HEAD else (value(tails[k - HEAD]) if k < m_terms else arb(0)))
            for k in range(DEGREE + 1)
        ]
        for _, _, h_terms, m_terms in ROW_BRANCHES
    }
    odd = kind == "D" and j == 0
    thresholds = [b_hi * (1 + 8 * U) for _, b_hi, _, _ in ROW_BRANCHES[:-1]]
    for u0 in pieces(*u_range, count):
        for v0 in pieces(*v_range, count):
            lo0, hi0 = box_r2_bounds(u0, v0)
            straddles = any(lo0 <= thr < hi0 for thr in thresholds)
            sub = (
                [(u, v) for u in pieces(arb(u0.lower()), arb(u0.upper()), 4)
                        for v in pieces(arb(v0.lower()), arb(v0.upper()), 4)]
                if straddles else [(u0, v0)]
            )
            for u, v in sub:
                lo_r2, hi_r2 = box_r2_bounds(u, v)
                box = Box(u, v, dekker)
                t = (Val((1, 0), 1) if odd else Val((0, 0), u), Val((0, 1), sign))
                exact_re, exact_im = centered(series, bound, u, v, sign, (odd, True))
                worst_re_err, worst_im_err = arb(0), arb(0)
                for b_lo, b_hi, h_terms, m_terms in ROW_BRANCHES:
                    if hi_r2 < b_lo * (1 - 8 * U) or lo_r2 > b_hi * (1 + 8 * U):
                        continue
                    re, im = real_taylor_error(box, t, head, tail, h_terms, m_terms)
                    assert re.f == ((1, 0) if odd else (0, 0)) and im.f == (0, 1), (kind, j, re.f, im.f)
                    e_re, e_im = deviations(box, t, series, branch_words[(h_terms, m_terms)], bound)
                    worst_re_err = max(worst_re_err, upper(re.e + e_re))
                    worst_im_err = max(worst_im_err, upper(im.e + e_im))
                yield u, v, exact_re, worst_re_err, exact_im, worst_im_err


def row_errors(kind: str, j: int, dekker: bool, u_range, v_range, count: int, sign: int, boxes=None):
    """The relative errors of both components of a row over its boxes, the
    imaginary part relative to its least value over v; None for the imaginary
    part where its range contains zero, and then its largest error over v."""
    worst_re, worst_im, absolute = arb(0), arb(0), arb(0)
    for _, _, re, re_error, im, im_error in (boxes or row_boxes)(kind, j, dekker, u_range, v_range, count, sign):
        assert lower(abs(re)) > 0, (kind, j, re)
        worst_re = max(worst_re, upper(re_error / lower(abs(re))))
        absolute = max(absolute, im_error)
        if worst_im is not None and lower(abs(im)) > 0:
            worst_im = max(worst_im, upper(im_error / lower(abs(im))))
        else:
            worst_im = None
    return worst_re, worst_im, absolute


def f_rows(dekker: bool, boxes=None) -> list[tuple[arb, arb]]:
    """P1: w(x + iy) = F(y - ix) on each row, u = y - j/2, v = x."""
    out = []
    for j in range(ROWS):
        c = arb(j) / 2
        re, im, _ = row_errors("F", j, dekker, (max(arb(-1) / 4, -c), min(arb(1) / 4, 8 - c)),
                               (0, arb(1) / 2), 16, -1, boxes)
        assert im is not None, j
        out.append((re, im))
    return out


def cells_error(dekker: bool) -> list[tuple[arb, arb]]:
    """P3: the relative errors of both components of w on each cell, with the
    polynomial of its class: the double words below a_h, the high words from
    a_h to a_6, and the tail to a_n."""
    out = []
    value = E.value
    for (n, m), heads, tails in zip(cells(), TABLE["FADDEEVA_CELLS_HEAD"], TABLE["FADDEEVA_CELLS_TAIL"]):
        series = series_of("C", (n, m))
        h, degree, beside = cell_class(n, m)
        words = [acb(value(heads[k][0]) + value(heads[k][1]), value(heads[k][2]) + value(heads[k][3])) if k < h
                 else acb(value(heads[k][0]), value(heads[k][2])) if k < HEAD
                 else acb(*(value(word) for word in tails[k - HEAD])) if k <= degree
                 else acb(0) for k in range(DEGREE + 1)]
        head, tail = parts(heads, tails, True)
        worst_re, worst_im = arb(0), arb(0)
        for u in pieces(arb(-1) / 2, arb(1) / 2, 16):
            for v in pieces(arb(-1) / 2, arb(1) / 2, 16):
                box = Box(u, v, dekker)
                t = (Val((0, 0), u), Val((0, 0), v))
                re, im = taylor_error(box, t, head, tail, h, degree, beside)
                e_re, e_im = deviations(box, t, series, words, bound_w(m))
                least_re, least_im = lower(abs(re.x)) - e_re, lower(abs(im.x)) - e_im
                assert least_re > 0 and least_im > 0, ((n, m), u, v)
                worst_re = max(worst_re, upper((re.e + e_re) / least_re))
                worst_im = max(worst_im, upper((im.e + e_im) / least_im))
        out.append((worst_re, worst_im))
    return out


def d_rows(dekker: bool, boxes=None) -> list:
    """D on its rows (u = x - j/2, v = y in [0, 1/2]): the relative errors of
    the real part, and of the imaginary part over y where it keeps one sign,
    else its largest error over y."""
    out = []
    for j in range(ROWS):
        c = arb(j) / 2
        out.append(row_errors("D", j, dekker, (max(arb(-1) / 4, -c), min(arb(1) / 4, 8 - c)),
                              (0, arb(1) / 2), 16, 1, boxes))
    return out


# sine.md: sin and cos of the reduced angle within a relative delta of the
# values at the computed angle (radians path).
SINE = {False: arb("0.00535") * U, True: arb("0.00665") * U}
# reduction.md: the parts of pi/64 and the bound on k below 2^18.
REDUCTION_C = arb(2) ** arb("-139.8")


def exponential_error(dekker: bool) -> tuple[arb, arb, arb]:
    """`gaussian_normal` and `Faddeeva::gaussian_with` (optional double-word scale) for
    0 <= x, y < 2^20 and |y^2 - x^2| < 1400: each component of
    s e^(-z^2) = s e^g (cos 2xy - i sin 2xy) within rel |component| + abs |s| e^g,
    abs only where 2xy >= pi/128 (else the angle is exact). Returns rel, abs
    for the radians path, abs for `turns`.

    - g: the double word of y^2 - x^2 renormalized by TwoSum differs from it
      by the rounding of (error + (first_l - second_l)), at most
      u (2^-12 + 2^-12) for squares below 2^40, plus u^2 1420.
    - e^g = s(1 + T*) with |t - T*| <= eps_t and |t| <= tau (`gaussian.md`).
      Forming the double word of T(1 + t) by exact `two_product` + `Fast2Sum`,
      optionally scaling by a double-word constant (`double_product` + exact
      `Fast2Sum`, <= 9.05 u^2 including the constant's rounding), renormalizing
      cos and sin by exact `Fast2Sum` (|low| <= u |high|), and multiplying via
      `double_product` adds at most 19 u^2 on `Dekker`.
    - The angle: k = 0 is exact; otherwise within u 2^-38 (2xy < 2^16, so
      |phase_low| <= u 2^15 = 2^-38 joins the reduced low word) plus u |y_l|,
      2.04 u^2 |y*| and |k| 2^-139.8 (`reduction.md`, |k| < 2^20.36). `turns`:
      the 128-bit fraction within 2^-128 + 2^-128 (the set bit) + 2^-143,
      times pi/64, and 2^-102.5 of the angle."""
    gap = 2 * U * arb(2) ** -12 * (1 + U) + U * U * 1420
    tau, eps_t = E.TAIL, E.TAIL_ERROR
    delta = SINE[dekker]
    rounding = 19 * U * U
    rel = ((1 + tau) * delta + eps_t + rounding) / (1 - tau - eps_t) + gap * (1 + gap)
    k = arb(2) ** arb("20.36")
    angle = U * arb(2) ** -38 + U * U * PI / 128 + arb("2.04") * U * U * PI / 128 + k * REDUCTION_C
    turned = (2 * arb(2) ** -128 + arb(2) ** -143) * PI / 64 + arb(2) ** arb("-102.5") * PI / 128
    scale = (1 + tau) / (1 - tau - eps_t)
    return upper(rel), upper(angle * scale), upper(turned * scale)


def gaussian_box(x: arb, y: arb) -> tuple[arb, arb, arb]:
    """e^(y^2 - x^2), cos 2xy, and -sin 2xy over the box."""
    return (y * y - x * x).exp(), (2 * x * y).cos(), -(2 * x * y).sin()


def band(dekker: bool, boxes=None) -> tuple[arb, arb, arb]:
    """P2: w = e^(-z^2) + i kappa D for 1/2 < x < 8, 0 <= y <= 1/2, from the D
    rows and `gaussian`: Re w = e^g cos 2xy - kappa Im D and
    Im w = -e^g sin 2xy + kappa Re D. On each box, where both terms of a
    component keep the same sign, its relative error is at most the larger of
    theirs (the mediant inequality); elsewhere the sum of the errors over
    the least value of the sum. kappa D adds the error of double_product with
    the double word of kappa (3u^2 of the product), and the sums by TwoSum
    round their low words once (3u^2 of the terms). Also certifies the
    mirrored `erfc`/`erf` Dawson-strip path on a <= 1/2, 1/2 < b < 8 against
    S_w (returning its worst mixed coefficient as the third value)."""
    rel, absolute, _ = exponential_error(dekker)
    kappa = KAPPA
    worst_re, worst_im = arb(0), arb(0)
    worst_strip_re, worst_strip_im, worst_strip_allow = arb(0), arb(0), arb(0)
    for j in range(1, ROWS):
        c = arb(j) / 2
        u_range = (max(arb(-1) / 4, arb(1) / 2 - c), min(arb(1) / 4, 8 - c))
        for u, v, re, re_error, im, im_error in (boxes or row_boxes)("D", j, dekker, u_range, (0, arb(1) / 2), 16, 1):
            x, y = c + u, v
            magnitude, cosine, sine = gaussian_box(x, y)
            phase = arb(1) if upper(2 * x * y) >= PI / 128 else arb(0)
            first, first_error = magnitude * cosine, rel * upper(magnitude * cosine) + absolute * phase * upper(magnitude)
            second = -kappa * y * im
            second_error = kappa * upper(y) * (im_error + 3 * U * U * upper(im))
            sum_error = 3 * U * U * (upper(first) + upper(second))
            least = lower(first + second)
            explicit = upper((first_error + second_error + sum_error) / least) if least > 0 else None
            if lower(first) > 0 and lower(-im) > 0:
                # Same signs: Re w = |first| + kappa y |Im D / y|, and the
                # relative error is at most the larger of the two.
                mediant = max(upper(first_error / lower(first)),
                              upper((im_error + 3 * U * U * upper(im)) / lower(-im))) + 3 * U * U
                explicit = mediant if explicit is None else min(explicit, mediant)
            assert explicit is not None, ("Re w", x, y)
            worst_re = max(worst_re, explicit)
            other = magnitude * sine
            other_error = rel * upper(other) + absolute * phase * upper(magnitude)
            dawson = kappa * re
            dawson_error = kappa * (re_error + 3 * U * U * upper(re))
            least_im = lower(other + dawson)
            assert least_im > 0, ("Im w", x, y)
            worst_im = max(worst_im, upper((other_error + dawson_error + 3 * U * U * (upper(other) + upper(dawson))) / least_im))
            # Mirrored erfc / erf (a = y <= 1/2, b = x in (1/2, 8)): error of
            # kappa i E conj D(b + ia) divided by S_w via the mediant bound.
            b_num = kappa * (re_error + (rel + 4 * U * U) * upper(re))
            worst_strip_im = max(worst_strip_im, upper(b_num / least_im))
            a_num = kappa * upper(y) * (im_error + (rel + 4 * U * U) * upper(im))
            strip_a = upper(a_num / least) if least > 0 else None
            if lower(first) > 0 and lower(-im) > 0:
                mediant_a = upper((im_error + (rel + 4 * U * U) * upper(im)) / lower(-im))
                strip_a = mediant_a if strip_a is None else min(strip_a, mediant_a)
            assert strip_a is not None, ("erfc strip", x, y)
            worst_strip_re = max(worst_strip_re, strip_a)
            denom = max(arb(0), least) + least_im
            worst_strip_allow = max(worst_strip_allow, upper(kappa * (upper(re) + upper(y) * upper(im)) / denom))
    strip_allow = absolute * arb(2) ** 25 * 128 / PI * worst_strip_allow
    strip_mixed = upper(max(worst_strip_re, worst_strip_im, strip_allow) + 7 * U * U)
    return worst_re, worst_im, strip_mixed


# The adaptive asymptotic ranges (radius R, term count N): N = 32 on |z| >= 8,
# N = 18 on |z| >= 12, N = 14 on |z| >= 16, N = 10 on |z| >= 32.
FAR_RANGES = ((8, 32), (12, 18), (16, 14), (32, 10))
N_TERMS = 32


def remainder_dawson_real(x: arb, n_terms: int, start: int) -> arb:
    """|rho(x)| for real x >= start + 1, rho = D - D_N:
    rho' = -2x rho + c_N x^(-2N) gives
    rho(x) = e^(-x^2)(rho(x0) e^(x0^2) + c_N int_x0^x t^(-2N) e^(t^2) dt),
    and the integrand's logarithmic derivative 2t - 2N/t is at least ld on
    [x0, x], so the integral is at most (1/ld) x^(-2N) e^(x^2)."""
    x0 = arb(start)
    c_n = arb(math.prod(range(1, 2 * n_terms, 2))) / 2**n_terms
    ld = 2 * x0 - 2 * n_terms / x0
    assert lower(ld) > 1, (n_terms, start)
    exact = PI.sqrt() / 2 * (-(x0 * x0)).exp() * x0.erfi()
    partial = sum(arb(math.prod(range(1, 2 * n, 2))) / 2**n / x0 ** (2 * n) for n in range(n_terms)) / (2 * x0)
    rho0 = abs(exact - partial)
    return upper((x0 * x0 - x * x).exp() * rho0 + (1 / ld) * c_n * x ** (-2 * n_terms))


def far_remainder(ranges=FAR_RANGES, dawson_limit=arb(2) ** -63) -> tuple[arb, arb]:
    """|w - A_N| over all four adaptive ranges (|z| >= 8 with N = 32,
    |z| >= 12 with N = 18, |z| >= 16 with N = 14, |z| >= 32 with N = 10),
    relative to q/sqrt(pi) (real part) and p/sqrt(pi) (imaginary part)."""
    root = PI.sqrt()
    worst_re, worst_im = arb(0), arb(0)
    for radius, n_terms in ranges:
        r = arb(radius)
        c_n = arb(math.prod(range(1, 2 * n_terms, 2))) / 2**n_terms
        # (I) x, y >= 1/8
        first = c_n * r ** (2 - 2 * n_terms) * 64
        # (II) y < 1/8, x >= sqrt(R^2 - 1/64)
        x = (r * r - arb(1) / 64).sqrt() * (1 - 4 * U)
        rho = remainder_dawson_real(x, n_terms, max(6, radius // 2))
        y = arb(1) / 8
        size = (x * x + y * y).sqrt()
        near = (y * y).exp() * (rho + c_n * y * x ** (-2 * n_terms))
        slope = 2 * size * near + c_n * x ** (-2 * n_terms)
        second_re = KAPPA * slope * root * size * size
        second_im = KAPPA * near * root * size * size / x
        omitted = max(upper((arb(1) / 64 - x * x).exp() * root * size * size / arb(2) ** -15),
                      upper((-arb(676)).exp() * root * 677 / arb(2) ** -900)) if radius == 8 else arb(0)
        omitted_im = upper((y * y - x * x).exp() * 2 * x * y * root * size * size / x) if radius == 8 else arb(0)
        # (III) x < 1/8, y >= sqrt(R^2 - 1/64)
        rho_f = c_n / (root * x ** (2 * n_terms + 1)) + KAPPA * c_n * y * x ** (-2 * n_terms)
        third_re = rho_f * root * size * size / x
        third_im = (2 * size * rho_f + KAPPA * c_n * x ** (-2 * n_terms)) * root * size * size
        # D on 1/8 <= y <= 1/2 near the real axis.
        wide = arb(1) / 2
        near_d = (wide * wide).exp() * (rho + c_n * wide * x ** (-2 * n_terms))
        slope_d = 2 * (x * x + wide * wide).sqrt() * near_d + c_n * x ** (-2 * n_terms)
        dawson_re = near_d * 2 * (x * x + wide * wide) / x
        dawson_im = slope_d * 2 * (x * x + wide * wide)
        assert max(dawson_re, dawson_im) < dawson_limit, ("D far remainder", radius, n_terms)
        worst_re = max(worst_re, upper(max(first, second_re + omitted, third_re)))
        worst_im = max(worst_im, upper(max(first, second_im + omitted_im, third_im)))
    # The stored c_n (exact for n <= 15) against the exact ones: X = v^2 S'' moves
    # by at most sum |c_n - stored| |v|^n, |v| <= 1/64.
    stored_c = [E.value(word) for word in TABLE["FADDEEVA_ASYMPTOTIC"]]
    shift = sum(abs(stored_c[n - 2] - arb(math.prod(range(1, 2 * n, 2))) / 2**n) * (arb(1) / 64) ** n
                for n in range(2, N_TERMS))
    assert upper(shift) < arb(2) ** -100, "rounded c_n"
    return worst_re, worst_im


def far_evaluation(dekker: bool) -> tuple[arb, arb]:
    """`far` over boxes of (p, q) = (x, y)/|z|^2 for all four adaptive ranges
    (R = 8, 12, 16, 32): single reciprocal `inverse = 1 / norm` (giving
    |p_low| <= 4.04 u |p| and |p + p_low - p*| <= 28 u^2 |p|), S'' in
    four-term real blocks, and the leading O(|z|^-2) terms absorbed into q and
    p by exact `TwoSum` + `two_product` + `Fast2Sum`, leaving only O(|z|^-4) in
    the low words. Relative errors of R/q and J/p."""
    words = [constant(E.value(word)) for word in TABLE["FADDEEVA_ASYMPTOTIC"]]
    worst_re, worst_im = arb(0), arb(0)
    extra_round = 1 if dekker else 0
    for radius, n_terms in FAR_RANGES:
        limit = arb(1) / radius
        r2 = arb(1) / (radius * radius)
        for p_piece in pieces(0, limit, 8):
            for q_piece in pieces(0, limit, 8):
                if lower(p_piece * p_piece + q_piece * q_piece) > r2:
                    continue
                box = Box(p_piece, q_piece, dekker)
                real_v = Val((0, 0), p_piece * p_piece - q_piece * q_piece,
                             U * upper(abs(p_piece * p_piece - q_piece * q_piece)) + 120 * U * U * r2)
                imag_v = Val((1, 1), arb(-2), 2 * U * (1 + 100 * U))
                v1 = (real_v, imag_v)
                v2 = square(box, v1)
                v3 = cmul_val(box, v1, v2)
                v4 = square(box, v2)
                b0 = real_block4_val(box, words[0:4], v1, v2, v3)
                b1 = real_block4_val(box, words[4:8], v1, v2, v3)
                if n_terms == 10:
                    series = cmul_add_val(box, v4, b1, b0)
                elif n_terms == 14:
                    b2 = real_block4_val(box, words[8:12], v1, v2, v3)
                    series = cmul_add_val(box, v4, cmul_add_val(box, v4, b2, b1), b0)
                elif n_terms == 18:
                    v8 = square(box, v4)
                    b2 = real_block4_val(box, words[8:12], v1, v2, v3)
                    b3 = real_block4_val(box, words[12:16], v1, v2, v3)
                    c0 = cmul_add_val(box, v4, b1, b0)
                    c1 = cmul_add_val(box, v4, b3, b2)
                    series = cmul_add_val(box, v8, c1, c0)
                else:
                    v8 = square(box, v4)
                    v16 = square(box, v8)
                    b2 = real_block4_val(box, words[8:12], v1, v2, v3)
                    b3 = real_block4_val(box, words[12:16], v1, v2, v3)
                    b4 = real_block4_val(box, words[16:20], v1, v2, v3)
                    b5 = real_block4_val(box, words[20:24], v1, v2, v3)
                    b6 = real_block4_val(box, words[24:28], v1, v2, v3)
                    b7 = (box.fma(words[29], v1[0], words[28]), box.rnd(box.mul(words[29], v1[1])))
                    c0 = cmul_add_val(box, v4, b1, b0)
                    c1 = cmul_add_val(box, v4, b3, b2)
                    c2 = cmul_add_val(box, v4, b5, b4)
                    c3 = cmul_add_val(box, v4, b7, b6)
                    series = cmul_add_val(box, v16, cmul_add_val(box, v8, c3, c2), cmul_add_val(box, v8, c1, c0))
                extra = box.fma(v2[0], series[0], Val(*_negated(box.rnd(box.mul(v2[1], series[1])))))
                extra_im = box.fma(v2[0], series[1], box.rnd(box.mul(v2[1], series[0])))
                assert extra.f == (0, 0) and extra_im.f == (1, 1), (extra.f, extra_im.f)
                p2, q2 = upper(p_piece * p_piece), upper(q_piece * q_piece)
                xr, xr_error = upper(extra.x), extra.e
                xi, xi_error = upper(extra_im.x), extra_im.e
                out = []
                for big, small in ((p2, q2), (q2, p2)):
                    # lead = 1.5*big - 0.5*small via exact Fast2Sum (1.5*big) + TwoSum.
                    # Single reciprocal gives |base_low| <= 4.04 u |base| and
                    # |first_low| <= 9.10 u p^2 (error <= 90 u^2 p^2).
                    lead_mag = arb("1.5") * big + arb("0.5") * small
                    e1 = arb("1.5") * U * big
                    e2 = U * lead_mag
                    s1 = e1 + e2
                    s2 = s1 + xr
                    s3 = arb("0.5") * arb("9.10") * U * small + s2
                    tail_mag = arb("1.5") * arb("9.10") * U * big + s3
                    tail_error = U * (s1 + s2 + s3 + tail_mag) + xr_error \
                        + U * U * (135 * big + 45 * small) \
                        + extra_round * U * (arb("1.5") * arb("9.10") * U * big)
                    q_adj = arb("4.04") * U * (1 + lead_mag)
                    t_sum1 = q_adj + U * lead_mag
                    t_sum2 = t_sum1 + U * (1 + lead_mag)
                    inner = big * xi + t_sum2
                    outer = tail_mag + inner
                    low_error = U * (q_adj + t_sum1 + t_sum2 + inner + outer) \
                        + extra_round * U * (arb("4.04") * U * lead_mag + big * xi + tail_mag) \
                        + tail_error + big * xi_error + arb("4.04") * U * (tail_mag + big * xi) + 32 * U * U
                    value = 1 - lead_mag - xr - big * xi
                    # double_product with 1/sqrt(pi) adds (1 + extra_round) u |low|/|high| + 3 u^2.
                    scale_error = (1 + extra_round) * U * outer + 3 * U * U
                    out.append(upper((low_error + scale_error) / lower(value)))
                worst_re, worst_im = max(worst_re, out[0]), max(worst_im, out[1])
    return worst_re, worst_im


def _negated(a: Val) -> tuple:
    return (a.f, -a.x, a.e)


def constants() -> None:
    """The constants of `faddeeva.rs`, `faddeeva_series.rs`,
    `faddeeva_wide.rs`, and `complex_error.rs`, and the facts their comments
    state."""
    source = "".join((HERE / name).read_text(encoding="utf-8")
                     for name in ("faddeeva.rs", "faddeeva_series.rs", "faddeeva_wide.rs", "complex_error.rs"))

    def word(name: str) -> arb:
        found = re.search(rf"const {name}: f64 = f64::from_bits\(0x([0-9a-f_]+)\);", source)
        assert found is not None, name
        return E.value(int(found.group(1).replace("_", ""), 16))

    def number(name: str) -> arb:
        found = re.search(rf"const {name}: (?:f64|i64) = ([0-9.]+);", source)
        assert found is not None, name
        return arb(found.group(1))

    columns_found = re.search(r"const COLUMNS: \[usize; 8\] = \[([0-9, ]+)\];", source)
    assert columns_found is not None and [int(c) for c in columns_found.group(1).split(",")] == columns()
    for name, members in (("NEAR", NEAR_CELLS), ("MIDDLE", MIDDLE_CELLS)):
        mask = re.search(rf"const {name}: u64 = 0x([0-9a-f_]+);", source)
        assert mask is not None and int(mask.group(1).replace("_", ""), 16) == \
            sum(1 << index for index, cell in enumerate(cells()) if cell in members), name
    assert word("TINY") == arb(2) ** -900 and word("HUGE") == arb(2) ** 20 and number("FADED") == 26
    assert word("GAUSSIAN") == arb(2) ** -15 and word("TURN") == arb(2) ** 16
    assert word("LIFT") == arb(2) ** 200 and word("SQUARED") == arb(2) ** 511
    assert word("NORMAL_GUARD") == arb(2) ** -1021
    decayed = number("DECAYED")
    # DECAYED = 750: e^-750 < 2^-1082; 2 e^(-z^2) is below 2^-170 of Re w(-z)
    # over [2^-900, 2^20) with a^2 - b^2 >= 750; e^750 > 2^1082 so with a
    # 0.02 max(a, b) margin (over 6x the <= 0.0022 asymptotic perturbation)
    # every overflowed component exceeds 2^1051 >> 2^1024 and every underflowed
    # component is below 2^-1087 < 2^-1075.
    assert decayed == 750 and (-decayed).exp() < arb(2) ** -1082
    assert 2 * PI.sqrt() * (-decayed).exp() * (2 * arb(2) ** -900 + decayed * arb(2) ** 900) < arb(2) ** -170
    assert decayed.exp() * arb("0.015") / (2 * PI.sqrt() * arb(2) ** 20) > arb(2) ** 1051
    assert (-decayed).exp() * arb("1.003") / (PI.sqrt() * decayed.sqrt()) < arb(2) ** -1087
    assert 1 / (2 * decayed) + 1 / (PI.sqrt() * decayed * arb("0.5")) < arb("0.003")
    # Every point with x, y > 1/2 and |z| < 8 lies in a cell whose lower-left
    # corner (n + 1/2, m + 1/2) has (2n + 1)^2 + (2m + 1)^2 < 256: the corner
    # is below the point in both components; and no sum of two odd squares is
    # 256 (it is 2 modulo 8), so a corner at |s| >= 8 has |s|^2 >= 258/4 and
    # no computed |z|^2 below 64 reaches it.
    assert all((2 * n + 1) ** 2 + (2 * m + 1) ** 2 != 256 for n in range(8) for m in range(8))
    # The rows: 2u + SHIFT rounds 2u below 16.5 to j <= 16 (y < 8 or x < 8).
    assert ROWS == 17
    # The far term e^(-z^2) for y < 2^-15, x < 26: (2xy)^2 < 2^-18, so the
    # cosine series to phi^4/24 is within phi^6/720 < 2^-63.4 of cos phi.
    phi2 = (2 * 26 * arb(2) ** -15) ** 2
    assert phi2 < arb(2) ** -18 and phi2**3 / 720 < arb(2) ** arb("-63.4")
    # EXPONENT = 700: the scale 2^m of e^(|y^2 - x^2|) lies in [2^-1011, 2^1011],
    # so 2^m and 2 * 2^m <= 2^1012 stay normal, and a subnormal low word adds
    # at most 2^-1075 / 2^-1011 = 2^-64 of |E|.
    exponent = number("EXPONENT")
    # k = round(g 128/ln 2) and m = floor(k/128): |g|/ln 2 < 1009.9 gives |m| <= 1011.
    assert exponent == 700 and exponent / LN2 < arb("1009.9")
    # Beyond b >= 8 on the erfc/erf Dawson strip (a <= 1/2), e^(a^2 - b^2) <= e^(1/4 - 64)
    # is below 2^-80 of W_r (when cos 2ab < 0, a > pi/(4b)) and W_i, so S_D/S_w <= 1 + 2^-80.
    assert (arb("0.25") - 64).exp() / (PI.sqrt() / (4 * 8**3)) < arb(2) ** -80
    # LIMIT = 2800: |(y^2 - x^2)/2| < 1400 < 1419 keeps |k| < 2^18 in
    # `Power::reduce_sum`; beyond it e^(-z^2) is below 2^-4039 or above 2^4039.
    limit = number("LIMIT")
    assert limit / 2 * 128 / LN2 + 1 < 2**18 and limit / LN2 > 4039
    # SQUARED = 2^511: a != b with max(a, b) >= 2^511 gives |b^2 - a^2| >= 2^970.
    assert arb(2) ** (511 - 52) * arb(2) ** 511 >= arb(2) ** 970
    # The lift by 2^200: components below 2^-900 become [2^-874, 2^-700), and
    # with the other component below 2^20 every term beyond the first order is
    # below 2^-1300 of it.
    assert (arb(2) ** -700 * arb(2) ** 20) ** 2 < arb(2) ** -1300
    print("constants: COLUMNS, NEAR, MIDDLE, TINY, HUGE, FADED, GAUSSIAN, TURN, LIFT, SQUARED, EXPONENT, DECAYED, LIMIT")


def summary(results: dict) -> None:
    """The relative errors of each path before the last rounding, the mixed
    coefficients of the compositions, and the bounds in ULP."""
    worst = {}
    for label, r in results.items():
        w = max(r["P1"] + r["P3"] + [r["P2re"], r["P2im"], r["far"]])
        d_rel = max(r["Drows"] + [r["far"]])
        e_rel, e_abs = r["E"]
        # The allowance 2^-25 min(1, 2|xy|) |e^(-z^2)| in S covers the absolute
        # error of e^(-z^2), which only occurs where 2|xy| >= pi/128.
        allowance = e_abs * arb(2) ** 25 * 128 / PI
        mixed = max(r["N"], r["strip"], w + e_rel + allowance, d_rel + e_rel + allowance) + 4 * U * U
        worst[label] = (w, d_rel, mixed)
        print(f"{label}: w 2^{log2(w)}, D relative 2^{log2(d_rel)}, mixed 2^{log2(mixed)} (strip 2^{log2(r['strip'])})")
    w = max(v[0] for v in worst.values())
    d_rel = max(v[1] for v in worst.values())
    mixed = max(v[2] for v in worst.values())
    ulp = lambda x: log2(2**53 * x)
    print(f"binary64: w and erfcx (upper half plane) <= 0.5 + 2^{ulp(w)} ULP; D relative parts"
          f" <= 0.5 + 2^{ulp(d_rel)} ULP; mixed <= 0.5 + 2^{ulp(mixed)} ULP(S)")
    narrow = lambda x: log2(2**24 * (x + U))
    print(f"binary32: <= 0.5 + 2^{narrow(w)} ULP, mixed 0.5 + 2^{narrow(mixed)} ULP(S)")


TABLE: dict = {}


def main() -> None:
    generated = generate()
    if "--write" in sys.argv[1:]:
        TABLES.write_text(text(generated), encoding="utf-8")
        print("tables/faddeeva.rs: written")
    assert TABLES.read_text(encoding="utf-8") == text(generated), "tables/faddeeva.rs differs from the generated rows"
    TABLE.update(generated)
    constants()
    remainder_re, remainder_im = far_remainder()
    print(f"P4 far remainder: Re 2^{log2(remainder_re)}, Im 2^{log2(remainder_im)}")
    results = {}
    for dekker in (False,) if "--fast" in sys.argv[1:] else (False, True):
        label = "Dekker" if dekker else "Fma"
        rows = f_rows(dekker)
        cell = cells_error(dekker)
        e_rel, e_abs, turned = exponential_error(dekker)
        band_re, band_im, strip_mixed = band(dekker)
        far_re, far_im = far_evaluation(dekker)
        far = max(far_re, far_im) + max(remainder_re, remainder_im)
        d = d_rows(dekker)
        relative = [max(r, i) for r, i, _ in d[:1] + d[3:]] + [d[1][0], d[2][0]]
        absolute = max(d[1][2], d[2][2])
        print(f"{label} P1 F rows: Re 2^{log2(max(r for r, _ in rows))}, Im 2^{log2(max(i for _, i in rows))}")
        print(f"{label} P3 cells: Re 2^{log2(max(r for r, _ in cell))}, Im 2^{log2(max(i for _, i in cell))}")
        print(f"{label} P2 band: Re 2^{log2(band_re)}, Im 2^{log2(band_im)}, erfc strip 2^{log2(strip_mixed)}")
        print(f"{label} P4 far: Re 2^{log2(far_re)}, Im 2^{log2(far_im)} (with the remainder 2^{log2(far)})")
        print(f"{label} e^(-z^2): rel 2^{log2(e_rel)}, abs 2^{log2(e_abs)}, turns abs 2^{log2(turned)}")
        print(f"{label} D rows: relative 2^{log2(max(relative))}; |x| in [1/4, 5/4] per unit |y| 2^{log2(absolute)}")
        results[label] = {"P1": [max(r, i) for r, i in rows], "P3": [max(r, i) for r, i in cell],
                          "P2re": band_re, "P2im": band_im, "strip": strip_mixed, "far": far,
                          "E": (e_rel, max(e_abs, turned)), "Drows": relative, "N": absolute}
    summary(results)


if __name__ == "__main__":
    main()
