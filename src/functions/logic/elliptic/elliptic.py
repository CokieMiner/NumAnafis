r"""Generate the tables of `elliptic.rs` and certify them with the error sums
of `elliptic.md` (complete elliptic integrals $K(m)$ and $E(m)$).

The words are read from `tables/elliptic/elliptic.rs`, `tables/constants.rs`,
and `elliptic.rs`.

1. The tables equal the generated rows:
   - `ELLIPTIC_K_MID`, `ELLIPTIC_E_MID`: 33 uniform rows on $[-1/2, 1/2]$
     (centers $c_k = (k - 16)/32$, $h = 1/64$), degree 9, $c_0$ and $c_1$ as
     double words; `MID32`: 17 rows (step $1/16$, $h = 1/32$), degree 7,
     single words.
   - `ELLIPTIC_K_NEAR`, `ELLIPTIC_E_NEAR`: 48 binade rows on
     $t = 1 - m \in (1/16, 1/2)$ (3 binades, 16 rows/binade, $h = 2^{e-5}$),
     degree 9, $c_0$ and $c_1$ as double words; `NEAR32`: 24 rows (8/binade),
     degree 7, single words.
   - `ELLIPTIC_K_NEG`, `ELLIPTIC_E_NEG`: 80 binade rows on
     $u = -m \in (1/2, 16)$ (5 binades, 16 rows/binade, $h = 2^{e-5}$),
     degree 9, $c_0$ and $c_1$ as double words; `NEG32`: 40 rows (8/binade),
     degree 7, single words.
   - `ELLIPTIC_K_LOG_P`, `ELLIPTIC_K_LOG_Q`, `ELLIPTIC_E_LOG_P`,
     `ELLIPTIC_E_LOG_Q`: degree-10 Chebyshev interpolants on $t \in [0, 1/16]$
     of $P_K(t)$, $Q_K(t)$, $P_E(t)$, and $\tilde{Q}_E(t) = Q_E(t)/t$ in the
     decomposition $K(1-t) = P_K(t) - Q_K(t)\ln t$,
     $E(1-t) = P_E(t) - t\tilde{Q}_E(t)\ln t$, with $c_0$ and $c_1$ as double
     words; the `32` counterparts are degree 6, single words.
2. Rigorous approximation errors on every row via exact Picard-Fuchs Taylor
   series (or positive power series for $P, Q$) to 28 terms plus closed-form
   Cauchy / geometric tail bounds, bounded over 64 sub-pieces of each interval.
3. Certified rounding error budgets for both multipliers (`Fma` and `Dekker`)
   across all six binary64 regions and all five binary32 regions, plus
   `Fast2Sum` preconditions and huge-negative asymptotic bounds ($m \le -2^{70}$).

Every certified quantity is a ball of python-flint `arb` at 320-bit working
precision (plain single-string parses, arithmetic, transcendentals, and exact
`lower()`/`upper()` accessors; no `arb.union`, two-argument `arb`, or `+/-`).

Run: .venv/bin/python -I elliptic.py            (certify)
     .venv/bin/python -I elliptic.py --write    (rewrite `tables/elliptic/elliptic.rs`)
"""

from __future__ import annotations

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import acb, arb, arb_poly, ctx

ctx.prec = 320
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "elliptic" / "elliptic.rs"
CONSTANTS = HERE.parent / "tables" / "constants.rs"

U = arb(2) ** -53
U32 = arb(2) ** -24
PI = arb.pi()
LN2 = arb(2).log()
LN4 = 2 * LN2
TERMS = 28
PIECES = 64

def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def lower(x) -> arb:
    return arb(abs(arb(x)).lower())


# Certified bounds imported from `pow.md`, `log.md`, `multiplier.md`, `quotient.md`.
EPS_L = {False: arb(2) ** arb("-68.72"), True: arb(2) ** arb("-68.36")}
# `Reduction::extended_sum` (`pow.md`) on s_h >= 17, |s_l| <= u s_h:
# |ell| <= u(1 + rho) <= 1.006 u, adding 5u|ell| + |ell|rho^4/(1-rho) + ell^2/2
# plus one rounding joining the constant word (<= 71 * 2^-43 + u), divided by ln(17).
RHO_LOG = arb(2) ** arb("-7.472")
ELL_MAX = U * (1 + RHO_LOG)
EXT_SUM_EXTRA = upper(
    (5 * U * ELL_MAX + ELL_MAX * (RHO_LOG ** 4) / (1 - RHO_LOG) + ELL_MAX * ELL_MAX / 2
     + U * (71 * arb(2) ** -43 + ELL_MAX))
    / arb(17).log()
)
EPS_L_SUM = {dekker: upper(EPS_L[dekker] + EXT_SUM_EXTRA) for dekker in (False, True)}
EPS_L32 = arb(2) ** arb("-43.06")
EPS_DSQRT = arb("5.2") * U * U
EPS_DRECIP = {False: arb("9.1") * U * U, True: arb("18.2") * U * U}
EPS_DPROD = {False: arb(4) * U * U, True: arb(6) * U * U}
EPS_DIV = {False: arb(41) * U * U, True: arb("48.5") * U * U}


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    if field == 0:
        return arb(sign * fraction) * arb(2) ** -1074
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def nearest(x: arb) -> int:
    """The binary64 word nearest the midpoint of x."""
    mid = x.mid()
    if mid == 0:
        return 0
    man, exp = mid.man_exp()
    exact = Fraction(int(man)) * Fraction(2) ** int(exp)
    return int.from_bytes(struct.pack(">d", exact.numerator / exact.denominator), "big")


def double_word(x: arb) -> tuple[int, int]:
    """(high, low) binary64 words of x."""
    h = nearest(x)
    l = nearest(x - value(h))
    return h, l


def k_val(m: arb) -> arb:
    return acb(m).elliptic_k().real


def e_val(m: arb) -> arb:
    return acb(m).elliptic_e().real


def taylor_k_at(c: arb, nterms: int) -> list[arb]:
    """Taylor coefficients k_n = K^{(n)}(c) / n! for m = c + t, c < 1."""
    if c == 0:
        out = [PI / 2]
        for n in range(1, nterms):
            out.append(out[-1] * (arb(2 * n - 1) / (2 * n)) ** 2)
        return out
    k0 = k_val(c)
    e0 = e_val(c)
    k1 = (e0 - (1 - c) * k0) / (2 * c * (1 - c))
    out = [k0, k1]
    denom_base = 4 * c * (1 - c)
    b = 4 * (1 - 2 * c)
    for n in range(nterms - 2):
        num = (2 * n + 1) ** 2 * out[n] - b * (n + 1) ** 2 * out[n + 1]
        out.append(num / (denom_base * (n + 2) * (n + 1)))
    return out


def taylor_e_at(c: arb, nterms: int) -> list[arb]:
    """Taylor coefficients e_n = E^{(n)}(c) / n! for m = c + t, c < 1."""
    if c == 0:
        a = arb(1)
        out = [PI / 2]
        for n in range(1, nterms):
            a = a * (arb(2 * n - 1) / (2 * n)) ** 2
            out.append((PI / 2) * a / (1 - 2 * n))
        return out
    k0 = k_val(c)
    e0 = e_val(c)
    e1 = (e0 - k0) / (2 * c)
    out = [e0, e1]
    denom_base = 4 * c * (1 - c)
    for n in range(nterms - 2):
        num = (2 * n - 1) * (2 * n + 1) * out[n] - 4 * ((1 - 2 * c) * n + (1 - c)) * (n + 1) * out[n + 1]
        out.append(num / (denom_base * (n + 2) * (n + 1)))
    return out


def series_pq(nterms: int) -> dict[str, list[arb]]:
    """Exact positive power-series coefficients in t of P_K, Q_K, P_E, Q_E_tilde."""
    a = [arb(1)]
    b = [arb(0)]
    for n in range(1, nterms + 1):
        a.append(a[-1] * (arb(2 * n - 1) / (2 * n)) ** 2)
        b.append(b[-1] + arb(2) / ((2 * n - 1) * (2 * n)))
    c = [arb(0)] + [a[n] * (arb(2 * n) / (2 * n - 1)) for n in range(1, nterms + 1)]
    d = [arb(0)] + [b[n] - arb(1) / ((2 * n - 1) * (2 * n)) for n in range(1, nterms + 1)]
    return {
        "K_LOG_P": [a[n] * (LN4 - b[n]) for n in range(nterms)],
        "K_LOG_Q": [a[n] / 2 for n in range(nterms)],
        "E_LOG_P": [arb(1)] + [c[n] * (LN4 - d[n]) for n in range(1, nterms)],
        "E_LOG_Q": [c[n + 1] / 2 for n in range(nterms)],
    }


def chebyshev_power_coeffs(func, a: arb, b: arb, deg: int, shift_center: arb) -> list[arb]:
    """Interpolate `func(shift_center + u)` at Chebyshev nodes of u in [a - shift_center, b - shift_center],
    returning the monomial coefficients in u of degree `deg`."""
    n = deg + 1
    mid = (a + b) / 2
    half = (b - a) / 2
    # Evaluate on Chebyshev nodes of [-1, 1] -> x = mid + half * s
    s_nodes = [((2 * k + 1) * PI / (2 * n)).cos() for k in range(n)]
    ys = [func(mid + half * s) for s in s_nodes]
    # Chebyshev coefficients c_j in sum c_j T_j(s)
    cheb = []
    for j in range(n):
        acc = arb(0)
        for k in range(n):
            acc += ys[k] * (j * (2 * k + 1) * PI / (2 * n)).cos()
        cheb.append((arb(1) if j == 0 else arb(2)) * acc / n)
    # Build polynomial in s, then compose s = (u + shift_center - mid) / half
    # T_0 = 1, T_1 = s, T_{j+1} = 2s T_j - T_{j-1}
    p_s = arb_poly([arb(0)])
    t_prev = arb_poly([arb(1)])
    t_curr = arb_poly([arb(0), arb(1)])
    p_s += cheb[0] * t_prev
    if n > 1:
        p_s += cheb[1] * t_curr
    for j in range(2, n):
        t_next = arb_poly([arb(0), arb(2)]) * t_curr - t_prev
        p_s += cheb[j] * t_next
        t_prev, t_curr = t_curr, t_next
    # s(u) = (shift_center - mid)/half + (1/half) * u
    u_to_s = arb_poly([(shift_center - mid) / half, arb(1) / half])
    p_u = p_s(u_to_s)
    return [p_u[j] for j in range(n)]


def pack_row(coeffs: list[arb], dw: bool) -> list[int]:
    if not dw:
        return [nearest(c) for c in coeffs]
    h0, l0 = double_word(coeffs[0])
    h1, l1 = double_word(coeffs[1])
    return [h0, l0, h1, l1] + [nearest(c) for c in coeffs[2:]]


def unpack_row(words: list[int], dw: bool) -> list[arb]:
    if not dw:
        return [value(w) for w in words]
    return [value(words[0]) + value(words[1]), value(words[2]) + value(words[3])] + [
        value(w) for w in words[4:]
    ]


def poly_diff_bound(taylor: list[arb], poly_coeffs: list[arb], a: arb, b: arb, tail: arb) -> arb:
    """Rigorous upper bound on max_{u in [a, b]} |P(u) - f(u)| where f(u) = sum_{n<N} taylor[n] u^n + R(u),
    |R(u)| <= tail, by re-expanding D(u) = P(u) - T_N(u) on PIECES subintervals."""
    n = len(taylor)
    diff = [arb(0)] * n
    for j in range(n):
        diff[j] = (poly_coeffs[j] if j < len(poly_coeffs) else arb(0)) - taylor[j]
    poly_d = arb_poly(diff)
    step = (b - a) / PIECES
    half = step / 2
    best = arb(0)
    for i in range(PIECES):
        center = a + step * (i + arb("0.5"))
        # Exact shift D(center + v) via composition with center + v
        shifted = poly_d(arb_poly([center, arb(1)]))
        bound = arb(0)
        hp = arb(1)
        for j in range(len(shifted)):
            bound += upper(shifted[j]) * hp
            hp *= half
        best = max(best, upper(bound))
    return upper(best + tail)


def cauchy_tail_k(c: arb, h: arb, r: arb, nterms: int) -> arb:
    """Cauchy tail bound for K(m) on |m - c| <= h < r < 1 - c."""
    min_den = min(arb(1), 1 - c - r)
    assert min_den > 0
    m_bound = (PI / 2) / min_den.sqrt()
    ratio = h / r
    assert ratio < 1
    return upper(m_bound * (ratio ** nterms) / (1 - ratio))


def cauchy_tail_e(c: arb, h: arb, r: arb, nterms: int) -> arb:
    """Cauchy tail bound for E(m) on |m - c| <= h < r < 1 - c."""
    m_bound = (PI / 2) * (1 + abs(c) + r).sqrt()
    ratio = h / r
    assert ratio < 1
    return upper(m_bound * (ratio ** nterms) / (1 - ratio))


def binade_interval(j: int, count: int, e0: int) -> tuple[arb, arb]:
    """Middle c and half-width h of row j in binade table starting at 2^{e0}."""
    e = j // count + e0
    i = j % count
    h = arb(2) ** e / (2 * count)
    c = arb(2) ** e * (1 + arb(i) / count) + h
    return c, h


def generate_all() -> dict[str, tuple[bool, list[list[int]] | list[int]]]:
    """Generate all binary64 and binary32 elliptic tables."""
    pq = series_pq(TERMS + 4)

    def eval_pq(key: str, t: arb) -> arb:
        cs = pq[key]
        # Evaluate Horner on TERMS + 4 terms (tail < 2^-120 on [0, 1/16])
        acc = arb(0)
        for coef in reversed(cs):
            acc = acc * t + coef
        return acc

    out: dict[str, tuple[bool, list]] = {}
    for fn_name, fn in (("K", k_val), ("E", e_val)):
        # MID: 33 rows on [-1/2, 1/2], c_k = (k - 16)/32, h = 1/64, deg 9, dw
        rows = []
        for k in range(33):
            c = arb(k - 16) / 32
            h = arb(1) / 64
            coeffs = chebyshev_power_coeffs(fn, c - h, c + h, 9, c)
            rows.append(pack_row(coeffs, True))
        out[f"ELLIPTIC_{fn_name}_MID"] = (True, rows)

        # MID32: 17 rows on [-1/2, 1/2], c_k = (k - 8)/16, h = 1/32, deg 7, sw
        rows32 = []
        for k in range(17):
            c = arb(k - 8) / 16
            h = arb(1) / 32
            coeffs = chebyshev_power_coeffs(fn, c - h, c + h, 7, c)
            rows32.append(pack_row(coeffs, False))
        out[f"ELLIPTIC_{fn_name}_MID32"] = (False, rows32)

        # NEAR: 48 rows on t = 1 - m in (1/16, 1/2), e0 = -4, 16/binade, deg 9, dw
        near_fn = lambda t, f=fn: f(1 - t)
        rows = []
        for j in range(48):
            c, h = binade_interval(j, 16, -4)
            coeffs = chebyshev_power_coeffs(near_fn, c - h, c + h, 9, c)
            rows.append(pack_row(coeffs, True))
        out[f"ELLIPTIC_{fn_name}_NEAR"] = (True, rows)

        # NEAR32: 24 rows, 8/binade, deg 7, sw
        rows32 = []
        for j in range(24):
            c, h = binade_interval(j, 8, -4)
            coeffs = chebyshev_power_coeffs(near_fn, c - h, c + h, 7, c)
            rows32.append(pack_row(coeffs, False))
        out[f"ELLIPTIC_{fn_name}_NEAR32"] = (False, rows32)

        # NEG: 80 rows on u = -m in (1/2, 16), e0 = -1, 16/binade, deg 9, dw
        neg_fn = lambda u, f=fn: f(-u)
        rows = []
        for j in range(80):
            c, h = binade_interval(j, 16, -1)
            coeffs = chebyshev_power_coeffs(neg_fn, c - h, c + h, 9, c)
            rows.append(pack_row(coeffs, True))
        out[f"ELLIPTIC_{fn_name}_NEG"] = (True, rows)

        # NEG32: 40 rows, 8/binade, deg 7, sw
        rows32 = []
        for j in range(40):
            c, h = binade_interval(j, 8, -1)
            coeffs = chebyshev_power_coeffs(neg_fn, c - h, c + h, 7, c)
            rows32.append(pack_row(coeffs, False))
        out[f"ELLIPTIC_{fn_name}_NEG32"] = (False, rows32)

        # LOG_P / LOG_Q on t in [0, 1/16], shift_center = 0
        for part in ("LOG_P", "LOG_Q"):
            key = f"{fn_name}_{part}"
            f_pq = lambda t, k=key: eval_pq(k, t)
            c64 = chebyshev_power_coeffs(f_pq, arb(0), arb(1) / 16, 10, arb(0))
            out[f"ELLIPTIC_{key}"] = (True, pack_row(c64, True))
            c32 = chebyshev_power_coeffs(f_pq, arb(0), arb(1) / 16, 6, arb(0))
            out[f"ELLIPTIC_{key}32"] = (False, pack_row(c32, False))

    return out


def fmt_word(w: int) -> str:
    h = f"{w:016x}"
    return f"0x{h[0:4]}_{h[4:8]}_{h[8:12]}_{h[12:16]}"


def render_tables(generated: dict[str, tuple[bool, list]]) -> str:
    docs = {
        "ELLIPTIC_K_MID": "Uniform rows on $[-1/2, 1/2]$ ($c_{k} = (k - 16)/32$, $h = 1/64$): degree-9 Chebyshev interpolants of $K(c_{k} + t)$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_E_MID": "Uniform rows on $[-1/2, 1/2]$ ($c_{k} = (k - 16)/32$, $h = 1/64$): degree-9 Chebyshev interpolants of $E(c_{k} + t)$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_K_NEAR": "Binade rows on $t = 1 - m \\in (1/16, 1/2)$ (16/binade): degree-9 Chebyshev interpolants of $K(1 - c_{j} - v)$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_E_NEAR": "Binade rows on $t = 1 - m \\in (1/16, 1/2)$ (16/binade): degree-9 Chebyshev interpolants of $E(1 - c_{j} - v)$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_K_NEG": "Binade rows on $u = -m \\in (1/2, 16)$ (16/binade): degree-9 Chebyshev interpolants of $K(-(c_{j} + v))$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_E_NEG": "Binade rows on $u = -m \\in (1/2, 16)$ (16/binade): degree-9 Chebyshev interpolants of $E(-(c_{j} + v))$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_K_LOG_P": "Degree-10 Chebyshev interpolant of $P_{K}(t)$ on $[0, 1/16]$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_K_LOG_Q": "Degree-10 Chebyshev interpolant of $Q_{K}(t)$ on $[0, 1/16]$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_E_LOG_P": "Degree-10 Chebyshev interpolant of $P_{E}(t)$ on $[0, 1/16]$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_E_LOG_Q": "Degree-10 Chebyshev interpolant of $\\tilde{Q_{E}}(t) = Q_{E}(t)/t$ on $[0, 1/16]$, $c_{0}, c_{1}$ as double words.",
        "ELLIPTIC_K_MID32": "Binary32 uniform rows on $[-1/2, 1/2]$ ($c_{k} = (k - 8)/16$, $h = 1/32$): degree-7 single-word interpolants of $K(c_{k} + t)$.",
        "ELLIPTIC_E_MID32": "Binary32 uniform rows on $[-1/2, 1/2]$ ($c_{k} = (k - 8)/16$, $h = 1/32$): degree-7 single-word interpolants of $E(c_{k} + t)$.",
        "ELLIPTIC_K_NEAR32": "Binary32 binade rows on $t = 1 - m \\in (1/16, 1/2)$ (8/binade): degree-7 single-word interpolants of $K(1 - c_{j} - v)$.",
        "ELLIPTIC_E_NEAR32": "Binary32 binade rows on $t = 1 - m \\in (1/16, 1/2)$ (8/binade): degree-7 single-word interpolants of $E(1 - c_{j} - v)$.",
        "ELLIPTIC_K_NEG32": "Binary32 binade rows on $u = -m \\in (1/2, 16)$ (8/binade): degree-7 single-word interpolants of $K(-(c_{j} + v))$.",
        "ELLIPTIC_E_NEG32": "Binary32 binade rows on $u = -m \\in (1/2, 16)$ (8/binade): degree-7 single-word interpolants of $E(-(c_{j} + v))$.",
        "ELLIPTIC_K_LOG_P32": "Binary32 degree-6 single-word interpolant of $P_{K}(t)$ on $[0, 1/16]$.",
        "ELLIPTIC_K_LOG_Q32": "Binary32 degree-6 single-word interpolant of $Q_{K}(t)$ on $[0, 1/16]$.",
        "ELLIPTIC_E_LOG_P32": "Binary32 degree-6 single-word interpolant of $P_{E}(t)$ on $[0, 1/16]$.",
        "ELLIPTIC_E_LOG_Q32": "Binary32 degree-6 single-word interpolant of $\\tilde{Q_{E}}(t) = Q_{E}(t)/t$ on $[0, 1/16]$.",
    }
    order = list(docs.keys())
    lines = [
        "//! The tables of the real complete elliptic integral kernels",
        "//! (`elliptic/elliptic.rs`), generated and certified by",
        "//! `elliptic/elliptic.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
    ]
    for name in order:
        _, data = generated[name]
        lines.append(f"    /// {docs[name]}")
        lines.append("    #[rustfmt::skip]")
        if isinstance(data[0], list):
            r = len(data)
            c = len(data[0])
            lines.append(f"    pub const {name}: &[[f64; {c}]; {r}] = {{")
            lines.append(f"        static WORDS: [[f64; {c}]; {r}] = Tables::f64_2d([")
            for row in data:
                lines.append("            [" + ", ".join(fmt_word(w) for w in row) + "],")
            lines.append("        ]);")
            lines.append("        &WORDS")
            lines.append("    };")
        else:
            c = len(data)
            lines.append(f"    pub const {name}: [f64; {c}] = Self::f64_1d([")
            for i in range(0, c, 4):
                chunk = ", ".join(fmt_word(w) for w in data[i : i + 4])
                lines.append(f"        {chunk},")
            lines.append("    ]);")
        lines.append("")
    lines[-1] = "}"
    lines.append("")
    return "\n".join(lines)


def parse_tables(source: str) -> dict[str, list]:
    """Read all hex tables back from `tables/elliptic/elliptic.rs`."""
    parsed: dict[str, list] = {}
    for m in re.finditer(
        r"pub const (ELLIPTIC_[A-Z0-9_]+):[^=]+=\s*(?:\{\s*static WORDS:[^=]+=\s*Tables::f64_2d\(\[(.*?)\]\);\s*&WORDS\s*\}|Self::f64_1d\(\[(.*?)\]\));",
        source,
        re.S,
    ):
        name = m.group(1)
        if m.group(2) is not None:
            rows = []
            for row_m in re.finditer(r"\[([^\]]+)\]", m.group(2)):
                rows.append([int(w.replace("_", ""), 16) for w in re.findall(r"0x([0-9a-f_]+)", row_m.group(1))])
            parsed[name] = rows
        else:
            parsed[name] = [int(w.replace("_", ""), 16) for w in re.findall(r"0x([0-9a-f_]+)", m.group(3))]
    return parsed


def estrin9_dw_error(words: list[int], h: arb, dekker: bool) -> tuple[arb, arb]:
    """Absolute rounding error of `row9::<M>(t, words)` for |t| <= h, returning (err_abs, max_tail_abs).
    Evaluates:
      square = RN(t * t), fourth = RN(square * square)
      series = mul_add(fourth, mul_add(square, mul_add(t, c9, c8), mul_add(t, c7, c6)),
                       mul_add(square, mul_add(t, c5, c4), mul_add(t, c3, c2)))
      (prod, prod_err) = two_product(c1, t)
      (head, head_err) = c0.fast_two_sum(prod)
      low = mul_add(square, series, mul_add(c1_low, t, head_err + (prod_err + c0_low)))
      return (head, low)
    """
    c = [value(w) for w in words]
    c0, c0_l, c1, c1_l = c[0], c[1], c[2], c[3]
    tail = c[4:]  # c2..c9
    # Check Fast2Sum precondition |c1 * t| <= |c0|
    assert upper(abs(c1) * h) * (1 + U) <= lower(abs(c0)), "Fast2Sum precondition violated in row9"

    def fma_err(a_mag: arb, a_err: arb, b_mag: arb, b_err: arb, d_mag: arb, d_err: arb) -> tuple[arb, arb]:
        # mul_add(a, b, d): exact value a*b + d
        ab_mag = a_mag * b_mag
        ab_err = a_mag * b_err + b_mag * a_err + a_err * b_err
        if dekker:
            # RN(RN(a*b) + d)
            p_err = ab_err + U * (ab_mag + ab_err)
            val_mag = ab_mag + d_mag
            val_err = p_err + d_err + U * (ab_mag + p_err + d_mag + d_err)
        else:
            val_mag = ab_mag + d_mag
            val_err = ab_err + d_err + U * (ab_mag + ab_err + d_mag + d_err)
        return upper(val_mag), upper(val_err)

    h2 = h * h
    sq_mag, sq_err = h2, U * h2
    h4 = h2 * h2
    f4_mag, f4_err = h4, (sq_err * (2 * sq_mag + sq_err)) + U * (sq_mag + sq_err) ** 2

    # Pairs: (c9*t + c8), (c7*t + c6), (c5*t + c4), (c3*t + c2)
    p98 = fma_err(h, arb(0), abs(tail[7]), arb(0), abs(tail[6]), arb(0))
    p76 = fma_err(h, arb(0), abs(tail[5]), arb(0), abs(tail[4]), arb(0))
    p54 = fma_err(h, arb(0), abs(tail[3]), arb(0), abs(tail[2]), arb(0))
    p32 = fma_err(h, arb(0), abs(tail[1]), arb(0), abs(tail[0]), arb(0))

    hi_q = fma_err(sq_mag, sq_err, p98[0], p98[1], p76[0], p76[1])
    lo_q = fma_err(sq_mag, sq_err, p54[0], p54[1], p32[0], p32[1])
    ser_mag, ser_err = fma_err(f4_mag, f4_err, hi_q[0], hi_q[1], lo_q[0], lo_q[1])

    # prod + prod_err = c1 * t exact; |prod_err| <= u |c1| h
    prod_mag = abs(c1) * h * (1 + U)
    prod_err_mag = U * abs(c1) * h
    head_err_mag = U * (abs(c0) + prod_mag)
    # s1 = RN(prod_err + c0_low)
    s1_mag = prod_err_mag + abs(c0_l)
    s1_err = U * s1_mag
    # s2 = RN(head_err + s1)
    s2_mag = head_err_mag + s1_mag
    s2_err = s1_err + U * (head_err_mag + s1_mag + s1_err)
    # s3 = mul_add(c1_low, t, s2)
    s3_mag, s3_err = fma_err(abs(c1_l), arb(0), h, arb(0), s2_mag, s2_err)
    # low = mul_add(square, series, s3)
    low_mag, low_err = fma_err(sq_mag, sq_err, ser_mag, ser_err, s3_mag, s3_err)
    return upper(low_err), upper(low_mag)


def estrin10_dw_error(words: list[int], h: arb, t_low_max: arb, dekker: bool) -> tuple[arb, arb]:
    """Absolute rounding error of `poly10::<M, HAS_LOW>(t, t_low, words)` on t in [0, h], |t_low| <= t_low_max."""
    c = [value(w) for w in words]
    c0, c0_l, c1, c1_l = c[0], c[1], c[2], c[3]
    tail = c[4:]  # c2..c10 (9 terms)
    assert upper(abs(c1) * h) * (1 + U) <= lower(abs(c0)), "Fast2Sum precondition violated in poly10"

    def fma_err(a_mag: arb, a_err: arb, b_mag: arb, b_err: arb, d_mag: arb, d_err: arb) -> tuple[arb, arb]:
        ab_mag = a_mag * b_mag
        ab_err = a_mag * b_err + b_mag * a_err + a_err * b_err
        if dekker:
            p_err = ab_err + U * (ab_mag + ab_err)
            val_mag = ab_mag + d_mag
            val_err = p_err + d_err + U * (ab_mag + p_err + d_mag + d_err)
        else:
            val_mag = ab_mag + d_mag
            val_err = ab_err + d_err + U * (ab_mag + ab_err + d_mag + d_err)
        return upper(val_mag), upper(val_err)

    h2 = h * h
    sq_mag, sq_err = h2, U * h2
    h4 = h2 * h2
    f4_mag, f4_err = h4, (sq_err * (2 * sq_mag + sq_err)) + U * (sq_mag + sq_err) ** 2

    # tail = c2 + c3 t + c4 t^2 + c5 t^3 + c6 t^4 + c7 t^5 + c8 t^6 + c9 t^7 + c10 t^8
    # = (c2 + c3 t) + t^2(c4 + c5 t) + t^4((c6 + c7 t) + t^2(c8 + c9 t + c10 t^2))
    p10_8 = fma_err(sq_mag, sq_err, abs(tail[8]), arb(0), abs(tail[6]), arb(0))
    p10_98 = fma_err(h, arb(0), abs(tail[7]), arb(0), p10_8[0], p10_8[1])
    p76 = fma_err(h, arb(0), abs(tail[5]), arb(0), abs(tail[4]), arb(0))
    p54 = fma_err(h, arb(0), abs(tail[3]), arb(0), abs(tail[2]), arb(0))
    p32 = fma_err(h, arb(0), abs(tail[1]), arb(0), abs(tail[0]), arb(0))
    hi_q = fma_err(sq_mag, sq_err, p10_98[0], p10_98[1], p76[0], p76[1])
    lo_q = fma_err(sq_mag, sq_err, p54[0], p54[1], p32[0], p32[1])
    ser_mag, ser_err = fma_err(f4_mag, f4_err, hi_q[0], hi_q[1], lo_q[0], lo_q[1])

    prod_mag = abs(c1) * h * (1 + U)
    prod_err_mag = U * abs(c1) * h
    head_err_mag = U * (abs(c0) + prod_mag)
    s1_mag = prod_err_mag + abs(c0_l)
    s1_err = U * s1_mag
    s2_mag = head_err_mag + s1_mag
    s2_err = s1_err + U * (head_err_mag + s1_mag + s1_err)
    s3_mag, s3_err = fma_err(abs(c1_l), arb(0), h, arb(0), s2_mag, s2_err)
    low_mag, low_err = fma_err(sq_mag, sq_err, ser_mag, ser_err, s3_mag, s3_err)

    if t_low_max > 0:
        # Add deriv * t_low where deriv = c1 + t * (2*c2 + 3*c3*t)
        d_inner_mag, d_inner_err = fma_err(h, arb(0), 3 * abs(tail[1]), arb(0), 2 * abs(tail[0]), arb(0))
        d_mag, d_err = fma_err(h, arb(0), d_inner_mag, d_inner_err, abs(c1), arb(0))
        low_mag, low_err = fma_err(t_low_max, arb(0), d_mag, d_err, low_mag, low_err)
        # Omitted derivative terms sum_{k>=4} k |c_k| h^{k-1} t_low_max + quadratic t_low^2 term
        omit = arb(0)
        for k in range(4, 11):
            omit += k * abs(c[k + 2]) * (h ** (k - 1)) * t_low_max
        # Quadratic (1/2) p''(h) t_low^2
        p2_bound = sum(k * (k - 1) * abs(c[k + 2]) * (h ** (k - 2)) for k in range(2, 11))
        omit += arb("0.5") * p2_bound * (t_low_max ** 2)
        low_err = upper(low_err + omit)

    # Final fast_two_sum(head, low) is exact provided |low| <= |head|
    head_min = lower(abs(c0) - prod_mag)
    assert upper(low_mag + low_err) <= head_min, "Fast2Sum norm violated in poly10"
    return upper(low_err), upper(abs(c0) + prod_mag + low_mag + low_err)


def sw_estrin_error(words: list[int], h: arb, dekker: bool) -> arb:
    """Absolute rounding error of single-word binary64 Estrin evaluation of degree 6 or 7 on |t| <= h."""
    c = [abs(value(w)) for w in words]

    def fma_err(a_mag: arb, a_err: arb, b_mag: arb, b_err: arb, d_mag: arb, d_err: arb) -> tuple[arb, arb]:
        ab_mag = a_mag * b_mag
        ab_err = a_mag * b_err + b_mag * a_err + a_err * b_err
        if dekker:
            p_err = ab_err + U * (ab_mag + ab_err)
            return upper(ab_mag + d_mag), upper(p_err + d_err + U * (ab_mag + p_err + d_mag + d_err))
        return upper(ab_mag + d_mag), upper(ab_err + d_err + U * (ab_mag + ab_err + d_mag + d_err))

    h2 = h * h
    sq_mag, sq_err = h2, U * h2
    h4 = h2 * h2
    f4_mag, f4_err = h4, (sq_err * (2 * sq_mag + sq_err)) + U * (sq_mag + sq_err) ** 2

    if len(c) == 8:
        p76 = fma_err(h, arb(0), c[7], arb(0), c[6], arb(0))
        p54 = fma_err(h, arb(0), c[5], arb(0), c[4], arb(0))
        p32 = fma_err(h, arb(0), c[3], arb(0), c[2], arb(0))
        p10 = fma_err(h, arb(0), c[1], arb(0), c[0], arb(0))
        hi = fma_err(sq_mag, sq_err, p76[0], p76[1], p54[0], p54[1])
        lo = fma_err(sq_mag, sq_err, p32[0], p32[1], p10[0], p10[1])
        _, err = fma_err(f4_mag, f4_err, hi[0], hi[1], lo[0], lo[1])
        return upper(err)
    assert len(c) == 7
    p54 = fma_err(sq_mag, sq_err, c[6], arb(0), c[4], arb(0))
    # Evaluated as (c0 + c1 t) + t^2(c2 + c3 t) + t^4((c4 + c5 t) + c6 t^2)
    p456 = fma_err(h, arb(0), c[5], arb(0), p54[0], p54[1])
    p32 = fma_err(h, arb(0), c[3], arb(0), c[2], arb(0))
    p10 = fma_err(h, arb(0), c[1], arb(0), c[0], arb(0))
    lo = fma_err(sq_mag, sq_err, p32[0], p32[1], p10[0], p10[1])
    _, err = fma_err(f4_mag, f4_err, p456[0], p456[1], lo[0], lo[1])
    return upper(err)


def certify(generated: dict[str, tuple[bool, list]]) -> None:
    source = TABLES.read_text(encoding="utf-8")
    parsed = parse_tables(source)
    for name, (_, expected) in generated.items():
        assert name in parsed, f"missing table {name}"
        assert parsed[name] == expected, f"table {name} does not match generated words (run --write)"
    print(f"tables: all {len(generated)} tables in tables/elliptic/elliptic.rs match generated words")

    # Verify LN_2 double word in tables/constants.rs
    consts = CONSTANTS.read_text(encoding="utf-8")
    ln2_m = re.search(r"const LN_2: \[f64; 2\] = \[(.*?)\];", consts, re.S)
    assert ln2_m is not None
    ln2_words = [int(w.replace("_", ""), 16) for w in re.findall(r"0x([0-9a-f_]+)", ln2_m.group(1))]
    ln2_err = upper(abs(value(ln2_words[0]) + value(ln2_words[1]) - LN2))
    assert ln2_err < arb(2) ** -106 * LN2

    pq_series = series_pq(TERMS + 2)
    # Tail bounds for P_K, Q_K, P_E, Q_E_tilde on [0, 1/16]
    a_n = pq_series["K_LOG_Q"][TERMS] * 2
    b_n = LN4 - pq_series["K_LOG_P"][TERMS] / a_n
    c_n = pq_series["E_LOG_Q"][TERMS - 1] * 2
    d_n = LN4 - pq_series["E_LOG_P"][TERMS] / c_n
    t_max = arb(1) / 16
    pq_tails = {
        "K_LOG_P": upper(a_n * (LN4 - b_n) * (t_max ** TERMS) / (1 - t_max)),
        "K_LOG_Q": upper((a_n / 2) * (t_max ** TERMS) / (1 - t_max)),
        "E_LOG_P": upper(c_n * (LN4 - d_n) * (t_max ** TERMS) / (1 - t_max)),
        "E_LOG_Q": upper((pq_series["E_LOG_Q"][TERMS]) * (t_max ** TERMS) / (1 - t_max)),
    }

    # Certify polynomial regions A (MID), B (NEAR), D (NEG)
    worst64 = {("K", False): arb(0), ("K", True): arb(0), ("E", False): arb(0), ("E", True): arb(0)}
    worst32 = {"K": arb(0), "E": arb(0)}

    for fn_name in ("K", "E"):
        is_k = fn_name == "K"
        f_eval = k_val if is_k else e_val
        t_fn = taylor_k_at if is_k else taylor_e_at
        c_tail = cauchy_tail_k if is_k else cauchy_tail_e

        # --- Region A: MID ---
        # K is strictly increasing on (-inf, 1); E is strictly decreasing on (-inf, 1).
        reg_a64 = {False: arb(0), True: arb(0)}
        for k, row in enumerate(parsed[f"ELLIPTIC_{fn_name}_MID"]):
            c = arb(k - 16) / 32
            h = arb(1) / 64
            r = (1 - c) / 2
            taylor = t_fn(c, TERMS)
            tail = c_tail(c, h, r, TERMS)
            approx = poly_diff_bound(taylor, unpack_row(row, True), -h, h, tail)
            f_min = lower(f_eval(c - h)) if is_k else lower(f_eval(c + h))
            for dekker in (False, True):
                rnd, _ = estrin9_dw_error(row, h, dekker)
                reg_a64[dekker] = max(reg_a64[dekker], upper((approx + rnd) / f_min))
        reg_a32 = arb(0)
        for k, row in enumerate(parsed[f"ELLIPTIC_{fn_name}_MID32"]):
            c = arb(k - 8) / 16
            h = arb(1) / 32
            r = (1 - c) / 2
            taylor = t_fn(c, TERMS)
            tail = c_tail(c, h, r, TERMS)
            approx = poly_diff_bound(taylor, unpack_row(row, False), -h, h, tail)
            f_min = lower(f_eval(c - h)) if is_k else lower(f_eval(c + h))
            rnd = sw_estrin_error(row, h, True)
            reg_a32 = max(reg_a32, upper((approx + rnd) / f_min))

        # --- Region B: NEAR (t = 1 - m in (1/16, 1/2), f(1 - (c + v)) = f((1 - c) - v)) ---
        reg_b64 = {False: arb(0), True: arb(0)}
        for j, row in enumerate(parsed[f"ELLIPTIC_{fn_name}_NEAR"]):
            c_t, h = binade_interval(j, 16, -4)
            c_m = 1 - c_t
            r = c_t / 2
            raw = t_fn(c_m, TERMS)
            # f(1 - (c_t + v)) = f(c_m - v) => negate odd Taylor terms
            taylor = [(-raw[n] if n % 2 else raw[n]) for n in range(TERMS)]
            tail = c_tail(c_m, h, r, TERMS)
            approx = poly_diff_bound(taylor, unpack_row(row, True), -h, h, tail)
            # K(1-t) decreases with t, E(1-t) increases with t
            f_min = lower(f_eval(1 - (c_t + h))) if is_k else lower(f_eval(1 - (c_t - h)))
            for dekker in (False, True):
                rnd, _ = estrin9_dw_error(row, h, dekker)
                reg_b64[dekker] = max(reg_b64[dekker], upper((approx + rnd) / f_min))
        reg_b32 = arb(0)
        for j, row in enumerate(parsed[f"ELLIPTIC_{fn_name}_NEAR32"]):
            c_t, h = binade_interval(j, 8, -4)
            c_m = 1 - c_t
            r = c_t / 2
            raw = t_fn(c_m, TERMS)
            taylor = [(-raw[n] if n % 2 else raw[n]) for n in range(TERMS)]
            tail = c_tail(c_m, h, r, TERMS)
            approx = poly_diff_bound(taylor, unpack_row(row, False), -h, h, tail)
            f_min = lower(f_eval(1 - (c_t + h))) if is_k else lower(f_eval(1 - (c_t - h)))
            rnd = sw_estrin_error(row, h, True)
            reg_b32 = max(reg_b32, upper((approx + rnd) / f_min))

        # --- Region D: NEG (u = -m in (1/2, 16), f(-(c_u + v))) ---
        reg_d64 = {False: arb(0), True: arb(0)}
        for j, row in enumerate(parsed[f"ELLIPTIC_{fn_name}_NEG"]):
            c_u, h = binade_interval(j, 16, -1)
            c_m = -c_u
            r = c_u / 2
            raw = t_fn(c_m, TERMS)
            taylor = [(-raw[n] if n % 2 else raw[n]) for n in range(TERMS)]
            tail = c_tail(c_m, h, r, TERMS)
            approx = poly_diff_bound(taylor, unpack_row(row, True), -h, h, tail)
            # K(-u) decreases with u, E(-u) increases with u
            f_min = lower(f_eval(-(c_u + h))) if is_k else lower(f_eval(-(c_u - h)))
            for dekker in (False, True):
                rnd, _ = estrin9_dw_error(row, h, dekker)
                reg_d64[dekker] = max(reg_d64[dekker], upper((approx + rnd) / f_min))
        reg_d32 = arb(0)
        for j, row in enumerate(parsed[f"ELLIPTIC_{fn_name}_NEG32"]):
            c_u, h = binade_interval(j, 8, -1)
            c_m = -c_u
            r = c_u / 2
            raw = t_fn(c_m, TERMS)
            taylor = [(-raw[n] if n % 2 else raw[n]) for n in range(TERMS)]
            tail = c_tail(c_m, h, r, TERMS)
            approx = poly_diff_bound(taylor, unpack_row(row, False), -h, h, tail)
            f_min = lower(f_eval(-(c_u + h))) if is_k else lower(f_eval(-(c_u - h)))
            rnd = sw_estrin_error(row, h, True)
            reg_d32 = max(reg_d32, upper((approx + rnd) / f_min))

        # --- Regions C (m in [15/16, 1)) & E (-2^70 < m <= -16) ---
        p_key = f"{fn_name}_LOG_P"
        q_key = f"{fn_name}_LOG_Q"
        p_approx64 = poly_diff_bound(pq_series[p_key][:TERMS], unpack_row(parsed[f"ELLIPTIC_{p_key}"], True), arb(0), t_max, pq_tails[p_key])
        q_approx64 = poly_diff_bound(pq_series[q_key][:TERMS], unpack_row(parsed[f"ELLIPTIC_{q_key}"], True), arb(0), t_max, pq_tails[q_key])
        p_approx32 = poly_diff_bound(pq_series[p_key][:TERMS], unpack_row(parsed[f"ELLIPTIC_{p_key}32"], False), arb(0), t_max, pq_tails[p_key])
        q_approx32 = poly_diff_bound(pq_series[q_key][:TERMS], unpack_row(parsed[f"ELLIPTIC_{q_key}32"], False), arb(0), t_max, pq_tails[q_key])

        p_min = lower(pq_series[p_key][0])
        q_min = lower(pq_series[q_key][0])

        reg_c64 = {False: arb(0), True: arb(0)}
        reg_e64 = {False: arb(0), True: arb(0)}
        for dekker in (False, True):
            # Region C: t exact in [2^-53, 1/16], L = -ln t >= ln 16
            p_rnd, _ = estrin10_dw_error(parsed[f"ELLIPTIC_{p_key}"], t_max, arb(0), dekker)
            q_rnd, _ = estrin10_dw_error(parsed[f"ELLIPTIC_{q_key}"], t_max, arb(0), dekker)
            rel_p = upper((p_approx64 + p_rnd) / p_min)
            rel_q = upper((q_approx64 + q_rnd) / q_min)
            # For E: q_full = scale_double(t, q_tilde) adds <= (2u if dekker else u)*u + u^2 <= 4u^2 relative
            rel_q_full = rel_q if is_k else upper(rel_q + EPS_DPROD[dekker])
            # ql = double_product(q_full, L), both normalized; add double_product error + EPS_L
            rel_ql = upper(rel_q_full + EPS_L[dekker] + rel_q_full * EPS_L[dekker] + EPS_DPROD[dekker])
            # Positive sum P + Q*L: TwoSum + low add (at most 8u^2 of sum)
            # Both terms positive -> relative error <= max(rel_p, rel_ql) + 8u^2
            reg_c64[dekker] = upper(max(rel_p, rel_ql) + 8 * U * U)

            # Region E: s = 1 - m in [17, 2^70 + 1), t = double_reciprocal(s) in (0, 1/17], |t_l| <= 2.01u/17
            t_e = arb(1) / 17
            t_low_max = upper(arb("2.01") * U * t_e)
            p_rnd_e, _ = estrin10_dw_error(parsed[f"ELLIPTIC_{p_key}"], t_e, t_low_max, dekker)
            q_rnd_e, _ = estrin10_dw_error(parsed[f"ELLIPTIC_{q_key}"], t_e, t_low_max, dekker)
            # Input error of t from double_reciprocal: <= EPS_DRECIP[dekker] relative -> <= EPS_DRECIP * |P'(1/17)| / P_min
            # Include exact geometric derivative tail sum_{k>=N} k a_N t^{k-1}.
            t_err_abs = EPS_DRECIP[dekker] * t_e
            deriv_tail_fac = TERMS * (t_e ** (TERMS - 1)) / (1 - t_e) + (t_e ** TERMS) / ((1 - t_e) ** 2)
            p_deriv_max = upper(
                sum(k * pq_series[p_key][k] * (t_e ** (k - 1)) for k in range(1, TERMS))
                + pq_series[p_key][TERMS] * deriv_tail_fac
            )
            q_deriv_max = upper(
                sum(k * pq_series[q_key][k] * (t_e ** (k - 1)) for k in range(1, TERMS))
                + pq_series[q_key][TERMS] * deriv_tail_fac
            )
            rel_p_e = upper((p_approx64 + p_rnd_e + t_err_abs * p_deriv_max) / p_min)
            rel_q_e = upper((q_approx64 + q_rnd_e + t_err_abs * q_deriv_max) / q_min)
            # For E: q_full = double_product_norm(t, q_tilde) adds EPS_DRECIP + EPS_DPROD
            rel_q_full_e = rel_q_e if is_k else upper(rel_q_e + EPS_DRECIP[dekker] + EPS_DPROD[dekker])
            rel_ql_e = upper(rel_q_full_e + EPS_L_SUM[dekker] + rel_q_full_e * EPS_L_SUM[dekker] + EPS_DPROD[dekker])
            rel_v = upper(max(rel_p_e, rel_ql_e) + 8 * U * U)
            # Combine V with root = double_sqrt(s) (relative error EPS_DSQRT)
            if is_k:
                # K = divide(V_norm, root_norm, 1/root_h): adds EPS_DIV
                reg_e64[dekker] = upper(rel_v + EPS_DSQRT + rel_v * EPS_DSQRT + EPS_DIV[dekker] + 8 * U * U)
            else:
                # E = double_product(root_norm, V_norm): adds EPS_DPROD
                reg_e64[dekker] = upper(rel_v + EPS_DSQRT + rel_v * EPS_DSQRT + EPS_DPROD[dekker] + 8 * U * U)

        # --- Region F: huge negative m <= -2^70 (f64 only) ---
        t_huge = arb(2) ** -70
        l_huge = 1024 * LN2  # max ln(-m) for finite binary64
        reg_f64 = {False: arb(0), True: arb(0)}
        if is_k:
            # K(m) vs (ln 4 + 0.5 ln(-m)) / sqrt(-m):
            # |P_K(t) - ln 4| <= (1/4)(ln 4 - 1) t/(1-t), |Q_K(t) - 1/2| <= (1/8) t/(1-t),
            # |ln(1-m) - ln(-m)| <= t, |1 - sqrt(1 - t)| <= t/(2(1 - t))
            trunc_f = upper(
                (arb("0.25") * (LN4 - 1) * t_huge / (1 - t_huge)
                 + (arb("0.125") * t_huge / (1 - t_huge)) * l_huge
                 + arb("0.5") * t_huge)
                / (LN4 + arb(35) * LN2)
                + t_huge / (2 * (1 - t_huge))
            )
            for dekker in (False, True):
                # num = 0.5*ln_s + 2*LN_2, root = double_sqrt(-m), divide
                reg_f64[dekker] = upper(
                    trunc_f + EPS_L[dekker] + 2 * ln2_err / (LN4 + arb(35) * LN2)
                    + EPS_DSQRT + EPS_DIV[dekker] + 4 * U * U
                )
        else:
            # E(m)/sqrt(-m) - 1 <= t/(2(1-t)) + (t/(1-t)^2) * ((ln 4 - 1/2)/2 + l_huge/4)
            trunc_f = upper(
                t_huge / (2 * (1 - t_huge))
                + (t_huge / ((1 - t_huge) ** 2)) * ((LN4 - arb("0.5")) / 2 + l_huge / 4)
            )
            for dekker in (False, True):
                reg_f64[dekker] = trunc_f

        # --- Binary32 Regions C32 & E32 ---
        p_rnd32 = sw_estrin_error(parsed[f"ELLIPTIC_{p_key}32"], t_max, True)
        q_rnd32 = sw_estrin_error(parsed[f"ELLIPTIC_{q_key}32"], t_max, True)
        rel_p32 = upper((p_approx32 + p_rnd32) / p_min)
        rel_q32 = upper((q_approx32 + q_rnd32) / q_min)
        # Region C32: P + Q * (-ln t) in single binary64
        rel_q_full32 = rel_q32 if is_k else upper(rel_q32 + U)
        rel_ql32 = upper(rel_q_full32 + EPS_L32 + U)
        reg_c32 = upper(max(rel_p32, rel_ql32) + 2 * U)
        # Region E32: s = RN(1 - m) (rel err <= u), t = RN(1/s) (rel err <= 2.01u),
        # ln_s via evaluate32 (err <= EPS_L32 + u/ln(17)), root = sqrt(s) (rel err <= 1.51u)
        s_rel = U
        t_e = arb(1) / 17
        t_err32 = 3 * U * t_e
        deriv_tail_fac = TERMS * (t_e ** (TERMS - 1)) / (1 - t_e) + (t_e ** TERMS) / ((1 - t_e) ** 2)
        p_deriv32 = upper(
            sum(k * pq_series[p_key][k] * (t_e ** (k - 1)) for k in range(1, TERMS))
            + pq_series[p_key][TERMS] * deriv_tail_fac
        )
        q_deriv32 = upper(
            sum(k * pq_series[q_key][k] * (t_e ** (k - 1)) for k in range(1, TERMS))
            + pq_series[q_key][TERMS] * deriv_tail_fac
        )
        rel_p_e32 = upper(rel_p32 + t_err32 * p_deriv32 / p_min)
        rel_q_e32 = upper(rel_q32 + t_err32 * q_deriv32 / q_min)
        rel_q_full_e32 = rel_q_e32 if is_k else upper(rel_q_e32 + 3 * U)
        rel_l_e32 = upper(EPS_L32 + s_rel / arb(17).log())
        rel_ql_e32 = upper(rel_q_full_e32 + rel_l_e32 + U)
        rel_v32 = upper(max(rel_p_e32, rel_ql_e32) + 2 * U)
        reg_e32 = upper(rel_v32 + 2 * U + U)  # root (1.5u) + mul/div (u)

        for dekker in (False, True):
            worst64[(fn_name, dekker)] = max(
                reg_a64[dekker], reg_b64[dekker], reg_c64[dekker],
                reg_d64[dekker], reg_e64[dekker], reg_f64[dekker],
            )
        worst32[fn_name] = max(reg_a32, reg_b32, reg_c32, reg_d32, reg_e32)

        print(
            f"{fn_name} f64 (Fma/Dekker): "
            f"A 2^{log2(reg_a64[False])}/2^{log2(reg_a64[True])}, "
            f"B 2^{log2(reg_b64[False])}/2^{log2(reg_b64[True])}, "
            f"C 2^{log2(reg_c64[False])}/2^{log2(reg_c64[True])}, "
            f"D 2^{log2(reg_d64[False])}/2^{log2(reg_d64[True])}, "
            f"E 2^{log2(reg_e64[False])}/2^{log2(reg_e64[True])}, "
            f"F 2^{log2(reg_f64[False])}/2^{log2(reg_f64[True])}"
        )
        print(
            f"{fn_name} f32: "
            f"A 2^{log2(reg_a32)}, B 2^{log2(reg_b32)}, C 2^{log2(reg_c32)}, "
            f"D 2^{log2(reg_d32)}, E 2^{log2(reg_e32)}"
        )

    # Assert headline bounds (pre-rounding relative error -> ULP = 0.5 + err / u):
    # binary64: <= 2^-60 relative -> <= 0.5 + 2^-7 ULP (both multipliers)
    # binary32: <= 2^-42 relative -> <= 0.5 + 2^-18 ULP (both multipliers)
    for fn_name in ("K", "E"):
        for dekker in (False, True):
            ulp_extra = worst64[(fn_name, dekker)] / U
            assert ulp_extra < arb(2) ** -7, (fn_name, dekker, log2(ulp_extra))
        ulp_extra32 = worst32[fn_name] / U32
        assert ulp_extra32 < arb(2) ** -18, (fn_name, log2(ulp_extra32))
        print(
            f"certified {fn_name}: "
            f"f64 <= 0.5 + 2^{log2(worst64[(fn_name, True)] / U)} ULP (Dekker), "
            f"0.5 + 2^{log2(worst64[(fn_name, False)] / U)} ULP (Fma); "
            f"f32 <= 0.5 + 2^{log2(worst32[fn_name] / U32)} ULP"
        )


def main() -> None:
    generated = generate_all()
    if "--write" in sys.argv:
        TABLES.write_text(render_tables(generated), encoding="utf-8")
        print(f"wrote {TABLES.relative_to(HERE.parent.parent.parent.parent)}")
    certify(generated)


if __name__ == "__main__":
    main()
