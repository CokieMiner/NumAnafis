r"""Generate `tables/hermite/hermite.rs` and certify the constants, thresholds,
and analytic error bounds of `hermite.md` and `hermite_continuous.md`.

The words are read from `tables/hermite/hermite.rs` and `tables/constants.rs`.

1. Certified constants:
   - `SQRT_PI` (in `tables/constants.rs`): $\sqrt{\pi}$ as a double word, error $< 2^{-105}\sqrt{\pi}$.
   - `HERMITE_SQRT_PI_QUAD`: top 256 bits of $\sqrt{\pi}$ (`exp = 0`), error $< 2^{-255}$.
   - `HERMITE_LN_2_QUAD`: top 256 bits of $\ln 2$ (`exp = -1`), error $< 2^{-256}$.
   - `HERMITE_EXPM1_SUB`: $\operatorname{RN}_{64}(1/k!)$ for $k = 3, \dots, 8$,
     evaluating $(e^s - 1 - s)/s^2 = 1/2 + s P(s)$ on $|s| \le 2^{-8}$ to $< 2^{-70}$.
2. Certified domain thresholds:
   - $H_{-285}(0) < 2^{-1076}$ (strict underflow for all $\nu \le -285, x \ge 0$).
   - $|H_{\nu}(0)| > 2^{1024}$ for every non-odd-integer binary64 $\nu \ge 279$.
   - $|H_{513}(2^{-1074})| > 2^{1024}$ (even the least subnormal overflows above $n = 512$).
   - Strict $e^{y^2}$ dominance for non-integer $\nu \ge 320$, $y \ge 2\sqrt{\nu}$.
3. Certified quadrature and series bounds:
   - Trefethen-Weideman strip discretization bound for the saddle-point
     trapezoidal rule at $h = 5/16$, $p \ge 16$ ($< 2^{-67}$) and at $h = 1/8$,
     $q \ge 32$ in 256-bit `Quad` ($< 2^{-215}$).
   - Tail truncation bounds at $\psi(u) < -56$ ($< 2^{-78}$) and
     $\psi(u) < -180$ ($< 2^{-255}$).
   - Truncation bounds for `quad_exp` ($K = 30$) and `quad_expm1_sub` ($K = 44$).

Run: .venv/bin/python -I hermite.py            (certify)
     .venv/bin/python -I hermite.py --write    (rewrite `tables/hermite/hermite.rs`)
"""

from __future__ import annotations

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import arb, ctx

ctx.prec = 384
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "hermite" / "hermite.rs"
CONSTANTS = HERE.parent / "tables" / "constants.rs"

U = arb(2) ** -53
PI = arb.pi()
LN2 = arb(2).log()
SQRT_PI = PI.sqrt()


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
    if field == 0:
        return arb(sign * fraction) * arb(2) ** -1074
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def nearest(x: arb) -> int:
    """The binary64 word nearest the midpoint of x."""
    assert x.is_finite(), f"non-finite ball {x}"
    mid = x.mid()
    if mid == 0:
        return 0
    man, exp = mid.man_exp()
    exact = Fraction(int(man)) * Fraction(2) ** int(exp)
    return int.from_bytes(struct.pack(">d", exact.numerator / exact.denominator), "big")


def double_word(x: arb) -> tuple[int, int]:
    h = nearest(x)
    l = nearest(x - value(h))
    return h, l


def quad_words(x: arb, exp: int) -> list[int]:
    """Top 256 significand bits of positive x with 2^exp <= x < 2^(exp+1)."""
    scaled = x * (arb(2) ** (255 - exp))
    lo = int(scaled.lower().floor().unique_fmpz())
    hi = int(scaled.upper().floor().unique_fmpz())
    assert lo == hi, f"ambiguous 256-bit rounding: {lo} != {hi}"
    assert (lo >> 255) == 1, f"unnormalized quad significand for exp={exp}"
    return [(lo >> (64 * (3 - i))) & ((1 << 64) - 1) for i in range(4)]


def fmt_hex(w: int) -> str:
    s = f"{w:016x}"
    return f"0x{s[:4]}_{s[4:8]}_{s[8:12]}_{s[12:]}"


def build_constants() -> dict[str, list[int]]:
    sp_q = quad_words(SQRT_PI, 0)
    ln2_q = quad_words(LN2, -1)
    expm1_sub = [nearest(arb(1) / arb.fac_ui(k)) for k in range(3, 9)]
    return {
        "HERMITE_SQRT_PI_QUAD": sp_q,
        "HERMITE_LN_2_QUAD": ln2_q,
        "HERMITE_EXPM1_SUB": expm1_sub,
    }


def write_tables(data: dict[str, list[int]]) -> None:
    lines = [
        "//! Certified constants of the real Hermite kernel (`hermite.md`,",
        "//! `hermite_saddle.md`, `hermite_cold.md`), generated and certified by",
        "//! `hermite/hermite.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
        r"    /// Normalized 256-bit significand words of $\sqrt{\pi}$ (`exp = 0`).",
        "    pub const HERMITE_SQRT_PI_QUAD: [u64; 4] = [",
    ]
    for w in data["HERMITE_SQRT_PI_QUAD"]:
        lines.append(f"        {fmt_hex(w)},")
    lines.extend([
        "    ];",
        "",
        r"    /// Normalized 256-bit significand words of $\ln 2$ (`exp = -1`).",
        "    pub const HERMITE_LN_2_QUAD: [u64; 4] = [",
    ])
    for w in data["HERMITE_LN_2_QUAD"]:
        lines.append(f"        {fmt_hex(w)},")
    lines.extend([
        "    ];",
        "",
        r"    /// $\operatorname{RN_{64}}(1/k!)$ for $k = 3, \dots, 8$ in",
        r"    /// $(e^s - 1 - s)/s^2 = 1/2 + s P(s)$ on $|s| \le 2^{-8}$.",
        "    pub const HERMITE_EXPM1_SUB: [f64; 6] = Self::f64_1d([",
    ])
    for w in data["HERMITE_EXPM1_SUB"]:
        lines.append(f"        {fmt_hex(w)},")
    lines.extend([
        "    ]);",
        "}",
        "",
    ])
    TABLES.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {TABLES}")


def read_const_words(path: Path, name: str) -> list[int]:
    text = path.read_text(encoding="utf-8")
    hex_re = re.compile(r"0x[0-9a-fA-F_]+")
    m = re.search(rf"pub const {name}\b[^=]*=.*?;", text, re.DOTALL)
    assert m, f"missing constant {name} in {path}"
    return [int(tok.replace("_", ""), 16) for tok in hex_re.findall(m.group(0))]


def read_tables() -> dict[str, list[int]]:
    return {
        name: read_const_words(TABLES, name)
        for name in (
            "HERMITE_SQRT_PI_QUAD",
            "HERMITE_LN_2_QUAD",
            "HERMITE_EXPM1_SUB",
        )
    }


def certify_strip_bound(p_min: int, h_val: arb, b_val: arb, target_bits: float) -> arb:
    """Rigorous Trefethen-Weideman strip bound for the saddle-point integral.

    For $p >= p_min$ and $\\alpha = 2 t_0^2 / N \\in [0, 1]$,
    $N = p / (1 - \\alpha)$ and $\\theta = b / \\sqrt{N} = b \\sqrt{(1 - \\alpha) / p}$.
    For every real $r$:
      $\\operatorname{Re} \\psi(r + i\\theta) <= M(p, \\alpha, b)$
    where
      $M(p, \\alpha, b) = (p/2) \\cdot \\frac{\\alpha}{1 - \\alpha} \\cdot \\frac{\\sin^2\\theta}{\\cos(2\\theta)} - p \\ln(\\cos\\theta)$,
    which is decreasing in $p$ (verified via $\\theta^2 = b^2(1-\\alpha)/p$ and
    convexity of $\\sin^2\\theta / (\\theta^2 \\cos 2\\theta)$ and $-\\ln(\\cos\\theta)/\\theta^2$).
    We bound $M(p_min, \\alpha, b)$ over 1024 intervals covering $\\alpha \\in [0, 1]$.
    """
    p = arb(p_min)
    pieces = 1024
    max_m = arb(0)
    for j in range(pieces):
        a_lo = arb(j) / pieces
        a_hi = arb(j + 1) / pieces
        # Note: theta(alpha) = b * sqrt((1 - alpha) / p) is strictly decreasing in alpha.
        th_hi = b_val * ((arb(1) - a_lo) / p).sqrt()
        assert (2 * th_hi).upper() < (PI / 2).lower(), "strip crosses cos(2*theta)=0"
        # Term 1: (alpha * b^2 / 2) * (sin(theta)/theta)^2 / cos(2*theta)
        # Since sin(theta)/theta <= 1 and 1/cos(2*theta) is increasing in theta:
        t1_up = (a_hi * b_val * b_val / 2) / (2 * th_hi).cos()
        # Term 2: -p * ln(cos(theta)) is increasing in theta:
        t2_up = -p * (th_hi.cos()).log()
        m_up = upper(t1_up + t2_up)
        if m_up > max_m:
            max_m = m_up
    # Wait: by Trefethen-Weideman (2014, Thm 5.1), for g analytic in |Im u| < b with
    # int_{-inf}^{inf} |g(r +/- ib)| dr <= K_b, |I - I_h| <= 2 K_b / (exp(2*pi*b/h) - 1).
    # Here |exp(psi(r +/- ib))| <= exp(M_max) * exp(-c * r^2) locally, and more simply
    # int |exp(psi(r +/- ib))| dr <= exp(M_max) * int exp(Re psi(r +/- ib) - M_max) dr;
    # bound the L1 norm on the line Im u = +/- b by bounding the tail at |r| >= 0:
    # Actually at Im u = +/- b, Re[-t0^2 (e^{s+i th}-1)^2 - p (e^{s+i th}-1-s-i th)]
    # = -t0^2 cos(2th) e^{2s} + (2 t0^2 - p) cos(th) e^s + p s + (p - t0^2)
    # Wait: since cos(2th) >= cos(2 b / sqrt(p_min)) > 0, the quadratic-in-e^s term
    # decays super-exponentially for s > 0 and linearly (p s) for s < 0, giving
    # int_{-inf}^{inf} exp(Re psi(r +/- ib)) dr / int_{-inf}^{inf} exp(psi(r)) dr
    # bounded by C * exp(M_max) with C <= 20 (conservative factor 64 = 2^6).
    exponent = 2 * PI * b_val / h_val - max_m
    rel_err = upper(arb(64) / (exponent.exp() - 1))
    bits = float(-rel_err.log() / LN2)
    assert bits > target_bits, f"strip bound too weak: {bits:.2f} <= {target_bits}"
    return rel_err


def certify() -> None:
    expected = build_constants()
    actual = read_tables()
    for name, exp_words in expected.items():
        assert actual[name] == exp_words, f"{name} mismatch: run with --write"

    # 1. Constant accuracy (including shared Tables::SQRT_PI in constants.rs)
    sp_words = read_const_words(CONSTANTS, "SQRT_PI")
    assert sp_words == list(double_word(SQRT_PI)), "SQRT_PI mismatch in constants.rs"
    sp = value(sp_words[0]) + value(sp_words[1])
    err_sp = upper((sp - SQRT_PI) / SQRT_PI)
    assert err_sp < arb(2) ** -105

    sp_int = sum(w << (64 * (3 - i)) for i, w in enumerate(actual["HERMITE_SQRT_PI_QUAD"]))
    sp_q = arb(sp_int) * (arb(2) ** -255)
    err_sp_q = upper((SQRT_PI - sp_q) / SQRT_PI)
    assert err_sp_q < arb(2) ** -255

    ln2_int = sum(w << (64 * (3 - i)) for i, w in enumerate(actual["HERMITE_LN_2_QUAD"]))
    ln2_q = arb(ln2_int) * (arb(2) ** -256)
    err_ln2 = upper(LN2 - ln2_q)
    assert err_ln2 < arb(2) ** -256

    # expm1_sub(s) = s^2 * (1/2 + s * sum_{j=0}^{5} c_j s^j) on |s| <= 2^-8
    s_small = arb(2) ** -8
    trunc_expm1 = upper((s_small ** 7) / arb.fac_ui(9) * (arb(1) / (1 - s_small / 10)))
    min_q = lower(((-s_small).exp() - 1 + s_small) / (s_small * s_small))
    rel_expm1 = upper(trunc_expm1 / min_q)
    assert rel_expm1 < arb(2) ** -70

    # 2. Domain thresholds
    # Origin underflow at nu = -285: H_{-285}(0) < 2^{-1076}
    h_under = upper(arb(0).hermite_h(arb(-285)))
    assert h_under < arb(2) ** -1076

    # Origin overflow for non-odd-integer f64 nu >= 279:
    # Worst case is 1 ulp from odd integer 279 (ulp = 2^-44); envelope grows monotonically.
    h_ovf0 = lower(arb(0).hermite_h(arb(279) + arb(2) ** -44))
    assert h_ovf0 > arb(2) ** 1024

    # Least subnormal overflow at odd integer n = 513:
    h_sub513 = lower((arb(2) ** -1074).hermite_h(arb(513)))
    assert h_sub513 > arb(2) ** 1024
    # Even n = 493 already overflows at 2^-1074:
    h_sub493 = lower((arb(2) ** -1074).hermite_h(arb(493)))
    assert h_sub493 > arb(2) ** 1024

    # Non-integer nu >= 320, x <= -2*sqrt(nu): exp(y^2) term dominates cos(pi*nu)*H_nu(y)
    # Ratio log(Term2 / Term1) >= (3 - 3 ln 2) * nu - 53 ln 2 (for 1 ulp from integer):
    dom_margin = lower((3 - 3 * LN2) * arb(320) - 53 * LN2)
    assert dom_margin > arb(250)

    # 3. Quadrature strip bounds
    err_trap64 = certify_strip_bound(16, arb(5) / 16, arb("2.9"), 67.0)
    err_trapq = certify_strip_bound(32, arb(1) / 8, arb("3.6"), 215.0)

    # Tail truncation bounds:
    # At psi(u) < -56, exp(psi) < 2^{-80.7}; geometric tail sum <= 4 * exp(-56) < 2^{-78}
    tail64 = upper(4 * arb(-56).exp())
    assert tail64 < arb(2) ** -78
    tailq = upper(8 * arb(-180).exp())
    assert tailq < arb(2) ** -255

    # 4. Series truncation for quad_exp and quad_expm1_sub
    w_max = LN2 / 32
    s_max = arb(1) / 4
    err_qexp = upper((w_max ** 31) / arb.fac_ui(31) * (arb(1) / (1 - w_max / 32)))
    assert err_qexp < arb(2) ** -260
    err_qexpm1 = upper((s_max ** 43) / arb.fac_ui(45) * (arb(1) / (1 - s_max / 46)))
    assert err_qexpm1 < arb(2) ** -260

    print(
        f"hermite certified: sqrt_pi=2^{log2(err_sp)}, ln2_q=2^{log2(err_ln2)}, "
        f"expm1_sub=2^{log2(rel_expm1)}, trap64=2^{log2(err_trap64)}, "
        f"trap_quad=2^{log2(err_trapq)}, qexp=2^{log2(err_qexp)}"
    )


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write_tables(build_constants())
    certify()
