"""Generate `tables/eulerian/polygamma_higher.rs` and certify the constants,
thresholds, remainders, and rounding error sums of `polygamma_higher.rs` and
`polygamma_higher_cold.rs` (`polygamma_higher.md`, `polygamma_higher_cold.md`)
for real polygamma orders n >= 3.

The words are read from `tables/eulerian/polygamma_higher.rs`,
`polygamma_higher.rs`, and `polygamma_higher_cold.rs`; helpers and the ball
error model are loaded from `gamma.py` and `polygamma.py`.

1. `POLYGAMMA_HIGHER_INV_TWO_PI` holds 1 / (2 pi) as a double word.
2. `POLYGAMMA_HIGHER_ZETA` holds (-1)^(j - 1) * 2 * zeta(2j) = (2 pi)^(2j) B_{2j}/(2j)!
   as double words for j = 1, ..., 32.
3. `POLYGAMMA_HIGHER_FACTORIALS` holds the exact unscaled double word (F_h, F_l)
   of k! for k = 2, ..., 35 (odd part <= 101 bits).
4. `POLYGAMMA_HIGHER_POWERS` holds the double word of (2 pi)^(n + 1) for
    n = 3, ..., 35.
5. `POLYGAMMA_HIGHER_COTANGENT` holds the double words of the positive
   normalized cotangent derivative coefficients a_{n, 0}, ..., a_{n, m}
   (m = (n + 1) // 2) for n = 3, ..., 35 (355 rows).
6. `POLYGAMMA_HIGHER_EM` holds the order-specific EM cutoffs, early Hurwitz
   truncation ratios, single-word shift cutoff ratios, and EM coefficients.
7. Domain split constants, exact overflow gates, Euler-Maclaurin remainders
   (fast J = 15, suppressed single-word J = 11, binary32 J = 11, general J = 32
   across 3 <= n <= 2^63 - 1), direct Hurwitz tail (K = 47), and rounding error
   sums for `Fma` and `Dekker`.

Run: .venv/bin/python -I polygamma_higher.py            (certify)
     .venv/bin/python -I polygamma_higher.py --write    (rewrite `tables/eulerian/polygamma_higher.rs`)
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import sys
from pathlib import Path

from flint import acb, arb, fmpq

HERE = Path(__file__).parent
TABLES = HERE.parent.parent / "tables" / "eulerian" / "polygamma_higher.rs"
SPEC = importlib.util.spec_from_file_location("polygamma", HERE.parent / "polygamma" / "polygamma.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
G = P.G
U, U32, PI, LN2 = G.U, G.U32, G.PI, G.LN2
upper, lower, log2, value, nearest, expansion = (
    G.upper,
    G.lower,
    G.log2,
    G.value,
    G.nearest,
    G.expansion,
)

ZETA_LEN = 32
FAST_MAX = 35
REFLECTION_MAX = 155


def cotangent_rows(limit: int) -> dict[int, list[arb]]:
    """Positive coefficients a_{n, 0..m} of |cot^(n)(u)| / n! in t^2 = cot^2(u)
    (times |t| when n is even), for 1 <= n <= limit."""
    out: dict[int, list[arb]] = {1: [arb(1), arb(1)]}
    cur = out[1]
    for n in range(1, limit):
        nxt = n + 1
        m = len(cur) - 1
        if n % 2 == 1:
            cur = [
                ((2 * k + 2) * (cur[k + 1] if k + 1 <= m else 0) + 2 * k * cur[k]) / nxt
                for k in range(m + 1)
            ]
        else:
            cur = [
                (
                    (2 * k + 1) * (cur[k] if k <= m else 0)
                    + (2 * k - 1) * (cur[k - 1] if k >= 1 else 0)
                )
                / nxt
                for k in range(m + 2)
            ]
        out[nxt] = cur
    return out


def zeta_scaled(j: int) -> arb:
    """(-1)^(j - 1) * 2 * zeta(2j) = (2 pi)^(2j) * B_{2j} / (2j)!."""
    b = fmpq.bernoulli(2 * j)
    return (arb(b.p) / arb(b.q)) / arb.fac_ui(2 * j) * (2 * PI) ** (2 * j)


def factorial_entry(k: int) -> list[int]:
    """Exact unscaled double word [F_h, F_l] of k! for 2 <= k <= 35."""
    return expansion(arb(math.factorial(k)), 2)


def dyadic_eighth_ceil(target: arb) -> int:
    """Least multiple of 1/8 at or above `target`, encoded as binary64 bits."""
    eighths = math.ceil(float(upper(target * 8)))
    return nearest(arb(eighths) / 8)


def generate() -> dict[str, list[list[int]]]:
    G.ctx.prec = 320
    cot = cotangent_rows(FAST_MAX)
    flat_cot: list[list[int]] = []
    for n in range(3, FAST_MAX + 1):
        for coeff in cot[n]:
            flat_cot.append(expansion(coeff, 2))
    assert len(flat_cot) == 355
    return {
        "POLYGAMMA_HIGHER_GAUSS12": [
            [word for value in arb.legendre_p_root(12, j, weight=True) for word in expansion(value, 2)]
            for j in range(6)
        ],
        "POLYGAMMA_HIGHER_LN2": [[(high := nearest(LN2) & ~0xFFFF), *expansion(LN2 - value(high), 2)]],
        "POLYGAMMA_HIGHER_ZETA": [expansion(zeta_scaled(j), 2) for j in range(1, ZETA_LEN + 1)],
        "POLYGAMMA_HIGHER_EM": [em_row(n) for n in range(3, FAST_MAX + 1)],
        "POLYGAMMA_HIGHER_FACTORIALS": [factorial_entry(k) for k in range(2, FAST_MAX + 1)],
        "POLYGAMMA_HIGHER_POWERS": [expansion((2 * PI) ** (n + 1), 2) for n in range(3, FAST_MAX + 1)],
        "POLYGAMMA_HIGHER_COTANGENT": flat_cot,
    }


def em_row(n: int) -> list[int]:
    """Two EM cutoffs, two Hurwitz truncation ratios, single-word shift ratio,
    high EM coefficients c_1..c_15, and low words of c_1..c_3."""
    s = arb(n + 1)
    radii = []
    for original, minimum, real_terms, complex_terms, real_bits, complex_bits in (
        (9 + 5 * s / 8, 9 + 11 * s / 32, 15, 15, arb(62), 60),
        (7 + 7 * s / 16, arb(6), 11, 10, arb(153) / 4, 33),
    ):
        radius = original
        while True:
            candidate = radius - arb(1) / 8
            r = candidate * (1 - arb(2) ** -44)
            if not (
                candidate >= minimum
                and em_remainder(n, real_terms, r) < arb(2) ** -real_bits
                and em_remainder(n, complex_terms, r, complex_arg=True) < arb(2) ** -complex_bits
            ):
                break
            radius = candidate
        radii.append(nearest(radius))
    trunc64 = dyadic_eighth_ceil((arb(64) * arb(2) ** 64) ** (1 / s))
    trunc32 = dyadic_eighth_ceil((arb(64) * arb(2) ** 40) ** (1 / s))
    single64 = dyadic_eighth_ceil((arb(2) ** 22) ** (1 / s))
    coeffs = [expansion(em_coefficient(n, j), 2) for j in range(1, 16)]
    return (
        radii
        + [trunc64, trunc32, single64]
        + [hi for hi, _ in coeffs]
        + [lo for _, lo in coeffs[:3]]
    )


def em_coefficient(n: int, j: int) -> arb:
    numerator = fmpq.bernoulli(2 * j) * math.comb(n + 2 * j - 1, 2 * j)
    return arb(numerator.p) / arb(numerator.q)


def em_remainder(n: int, terms: int, radius: arb, *, complex_arg: bool = False) -> arb:
    first_omitted = abs(em_coefficient(n, terms + 1)) / radius ** (2 * terms + 2)
    return (
        first_omitted * (1 + (n + 2 * terms + 2) * PI / (2 * radius))
        if complex_arg
        else first_omitted
    )


DOCS = {
    "POLYGAMMA_HIGHER_GAUSS12": [
        "Double-word positive nodes and weights of 12-point Gauss–Legendre quadrature on $[-1,1]$.",
    ],
    "POLYGAMMA_HIGHER_LN2": ["The three-word expansion of $\\ln 2$ for Fourier decay reduction."],
    "POLYGAMMA_HIGHER_ZETA": [
        "For $j = 1, \\dots, 32$: the double word of",
        "$\\beta_{j} = (-1)^{j - 1}2\\zeta(2j) = (2\\pi)^{2j}B_{2j}/(2j)!$.",
    ],
    "POLYGAMMA_HIGHER_EM": [
        "For $n = 3, \\dots, 35$: binary64 and binary32 EM cutoffs, binary64 and",
        "binary32 Hurwitz truncation ratios, the binary64 single-word shift ratio,",
        "the high words of $c_{1}, \\dots, c_{15}$, and the low words of $c_{1}, c_{2}, c_{3}$,",
        "where $c_{j} = B_{2j}\\binom{n+2j-1}{2j}$.",
    ],
    "POLYGAMMA_HIGHER_FACTORIALS": [
        "For $k = 2, \\dots, 35$ (`index = k - 2`): the exact unscaled double word",
        "$(F_{h}, F_{l})$ of $k!$.",
    ],
    "POLYGAMMA_HIGHER_POWERS": [
        "For $n = 3, \\dots, 35$ (`index = n - 3`): the double word of $(2\\pi)^{n + 1}$.",
    ],
    "POLYGAMMA_HIGHER_COTANGENT": [
        "For $n = 3, \\dots, 35$, starting at $3(n - 3) + q(q - 1 + r)$ with",
        "$q = (n - 3) \\gg 1$ and $r = (n - 3) \\mathbin{\\&} 1$: the $\\lfloor(n + 3)/2\\rfloor$",
        "double words of $a_{n, 0}, \\dots, a_{n, m}$ in",
        "$|\\cot^{(n)}(u)|/n! = |\\cot u|^{1 - (n \\bmod 2)}\\sum_{j = 0}^{m} a_{n, j}(\\cot^{2} u)^{j}$.",
    ],
}


def write() -> None:
    """Write `tables/eulerian/polygamma_higher.rs` from the generated rows."""
    out = [
        "//! The tables of the higher-order polygamma kernels",
        "//! (`eulerian/polygamma_higher/polygamma_higher.rs` and",
        "//! `eulerian/polygamma_higher/complex_polygamma_higher.rs`),",
        "//! certified by `polygamma_higher.py` and `complex_polygamma_higher.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
        "    /// The correction to the logarithm of twice the double word `PI`.",
        "    pub const POLYGAMMA_HIGHER_LOG_TAU_CORRECTION: f64 = f64::from_bits(0xb913_cc6c_dc4b_6e2f);",
        "",
    ]
    for index, (name, values) in enumerate(generate().items()):
        if index:
            out.append("")
        out += [f"    /// {line}" for line in DOCS[name]]
        width = len(values[0])
        if len(values) == 1:
            words = [G.hex_word(word) for word in values[0]]
            declaration = f"    pub const {name}: [f64; {width}] = Self::f64_1d(["
            if width == 2:
                out.append(declaration + ", ".join(words) + "]);")
            else:
                out += [declaration, *(f"        {word}," for word in words), "    ]);"]
            continue
        out += [
            "    #[rustfmt::skip]",
            f"    pub const {name}: &[[f64; {width}]; {len(values)}] = {{",
            f"        static WORDS: [[f64; {width}]; {len(values)}] = Tables::f64_2d([",
        ]
        out += [
            "            [" + ", ".join(G.hex_word(word) for word in row) + "],"
            for row in values
        ]
        out += ["        ]);", "        &WORDS", "    };"]
    out.append("}")
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tables/eulerian/polygamma_higher.rs: {len(DOCS)} tables written")


def tables() -> None:
    generated = generate()
    for name, rows in generated.items():
        assert G.read(name) == rows, f"{name} differs from generated rows: run --write"
    itp = G.read("INV_TWO_PI")[0]
    assert itp == expansion(1 / (2 * PI), 2)
    assert abs((1 / (2 * PI)) - (value(itp[0]) + value(itp[1]))) <= arb(2) ** -105 / (2 * PI)
    ip = G.read("INV_PI")[0]
    assert ip == expansion(1 / PI, 2)
    tau = G.read("TWO_PI_TRIPLE")[0]
    assert tau == expansion(2 * PI, 3)
    for j, row in enumerate(G.read("POLYGAMMA_HIGHER_ZETA"), 1):
        target = zeta_scaled(j)
        stored = value(row[0]) + value(row[1])
        assert abs(target - stored) <= arb(2) ** -105 * abs(target)
        assert abs(value(row[1])) <= U * abs(value(row[0]))
    for n, row in enumerate(G.read("POLYGAMMA_HIGHER_EM"), 3):
        for j, word in enumerate(row[5:20], 1):
            coefficient = em_coefficient(n, j)
            high = value(word)
            assert abs(high - coefficient) <= U * abs(coefficient)
            if j <= 3:
                low = value(row[19 + j])
                assert abs(high + low - coefficient) <= 2 * U * U * abs(coefficient)
                assert abs(low) <= U * abs(high)
    for k, row in enumerate(G.read("POLYGAMMA_HIGHER_FACTORIALS"), 2):
        exact = arb(math.factorial(k))
        stored = value(row[0]) + value(row[1])
        assert exact == stored, f"factorial {k}! is not exact"
        assert abs(value(row[1])) <= U * value(row[0])
    for n, row in enumerate(G.read("POLYGAMMA_HIGHER_POWERS"), 3):
        tp = (2 * PI) ** (n + 1)
        stored_tp = value(row[0]) + value(row[1])
        assert abs(tp - stored_tp) <= arb(2) ** -105 * tp
        assert abs(value(row[1])) <= U * value(row[0])
    cot = cotangent_rows(REFLECTION_MAX)
    stored_cot = G.read("POLYGAMMA_HIGHER_COTANGENT")
    for n in range(3, FAST_MAX + 1):
        d = n - 3
        q, r = d >> 1, d & 1
        offset = 3 * d + q * (q - 1 + r)
        length = ((n + 1) >> 1) + 1
        assert len(cot[n]) == length
        for j, target in enumerate(cot[n]):
            w0, w1 = stored_cot[offset + j]
            approx = value(w0) + value(w1)
            assert abs(target - approx) <= arb(2) ** -105 * target
    min_c, max_c = arb(1), arb(1)
    for n in range(3, REFLECTION_MAX + 1):
        for c in cot[n]:
            min_c = min(min_c, lower(c))
            max_c = max(max_c, upper(c))
        assert cot[n][-1] == 1
    assert min_c > arb(2) ** -101 and max_c < arb(2) ** 52
    print(
        f"tables certified: 1/(2pi), 32 zeta rows, 34 exact factorials, 33 power rows, 355 cotangent rows; "
        f"cot[3..155] in [2^{log2(min_c)}, 2^{log2(max_c)}]"
    )


def thresholds_and_remainders() -> tuple[arb, arb, arb, arb, arb, arb, arb]:
    """Certify domain constants, exact overflow gates, and series truncation bounds."""
    assert G.literal("FAST_LIMIT", "64.0") == 64
    assert G.literal("NEGATIVE", "-0.25") == arb(-1) / 4
    assert G.constant("NEAR") == arb(2) ** -24
    assert G.constant("NEAR32") == arb(2) ** -14
    assert G.constant("HALVES") == -arb(2) ** 51
    assert G.constant("INTEGERS") == -arb(2) ** 52

    odd_min = 2 * arb.fac_ui(151) * (arb(2) ** 152 - 1) * arb(152).zeta() - arb.fac_ui(
        151
    ) * arb.zeta(arb(152), arb("1.25"))
    assert lower(odd_min) > G.OMEGA * arb(2) ** 8
    g_edge = arb("0.5") - arb(2) ** -54
    even_tn = arb.fac_ui(156) * abs(arb.zeta(arb(157), g_edge) - arb.zeta(arb(157), 1 - g_edge))
    even_ref = arb.fac_ui(156) * arb.zeta(arb(157), arb("1.25"))
    assert lower(even_tn - even_ref) > G.OMEGA * arb(2) ** 4

    shifted_min = arb.fac_ui(152) * arb(2) ** 153 - arb.fac_ui(152) * arb.zeta(
        arb(153), arb("0.75")
    )
    assert lower(shifted_min) > G.OMEGA * arb(2) ** 15

    s_ov = arb(15001)
    a_ov = 9 + arb(11) / 32 * s_ov
    lg_ov = (arb(15001).lgamma() - s_ov * a_ov.log()) / LN2
    assert lower(lg_ov) > 1035

    # Tabulated EM cutoffs, Hurwitz truncation ratios, and single-word shift ratios.
    fast_rem = arb(0)
    tail_bound = arb(0)
    fast32_rem = arb(0)
    trunc64_err = arb(0)
    trunc32_err = arb(0)
    sup_scale = arb(0)
    sup_rem = arb(0)
    max_dw_shifts = 0
    for n, (word64, word32, w_tr64, w_tr32, w_sw64, *_) in enumerate(
        G.read("POLYGAMMA_HIGHER_EM"), 3
    ):
        s = arb(n + 1)
        rad64, rad32 = value(word64), value(word32)
        tr64, tr32, sw64 = value(w_tr64), value(w_tr32), value(w_sw64)
        assert 9 + arb(11) / 32 * s <= rad64 <= 9 + arb(5) / 8 * s
        assert 6 <= rad32 <= 7 + arb(7) / 16 * s
        assert rad64 <= arb(63) / 2 and rad32 <= arb(47) / 2
        for exact_val in (rad64, rad32, tr64, tr32, sw64):
            assert value(nearest(exact_val * exact_val)) == exact_val * exact_val
        r64, r32 = [r * (1 - arb(2) ** -44) for r in (rad64, rad32)]
        tr64_eff, tr32_eff, sw64_eff = [r * (1 - arb(2) ** -44) for r in (tr64, tr32, sw64)]
        dw_count = math.ceil(float(upper(rad64 * (1 - 1 / sw64_eff)))) + 1
        max_dw_shifts = max(max_dw_shifts, dw_count)
        trunc64_err = max(trunc64_err, upper((1 + arb(65) / n) / (tr64_eff**s)))
        trunc32_err = max(trunc32_err, upper((1 + arb(65) / n) / (tr32_eff**s)))
        sc = upper((1 + arb(65) / n) / (sw64_eff**s))
        sup_scale = max(sup_scale, sc)
        sup_rem = max(sup_rem, upper(sc * em_remainder(n, 11, r64)))

        fast_rem = max(fast_rem, upper(em_remainder(n, 15, r64)))
        fast32_rem = max(fast32_rem, upper(em_remainder(n, 11, r32)))
        w64 = [abs(em_coefficient(n, j)) / r64 ** (2 * j) for j in range(1, 16)]
        w32 = [abs(em_coefficient(n, j)) / r32 ** (2 * j) for j in range(1, 12)]
        assert upper(sum(w64)) < arb(1) / 8
        assert upper(sum(w32)) < arb(1) / 4
        assert upper(sum(j * w for j, w in enumerate(w32, 1))) < arb(1) / 4
        assert n / (2 * r32) < 1
        for k in range(3):
            assert upper(sum(w64[k + 1 :])) < lower(w64[k]) / 3
        tail_bound = max(tail_bound, upper(sum(w64[3:])))
    assert max_dw_shifts <= 14
    assert trunc64_err < arb(2) ** -64 and trunc32_err < arb(2) ** -40
    assert sup_scale < arb(2) ** -17 and sup_rem < arb(2) ** -67
    assert fast_rem < arb(2) ** -62 and fast32_rem < arb(2) ** (-arb(153) / 4)

    # General RHP EM_32 remainder (3 <= n <= 2^63 - 1, J = 32, |w| >= 9 + 11/32 * s):
    b66 = abs(arb(fmpq.bernoulli(66).p) / arb(fmpq.bernoulli(66).q))
    gen_rem = arb(0)
    for n in list(range(3, 200)) + [500, 2000, 15000, 10**6, 10**12, 2**63 - 1]:
        s = arb(n + 1)
        a = 9 + arb(11) / 32 * s
        ratio_prod = arb(1)
        for i in range(-1, 65):
            ratio_prod *= (s + i) / a
        rem = upper(b66 / arb.fac_ui(66) * ratio_prod * (1 + ((s + 65) / a) * (PI / 2)))
        gen_rem = max(gen_rem, rem)
    assert gen_rem < arb(2) ** -65

    s0 = arb(37)
    x0 = arb("0.35") * s0
    hurwitz_tail = upper((x0 / 36) * (x0 / (x0 + 46)) ** 36)
    assert hurwitz_tail < arb(2) ** -66

    assert upper(arb.zeta(arb(4), arb("1.5")) / 16) < arb(2) ** -6
    assert upper(arb.zeta(arb(4), arb("0.75")) / 256) < arb(2) ** -6
    odd3_ratio = upper(arb.zeta(arb(4), arb("1.25")) / (2 * (arb(2) ** 4 - 1) * arb(4).zeta()))
    assert odd3_ratio < arb(2) ** -6
    # For even n >= 30, the half-integer itself is the only binary64 input
    # within 2^-54 of the half-integer; at the next input the pole difference wins.
    s = arb(31)
    for h, u_min in ((arb(2) ** -42, arb("1.25")), (arb(2) ** -54, arb("1.5") - arb(2) ** -42)):
        ratio = (1 + u_min / (s - 1)) * (1 / (2 * u_min)) ** s / (4 * s * h)
        assert upper(ratio) < arb(1) / 4
    s = arb(5)
    for h, u_min in ((arb(1) / 4, arb(5) / 4), (arb(2) ** -45, arb(512))):
        ratio = (1 + u_min / (s - 1)) * (1 / (2 * u_min)) ** s / (4 * s * h)
        assert upper(ratio) < arb(1) / 4

    print(
        f"remainders certified: fast 2^{log2(fast_rem)}, fast32 2^{log2(fast32_rem)}, "
        f"trunc64 2^{log2(trunc64_err)}, sup_scale 2^{log2(sup_scale)} (max_dw={max_dw_shifts}), "
        f"general RHP 2^{log2(gen_rem)}, hurwitz 2^{log2(hurwitz_tail)}"
    )
    return fast_rem, tail_bound, fast32_rem, trunc64_err, sup_scale, gen_rem, hurwitz_tail


def error_sums(
    fast_rem: arb,
    tail_bound: arb,
    fast32_rem: arb,
    trunc64_err: arb,
    sup_scale: arb,
    gen_rem: arb,
    hurwitz_tail: arb,
) -> None:
    """Certify ULP bounds across all real paths for `Fma` and `Dekker`."""
    worst_pos = arb(0)
    worst_refl_odd = arb(0)
    worst_refl_even = arb(0)
    for dekker in (False, True):
        mul_factor = arb(6 if dekker else 4) * U * U
        # At most 14 double-word batch factors, amplified by <= 36 in the 6-bit power.
        pow_rel = 2048 * mul_factor
        sw_tail_rel = sup_scale * 2048 * U + trunc64_err
        shifts_rel = pow_rel + sw_tail_rel
        em15_rel = fast_rem + 256 * U * U + tail_bound * 128 * U
        fast_pos_rel = upper(
            max(shifts_rel, pow_rel + em15_rel * (1 + pow_rel) + sw_tail_rel) + 4 * mul_factor
        )
        shifted_rel = upper(pow_rel + fast_pos_rel / 64 + sw_tail_rel + 4 * U * U)
        wide_pos_rel = upper(gen_rem + 160 * mul_factor + 2 * U * U)
        fixed_rel = upper(
            (G.EXPONENTIAL[dekker] * U)
            + (gen_rem + hurwitz_tail + 250 * mul_factor)
            + arb(2) ** -80
        )

        pos_ulp = upper(arb("1.5") * max(fast_pos_rel, shifted_rel, wide_pos_rel, fixed_rel) / U)
        worst_pos = max(worst_pos, pos_ulp)

        # Fast reflection across ALL 3 <= n <= 35 via Angle::half_turns +
        # sine_cosine_double (<= 2^-72 relative per component) + 2-way Horner:
        trig_rel_fast = 144 * arb(2) ** -72 + 512 * mul_factor
        trig_rel_cold = 156 * arb(2) ** -100 + 400 * arb(6) * U * U
        cold_refl = upper(2 * max(wide_pos_rel, trig_rel_cold) + 16 * U * U)
        assert upper(arb(5) / 3 * cold_refl / U) < arb(2) ** -8
        wide_odd_ulp = upper(arb("1.5") * (arb(65) / 63) * (max(wide_pos_rel, trig_rel_cold) + 16 * U * U) / U)
        wide_even_ulp = upper(33 * arb("1.5") * (max(wide_pos_rel, trig_rel_cold) + 16 * U * U) / U)
        assert wide_odd_ulp < arb(2) ** -10
        assert wide_even_ulp < arb(2) ** -6
        comb_even = upper(
            arb("1.5") * (max(fast_pos_rel, trig_rel_fast, trig_rel_cold) + 3 * U * U) / U
        )
        comb_odd = upper(comb_even / (1 - arb(2) ** -5))
        worst_refl_even = max(worst_refl_even, comb_even)
        worst_refl_odd = max(worst_refl_odd, comb_odd)
        label = "Dekker" if dekker else "Fma"
        print(
            f"binary64 {label}: x >= -1/4 <= 0.5 + 2^{log2(pos_ulp)} ULP, "
            f"odd refl <= 0.5 + 2^{log2(comb_odd)} ULP, "
            f"even refl <= 0.5 + 2^{log2(comb_even)} ULP(S), "
            f"2*even <= 2^{log2(2 * comb_even)} ULP, "
            f"wide odd <= 2^{log2(wide_odd_ulp)} ULP, wide even <= 2^{log2(wide_even_ulp)} ULP"
        )

    assert worst_pos < arb(2) ** -5
    assert worst_refl_odd < arb(2) ** -5
    assert worst_refl_even < arb(2) ** -5
    assert upper(2 * worst_refl_even) < arb(2) ** -4

    # Bound the separate positive-tail and cotangent terms before combining.
    trig_input = arb(2) ** -45
    trig32 = ((1 + trig_input) / (1 - trig_input)) ** 36 - 1
    arithmetic32 = 2048 * U
    fast32_rel = (1 + arithmetic32) * (1 + max(fast32_rem, upper(trig32)) + arb(2) ** -40) - 1
    fast32_ulp = upper(arb("1.5") * (arb(65) / 63 * fast32_rel + U) / U32)
    narrowed_ulp = upper((arb("0.6") + worst_refl_odd) * U / U32)
    worst32 = max(fast32_ulp, narrowed_ulp)
    assert worst32 < arb(2) ** -13
    assert upper(8 * arb("1.5") * (fast32_rel + U) / U32) < arb(2) ** -10
    print(f"binary32: <= 0.5 + 2^{log2(worst32)} ULP before even-order conditioning")


def main() -> None:
    if "--write" in sys.argv:
        write()
        return
    G.SOURCE = (
        (HERE.parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + TABLES.read_text(encoding="utf-8")
        + (HERE / "polygamma_higher.rs").read_text(encoding="utf-8")
        + (HERE / "polygamma_higher_cold.rs").read_text(encoding="utf-8")
        + (HERE / "polygamma_higher_reflection.rs").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        G.extended_errors()
    tables()
    rem = thresholds_and_remainders()
    error_sums(*rem)
    certify_root_neighbors()


def certify_root_neighbors() -> None:
    """Enclose each potentially cancelling even-order root (n >= 2) on the binary64 grid."""
    assert upper((arb(65536) ** -3) * (1 + arb(65536) / 2)) < 96 * arb(2) ** -36 / 4
    for n in range(2, 30, 2):
        factorial = math.factorial(n)
        for m in range(65_536 if n == 2 else 512):
            half, right = -m - 0.5, -m - 0.25
            positive = factorial * arb.zeta(arb(n + 1), arb(1) - arb(right))
            floor = 3 * positive * arb(2) ** -70
            floor = max(floor, arb(2) ** -96, key=upper)

            def residual(x: float) -> arb:
                if n == 2:
                    # Expand about the half-integer to preserve the small offset.
                    sine, cosine = (arb(x - half) * PI).sin_cos()
                    return 2 * PI**3 * sine / cosine**3 - factorial * arb.zeta(arb(3), arb(1) - arb(x))
                return acb(x).polygamma(n).real

            lo, hi = half, math.nextafter(half, right)
            value_hi = residual(hi)
            if value_hi < 0:
                lo, value_lo = hi, value_hi
                if n == 2:
                    # An estimate only; both endpoints are checked rigorously below.
                    hi = min(right, math.nextafter(half + float(positive) / (2 * math.pi**4), right))
                else:
                    hi = right
                value_hi = residual(hi)
                if not value_hi > 0:
                    hi, value_hi = right, residual(right)
                assert value_hi > 0
                while math.nextafter(lo, hi) < hi:
                    midpoint = (lo + hi) * 0.5
                    value_mid = residual(midpoint)
                    if value_mid < 0:
                        lo, value_lo = midpoint, value_mid
                    else:
                        assert value_mid > 0
                        hi, value_hi = midpoint, value_mid
                assert value_lo < -floor, (n, m, lo)
            assert value_hi > floor, (n, m, hi)
    # 256-bit Quad Euler-Maclaurin (J = 25) and circular (27-term) remainders:
    b52 = abs(arb.bernoulli(52))
    assert upper(b52 / (52 * arb(128) ** 52)) < arb(2) ** -230
    assert upper(b52 * math.comb(53, 52) / arb(128) ** 52) < arb(2) ** -230
    assert upper(b52 * math.comb(85, 52) / arb(256) ** 52) < arb(2) ** -230
    assert upper((PI / 4) ** 56 / math.factorial(56)) < arb(2) ** -260
    print("even reflection: root separation > 2^-70 S in the certified intervals")


if __name__ == "__main__":
    main()
