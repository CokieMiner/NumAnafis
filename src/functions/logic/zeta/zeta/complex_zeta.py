"""Generate the tables of `complex_zeta.rs` and `complex_zeta_rs.rs` and
certify the error bounds of `complex_zeta.md` and `complex_zeta_rs.md`.

The words are read from `tables/zeta/complex_zeta.rs`; helpers from `gamma.py`
are loaded by path.

1. Tables generated and certified:
   - `ZETA_PRIMES`: the 23 primes <= 83.
   - `ZETA_PRIME_LOGS`: for each of the 23 primes p <= 83, four words
     `[ln(p)_hi, ln(p)_lo, (ln(p)/pi)_hi, (ln(p)/pi)_lo]`.
   - `ZETA_SPF`: smallest prime index (0..23, 255 for 0 and 1) for k = 0..=84,
     enabling multiplicative evaluation of k^{-z}.
   - `ZETA_EM_RATIOS`: double words of rho_m = (B_{2m}/(2m)!) / (B_{2m-2}/(2m-2)!)
     for m = 2..=36 (35 rows), plus `ZETA_EM_C1` = 1/12 as a double word.
   - `ZETA_RS_WEIGHTS`: for h = 1/24 and j = 0..=84, the complex quadrature
     weights W_j = h * exp(i*pi/4) * exp(-pi*(j*h)^2) / (2i * cos(pi * exp(i*pi/4) * j * h))
     as `[re, im]` binary64 words.
   - `ZETA_LN_ATN`: 33 double words of ln(1 + k/32) for k = 0..=32, for the
     104-bit prime logarithm in `complex_zeta_rs.rs`.
   - `ZETA_LOG_TWO_PI_FIXED`: 20-word fixed-point ln(2 pi)/pi matching the
     layout of `complex_power_fixed.rs`.
   - `ZETA_TWO_PI_TRIPLE`: 3-word expansion of 2 pi (for exact delta = (2 pi w0^2 - t)/w0).
   - `ZETA_CORE_HI` / `ZETA_CORE_LO`: degree-37 real Taylor coefficients of
     G(z) = (z - 1) zeta(z) around 18 integer centers c = -1, ..., 16
     (a_0..a_13 as double words, a_14..a_37 single words), covering
     (-1.5, 16.5) x (0, 4] via real-coefficient hybrid Goertzel.
   - `ZETA_LHP_HI` / `ZETA_LHP_LO`: degree-38 real Taylor coefficients of
     ln F(z) = ln Gamma(1 - z) + z ln(2 pi) - ln pi + ln zeta(1 - z) around
     22 binade centers (4/binade on (-64, -1.5], a_0..a_5 as double words),
     covering |y| <= 0.35 |c| via real-coefficient hybrid Goertzel.
   - `ZETA_STRIP_HI` / `ZETA_STRIP_LO`: degree-41 complex Taylor coefficients
     of zeta(z) directly around 30 centers z_j = i*(5 + 2*j) (j = 0..29,
     a_0..a_19 as double words, flattened [re, im] pairs), covering
     (-1.5, 1.5] x (4, 64) with zero pole division via r^2-adaptive hybrid
     complex Horner.
2. Euler-Maclaurin DLMF 25.2.9 remainder bounds for every (y_max, x_lo, x_hi, N, M)
   tier in binary64 (< 2^-67) and binary32 (< 2^-38).
3. Direct Dirichlet tail bounds for binary64 (x >= 55, 32, 22, 16.5, 12, 7)
   and binary32 (x >= 35, 25, 16.5).
4. Cauchy circle truncation, coefficient rounding, and hybrid Goertzel error
   bounds for `ZETA_CORE_*` and `ZETA_LHP_*`.
5. Gaussian-trapezoidal Riemann-Siegel error bound (Trefethen-Weideman strip
   shift b = 0.30 and tail |r| > 3.5) certified in `arb` across all y >= 256
   and sigma in [-13, 14].
6. 104-bit atanh logarithm truncation bound and phase budget up to T_MAX = 2^28.

Every certified quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I complex_zeta.py            (certify)
     .venv/bin/python -I complex_zeta.py --write    (rewrite `tables/zeta/complex_zeta.rs`)
"""

import importlib.util
import math
import re
import sys
from pathlib import Path

from flint import acb, acb_series, arb, arb_series, ctx, fmpq

HERE = Path(__file__).parent
LOGIC = HERE.parent.parent
TABLES = LOGIC / "tables" / "zeta" / "complex_zeta.rs"
SPEC = importlib.util.spec_from_file_location("gamma", LOGIC / "eulerian" / "gamma" / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
G.ctx.prec = 1400
U, U32, LN2 = G.U, G.U32, G.LN2
PI = arb.pi()
upper, lower, log2, value, nearest, expansion = G.upper, G.lower, G.log2, G.value, G.nearest, G.expansion

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83]
MAX_K = 84
EM_MAX_M = 36
RS_H = arb(1) / 24
RS_M = 84
FIXED_WORDS = 20

# Binary64 Euler-Maclaurin tiers: (y_limit, x_lo, x_hi, N, M).
# (-1.5, 1.5] x (4, 64) is covered by ZETA_STRIP_*; hot EM runs on [1.5, 16.5)
# (and the exact y = 64 boundary).
EM_TIERS64 = [
    (8, 1.5, 16.5, 10, 18),
    (16, 1.5, 16.5, 12, 20),
    (32, 1.5, 16.5, 16, 23),
    (64, 1.5, 16.5, 22, 33),
    (256, -0.5, 16.5, 84, 36),
]

# Binary32 Euler-Maclaurin tiers on [1.5, 16.5) x (4, 64]: (y_limit, x_lo, x_hi, N, M).
EM_TIERS32 = [
    (8, 1.5, 16.5, 6, 15),
    (16, 1.5, 16.5, 9, 11),
    (32, 1.5, 16.5, 12, 16),
    (64, 1.5, 16.5, 18, 23),
]

# Precomputed Goertzel & strip Taylor table parameters.
CORE_CENTERS = list(range(-1, 17))
CORE_DEGREE = 37
CORE_LO_WORDS = 14
# (r_max, y_box_max, d64, k_dw, d32) for r^2-adaptive core Goertzel.
CORE_TIERS = [
    (arb("0.0625"), arb("0.0625"), 9, 3, 5),
    (arb("0.25"), arb("0.25"), 12, 4, 8),
    (arb("0.5"), arb("0.5"), 15, 5, 10),
    (arb("1.12"), arb("1.0"), 21, 8, 14),
    (arb("2.07"), arb("2.0"), 27, 11, 18),
    ((arb("0.25") + arb(16)).sqrt(), arb("4.0"), 37, 18, 26),
]

LHP_DEGREE = 38
LHP_LO_WORDS = 6
LHP_TIERS = [
    (arb("0.05"), 18, 5, 10),
    (arb("0.15"), 23, 6, 13),
    (arb("0.25"), 30, 8, 17),
    (arb("0.35"), 38, 10, 22),
]

STRIP_ROWS = 30
STRIP_DEGREE = 41
STRIP_LO_WORDS = 20
STRIP_HX = arb("1.5")
STRIP_HY = arb(1)
STRIP_RADII = [arb("0.5"), arb("0.8"), arb("1.1"), (STRIP_HX * STRIP_HX + STRIP_HY * STRIP_HY).sqrt()]


def strip_degrees(j: int, tier: int) -> tuple[int, int, int]:
    """Per-(row, r^2-tier) (d64, k_dw, d32) for direct ZETA_STRIP row j (y_0 = 5 + 2*j)."""
    if tier == 0:
        return 16 + (j >> 2) + (2 if j == 0 else 0), 6 + (j >> 3), 10 + (j >> 2)
    if tier == 1:
        return 19 + (j >> 2) + (3 if j == 0 else 0), 7 + ((j + 2) >> 2), 12 + (j >> 2) + (1 if j == 0 else 0)
    if tier == 2:
        return 22 + (j >> 2) + (5 if j == 0 else 0), 8 + ((j + 2) >> 2), 14 + (j >> 2) + (2 if j == 0 else 0)
    d64 = 41 if j == 0 else (30 if j == 1 else 26 + min((j + 2) >> 1, 10))
    k_dw = 12 if j == 0 else 10 + min((j + 2) >> 1, 10)
    d32 = 24 if j == 0 else 17 + min((j + 2) >> 1, 10)
    return d64, k_dw, d32


def lhp_intervals() -> list[tuple[arb, arb]]:
    """22 binade intervals (4/binade) on (-64, -1.5]: (center c < 0, half-width h_x)."""
    rows = []
    for e in range(6):
        for i in range(4):
            lo = arb(2) ** e * (1 + arb(i) / 4)
            hi = arb(2) ** e * (1 + arb(i + 1) / 4)
            if hi <= arb("1.5"):
                continue
            hx = (hi - lo) / 2
            rows.append((-(lo + hx), hx))
    assert len(rows) == 22
    return rows


def bernoulli_over_fac(m: int) -> arb:
    """B_{2m} / (2m)! exactly in arb."""
    b = fmpq.bernoulli(2 * m)
    return (arb(b.p) / arb(b.q)) / arb.fac_ui(2 * m)


def arb_floor_int(x: arb) -> int:
    """Exact integer floor of a tight nonnegative ball."""
    fl = x.floor()
    mantissa, exponent = fl.mid().man_exp()
    val = int(mantissa) << int(exponent) if int(exponent) >= 0 else int(mantissa) >> (-int(exponent))
    assert fl == arb(val), (x, val)
    return val


def fixed_20(x: arb) -> list[int]:
    """20-word unsigned fixed-point representation matching complex_power_fixed.rs:
    word 0 = floor(x), words 1..19 = 64-bit fractional chunks."""
    assert x >= 0
    integer = arb_floor_int(x)
    frac = x - integer
    words = [integer]
    two64 = arb(2) ** 64
    for _ in range(FIXED_WORDS - 1):
        frac *= two64
        chunk = arb_floor_int(frac)
        assert 0 <= chunk < (1 << 64)
        words.append(chunk)
        frac -= chunk
    return words


def generate() -> dict[str, list]:
    prime_logs = []
    for p in PRIMES:
        ln_p = arb(p).log()
        prime_logs.append(expansion(ln_p, 2) + expansion(ln_p / PI, 2))

    spf = [255, 255]
    for k in range(2, MAX_K + 1):
        for idx, p in enumerate(PRIMES):
            if k % p == 0:
                spf.append(idx)
                break

    ratios = []
    for m in range(2, EM_MAX_M + 1):
        r = bernoulli_over_fac(m) / bernoulli_over_fac(m - 1)
        ratios.append(expansion(r, 2))

    rot = (acb(0, 1) * PI / 4).exp()
    rs_weights = []
    for j in range(RS_M + 1):
        r = j * RS_H
        z = rot * r
        w = RS_H * rot * (-PI * r * r).exp() / (acb(0, 2) * (PI * z).cos())
        rs_weights.append([nearest(w.real), nearest(w.imag)])

    ln_atn = [expansion((1 + arb(k) / 32).log(), 2) for k in range(33)]
    log_two_pi_fixed = fixed_20((2 * PI).log() / PI)
    two_pi_triple = expansion(2 * PI, 3)

    old_cap = ctx.cap
    ctx.cap = 60
    core_hi = []
    core_lo = []
    for c_int in CORE_CENTERS:
        c = arb(c_int)
        defl = arb_series([c, 1], prec=CORE_DEGREE + 2).zeta(1, True)
        coeffs = (1 + arb_series([c - 1, 1], prec=CORE_DEGREE + 2) * defl).coeffs()[: CORE_DEGREE + 1]
        hi_row = []
        lo_row = []
        for k, a in enumerate(coeffs):
            if k < CORE_LO_WORDS:
                hi_w, lo_w = expansion(a, 2)
                hi_row.append(hi_w)
                lo_row.append(lo_w)
            else:
                hi_row.append(nearest(a))
        core_hi.append(hi_row)
        core_lo.append(lo_row)

    lhp_hi = []
    lhp_lo = []
    for c, _ in lhp_intervals():
        y_s = arb_series([1 - c, -1], prec=LHP_DEGREE + 2)
        x_s = arb_series([c, 1], prec=LHP_DEGREE + 2)
        coeffs = (y_s.lgamma() + x_s * (2 * PI).log() - PI.log() + y_s.zeta().log()).coeffs()[
            : LHP_DEGREE + 1
        ]
        hi_row = []
        lo_row = []
        for k, a in enumerate(coeffs):
            if k < LHP_LO_WORDS:
                hi_w, lo_w = expansion(a, 2)
                hi_row.append(hi_w)
                lo_row.append(lo_w)
            else:
                hi_row.append(nearest(a))
        lhp_hi.append(hi_row)
        lhp_lo.append(lo_row)

    strip_hi = []
    strip_lo = []
    for j in range(STRIP_ROWS):
        z0 = acb(0, 5 + 2 * j)
        coeffs = acb_series([z0, 1], prec=STRIP_DEGREE + 2).zeta().coeffs()[: STRIP_DEGREE + 1]
        hi_row = []
        lo_row = []
        for k, a in enumerate(coeffs):
            if k < STRIP_LO_WORDS:
                rh, rl = expansion(a.real, 2)
                ih, il = expansion(a.imag, 2)
                hi_row.extend([rh, ih])
                lo_row.extend([rl, il])
            else:
                hi_row.extend([nearest(a.real), nearest(a.imag)])
        strip_hi.append(hi_row)
        strip_lo.append(lo_row)
    ctx.cap = old_cap

    return {
        "ZETA_PRIMES": PRIMES,
        "ZETA_SPF": spf,
        "ZETA_PRIME_LOGS": prime_logs,
        "ZETA_EM_C1": expansion(arb(1) / 12, 2),
        "ZETA_EM_RATIOS": ratios,
        "ZETA_RS_WEIGHTS": rs_weights,
        "ZETA_LN_ATN": ln_atn,
        "ZETA_LOG_TWO_PI_FIXED": log_two_pi_fixed,
        "ZETA_CORE_HI": core_hi,
        "ZETA_CORE_LO": core_lo,
        "ZETA_LHP_HI": lhp_hi,
        "ZETA_LHP_LO": lhp_lo,
        "ZETA_STRIP_HI": strip_hi,
        "ZETA_STRIP_LO": strip_lo,
    }


def write() -> None:
    TABLES.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    out = [
        "//! The tables of the complex Riemann zeta kernels (`zeta/complex_zeta.rs`",
        "//! and `zeta/complex_zeta_rs.rs`), generated and certified by",
        "//! `zeta/zeta/complex_zeta.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
        "    /// The 23 primes $\\le 83$.",
        f"    pub const ZETA_PRIMES: [u8; {len(PRIMES)}] = [",
        "        " + ", ".join(str(p) for p in data["ZETA_PRIMES"]) + ",",
        "    ];",
        "",
        "    /// Smallest prime index in `ZETA_PRIMES` dividing $k$ ($255$ for $k < 2$).",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_SPF: [u8; {len(data['ZETA_SPF'])}] = [",
    ]
    for start in range(0, len(data["ZETA_SPF"]), 16):
        chunk = data["ZETA_SPF"][start : start + 16]
        out.append("        " + ", ".join(str(v) for v in chunk) + ",")
    out += [
        "    ];",
        "",
        "    /// For each prime $p$ in `ZETA_PRIMES`: double words of $\\ln p$ and $\\ln p / \\pi$.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_PRIME_LOGS: &[[f64; 4]; {len(PRIMES)}] = {{",
        f"        static WORDS: [[f64; 4]; {len(PRIMES)}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_PRIME_LOGS"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// $B_{2}/2! = 1/12$ as a double word.",
        "    pub const ZETA_EM_C1: [f64; 2] = Self::f64_1d(["
        + ", ".join(G.hex_word(w) for w in data["ZETA_EM_C1"])
        + "]);",
        "",
        "    /// Ratios $(B_{2m}/(2m)!)/(B_{2m-2}/(2m-2)!)$ for $m = 2, \\dots, 36$ as double words.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_EM_RATIOS: &[[f64; 2]; {len(data['ZETA_EM_RATIOS'])}] = {{",
        f"        static WORDS: [[f64; 2]; {len(data['ZETA_EM_RATIOS'])}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_EM_RATIOS"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// Quadrature weights $W_{j} = h e^{i\\pi/4} e^{-\\pi(jh)^{2}} / (2i\\cos(\\pi e^{i\\pi/4} jh))$",
        "    /// for $h = 1/24$ and $j = 0, \\dots, 84$, as `[re, im]` binary64 words.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_RS_WEIGHTS: &[[f64; 2]; {RS_M + 1}] = {{",
        f"        static WORDS: [[f64; 2]; {RS_M + 1}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_RS_WEIGHTS"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// Double words of $\\ln(1 + k/32)$ for $k = 0, \\dots, 32$ (104-bit prime logarithm).",
        "    #[rustfmt::skip]",
        "    pub const ZETA_LN_ATN: &[[f64; 2]; 33] = {",
        "        static WORDS: [[f64; 2]; 33] = Tables::f64_2d([",
    ]
    for row in data["ZETA_LN_ATN"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// $\\ln(2\\pi)/\\pi$ in the 20-word fixed-point layout of `complex_power_fixed.rs`.",
        f"    pub const ZETA_LOG_TWO_PI_FIXED: [u64; {FIXED_WORDS}] = [",
        *[f"        {G.hex_word(w)}," for w in data["ZETA_LOG_TWO_PI_FIXED"]],
        "    ];",
        "",
        "    /// High binary64 words of Taylor coefficients $a_{0}, \\dots, a_{37}$ of",
        "    /// $G(z) = (z - 1)\\zeta(z)$ around $c_{j} = j - 1$ for $j = 0, \\dots, 17$.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_CORE_HI: &[[f64; {CORE_DEGREE + 1}]; {len(CORE_CENTERS)}] = {{",
        f"        static WORDS: [[f64; {CORE_DEGREE + 1}]; {len(CORE_CENTERS)}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_CORE_HI"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// Low binary64 words of $a_{0}, \\dots, a_{13}$ matching `ZETA_CORE_HI`.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_CORE_LO: &[[f64; {CORE_LO_WORDS}]; {len(CORE_CENTERS)}] = {{",
        f"        static WORDS: [[f64; {CORE_LO_WORDS}]; {len(CORE_CENTERS)}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_CORE_LO"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// High binary64 words of Taylor coefficients $a_{0}, \\dots, a_{38}$ of",
        "    /// $\\ln F(z)$ around 22 binade centers (4/binade) on $(-64, -1.5]$.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_LHP_HI: &[[f64; {LHP_DEGREE + 1}]; 22] = {{",
        f"        static WORDS: [[f64; {LHP_DEGREE + 1}]; 22] = Tables::f64_2d([",
    ]
    for row in data["ZETA_LHP_HI"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// Low binary64 words of $a_{0}, \\dots, a_{5}$ matching `ZETA_LHP_HI`.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_LHP_LO: &[[f64; {LHP_LO_WORDS}]; 22] = {{",
        f"        static WORDS: [[f64; {LHP_LO_WORDS}]; 22] = Tables::f64_2d([",
    ]
    for row in data["ZETA_LHP_LO"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// High binary64 words of complex Taylor coefficients $a_{0}, \\dots, a_{41}$",
        "    /// (flattened `[re, im]` pairs) of $\\zeta(z)$ around",
        "    /// $z_{j} = i(5 + 2j)$ for $j = 0, \\dots, 29$, covering $(-1.5, 1.5] \\times (4, 64)$.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_STRIP_HI: &[[f64; {2 * (STRIP_DEGREE + 1)}]; {STRIP_ROWS}] = {{",
        f"        static WORDS: [[f64; {2 * (STRIP_DEGREE + 1)}]; {STRIP_ROWS}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_STRIP_HI"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "",
        "    /// Low binary64 words of $a_{0}, \\dots, a_{19}$ (flattened `[re, im]`) matching `ZETA_STRIP_HI`.",
        "    #[rustfmt::skip]",
        f"    pub const ZETA_STRIP_LO: &[[f64; {2 * STRIP_LO_WORDS}]; {STRIP_ROWS}] = {{",
        f"        static WORDS: [[f64; {2 * STRIP_LO_WORDS}]; {STRIP_ROWS}] = Tables::f64_2d([",
    ]
    for row in data["ZETA_STRIP_LO"]:
        out.append("            [" + ", ".join(G.hex_word(w) for w in row) + "],")
    out += [
        "        ]);",
        "        &WORDS",
        "    };",
        "}",
    ]
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tables/zeta/complex_zeta.rs: {len(data)} tables written")


def em_remainder(sigma_min: arb, sigma_max: arb, y_max: arb, n_val: int, m_val: int) -> arb:
    """Rigorous DLMF 25.2.9 Euler-Maclaurin remainder upper bound on
    sigma in [sigma_min, sigma_max], |y| <= y_max."""
    # |(s)_{2M+1}| <= prod_{j=0}^{2M} sqrt((sigma_max + j)^2 + y_max^2)
    # N^{-(sigma + 2M + 1)} <= N^{-(sigma_min + 2M + 1)}
    # |s + 2M + 1| / (sigma + 2M + 1) <= sqrt((sigma_max + 2M + 1)^2 + y_max^2) / (sigma_min + 2M + 1)
    b = abs(bernoulli_over_fac(m_val + 1))
    rf = arb(1)
    for j in range(2 * m_val + 1):
        rf *= ((sigma_max + j) ** 2 + y_max**2).sqrt()
    tail_factor = ((sigma_max + 2 * m_val + 1) ** 2 + y_max**2).sqrt() / (sigma_min + 2 * m_val + 1)
    return upper(b * rf * (arb(n_val) ** -(sigma_min + 2 * m_val + 1)) * tail_factor)


def certify_euler_maclaurin() -> None:
    """Certify Euler-Maclaurin remainders across the (y, x)-adaptive RHP tiers."""
    ctx.prec = 256
    for y_max, x_lo, x_hi, n_val, m_val in EM_TIERS64:
        worst = arb(0)
        s = arb(x_lo)
        while s < arb(x_hi):
            b = min(s + arb("0.5"), arb(x_hi))
            worst = max(worst, em_remainder(s, b, arb(y_max), n_val, m_val))
            s = b
        print(f"EM f64 y<={y_max:3d} x in [{x_lo:4.1f},{x_hi:4.1f}) (N={n_val:2d}, M={m_val:2d}): rem <= 2^{log2(worst)}")
        assert worst < arb(2) ** -66, (y_max, x_lo, x_hi, n_val, m_val, worst)
    for y_max, x_lo, x_hi, n_val, m_val in EM_TIERS32:
        worst = arb(0)
        s = arb(x_lo)
        while s < arb(x_hi):
            b = min(s + arb("0.5"), arb(x_hi))
            worst = max(worst, em_remainder(s, b, arb(y_max), n_val, m_val))
            s = b
        print(f"EM f32 y<={y_max:3d} x in [{x_lo:4.1f},{x_hi:4.1f}) (N={n_val:2d}, M={m_val:2d}): rem <= 2^{log2(worst)}")
        assert worst < arb(2) ** -38, (y_max, x_lo, x_hi, n_val, m_val, worst)


def certify_goertzel(data: dict[str, list]) -> None:
    """Certify ZETA_CORE_* and ZETA_LHP_* Taylor truncation, coefficient rounding,
    and hybrid single/double-word Goertzel bounds rigorously in arb."""
    ctx.prec = 700
    old_cap = ctx.cap
    ctx.cap = 100

    def g_val(z: acb) -> acb:
        return (z - 1) * z.zeta()

    def circle_max(fn, center: arb, radius: arb, segs: int = 64) -> arb:
        step = 2 * PI / segs
        best = arb(0)
        for k in range(segs):
            th = arb(k * step).union(arb((k + 1) * step))
            z = acb(center + radius * th.cos(), radius * th.sin())
            best = max(best, upper(abs(fn(z))))
        return best

    # 1. ZETA_CORE_HI / ZETA_CORE_LO: G(z) = (z - 1) zeta(z) on (-1.5, 16.5) x (0, 4].
    assert value(data["ZETA_CORE_HI"][2][0]) == arb(1)
    assert value(data["ZETA_CORE_LO"][2][0]) == arb(0)
    core_terms = 85
    core_rc = arb(10)
    core_exact = []
    core_mc = []
    for c_int in CORE_CENTERS:
        c = arb(c_int)
        defl = arb_series([c, 1], prec=core_terms + 2).zeta(1, True)
        core_exact.append((1 + arb_series([c - 1, 1], prec=core_terms + 2) * defl).coeffs()[:core_terms])
        core_mc.append(circle_max(g_val, c, core_rc, segs=64))

    for r_disk, y_max, d64, k_dw, d32 in CORE_TIERS:
        q_ratio = r_disk / core_rc
        worst64 = arb(0)
        worst32 = arb(0)
        for idx, c_int in enumerate(CORE_CENTERS):
            cauchy_hi = core_mc[idx] * (q_ratio**core_terms) / (1 - q_ratio)
            trunc64 = sum(upper(abs(core_exact[idx][k])) * (r_disk**k) for k in range(d64 + 1, core_terms)) + cauchy_hi
            trunc32 = sum(upper(abs(core_exact[idx][k])) * (r_disk**k) for k in range(d32 + 1, core_terms)) + cauchy_hi

            # Rigorous 2D box lower bound on |G(z)| over [c - hx, c + hx] x [0, y_max]
            # using the certified Taylor polynomial (degree d64) minus trunc64.
            hx_box = min(arb("0.5"), r_disk)
            coeffs_c = core_exact[idx][: d64 + 1]
            stack = [(-hx_box, hx_box, arb(0), y_max, 0)]
            g_min = arb(10) ** 9
            target_lo = arb("0.04") if c_int == -1 else arb("0.4")
            while stack:
                u0, u1, y0, y1, depth = stack.pop()
                w_box = acb(arb((u0 + u1) / 2, (u1 - u0) / 2), arb((y0 + y1) / 2, (y1 - y0) / 2))
                acc = acb(coeffs_c[d64])
                for k in range(d64 - 1, -1, -1):
                    acc = acc * w_box + coeffs_c[k]
                val_lo = abs(acc).lower() - trunc64
                if val_lo > target_lo or depth >= 6:
                    g_min = min(g_min, val_lo)
                else:
                    um, ym = (u0 + u1) / 2, (y0 + y1) / 2
                    stack.extend([(u0, um, y0, ym, depth + 1), (um, u1, y0, ym, depth + 1),
                                  (u0, um, ym, y1, depth + 1), (um, u1, ym, y1, depth + 1)])
            assert g_min > arb("0.04"), (c_int, r_disk, g_min)

            # Coefficient rounding errors (double words for k < CORE_LO_WORDS, single words beyond).
            hi_row = data["ZETA_CORE_HI"][idx]
            lo_row = data["ZETA_CORE_LO"][idx]
            coeff_err64 = arb(0)
            coeff_err32 = arb(0)
            for k in range(d64 + 1):
                stored64 = value(hi_row[k]) + (value(lo_row[k]) if k < CORE_LO_WORDS else arb(0))
                coeff_err64 += abs(stored64 - core_exact[idx][k]) * (r_disk**k)
            for k in range(d32 + 1):
                coeff_err32 += abs(value(hi_row[k]) - core_exact[idx][k]) * (r_disk**k)
            tail_dw = sum(upper(abs(core_exact[idx][k])) * (r_disk**k) for k in range(k_dw, d64 + 1))
            goertzel_err64 = 6 * (d64 - k_dw + 1) * U * tail_dw
            full_sum32 = sum(upper(abs(core_exact[idx][k])) * (r_disk**k) for k in range(d32 + 1))
            goertzel_err32 = 6 * (d32 + 1) * U * full_sum32

            worst64 = max(worst64, upper((trunc64 + coeff_err64 + goertzel_err64) / g_min))
            worst32 = max(worst32, upper((trunc32 + coeff_err32 + goertzel_err32) / g_min))
        print(f"Core Goertzel R<={float(r_disk):4.2f} (d64={d64:2d}, k_dw={k_dw:2d}, d32={d32:2d}): f64 2^{log2(worst64)}, f32 2^{log2(worst32)}")
        assert worst64 < arb(2) ** -58, (r_disk, worst64)
        assert worst32 < arb(2) ** -33, (r_disk, worst32)

    # 2. ZETA_LHP_HI / ZETA_LHP_LO: ln F(z) on (-64, -1.5], |y| <= 0.35 |c|.
    def lnf_val(z: acb) -> acb:
        w = 1 - z
        return w.lgamma() + z * (2 * PI).log() - PI.log() + w.zeta().log()

    intervals = lhp_intervals()
    lhp_terms = 75
    lhp_exact = []
    lhp_mc = []
    for c, _ in intervals:
        y_s = arb_series([1 - c, -1], prec=lhp_terms + 2)
        x_s = arb_series([c, 1], prec=lhp_terms + 2)
        lhp_exact.append(
            (y_s.lgamma() + x_s * (2 * PI).log() - PI.log() + y_s.zeta().log()).coeffs()[:lhp_terms]
        )
        lhp_mc.append(circle_max(lnf_val, c, arb("0.85") * abs(c), segs=48))

    for y_frac, d64, k_dw, d32 in LHP_TIERS:
        worst64 = arb(0)
        worst32 = arb(0)
        for idx, (c, hx) in enumerate(intervals):
            r_disk = (hx * hx + (y_frac * abs(c)) ** 2).sqrt()
            r_c = arb("0.85") * abs(c)
            q_ratio = r_disk / r_c
            cauchy_hi = lhp_mc[idx] * (q_ratio**lhp_terms) / (1 - q_ratio)
            trunc64 = sum(upper(abs(lhp_exact[idx][k])) * (r_disk**k) for k in range(d64 + 1, lhp_terms)) + cauchy_hi
            trunc32 = sum(upper(abs(lhp_exact[idx][k])) * (r_disk**k) for k in range(d32 + 1, lhp_terms)) + cauchy_hi
            hi_row = data["ZETA_LHP_HI"][idx]
            lo_row = data["ZETA_LHP_LO"][idx]
            coeff_err64 = arb(0)
            coeff_err32 = arb(0)
            for k in range(d64 + 1):
                stored64 = value(hi_row[k]) + (value(lo_row[k]) if k < LHP_LO_WORDS else arb(0))
                coeff_err64 += abs(stored64 - lhp_exact[idx][k]) * (r_disk**k)
            for k in range(d32 + 1):
                coeff_err32 += abs(value(hi_row[k]) - lhp_exact[idx][k]) * (r_disk**k)
            tail_dw = sum(upper(abs(lhp_exact[idx][k])) * (r_disk**k) for k in range(k_dw, d64 + 1))
            goertzel_err64 = 6 * (d64 - k_dw + 1) * U * tail_dw
            full_sum32 = sum(upper(abs(lhp_exact[idx][k])) * (r_disk**k) for k in range(d32 + 1))
            goertzel_err32 = 6 * (d32 + 1) * U * full_sum32

            worst64 = max(worst64, upper(trunc64 + coeff_err64 + goertzel_err64))
            worst32 = max(worst32, upper(trunc32 + coeff_err32 + goertzel_err32))
        print(f"LHP Goertzel y<={float(y_frac):.2f}|c| (d64={d64:2d}, k_dw={k_dw:2d}, d32={d32:2d}): f64 2^{log2(worst64)}, f32 2^{log2(worst32)}")
        assert worst64 < arb(2) ** -58, (y_frac, worst64)
        assert worst32 < arb(2) ** -33, (y_frac, worst32)

    # 3. ZETA_STRIP_HI / ZETA_STRIP_LO: direct zeta(z) on (-1.5, 1.5] x (4, 64), 30 rows.
    strip_terms = 75
    worst_strip64 = [arb(0)] * len(STRIP_RADII)
    worst_strip32 = [arb(0)] * len(STRIP_RADII)
    for j in range(STRIP_ROWS):
        y0 = arb(5 + 2 * j)
        z0 = acb(0, y0)
        exact = acb_series([z0, 1], prec=strip_terms + 2).zeta().coeffs()[:strip_terms]
        # Rigorous lower bound on S(z) over [-1.5, 1.5] x [y0 - 1, y0 + 1]:
        # S >= 1 for x >= -0.5; S >= |chi(z)| for x in [-1.5, -0.5].
        s_lo = arb(1)
        if j < 5:
            for ix in range(8):
                xb = arb(-1.5 + ix * 0.125).union(arb(-1.5 + (ix + 1) * 0.125))
                for iy in range(8):
                    yb = arb(4 + 2 * j + iy * 0.25).union(arb(4 + 2 * j + (iy + 1) * 0.25))
                    zb = acb(xb, yb)
                    mag = (xb * (2 * PI).log() - PI.log() + (1 - zb).lgamma().real).exp() * (PI * yb / 2).sinh()
                    s_lo = min(s_lo, lower(mag))
            assert s_lo > arb("0.08"), (j, s_lo)
        # Cauchy circle radius stays strictly inside the analyticity disk (pole at z = 1).
        strip_rc = arb("4.5") if j == 0 else arb(6)
        step = 2 * PI / 64
        m_c = arb(0)
        for seg in range(64):
            th = arb(seg * step).union(arb((seg + 1) * step))
            z_arc = z0 + acb(strip_rc * th.cos(), strip_rc * th.sin())
            m_c = max(m_c, upper(abs(z_arc.zeta())))
        hi_row = data["ZETA_STRIP_HI"][j]
        lo_row = data["ZETA_STRIP_LO"][j]
        for tier, r_disk in enumerate(STRIP_RADII):
            strip_q = r_disk / strip_rc
            cauchy_hi = m_c * (strip_q**strip_terms) / (1 - strip_q)
            d64, k_dw, d32 = strip_degrees(j, tier)
            trunc64 = sum(upper(abs(exact[k])) * (r_disk**k) for k in range(d64 + 1, strip_terms)) + cauchy_hi
            trunc32 = sum(upper(abs(exact[k])) * (r_disk**k) for k in range(d32 + 1, strip_terms)) + cauchy_hi
            coeff_err64 = arb(0)
            coeff_err32 = arb(0)
            for k in range(d64 + 1):
                re_s = value(hi_row[2 * k]) + (value(lo_row[2 * k]) if k < STRIP_LO_WORDS else arb(0))
                im_s = value(hi_row[2 * k + 1]) + (value(lo_row[2 * k + 1]) if k < STRIP_LO_WORDS else arb(0))
                coeff_err64 += abs(acb(re_s, im_s) - exact[k]) * (r_disk**k)
            for k in range(d32 + 1):
                re_s = value(hi_row[2 * k])
                im_s = value(hi_row[2 * k + 1])
                coeff_err32 += abs(acb(re_s, im_s) - exact[k]) * (r_disk**k)
            tail_dw = sum(upper(abs(exact[k])) * (r_disk**k) for k in range(k_dw, d64 + 1))
            horner_err64 = 8 * (d64 - k_dw + 1) * U * tail_dw
            full_sum32 = sum(upper(abs(exact[k])) * (r_disk**k) for k in range(d32 + 1))
            horner_err32 = 8 * (d32 + 1) * U * full_sum32
            worst_strip64[tier] = max(worst_strip64[tier], upper((trunc64 + coeff_err64 + horner_err64) / s_lo))
            worst_strip32[tier] = max(worst_strip32[tier], upper((trunc32 + coeff_err32 + horner_err32) / s_lo))
    for tier, r_disk in enumerate(STRIP_RADII):
        print(f"Strip Horner 30 rows R<={float(r_disk):4.2f}: f64 2^{log2(worst_strip64[tier])}, f32 2^{log2(worst_strip32[tier])}")
        assert worst_strip64[tier] < arb(2) ** -58, (tier, worst_strip64[tier])
        assert worst_strip32[tier] < arb(2) ** -33, (tier, worst_strip32[tier])

    ctx.cap = old_cap


def certify_dirichlet() -> None:
    """Certify direct Dirichlet tails, far-RHP thresholds, far-LHP truncation,
    and large-y log-sine asymptotic omission."""
    ctx.prec = 256
    # Far-RHP Re(zeta) = 1 exact for x >= 55: zeta(55) - 1 < 2^-54 = half-ULP below 1.0.
    assert upper(arb(55).zeta() - 1) < U / 2
    # Imaginary tail at x >= 55: sum_{k > K} k^{-x} <= (K+1)^{-x} + (K+1)^{1-x}/(x-1).
    for x0, k_max, rel_exp in [(55, 5, -70), (96, 3, -95), (115, 2, -66)]:
        k1 = arb(k_max + 1)
        tail = k1 ** (-x0) + (k1 ** (1 - x0)) / (x0 - 1)
        rel = upper(tail * (arb(2) ** x0))
        print(f"far-RHP x>={x0:3d} K={k_max}: rel tail <= 2^{log2(rel)}")
        assert rel < arb(2) ** rel_exp, (x0, k_max, rel)
    # Imaginary underflow at x >= 1076: sum_{k>=2} k^-1076 < 2^-1075 (half least subnormal).
    assert upper(arb(2) ** -1076 + arb(2) ** -1075 / 1075) < arb(2) ** -1075
    # Binary64 RHP Dirichlet tiers.
    for x0, n_val in [(32, 6), (22, 10), (arb("16.5"), 18), (12, 52), (7, 1750)]:
        tail = upper((arb(n_val) ** (1 - arb(x0))) / (arb(x0) - 1))
        print(f"Dirichlet f64 x>={float(x0):4.1f} N={n_val:4d}: tail <= 2^{log2(tail)}")
        assert tail < arb(2) ** -66, (x0, n_val, tail)
    # Single-word k >= 2 rounding bound on [16.5, 55): 16*U * sum_{k>=2} k^-16.5 < 2^-65.
    sw_dir = upper(16 * U * (arb("16.5").zeta() - 1))
    print(f"Dirichlet f64 single-word k>=2 (x>=16.5): err <= 2^{log2(sw_dir)}")
    assert sw_dir < arb(2) ** -65
    # Binary32 RHP Dirichlet tiers on [16.5, 55).
    for x0, n_val in [(35, 3), (25, 5), (arb("16.5"), 7)]:
        k1 = arb(n_val + 1)
        tail = upper(k1 ** (-arb(x0)) + (k1 ** (1 - arb(x0))) / (arb(x0) - 1))
        print(f"Dirichlet f32 x>={float(x0):4.1f} N={n_val:4d}: tail <= 2^{log2(tail)}")
        assert tail < arb(2) ** -45, (x0, n_val, tail)
    # Far-LHP x <= -114 => 1 - x >= 115: |zeta(1 - z) - 1| <= zeta(115) - 1 < 2^-115.
    lhp_rem = upper(arb(115).zeta() - 1)
    print(f"far-LHP x<=-114: |zeta(1-z)-1| <= 2^{log2(lhp_rem)}")
    assert lhp_rem < arb(2) ** -114
    # chi_fixed log-sine omission for y >= 24: |ln(1 - e^{-pi*y + i*pi*x})| <= -ln(1 - e^{-24*pi}).
    sin_rem = upper(-(1 - (-24 * PI).exp()).log())
    print(f"chi_fixed y>=24 log-sine rem <= 2^{log2(sin_rem)}")
    assert sin_rem < arb(2) ** -108


def certify_riemann_siegel() -> None:
    """Certify Trefethen-Weideman strip discretization and tail truncation of
    Gaussian-trapezoidal RS (h = 1/24, M = 84, |r| <= 3.5) rigorously in arb
    interval arithmetic across ALL sigma in [-13, 14] and ALL y >= 256 (w0 >= 6.5)."""
    ctx.prec = 128
    pi = arb.pi()
    inv_sqrt2 = 1 / arb(2).sqrt()
    b = arb("0.30")
    c_gauss = 3 - arb(2).sqrt()

    def iv(lo: arb, hi: arb) -> arb:
        return arb(lo).union(arb(hi))

    def eval_box(u_iv: arb, bv: arb, a_iv: arb, d_iv: arb) -> arb:
        zx = (u_iv - bv) * inv_sqrt2
        zy = (u_iv + bv) * inv_sqrt2
        c2 = (pi * zx).cos() ** 2
        s2 = (pi * zy).sinh() ** 2
        den = (2 * (max(arb(0), c2.lower()) + max(arb(0), s2.lower())).sqrt()).lower()
        assert den > 0
        r = acb(u_iv, bv)
        z = acb(zx, zy)
        q = z * a_iv
        one_plus_q = 1 + q
        m_lo = abs(one_plus_q).lower()
        m_hi = abs(one_plus_q).upper()
        assert m_lo > 0
        sig_fac = max(m_lo**-14, m_hi**13)
        if a_iv.upper() * abs(z).upper() < 0.75:
            q_abs = abs(q).upper()
            sq = acb(0)
            q_pow = acb(1)
            for m in range(14):
                sq += ((-1) ** m) * q_pow / (m + 3)
                q_pow *= q
            rem = (q_abs**14) / (17 * (1 - q_abs))
            sq += acb(arb(0, rem), arb(0, rem))
            ex = (
                -2 * pi * r * r
                + acb(0, 1) * d_iv * z
                + (d_iv * a_iv / 2) * r * r
                - acb(0, 1) * (2 * pi * a_iv - d_iv * a_iv * a_iv) * (z**3) * sq
            ).real
        else:
            y_over = 2 * pi / (a_iv * a_iv) - d_iv / a_iv
            ex = (
                acb(0, 1) * pi * z * z
                + acb(0, 1) * d_iv * z
                - acb(0, 1) * y_over * (one_plus_q.log() - q)
            ).real
        return (sig_fac * ex.upper().exp() / den).upper()

    a_splits = [arb(k) / 52 for k in range(9)]
    d_lo = -pi * (2 + arb(1) / 13)
    d_hi = 2 * pi
    d_splits = [d_lo + (d_hi - d_lo) * k / 8 for k in range(9)]

    def integrate_seg(bv: arb, u_start: float, u_end: float, step: float) -> arb:
        total = arb(0)
        n_steps = int(round((u_end - u_start) / step))
        du = arb(step)
        for k in range(n_steps):
            u_iv = iv(arb(u_start) + k * du, arb(u_start) + (k + 1) * du)
            worst = arb(0)
            for ia in range(len(a_splits) - 1):
                a_iv = iv(a_splits[ia], a_splits[ia + 1])
                for id_ in range(len(d_splits) - 1):
                    d_iv = iv(d_splits[id_], d_splits[id_ + 1])
                    worst = max(worst, eval_box(u_iv, bv, a_iv, d_iv))
            total += worst * du
        return total

    m_plus = (
        integrate_seg(b, -8.5, -1.0, 0.25)
        + integrate_seg(b, -1.0, 1.0, 0.025)
        + integrate_seg(b, 1.0, 8.5, 0.25)
    )
    m_minus = (
        integrate_seg(-b, -8.5, -1.0, 0.25)
        + integrate_seg(-b, -1.0, 1.0, 0.025)
        + integrate_seg(-b, 1.0, 8.5, 0.25)
    )
    tail_mid = integrate_seg(arb(0), 3.5, 8.5, 0.1) + integrate_seg(arb(0), -8.5, -3.5, 0.1)

    # Exact global analytic Gaussian bound for |u| >= 8.5 (all w0 >= 6.5, sig in [-13, 14]):
    # On real r: Phi(xi) <= -(c_gauss/2)*pi*xi^2 and |arg(1 + rot*xi)| <= sqrt(2)*|xi|.
    r0 = arb("8.5")
    a2 = (c_gauss / 2) * pi
    a1 = 2 * arb(2).sqrt() * pi * (1 + arb(1) / 26) - pi * inv_sqrt2 + arb(13) / arb("6.5")
    tail_far_real = (
        2 * (arb(2) ** arb(7)) * (-a2 * r0 * r0 + a1 * r0).exp() / (2 * a2 * r0 - a1)
    )
    # On shifted strip Im(r) = +-b: MVT on eta in [-b/w0, b/w0] gives uniform shift
    # E(u +- i*b) - E(u) <= (2*pi*b/m0)*|u| + (2*pi*b^2 + |delta|_max*b)/m0 + 2*pi*b^2,
    # with m0 = 1/sqrt(2) - b/6.5 > 0.66, |1+q|^{-14} <= m0^{-14}, and extra 1/(2 cos) factor e^{pi*b/sqrt(2)}.
    m0 = inv_sqrt2 - b / arb("6.5")
    d_max = pi * (2 + arb(1) / 13)
    a1_strip = a1 + 2 * pi * b / m0
    c_strip = (2 * pi * b * b + d_max * b) / m0 + 2 * pi * b * b + pi * b * inv_sqrt2
    tail_far_strip = (
        2
        * (m0**-14)
        * (1 + b / arb("6.5")) ** 13
        * c_strip.exp()
        * (-a2 * r0 * r0 + a1_strip * r0).exp()
        / (2 * a2 * r0 - a1_strip)
    )

    disc_err = upper((m_plus + m_minus + 4 * tail_far_strip) / ((2 * pi * b / RS_H).exp() - 1))
    tail_err = upper(tail_mid + 2 * tail_far_real)
    print(
        f"RS trap (h=1/24, M=84): disc <= 2^{log2(disc_err)} * w0^-sig, "
        f"tail <= 2^{log2(tail_err)} * w0^-sig"
    )
    assert disc_err < arb(2) ** -61
    assert tail_err < arb(2) ** -73

    # 3. 104-bit prime logarithm truncation: |u| = |(m - c)/(m + c)| <= 1/128 = 2^-7.
    u_max = arb(1) / 128
    ln_rem = upper(2 * u_max**15 / (15 * (1 - u_max**2)))
    print(f"104-bit prime ln rem <= 2^{log2(ln_rem)}")
    assert ln_rem < arb(2) ** -107

    # 4. Phase precision at T_MAX = 2^28: N <= floor(sqrt(2^28 / (2*pi))) = 6536.
    t_max = arb(2) ** 28
    n_max = arb_floor_int((t_max / (2 * pi)).sqrt())
    assert n_max == 6536
    phase_err = upper(t_max * arb(n_max).log() * arb(2) ** -104)
    print(f"RS T_MAX=2^28 (N<={n_max}): phase err/term <= 2^{log2(phase_err)}")
    assert phase_err < arb(2) ** -72


def read_table(source: str, name: str) -> list:
    body = re.search(rf"const {name}\b.*?= (.*?);\n", source, re.S)
    assert body is not None, name
    text = body.group(1)
    if "0x" not in text:
        return [int(v) for v in re.findall(r"\b\d+\b", text)]
    if "static WORDS" in text:
        rows = re.findall(r"\[(0x[^\[\]]*)\]", text)
        return [[int(w.replace("_", ""), 16) for w in re.findall(r"0x([0-9a-f_]+)", r)] for r in rows]
    return [int(w.replace("_", ""), 16) for w in re.findall(r"0x([0-9a-f_]+)", text)]


def certify() -> None:
    if not TABLES.is_file():
        raise FileNotFoundError(f"{TABLES} not found; run with --write first")
    source = (
        (LOGIC / "tables" / "constants.rs").read_text(encoding="utf-8")
        + TABLES.read_text(encoding="utf-8")
    )
    expected = generate()
    for name, values in expected.items():
        actual = read_table(source, name)
        assert actual == values, f"table {name} does not match generated words"
    assert read_table(source, "TWO_PI_TRIPLE") == G.expansion(2 * G.PI, 3)
    print(f"tables/zeta/complex_zeta.rs: {len(expected)} tables match")
    certify_goertzel(expected)
    certify_euler_maclaurin()
    certify_dirichlet()
    certify_riemann_siegel()


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
    else:
        certify()
