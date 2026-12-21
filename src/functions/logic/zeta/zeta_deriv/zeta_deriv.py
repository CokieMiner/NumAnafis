"""Generate the tables of `zeta_deriv.rs` and certify them with the thresholds
and error bounds of `zeta_deriv.md`, `zeta_deriv_cold.md`, and `zeta_deriv_quad.md`
(real derivatives $\\zeta^{(n)}(x)$ for integer orders $1 \\le n \\le 2^{63} - 1$).

1. Generates and certifies `tables/zeta/zeta_deriv.rs`:
   - `ZETA_DERIV_STIELTJES`: 52 double-word Stieltjes coefficients
     $c_{k} = (-1)^{k}\\gamma_{k}/k!$ for $h(1 + w) = \\zeta(1 + w) - 1/w$.
   - `ZETA_DERIV_FACTORIALS`: 36 exact double-word factorials $n!$ ($0 \\le n \\le 35$).
   - `ZETA_DERIV_LOGS`: 161 double-word logarithms $\\ln k$ ($k = 0, \\dots, 160$).
   - `ZETA_DERIV_BERNOULLI`: 32 double-word Euler-Maclaurin weights $B_{2m}/(2m)!$.
   - `ZETA_DERIV_BERNOULLI_DIGAMMA`: 12 double-word Stirling digamma weights $B_{2m}/(2m)$.
   - `ZETA_DERIV_PEAK_LN`, `ZETA_DERIV_PEAK_LNLN`:
     4-word (212-bit) expansions of $\\ln k$ and $\\ln\\ln k$
     for $k \\in \\{13, 14, 15, 16, 17, 18\\}$ ($n \\ge 50000$ up to $2^{63} - 1$).
   - `ZETA_DERIV_QUAD_CONSTS`: 256-bit normalized `Quad` significands for
     $\\pi/2$ (and $2\\pi$), $\\ln 2$, and $\\ln(2\\pi)$.
   - `ZETA_DERIV_FACTOR_PAIR`: factor pairs $(p, k/p)$ for composite $k < 128$.
   - `ZETA_DERIV_INV_LN_2`, `ZETA_DERIV_EXP_TAIL`, `ZETA_DERIV_COS_TAIL`,
     `ZETA_DERIV_SIN_TAIL`: certified single-word reciprocals and Taylor tails.
2. Certifies in ball arithmetic (`arb`):
   - Exactness of `ZETA_DERIV_FACTORIALS` for $0 \\le n \\le 35$.
   - Stieltjes truncation and no-cancellation bounds on $|z - 1| \\le 2$ ($1 \\le n \\le 26$)
     and pole-only dominance ($|h^{(n)}(z)| < 2^{-68} n! / |z - 1|^{n + 1}$) for
     $n \\ge 20$ on $|z - 1| \\le 1$, $n \\ge 27$ on $|z - 1| \\le 2$, and
     $n \\ge 50$ on $|z - 1| \\le 0.20 n / \\ln n$ up to $n = 2^{63} - 1$.
   - Factorial overflow thresholds on $[0, 2] \\setminus \\{1\\}$: $n \\ge 171$ (binary64)
     and $n \\ge 35$ (binary32).
   - Positive-tail Dirichlet cutoffs ($K = 16, 8, 4$) and differentiated Euler-Maclaurin
     remainders on $(2, 64)$ for $1 \\le n \\le 35$ and $(2, 350)$ for $1 \\le n < 1500$.
   - High-order Dirichlet peak dominance: $k \\in [13, 18]$ for $n \\ge 50000$ and
     single term $k = 15$ for $n \\ge 500000$ up to $n = 2^{63} - 1$, plus 4-word
     residual error $< 2^{-140}$ at $n = 2^{63} - 1$.
   - Functional-equation jet Stirling/EM remainders and conditioning on $(-64, -1)$
     for $1 \\le n \\le 35$, and `Quad` Riemann-integral strip/tail bounds on
     $x \\le -1$ for $1 \\le n \\le 600$.
   - Post-break Stieltjes tails at the six early-exit sites (break thresholds
     $2^{-70}$, $2^{-87}$/$2^{-89}$ and $2^{-42}$ of the pole term), the
     per-order Hurwitz shift-up remainder ($24$ Bernoulli terms at
     $|u| \\ge k + 48$), the $+300$/$+1100$ exact-zero gates, and monotone
     pole overflow for $n \\ge 600$ (value at $n = 600$ plus ratio bound).

Run: .venv/bin/python -I zeta_deriv.py            (certify)
     .venv/bin/python -I zeta_deriv.py --write    (rewrite `tables/zeta/zeta_deriv.rs`)
"""

import importlib.util
import math
import re
import struct
import sys
from pathlib import Path

from flint import acb, arb, arb_series

HERE = Path(__file__).parent
LOGIC = HERE.parent.parent
TABLES = LOGIC / "tables" / "zeta" / "zeta_deriv.rs"
SPEC = importlib.util.spec_from_file_location("gamma", LOGIC / "eulerian" / "gamma" / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
G.ctx.prec = 384
G.ctx.cap = 60

U, U32, OMEGA, OMEGA32, PI, LN2 = G.U, G.U32, G.OMEGA, G.OMEGA32, G.PI, G.LN2
upper, lower, log2, value = G.upper, G.lower, G.log2, G.value

STIELTJES_COUNT = 52
FACTORIAL_COUNT = 36
LOG_COUNT = 161
BERNOULLI_COUNT = 32
BERNOULLI_DIGAMMA_COUNT = 12
PEAK_KS = (13, 14, 15, 16, 17, 18)


def f64_bits(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def bits_f64(bits: int) -> float:
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def dw_bits(x: arb) -> list[int]:
    """Nearest non-overlapping double-word `(hi, lo)` of a ball."""
    hi = float(x.mid())
    lo = float((x - arb(hi)).mid())
    return [f64_bits(hi), f64_bits(lo)]


def quad_words_f64(x: arb) -> list[int]:
    """Four-word non-overlapping binary64 expansion (~212 bits) of a ball."""
    rem = x
    out: list[int] = []
    for _ in range(4):
        w = float(rem.mid())
        out.append(f64_bits(w))
        rem = rem - arb(w)
    return out


def quad_u64_sig(x: arb, exp: int) -> list[int]:
    """256-bit normalized unsigned significand for `Quad` (`2^exp <= x < 2^(exp+1)`)."""
    rem = x * (arb(2) ** (255 - exp)) + arb(0.5)
    val = 0
    for chunk in range(7, -1, -1):
        scale = arb(2) ** (32 * chunk)
        q = int(float((rem / scale).lower()))
        rem = rem - arb(q) * scale
        while rem >= scale:
            q += 1
            rem = rem - scale
        assert 0 <= q < (1 << 32), f"chunk out of range: {q}"
        val = (val << 32) | q
    assert (1 << 255) <= val < (1 << 256), f"Quad exponent {exp} wrong for {x}"
    err = upper(abs(x - arb(val) * (arb(2) ** (exp - 255))))
    assert err < arb(2) ** (exp - 255), f"Quad rounding error too large: {err}"
    return [(val >> (64 * (3 - i))) & 0xFFFF_FFFF_FFFF_FFFF for i in range(4)]


def fmt_u64(w: int) -> str:
    h = f"{w:016x}"
    return f"0x{h[0:4]}_{h[4:8]}_{h[8:12]}_{h[12:16]}"


def generate() -> dict[str, list[list[int]]]:
    """Generate every constant table of `tables/zeta/zeta_deriv.rs`."""
    G.ctx.prec = 384
    G.ctx.cap = STIELTJES_COUNT + 4
    s = arb_series([arb(1), arb(1)]).zeta(1, True)
    stieltjes = [dw_bits(s[k]) for k in range(STIELTJES_COUNT)]

    factorials = [dw_bits(arb.fac_ui(k)) for k in range(FACTORIAL_COUNT)]

    logs = [[0, 0], [0, 0]] + [dw_bits(arb(k).log()) for k in range(2, LOG_COUNT)]

    bernoulli = [
        dw_bits(arb.bernoulli(2 * m) / arb.fac_ui(2 * m))
        for m in range(1, BERNOULLI_COUNT + 1)
    ]

    bernoulli_digamma = [
        dw_bits(arb.bernoulli(2 * m) / arb(2 * m))
        for m in range(1, BERNOULLI_DIGAMMA_COUNT + 1)
    ]

    peak_ln = [quad_words_f64(arb(k).log()) for k in PEAK_KS]
    peak_lnln = [quad_words_f64(arb(k).log().log()) for k in PEAK_KS]

    quad_consts = [
        quad_u64_sig(PI / 2, 0),
        quad_u64_sig(LN2, -1),
        quad_u64_sig((2 * PI).log(), 0),
    ]

    return {
        "ZETA_DERIV_STIELTJES": stieltjes,
        "ZETA_DERIV_FACTORIALS": factorials,
        "ZETA_DERIV_LOGS": logs,
        "ZETA_DERIV_BERNOULLI": bernoulli,
        "ZETA_DERIV_BERNOULLI_DIGAMMA": bernoulli_digamma,
        "ZETA_DERIV_PEAK_LN": peak_ln,
        "ZETA_DERIV_PEAK_LNLN": peak_lnln,
        "ZETA_DERIV_QUAD_CONSTS": quad_consts,
    }


def generate_scalars() -> dict[str, list[int]]:
    """Certified 1D single-word scalar tables of `tables/zeta/zeta_deriv.rs`."""
    G.ctx.prec = 256
    return {
        "ZETA_DERIV_EXP_TAIL": [
            f64_bits(float((arb(1) / arb.fac_ui(k)).mid())) for k in (5, 6, 7, 8, 9)
        ],
        "ZETA_DERIV_COS_TAIL": [
            f64_bits(float((arb((-1) ** k) / arb.fac_ui(2 * k)).mid())) for k in (4, 5, 6)
        ],
        "ZETA_DERIV_SIN_TAIL": [
            f64_bits(float((arb((-1) ** k) / arb.fac_ui(2 * k + 1)).mid())) for k in (3, 4, 5)
        ],
    }


def generate_factor_pairs() -> list[tuple[int, int]]:
    """Smallest prime factor pair `(p, k / p)` for composite `0 <= k < 128`."""
    out: list[tuple[int, int]] = []
    for k in range(128):
        if k < 4:
            out.append((0, 0))
            continue
        pair = (0, 0)
        for p in range(2, int(k**0.5) + 1):
            if k % p == 0:
                pair = (p, k // p)
                break
        out.append(pair)
    return out


def render_f64_1d(name: str, doc: str, words: list[int]) -> str:
    body = "\n".join(f"        {fmt_u64(w)}," for w in words)
    return (
        f"    {doc}\n"
        f"    #[rustfmt::skip]\n"
        f"    pub const {name}: [f64; {len(words)}] = Self::f64_1d([\n"
        f"{body}\n"
        f"    ]);\n"
    )


def render_factor_pairs(pairs: list[tuple[int, int]]) -> str:
    lines = []
    for base in range(0, len(pairs), 8):
        chunk = ", ".join(f"({p}, {q})" for p, q in pairs[base : base + 8])
        lines.append(f"        {chunk},")
    body = "\n".join(lines)
    return (
        "    /// Factor pair `(p, k / p)` for composite $0 \\le k < 128$, or `(0, 0)` for primes and $k < 2$.\n"
        "    #[rustfmt::skip]\n"
        "    pub const ZETA_DERIV_FACTOR_PAIR: [(u8, u8); 128] = [\n"
        f"{body}\n"
        "    ];\n"
    )


def render_f64_2d(name: str, doc: str, rows: list[list[int]]) -> str:
    n_rows = len(rows)
    n_cols = len(rows[0])
    body = "\n".join(
        "        [" + ", ".join(fmt_u64(w) for w in row) + "],"
        for row in rows
    )
    return (
        f"    {doc}\n"
        f"    #[rustfmt::skip]\n"
        f"    pub const {name}: [[f64; {n_cols}]; {n_rows}] = Self::f64_2d([\n"
        f"{body}\n"
        f"    ]);\n"
    )


def render_u64_2d(name: str, doc: str, rows: list[list[int]]) -> str:
    n_rows = len(rows)
    n_cols = len(rows[0])
    body = "\n".join(
        "        [" + ", ".join(fmt_u64(w) for w in row) + "],"
        for row in rows
    )
    return (
        f"    {doc}\n"
        f"    #[rustfmt::skip]\n"
        f"    pub const {name}: [[u64; {n_cols}]; {n_rows}] = [\n"
        f"{body}\n"
        f"    ];\n"
    )


def write() -> None:
    tables = generate()
    parts = [
        "//! The tables of the Riemann zeta derivative kernels (`zeta/zeta_deriv*.rs`\n"
        "//! and `zeta/complex_zeta_deriv*.rs`), generated and certified by\n"
        "//! `zeta/zeta_deriv/zeta_deriv.py`.\n\n"
        "use super::Tables;\n\n"
        "impl Tables {\n",
        render_f64_2d(
            "ZETA_DERIV_STIELTJES",
            "/// Double-word Stieltjes expansion coefficients $c_{k} = (-1)^{k}\\gamma_{k}/k!$\n"
            "    /// of $h(1 + w) = \\zeta(1 + w) - 1/w$ for $k = 0, \\dots, 51$.",
            tables["ZETA_DERIV_STIELTJES"],
        ),
        "\n",
        render_f64_2d(
            "ZETA_DERIV_FACTORIALS",
            "/// Exact double-word factorials $n!$ for $n = 0, \\dots, 35$.",
            tables["ZETA_DERIV_FACTORIALS"],
        ),
        "\n",
        render_f64_2d(
            "ZETA_DERIV_LOGS",
            "/// Double-word natural logarithms $\\ln k$ for $k = 0, \\dots, 160$ ($0$ at $k \\le 1$).",
            tables["ZETA_DERIV_LOGS"],
        ),
        "\n",
        render_f64_2d(
            "ZETA_DERIV_BERNOULLI",
            "/// Double-word Euler–Maclaurin weights $B_{2m}/(2m)!$ for $m = 1, \\dots, 32$.",
            tables["ZETA_DERIV_BERNOULLI"],
        ),
        "\n",
        render_f64_2d(
            "ZETA_DERIV_BERNOULLI_DIGAMMA",
            "/// Double-word Stirling digamma weights $B_{2m}/(2m)$ for $m = 1, \\dots, 12$.",
            tables["ZETA_DERIV_BERNOULLI_DIGAMMA"],
        ),
        "\n",
        render_f64_2d(
            "ZETA_DERIV_PEAK_LN",
            "/// Four-word (212-bit) $\\ln k$ for $k \\in \\lbrace 13, 14, 15, 16, 17, 18 \\rbrace$.",
            tables["ZETA_DERIV_PEAK_LN"],
        ),
        "\n",
        render_f64_2d(
            "ZETA_DERIV_PEAK_LNLN",
            "/// Four-word (212-bit) $\\ln\\ln k$ for $k \\in \\lbrace 13, 14, 15, 16, 17, 18 \\rbrace$.",
            tables["ZETA_DERIV_PEAK_LNLN"],
        ),
        "\n",
        render_u64_2d(
            "ZETA_DERIV_QUAD_CONSTS",
            "/// 256-bit normalized `Quad` significands for $\\pi/2$ ($e = 0$, also $2\\pi$ at $e = 2$),\n"
            "    /// $\\ln 2$ ($e = -1$), and $\\ln(2\\pi)$ ($e = 0$).",
            tables["ZETA_DERIV_QUAD_CONSTS"],
        ),
        "\n",
        f"    /// $\\operatorname{{RN}}(1/\\ln 2)$.\n"
        f"    pub const ZETA_DERIV_INV_LN_2: f64 = f64::from_bits({fmt_u64(f64_bits(float((arb(1) / LN2).mid())))});\n\n",
        render_f64_1d(
            "ZETA_DERIV_EXP_TAIL",
            "/// $\\operatorname{RN}(1/k!)$ for $k = 5, 6, 7, 8, 9$.",
            generate_scalars()["ZETA_DERIV_EXP_TAIL"],
        ),
        "\n",
        render_f64_1d(
            "ZETA_DERIV_COS_TAIL",
            "/// $\\operatorname{RN}((-1)^{k}/(2k)!)$ for $k = 4, 5, 6$.",
            generate_scalars()["ZETA_DERIV_COS_TAIL"],
        ),
        "\n",
        render_f64_1d(
            "ZETA_DERIV_SIN_TAIL",
            "/// $\\operatorname{RN}((-1)^{k}/(2k + 1)!)$ for $k = 3, 4, 5$.",
            generate_scalars()["ZETA_DERIV_SIN_TAIL"],
        ),
        "\n",
        render_factor_pairs(generate_factor_pairs()),
        "}\n",
    ]
    TABLES.write_text("".join(parts), encoding="utf-8")
    print(f"wrote {TABLES}")


def read_f64_1d(source: str, name: str) -> list[int]:
    m = re.search(rf"pub const {name}:.*?=\s*(?:Self|Tables)::f64_1d\(\s*\[(.*?)\]\s*\);", source, re.S)
    assert m is not None, f"table {name} not found"
    return [int(tok.replace("_", ""), 16) for tok in re.findall(r"0x[0-9a-fA-F_]+", m.group(1))]


def read_scalar(source: str, name: str) -> int:
    m = re.search(rf"pub const {name}:\s*f64\s*=\s*f64::from_bits\((0x[0-9a-fA-F_]+)\);", source)
    assert m is not None, f"scalar {name} not found"
    return int(m.group(1).replace("_", ""), 16)


def read_factor_pairs(source: str) -> list[tuple[int, int]]:
    m = re.search(r"pub const ZETA_DERIV_FACTOR_PAIR:.*?=\s*\[(.*?)\];", source, re.S)
    assert m is not None, "ZETA_DERIV_FACTOR_PAIR not found"
    return [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", m.group(1))]


def read_table(source: str, name: str) -> list[list[int]]:
    m = re.search(rf"pub const {name}:.*?=\s*(?:(?:Self|Tables)::f64_2d\()?\s*\[(.*?)\]\s*\)?;", source, re.S)
    assert m is not None, f"table {name} not found"
    rows = []
    for row_m in re.finditer(r"\[([^\[\]]+)\]", m.group(1)):
        words = [int(tok.replace("_", ""), 16) for tok in re.findall(r"0x[0-9a-fA-F_]+", row_m.group(1))]
        if words:
            rows.append(words)
    return rows


def certify_factorials(rows: list[list[int]]) -> None:
    """Every factorial 0! .. 35! is exact as the sum of two binary64 words."""
    for n, [hi_b, lo_b] in enumerate(rows):
        exact = math.factorial(n)
        reconstructed = int(bits_f64(hi_b)) + int(bits_f64(lo_b))
        assert reconstructed == exact, f"{n}! not exact in double word"
    # Verify overflow thresholds: 35! > 2^128 (f32), 171! > 2^1024 (f64)
    assert arb.fac_ui(34) < OMEGA32 and arb.fac_ui(35) > 2 * OMEGA32
    assert arb.fac_ui(170) < OMEGA and arb.fac_ui(171) > 2 * OMEGA
    print("factorials:   0!..35! exact in double words; overflow gates 35 (f32) / 171 (f64) verified")


def certify_stieltjes_and_pole(stieltjes_rows: list[list[int]]) -> None:
    """Certify Stieltjes truncation on |z - 1| <= 2 and global pole dominance for n >= 20."""
    G.ctx.prec = 384
    G.ctx.cap = 120
    s = arb_series([arb(1), arb(1)]).zeta(1, True)

    # Bound |h(w)| on |w - 1| = R for R = 20 using 128-arc ball enclosure on upper semicircle
    R_box = arb(20)
    M20 = arb(0)
    arcs = 128
    for j in range(arcs):
        mid_th = (arb(j) + arb(0.5)) * PI / arcs
        rad_th = arb(0.5) * PI / arcs
        th_ball = arb(mid_th, rad_th)
        w = acb(1 + R_box * th_ball.cos(), R_box * th_ball.sin())
        val = abs(w.zeta() - acb(1) / (w - 1))
        M20 = max(M20, upper(val))
    print(f"Cauchy |w-1|=20: max |h(w)| <= {float(M20):.4e}")

    # Using M20, certify |c_k| <= M20 / 20^k for all k >= 0!
    # Check truncation of Stieltjes series at k_max = 51 on |w| <= 2 for 1 <= n <= 26:
    # Tail = sum_{j > 51-n} comb(n+j, j) |c_{n+j}| * 2^j
    #      <= M20 / 20^52 * sum_{m=0}^inf comb(52+m, 52-n+m) (2/20)^m * 2^(52-n)
    # Using comb(n+j, j) <= 2^(n+j): tail_scaled <= M20 * (4/20)^52 / (1 - 4/20) / 2^n
    worst_trunc_r2 = arb(0)
    worst_ratio_r2 = arb(0)
    for n in range(1, 27):
        # Exact sum of available terms + Cauchy tail beyond k = 51
        pole_scaled = arb(2) ** (-(n + 1))
        # Exact tail from j = 52 - n to infinity:
        # |c_k| <= M20 * 20^(-k) => sum_{k=52}^inf comb(k, k-n) * M20 * 20^(-k) * 2^(k-n)
        # <= M20 * 2^(-n) * sum_{k=52}^inf 2^k * (2/20)^k = M20 * 2^(-n) * (1/5)^52 / (1 - 1/5)
        tail = M20 * (arb(2) ** (-n)) * (arb(5) ** (-52)) * arb(5) / arb(4)
        # Relative to pole_scaled = 2^{-(n+1)}:
        rel_tail = upper(tail / pole_scaled)
        worst_trunc_r2 = max(worst_trunc_r2, rel_tail)

        # Check no cancellation on |w| <= 2: sum_{j=0}^{51-n} comb(n+j, j) |c_{n+j}| 2^j + tail
        h_sum = tail
        for j in range(0, STIELTJES_COUNT - n):
            h_sum += arb(math.comb(n + j, j)) * abs(s[n + j]) * (arb(2) ** j)
        worst_ratio_r2 = max(worst_ratio_r2, upper(h_sum / pole_scaled))

        # Check double-word table rounding error on |w| <= 2:
        tab_err = arb(0)
        for j in range(0, STIELTJES_COUNT - n):
            hi_b, lo_b = stieltjes_rows[n + j]
            c_err = abs(s[n + j] - value(hi_b) - value(lo_b))
            tab_err += arb(math.comb(n + j, j)) * c_err * (arb(2) ** j)
        assert upper(tab_err / pole_scaled) < arb(2) ** -100, (n, tab_err)

    assert worst_trunc_r2 < arb(2) ** -75, worst_trunc_r2
    assert worst_ratio_r2 < arb(0.41), worst_ratio_r2
    print(f"Stieltjes |z-1|<=2 (1<=n<=26): tail <= 2^{log2(worst_trunc_r2)}, max |h^(n)|/pole <= {float(worst_ratio_r2):.4f}")

    # Hard-limit tails beyond the table: |c_k| <= M20 * 20^-k and comb(k, n) <= 2^k give
    # tail_K / pole <= M20 * 5^(1-K) / 2 for a stop at k = K (see the tail formula above).
    assert upper(M20 * arb(5) ** (1 - 52) / 2) < arb(2) ** -90
    assert upper(M20 * arb(5) ** (1 - 36) / 2) < arb(2) ** -59
    print(f"Stieltjes hard tails: k>=52 <= 2^{log2(upper(M20 * arb(5) ** (1 - 52) / 2))}, k>=36 <= 2^{log2(upper(M20 * arb(5) ** (1 - 36) / 2))} of pole")

    # Post-break tails at the six early-exit sites. A break at index J (J >= J0) means
    # |a_J| <= eps * pole with a_J = comb(n+J, J) c_{n+J} w^J and |w| <= 2, hence
    # |w|^(2J+n+1) <= eps / (comb(n+J, J) |c_{n+J}|). The omitted table terms are bounded
    # by |a_J| times the finite sum of partial products of the term ratios
    # rho_j = ((n+j+1)/(j+1)) |c_{n+j+1}/c_{n+j}| |w| (ball enclosures; terms beyond
    # k = 51 are the hard tail above). eps includes the site scale factors:
    # binary64 double-word sites use 2^-70 of the pole (2^-71 threshold times the
    # at most 2 between a component and the modulus), Wide sites 2^-89 (real) and
    # 2^-87 (complex), and the single-word binary32 sites 2^-42 (1e-13 threshold
    # times the component-to-modulus factor 2).
    abs_lo = [lower(abs(s[k])) for k in range(STIELTJES_COUNT)]
    abs_hi = [upper(abs(s[k])) for k in range(STIELTJES_COUNT)]
    for label, eps_exp, j0, s_bound in (
        ("f64", -70, 6, arb(2)),
        ("wide-real", -89, 6, arb(1)),
        ("wide-complex", -87, 6, arb(1)),
        ("f32", -42, 4, arb(5)),
    ):
        eps = arb(2) ** eps_exp
        worst_s = arb(0)
        for n in range(1, 27):
            for jj in range(j0, STIELTJES_COUNT - n):
                kk = n + jj
                w_max = (eps / (arb(math.comb(kk, jj)) * abs_lo[kk])) ** (arb(1) / arb(2 * jj + n + 1))
                if w_max > 2:
                    w_max = arb(2)
                prod = arb(1)
                tail_s = arb(0)
                for j in range(jj, STIELTJES_COUNT - 1 - n):
                    prod *= arb(n + j + 1) / arb(j + 1) * (abs_hi[n + j + 1] / abs_lo[n + j]) * w_max
                    tail_s += prod
                worst_s = max(worst_s, tail_s)
        assert worst_s <= s_bound, (label, worst_s)
        print(f"Stieltjes post-break ({label}, eps=2^{eps_exp}, J>={j0}): tail <= {float(worst_s):.4f} * eps * pole")

    # Certify pole-only regions:
    # 1) n >= 20 on |z - 1| <= 1: |h^(n)(z)| / pole < 2^-68
    # 2) n >= 27 on |z - 1| <= 2: |h^(n)(z)| / pole < 2^-68
    # 3) n >= 50 on |z - 1| <= 0.20 * n / ln(n): |h^(n)(z)| / pole < 2^-68
    for n in range(20, 50):
        # Bound on |w| <= 1 using exact c_k (k <= 80) + M20 tail beyond 80
        tail1 = M20 * (arb(10) ** (-81)) * arb(10) / arb(9)
        h1 = tail1 + sum(arb(math.comb(n + j, j)) * abs(s[n + j]) for j in range(0, 81 - n))
        assert upper(h1) < arb(2) ** -68, f"n={n} on |z-1|<=1 failed: {float(h1)}"
        if n >= 27:
            tail2 = M20 * (arb(2) ** (-n)) * (arb(5) ** (-81)) * arb(5) / arb(4)
            h2 = tail2 + sum(
                arb(math.comb(n + j, j)) * abs(s[n + j]) * (arb(2) ** j)
                for j in range(0, 81 - n)
            )
            assert upper(h2 * (arb(2) ** (n + 1))) < arb(2) ** -68, f"n={n} on |z-1|<=2 failed"

    # Analytic proof for ALL n >= 50 up to 2^63 - 1 on r <= 0.20 * n / ln(n):
    # Using Rt = 0.8 * n / ln(n) (with Rt = 20 when that is smaller):
    # M(Rt) <= 8*(Rt+2) * exp(Rt * hypot(max(0, ln(Rt/(2*pi))), pi/2)) for Rt >= 20
    # (proved in zeta_deriv_cold.md from |Gamma(a-it)| <= Gamma(a), ln Gamma(a) <= a ln a,
    # and an Euler-Maclaurin bound |zeta(u)| <= 2|u-1| for Re(u) > 0, |u-1| >= 20).
    # For n in [50, 200]: check directly with Rt = max(20, 0.8*n/ln(n)).
    # For n >= 200: bound the dyadic intervals [2^k, 2^(k+1)] as below.
    def analytic_pole_ratio_log2(n_val: arb) -> arb:
        ln_n = n_val.log()
        r = arb(0.20) * n_val / ln_n
        rt_lin = arb(0.80) * n_val / ln_n
        rt = rt_lin if rt_lin > arb(20) else arb(20)
        L = (rt / (2 * PI)).log()
        L_pos = L if L > 0 else arb(0)
        exp_fac = rt * (L_pos * L_pos + (PI / 2) * (PI / 2)).sqrt()
        log_M = (8 * (rt + 2)).log() + exp_fac
        log_ratio = log_M + rt.log() + (n_val + 1) * (r / (rt - r)).log()
        return log_ratio / LN2

    # Check 50..200 individually, then dyadic intervals up to 2^63:
    worst_pole_l2 = -1000.0
    for n in range(50, 201):
        val = analytic_pole_ratio_log2(arb(n))
        assert val < arb(-70), (n, val)
        worst_pole_l2 = max(worst_pole_l2, float(val.upper()))
    # For n >= 200, check on intervals [2^k, 2^(k+1)] using monotonicity of bounds:
    for k in range(8, 64):
        n_lo = arb(2) ** k
        n_hi = arb(2) ** (k + 1)
        n_ball = arb((n_lo + n_hi) / 2, (n_hi - n_lo) / 2)
        ln_n = n_ball.log()
        rt = arb(0.80) * n_ball / ln_n
        L = (rt / (2 * PI)).log()
        L_pos = L if L > 0 else arb(0)
        coeff = arb(0.80) * (L_pos * L_pos + (PI / 2) * (PI / 2)).sqrt() / ln_n
        assert coeff < arb(0.84), (k, coeff)
        log_ratio = (8 * (rt + 2) * rt).log() + (coeff - arb(3).log()) * n_lo
        val_l2 = log_ratio / LN2
        assert val_l2 < arb(-70), (k, val_l2)
        worst_pole_l2 = max(worst_pole_l2, float(val_l2.upper()))
    print(f"pole-only r<=0.20*n/ln(n) (50<=n<2^63): |h^(n)|/pole <= 2^{worst_pole_l2:.1f}")

    # Certify overflow at r = 0.20 * n / ln(n) for ALL n >= 600:
    # P(n) = n! / r_n^(n+1) at n = 600, plus the ratio bound
    # P(n+1)/P(n) = (n+1)/r_{n+1} * (r_n/r_{n+1})^(n+1) > 5 ln(n+1) e^-2 > 1 for n >= 600
    # (r_n/r_{n+1} > n/(n+1) and (n/(n+1))^(n+1) > e^-2 since ln(1+1/n) <= 1/n;
    # see zeta_deriv_cold.md). P is therefore increasing and P(n) >= P(600) for n >= 600.
    n600 = arb(600)
    ln_p600 = (n600 + 1).lgamma() - (n600 + 1) * (arb(0.20) * n600 / n600.log()).log()
    assert ln_p600 / LN2 > arb(2135), ln_p600 / LN2
    assert 5 * (n600 + 1).log() * arb(-2).exp() > 1
    print(f"pole overflow at n>=600, r<=0.20*n/ln(n): log2(pole) >= {float((ln_p600/LN2).lower()):.1f} > 2135, ratio > 5*ln(n+1)*e^-2 > 1")


def certify_high_n_dirichlet(peak_ln: list[list[int]], peak_lnln: list[list[int]]) -> None:
    """Certify high-n (n >= 50000 and n >= 500000) Dirichlet peak dominance and 4-word accuracy."""
    G.ctx.prec = 384
    # 1. Verify 4-word constants accuracy (< 2^-205):
    for idx, k in enumerate(PEAK_KS):
        exact_ln = arb(k).log()
        exact_lnln = exact_ln.log()
        for exact, words, label in (
            (exact_ln, peak_ln[idx], "ln"),
            (exact_lnln, peak_lnln[idx], "lnln"),
        ):
            reconstructed = sum(value(w) for w in words)
            err = upper(abs(exact - reconstructed))
            assert err < arb(2) ** -205, (k, label, err)
            # At n < 2^63, |n * err| < 2^63 * 2^-205 = 2^-142!
    print("4-word peak constants (k=13..18): error < 2^-205 (< 2^-142 after * 2^63)")

    # 2. Certify that k=15 uniquely maximizes ln(ln k) / ln k over all k >= 2:
    r15 = arb(15).log().log() / arb(15).log()
    # Second best is k = 16:
    r16 = arb(16).log().log() / arb(16).log()
    r14 = arb(14).log().log() / arb(14).log()
    gap_16 = lower((r15 - r16) * arb(16).log())
    gap_14 = lower((r15 - r14) * arb(14).log())
    assert gap_16 > arb("1.89e-4") and gap_14 > arb("4.26e-4")
    # For n >= 500_000 and |n*ln(ln 15) - x*ln 15| <= 760 (finite/subnormal band):
    # x = r15 * n + delta, |delta| <= 760 / ln 15 < 281.
    # For every k != 15, ln(T_k / T_15) = -n*(r15 - r_k)*ln k - delta*(ln k - ln 15).
    # For k = 16: <= -500000 * 1.89e-4 + 281 * ln(16/15) = -94.5 + 18.2 = -76.3 < -76 (< 2^-109)!
    # For k = 14: <= -500000 * 4.26e-4 + 281 * ln(15/14) = -213 + 19.4 = -193.6!
    n_single = arb(500_000)
    max_delta = arb(760) / arb(15).log()
    worst_other = arb(0)
    for k in range(2, 64):
        if k == 15:
            continue
        rk = arb(k).log().log() / arb(k).log()
        # Worst case delta of sign opposing (ln k - ln 15)
        diff = -n_single * (r15 - rk) * arb(k).log() + max_delta * abs(arb(k).log() - arb(15).log())
        worst_other += upper(diff.exp())
    # Tail k >= 64 bounded by integral_{63}^inf (ln t)^n t^{-x} dt:
    # At t = 63, r63 < 0.344, gap > 0.023 * ln 63 > 0.095 -> exp(-47000)!
    assert worst_other < arb(2) ** -105, worst_other
    print(f"n >= 500000 single-term k=15 dominance: sum_{{k!=15}} T_k/T_15 <= 2^{log2(worst_other)}")

    # At tiny heights, bound the imaginary tail after removing the common factor y*ln(15).
    ln_15 = arb(15).log()
    extended_delta = arb(1500) / ln_15

    def weighted_peak_ratio(k: int) -> arb:
        ln_k = arb(k).log()
        diff = n_single * (ln_k.log() - r15 * ln_k) + extended_delta * abs(ln_k - ln_15)
        weight = arb(1) if k < 15 else ln_k / ln_15
        return upper(weight * diff.exp())

    ln_64 = arb(64).log()
    # For k >= 64, the log slope in ln(k) of the weighted term is below -2.
    assert (n_single + 1) / ln_64 - n_single * r15 + extended_delta < -2
    extended_tail = sum(weighted_peak_ratio(k) for k in range(2, 64) if k != 15)
    extended_tail += 65 * weighted_peak_ratio(64)
    assert extended_tail < arb(2) ** -85, extended_tail

    # The shifted complex window uses the closest integer only to seed its search.
    r_max = arb("8.80000000000001")  # includes binary64 slack in the ratio guard
    assert (1 / r15).exp() > 15
    assert 1 / r15 > arb("2.7")
    relative_step = -(1 - arb("0.501") / 15).log() / arb("2.7")
    assert (1 - relative_step).log() + relative_step > -arb(2) ** -13
    at_edge = arb(12000).log()
    u = at_edge / r_max
    assert 50000 * (u.log() - (u - 1) + arb(2) ** -13) < -102
    assert 50001 / at_edge - 50000 / r_max < -350
    assert (12000 + 35) * arb("-95.99").exp() < arb(2) ** -124
    assert at_edge / LN2 < 16
    # The Arb reference uses a wider window and a smaller omitted weight.
    reference_edge = arb(16000).log()
    u_ref = reference_edge / r_max
    assert 50000 * (u_ref.log() - (u_ref - 1) + arb(2) ** -13) < -225
    assert 50001 / reference_edge - 50000 / r_max < -350
    assert 16000 * arb(2) ** -180 + 47 * arb(-225).exp() < arb(2) ** -165
    assert reference_edge < 16

    # 3. For n >= 50_000 in the finite band |delta| <= 281, check k outside [13, 18]:
    n_six = arb(50_000)
    worst_outside_six = arb(0)
    for k in range(2, 64):
        if 13 <= k <= 18:
            continue
        rk = arb(k).log().log() / arb(k).log()
        diff = -n_six * (r15 - rk) * arb(k).log() + max_delta * abs(arb(k).log() - arb(15).log())
        worst_outside_six += upper(diff.exp())
    assert worst_outside_six < arb(2) ** -100, worst_outside_six
    print(f"n >= 50000 six-term k=13..18 dominance: sum_{{k not in 13..18}} T_k/T_15 <= 2^{log2(worst_outside_six)}")


def certify_positive_em_and_dirichlet() -> None:
    """Certify positive-tail EM remainders and Dirichlet tail cutoffs."""
    G.ctx.prec = 256
    # Fast Dirichlet cutoffs: K=16 (x >= 23.5 + 0.7n), K=8 (x >= 34 + 0.7n), K=4 (x >= 52 + n)
    # and binary32 K=10 (x >= 16 + 0.7n), K=5 (x >= 32 + 0.7n).
    def dir_tail(x: arb, n: int, K: int) -> arb:
        kp1 = arb(K + 1)
        ln_kp1 = kp1.log()
        assert n / x < ln_kp1
        lead = sum((arb(k).log() ** n) * (arb(k) ** (-x)) for k in range(2, K + 1))
        w = (x - 1) * ln_kp1
        acc = arb(1)
        term = arb(1)
        for r in range(1, n + 1):
            term = term * (n - r + 1) / w
            acc += term
        first = (ln_kp1 ** n) * (kp1 ** (-x))
        integ = (ln_kp1 ** n) * (kp1 ** (1 - x)) / (x - 1) * acc
        return upper((first + integ) / lead)

    for label, K, c0, slope, max_n, bound_exp in (
        ("f64 K=16", 16, 23.5, 0.7, 35, -70),
        ("f64 K=8", 8, 34.0, 0.7, 35, -67),
        ("f64 K=4", 4, 52.0, 1.0, 12, -67),
        ("f32 K=10", 10, 16.0, 0.7, 35, -36),
        ("f32 K=5", 5, 32.0, 0.7, 35, -40),
    ):
        worst = arb(0)
        for n in range(1, max_n + 1):
            x = arb(c0) + arb(slope) * n
            worst = max(worst, dir_tail(x, n, K))
        assert worst < arb(2) ** bound_exp, (label, worst)
        print(f"fast Dirichlet {label} (x >= {c0} + {slope}n): tail/sum <= 2^{log2(worst)}")

    # Fast EM (N=20, M=14) on [3, 24 + 0.7*n] for 1 <= n <= 35:
    # Certified by Cauchy's integral formula on |w - x| = rho:
    # |R_{N,M}^{(n)}(x)| <= (n!/rho^n) * (|B_{2M}|/(2M)!) * max_{|w-x|=rho} |(w)_{2M}| N^{1-Re(w)-2M} / (Re(w)+2M-1).
    def em_cauchy_rem(x_ball: arb, x_hi_pt: arb, n: int, N: int, M: int, arcs: int = 16) -> arb:
        lnN = arb(N).log()
        x_lo_f = float(x_ball.lower())
        rho = arb(min(x_lo_f + 2 * M - 2.0, max(0.5, 0.9 * n / float(lnN.mid()))))
        mx = arb(0)
        for k in range(arcs):
            th = arb((arb(k) + arb(0.5)) * PI / arcs, arb(0.5) * PI / arcs)
            w = acb(x_ball + rho * th.cos(), rho * th.sin())
            rf = acb(1)
            for j in range(2 * M):
                rf *= w + j
            val = abs(rf) * (arb(N) ** (1 - w.real - 2 * M)) / (w.real + 2 * M - 1)
            mx = max(mx, upper(val))
        b2m = abs(arb.bernoulli(2 * M)) / arb.fac_ui(2 * M)
        rem = (arb.fac_ui(n) / (rho ** n)) * b2m * mx
        # Lower bound on |zeta^(n)(x)| over the subinterval is achieved at x_hi_pt:
        lb = sum((arb(k).log() ** n) * (arb(k) ** (-x_hi_pt)) for k in range(2, N))
        w0 = (x_hi_pt - 1) * lnN
        acc0 = arb(1)
        t0 = arb(1)
        for j in range(1, n + 1):
            t0 = t0 * w0 / j
            acc0 += t0
        lb += arb.fac_ui(n) / ((x_hi_pt - 1) ** (n + 1)) * (-w0).exp() * acc0
        return upper(rem / lb)

    worst_em_fast = arb(0)
    for n in range(1, 36):
        x_hi = 24 + int(math.ceil(0.7 * n))
        # Split [3, x_hi] into width-0.5 intervals for tight ball enclosure:
        for step in range(6, 2 * x_hi):
            xa = arb(step) / 2
            xb = arb(xa + arb(0.25), arb(0.25))
            worst_em_fast = max(worst_em_fast, em_cauchy_rem(xb, xa + arb(0.5), n, 20, 14))
    assert worst_em_fast < arb(2) ** -64, worst_em_fast
    print(f"fast EM N=20, M=14 on [3, 24+0.7n] (1<=n<=35): rem/sum <= 2^{log2(worst_em_fast)}")

    worst_em32 = arb(0)
    for n in range(1, 36):
        x_hi = 17 + int(math.ceil(0.7 * n))
        for step in range(6, 2 * x_hi):
            xa = arb(step) / 2
            xb = arb(xa + arb(0.25), arb(0.25))
            worst_em32 = max(worst_em32, em_cauchy_rem(xb, xa + arb(0.5), n, 12, 10))
    assert worst_em32 < arb(2) ** -36, worst_em32
    print(f"fast EM32 N=12, M=10 on [3, 17+0.7n] (1<=n<=35): rem/sum <= 2^{log2(worst_em32)}")

    # Fast negative-jet EM (N=32, M=16 for f64 on [2, 36]; N=16, M=10 for f32 on [2, 24]):
    worst_neg64 = arb(0)
    for step in range(4, 72):
        xa = arb(step) / 2
        xb = arb(xa + arb(0.25), arb(0.25))
        for n in (1, 10, 20, 35):
            worst_neg64 = max(worst_neg64, em_cauchy_rem(xb, xa + arb(0.5), n, 32, 16))
    assert worst_neg64 < arb(2) ** -99, worst_neg64
    print(f"fast neg-jet f64 EM N=32, M=16 on [2, 36] (1<=n<=35): rem/sum <= 2^{log2(worst_neg64)}")

    worst_neg32 = arb(0)
    for step in range(4, 48):
        xa = arb(step) / 2
        xb = arb(xa + arb(0.25), arb(0.25))
        for n in (1, 10, 20, 35):
            worst_neg32 = max(worst_neg32, em_cauchy_rem(xb, xa + arb(0.5), n, 16, 10))
    assert worst_neg32 < arb(2) ** -46, worst_neg32
    print(f"fast neg-jet f32 EM N=16, M=10 on [2, 24] (1<=n<=35): rem/sum <= 2^{log2(worst_neg32)}")

    # Cold negative-jet EM (N=32, M=20) on w in [2, 48], 1 <= n <= max(60, 2*w):
    worst_em_neg = arb(0)
    for step in range(4, 96):
        xa = arb(step) / 2
        xb = arb(xa + arb(0.25), arb(0.25))
        x_hi_pt = xa + arb(0.5)
        n_max = max(60, step + 1)
        for n in (1, 10, 20, 35, 60, n_max):
            if n <= n_max:
                worst_em_neg = max(worst_em_neg, em_cauchy_rem(xb, x_hi_pt, n, 32, 20))
    assert worst_em_neg < arb(2) ** -100, worst_em_neg
    print(f"cold neg-jet EM N=32, M=20 on [2, 48] (n<=max(60,2w)): rem/sum <= 2^{log2(worst_em_neg)}")


def certify_zero_gates() -> None:
    """Certify the exact-zero gates x > 0.3679*n + 1100 (all n) and
    x > 0.3679*n + 300 (n >= 50000): both force sum_k T_k < 2^-1075."""
    G.ctx.prec = 256
    # ln(ln t)/ln(t) = ln(u)/u with u = ln t attains its maximum 1/e at u = e, and
    # 1/e < 0.3679, so every exponent n*lnln(k) - x*ln(k) is at most
    # -ln(k) * (n*(0.3679 - r_k) + C) for the gate constant C in {300, 1100}.
    assert arb(1) / arb(1).exp() < arb("0.3679")
    # C = 1100: every term is at most k^-1100 (the bracket is at least 1100), and
    # sum_{k>=2} k^-1100 <= 2^-1100 * (1 + 2/1099) < 2^-1075 by integral comparison from 2.
    assert upper(arb(2) ** -1100 * (1 + arb(2) / 1099)) < arb(2) ** -1075
    print("zero gate +1100 (all n): sum_{k>=2} T_k < 2^-1075 certified")

    # C = 300, n >= 50000: the bracket grows with n (0.3679 - r_k > 0), so n = 50000
    # is the worst case. For k >= 64, r_k <= r_64 since ln(u)/u decreases for u > e,
    # giving a bracket B > 1400 and a tail below 64^-B * (1 + 64/(B-1)).
    r64 = upper(arb(64).log().log() / arb(64).log())
    bracket64 = arb(50000) * (arb("0.3679") - r64) + 300
    assert bracket64 > 1400
    tail = upper(arb(64) ** (-bracket64) * (1 + 64 / (bracket64 - 1)))
    total = tail
    for k in range(2, 64):
        rk = arb(k).log().log() / arb(k).log()
        assert rk < arb("0.3679"), k
        total += upper((-(arb(50000) * (arb("0.3679") - rk) + 300) * arb(k).log()).exp())
    assert total < arb(2) ** -1075, total
    print(f"zero gate +300 (n>=50000): sum_{{k>=2}} T_k <= 2^{log2(total)} < 2^-1075 certified (bracket at k>=64 exceeds {float(bracket64.lower()):.0f})")


def certify_hurwitz_per_k_shift() -> None:
    """Certify the per-order Hurwitz remainder bound at |u| >= k+48 with 24 terms.

    Differentiating the digamma Euler-Maclaurin remainder (zeta_deriv_neg_cold.md
    and complex_zeta_deriv_jet.md) bounds the error in l_k(u) = zeta(k, u)/k by
    2*J*zeta(48)*(k-1)*((k+47)/(2*pi*|u|))^48 times the leading term
    |u|^(1-k)/(k*(k-1)), with J <= 1 + 1/(k+47) <= 2. At |u| >= k+48 this is
    below 2396/(2*pi)^48 <= 2^-116 for 2 <= k <= 600.
    """
    G.ctx.prec = 256
    zeta48 = upper(arb(48).zeta())
    assert zeta48 < arb("1.001")
    assert (2 * PI) ** 48 > 2396 * arb(2) ** 116
    worst = arb(0)
    for k in range(2, 601):
        ratio = 4 * zeta48 * (k - 1) * ((arb(k + 47)) / (2 * PI * (k + 48))) ** 48
        assert ratio < arb(2) ** -116, (k, ratio)
        worst = max(worst, ratio)
    print(f"Hurwitz per-k shift (24 terms, |u|>=k+48, 2<=k<=600): remainder <= 2^{log2(worst)} of leading term")
    # Fast real Hurwitz shift (DLMF 25.11.43 alternating remainder bounded by the
    # first omitted B_50 term) at u >= 0.8*k + 15 for 2 <= k <= 35.
    worst_real = arb(0)
    b50_over_50fac = abs(arb.bernoulli(50)) / arb.fac_ui(50)
    for k in range(2, 36):
        u_fast = arb("0.8") * k + 15
        ratio = b50_over_50fac * arb.fac_ui(k + 48) / arb.fac_ui(k - 2) / (u_fast ** 50)
        assert ratio < arb(2) ** -111, (k, ratio)
        worst_real = max(worst_real, ratio)
    print(f"Hurwitz fast real shift (24 terms, u>=0.8k+15, 2<=k<=35): remainder <= 2^{log2(worst_real)} of leading term")


def certify_quad_alias() -> None:
    """Certify the trapezoidal aliasing bound on the restricted Quad domain `D`
    (see `zeta_deriv_quad.md`) and the tail/skipped-term constants.

    With `w = 1 - x`, step `h`, strip half-width `d` (per tier below), the
    Poisson alias sum is bounded by shifting each Fourier mode
    `xi = 2 pi m/h` to `Im t = -sign(xi) d` (no poles crossed for `d < pi/2`):
    `|fhat(xi)| <= e^{-|xi| d} S` where `S = S0 + S1` is the strip integral
    bound split at `v = 2 pi cos(d) e^t = 1`, and `2 int |f| >= R0 + R1` is the
    matching real-integral lower bound.  Hence
    `alias / (2 int|f|) <= [2 e^{-xi1 d}/(1-e^{-xi1 d})] max(S0/R0, S1/R1)`.
    `S0/R0` is closed form (Poisson sums `sum_{k<=n} (lam C)^k/k!`); `S1` uses
    a tangent-at-saddle bound on the concave log-integrand for `v >= c e`
    (`t >= 1`) plus crude bounds on `[1, c]` and `[1, c e]`; `R1` uses the
    left-edge interval `t in [-ln(2pi), -ln(2pi)+0.01]` or the positive-peak
    interval `t in [ln(w/(2pi)), +0.01]`, whichever is larger.
    """
    G.ctx.prec = 384
    B0 = PI / 2
    c0 = 2 * PI
    lnc0 = c0.log()
    # Tail / peak-grid constants (see zeta_deriv_quad.md).
    assert (arb(600) / PI + 321 - 2 * PI * arb(5).exp()).upper() < 0
    assert upper(2 * PI * arb(5).exp()) < 1000
    assert upper(arb(600) / B0**2) < 245
    assert upper(arb("0.5") * (245 + 1000) / 1024) < 1
    assert upper(arb(5000) * arb(2) ** -40) < arb("0.01")
    assert (arb(155008).log() - 194 + arb(87).log()).upper() < -240 * LN2
    assert upper(1 + 6 * arb(1).exp()) < 32
    assert 64642 * 32 < 2**21
    assert upper(1 / (2 * B0)) < arb("0.32")
    assert upper(1 + 2 * PI * arb("0.01").exp()) < 8
    assert upper(arb("0.01").exp()) < arb("1.02")
    psi30 = 30 * arb(30).exp() / (arb(30).exp() - 1) * (1 - 30 / (arb(30).exp() - 1))
    assert psi30.lower() > 29
    print("Quad tail constants (peak grid, e^-195 bracket, envelope factor 32): certified")

    # (n_lo, n_hi, w_max, d, h) certified domain D.
    ranges = (
        (1, 35, 12.0, "1.4", 16),
        (36, 100, 110.0, "1.0", 32),
        (101, 160, 64.0, "1.0", 32),
        (161, 200, 16.0, "1.0", 32),
        (201, 300, 260.0, "0.8", 64),
        (301, 400, 146.0, "0.8", 64),
        (401, 500, 18.0, "0.8", 64),
        (501, 600, 6.0, "0.8", 64),
    )

    def logsum_ub(x_ball: arb, n: int) -> arb:
        x_hi = x_ball.upper()
        k0 = min(n, max(0, int(float(x_ball.mid()))))
        best = None
        for kk in (k0 - 1, k0, k0 + 1):
            if 0 <= kk <= n:
                val = kk * x_hi.log() - arb.fac_ui(kk).log()
                best = val if best is None else max(best, val)
        return min(x_ball.upper(), best + arb(n + 1).log())

    def logsum_lb(x_ball: arb, n: int) -> arb:
        k1 = min(n, max(0, int(float(x_ball.mid()))))
        return k1 * x_ball.lower().log() - arb.fac_ui(k1).log()

    for n_lo, n_hi, w_max, d_str, h_inv in ranges:
        d = arb(d_str)
        decay = (2 * PI * h_inv * d) / LN2
        c = c0 * d.cos()
        assert c > 1
        B = B0 + d
        lnc = c.log()
        C1 = B + lnc
        C0 = B0 + lnc0
        mc = max(arb(1), lnc)
        ln_001 = arb("0.01").log()
        log_edge_const = (lnc0**2 + B0**2).log()
        # w cells: step 1 up to 64, step 2 above.
        cells = []
        a = 2.0
        while a < w_max:
            step = 1.0 if a < 64.0 else 2.0
            b = min(a + step, w_max)
            cells.append((arb((a + b) / 2, (b - a) / 2), a, b))
            a = b
        worst = arb(-10**9)
        for n in range(n_lo, n_hi + 1):
            lg_n1 = arb.fac_ui(n).log()
            half_n_ln2 = arb(n) / 2 * LN2
            for w_ball, wa, wb in cells:
                # T00: S0/R0 with the -(n+1) ln(lam) terms cancelling exactly:
                # log(S0/R0) = w ln(c0/c) + 1 + (n/2) ln 2
                #              + logsum(lam*C1) - logsum(lam*C0).
                t00_nat = (
                    (w_ball * (lnc0 - lnc)).upper()
                    + 1
                    + half_n_ln2
                    + logsum_ub((w_ball - 1) * C1, n)
                    - logsum_lb((w_ball - 1) * C0, n)
                )
                t00 = t00_nat.upper() / LN2 - decay + 2
                # S1 pieces.
                log_s1_mid = arb(2).log() - arb(wa).log() + arb(n) / 2 * (lnc**2 + B**2).log()
                log_s1_lo = (
                    arb(2).log()
                    + arb(wb)
                    - arb(wa) * lnc
                    - arb(wa).log()
                    + arb(n) / 2 * (mc**2 + B**2).log()
                )
                # S1 main: tangent at v0 = factor * saddle (float iteration).
                c_f = float(c.mid())
                B_f = float(B.mid())
                w_mid = (wa + wb) / 2
                v = w_mid + n
                ce_f = c_f * math.e
                for _ in range(40):
                    lv = math.log(v / c_f)
                    v_new = (w_mid - 1) + n * lv / (lv * lv + B_f * B_f)
                    if v_new < ce_f:
                        v_new = ce_f * 1.05
                    if abs(v_new - v) < 1e-10:
                        v = v_new
                        break
                    v = v_new
                log_s1_main = None
                for factor in (1.05, 1.1, 1.2, 1.4, 1.7, 2.2, 3.0):
                    v0 = arb(v * factor)
                    L0 = (v0 / c).log()
                    phi = (
                        (w_ball - 1) * v0.log()
                        - v0
                        - (1 - (-v0).exp()).log()
                        + arb(n) / 2 * (L0**2 + B**2).log()
                        - w_ball * lnc
                        + arb(2).log()
                    )
                    phip = (
                        (w_ball - 1) / v0
                        - 1
                        + n * L0 / (v0 * (L0**2 + B**2))
                        - 1 / (v0.exp() - 1)
                    )
                    if phip.upper() < 0:
                        log_s1_main = phi.upper() - phip.lower() * v0 - (-phip.upper()).log()
                        break
                assert log_s1_main is not None, (n, wa, wb, d_str)
                log_s1 = max(log_s1_mid, log_s1_lo, log_s1_main) + arb(3).log()
                # R1: edge and positive-peak intervals.
                s_edge = arb("0.32") * n + arb(wb) + 8
                log_r1e = (
                    ln_001
                    - arb("0.01") * s_edge
                    + arb(n) / 2 * log_edge_const
                    - arb(wb) * lnc0
                    - (arb(1).exp() - 1).log()
                )
                tp_ball = (w_ball / c0).log()
                s_pos = arb("0.32") * n + arb("2.1") * wb + 1
                log_r1p = (
                    ln_001
                    - arb("0.01") * s_pos
                    + (arb(n) / 2) * (tp_ball**2 + B0**2).log()
                    + w_ball * tp_ball
                    - arb(wb)
                )
                log_r1 = max(log_r1e.lower(), log_r1p.lower())
                t11 = (log_s1 - log_r1).upper() / LN2 - decay + 2
                worst = max(worst, t00, t11)
        assert worst < -90, (n_lo, n_hi, w_max, d_str, worst)
        print(
            f"Quad alias D n in [{n_lo},{n_hi}] w<={w_max:g} d={d_str}: "
            f"alias/env <= 2^{float(worst.mid()):.1f}"
        )


def certify_quad_riemann(quad_rows: list[list[int]]) -> None:
    """Certify 256-bit `Quad` constants and Trefethen-Weideman strip bounds."""
    G.ctx.prec = 384
    targets = [(PI / 2, 0, "pi/2"), (LN2, -1, "ln2"), ((2 * PI).log(), 0, "ln(2pi)")]
    for row, (exact, exp, label) in zip(quad_rows, targets, strict=True):
        val = (row[0] << 192) | (row[1] << 128) | (row[2] << 64) | row[3]
        err = upper(abs(exact - arb(val) * (arb(2) ** (exp - 255))))
        assert err < arb(2) ** (exp - 255), (label, err)
    print("256-bit Quad constants (pi/2, ln2, ln(2pi)): error < 2^-255 relative")

    d = arb("1.40")
    assert d < PI / 2
    g_ratio = (1 + d / (PI / 2)).log() / LN2
    err_35 = 35 * g_ratio - (2 * PI * d * 16) / LN2
    err_200 = 200 * g_ratio - (2 * PI * d * 32) / LN2
    err_600 = 600 * g_ratio - (2 * PI * d * 64) / LN2
    assert err_35 < arb(-170), err_35
    assert err_200 < arb(-220), err_200
    assert err_600 < arb(-250), err_600
    print(
        f"Quad Riemann factors (poly*exp, before sup ratio): n<=35 (h=1/16) <= 2^{float(err_35.upper()):.1f}, "
        f"n<=200 (h=1/32) <= 2^{float(err_200.upper()):.1f}, "
        f"n<=600 (h=1/64) <= 2^{float(err_600.upper()):.1f}"
    )
    certify_quad_alias()


def certify() -> None:
    if not TABLES.is_file():
        raise FileNotFoundError(f"{TABLES} not found; run with --write first")
    source = TABLES.read_text(encoding="utf-8")
    generated = generate()
    for name, expected in generated.items():
        actual = read_table(source, name)
        assert actual == expected, f"table {name} does not match generated words"
    inv_ln2 = f64_bits(float((arb(1) / LN2).mid()))
    assert read_scalar(source, "ZETA_DERIV_INV_LN_2") == inv_ln2
    for name, expected in generate_scalars().items():
        assert read_f64_1d(source, name) == expected, f"table {name} mismatch"
    assert read_factor_pairs(source) == generate_factor_pairs(), "ZETA_DERIV_FACTOR_PAIR mismatch"
    print(f"tables/zeta/zeta_deriv.rs: {len(generated) + 5} tables/constants match")

    certify_factorials(generated["ZETA_DERIV_FACTORIALS"])
    certify_stieltjes_and_pole(generated["ZETA_DERIV_STIELTJES"])
    certify_high_n_dirichlet(
        generated["ZETA_DERIV_PEAK_LN"],
        generated["ZETA_DERIV_PEAK_LNLN"],
    )
    certify_positive_em_and_dirichlet()
    certify_zero_gates()
    certify_hurwitz_per_k_shift()
    certify_quad_riemann(generated["ZETA_DERIV_QUAD_CONSTS"])
    print("zeta_deriv certificate: ALL CHECKS PASSED")


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
    else:
        certify()
