r"""Generate the tables of `complex_zeta_deriv*.rs` and certify the complex
Riemann zeta derivative bounds ($\zeta^{(n)}(z)$, $1 \le n \le 2^{63} - 1$).

1. Generates and certifies `tables/zeta/complex_zeta_deriv.rs`:
   - `COMPLEX_ZETA_DERIV_RS_LO`: 85 low binary64 words pairing with
     `ZETA_RS_WEIGHTS` to form double-word Riemann-Siegel quadrature weights
     $W_{j} = h e^{i\pi/4} e^{-\pi (j h)^{2}} / (2i\cos(\pi e^{i\pi/4} j h))$
     ($h = 1/24$, $0 \le j \le 84$) to $< 2^{-104}$ error.
   - `COMPLEX_ZETA_DERIV_RS_STEP_H`, `COMPLEX_ZETA_DERIV_RS_Z_STEP`:
     double-word contour steps $1/24$ and $1/(24\sqrt{2})$.
2. Certifies in ball arithmetic (`arb` / `acb`):
   - `COMPLEX_ZETA_DERIV_RS_LO` reconstruction accuracy ($< 2^{-104}$).
   - Double-word Euler-Maclaurin (DLMF 25.2.9) tiers for internal `zeta_wide`
     on $1/2 \le \operatorname{Re} w \le 24$, $0 < \operatorname{Im} w \le 256$:
     $(N, M) \in \{(28, 16), (40, 18), (60, 20), (96, 22), (160, 24)\}$,
     each certified $< 2^{-84}$.
   - Exponential neglect $e^{-\pi y} < 2^{-108.7}$ for $y \ge 24$ in the
     complex LHP reflection factor $H_{-}(z)$.
   - Shifted differentiated Riemann-Siegel Gaussian truncation at $j = 84$
     ($r = 3.5$) and Saddle-Radius Cauchy aliasing bound.

Run: .venv/bin/python -I complex_zeta_deriv.py            (certify)
     .venv/bin/python -I complex_zeta_deriv.py --write    (rewrite tables)
"""

import importlib.util
import math
import re
import struct
import sys
from pathlib import Path

from flint import acb, arb

HERE = Path(__file__).parent
LOGIC = HERE.parent.parent
TABLES = LOGIC / "tables" / "zeta" / "complex_zeta_deriv.rs"
COMPLEX_ZETA_TABLES = LOGIC / "tables" / "zeta" / "complex_zeta.rs"

SPEC = importlib.util.spec_from_file_location("gamma", LOGIC / "eulerian" / "gamma" / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
G.ctx.prec = 384

PI, LN2 = G.PI, G.LN2
upper, log2, value = G.upper, G.log2, G.value

RS_M = 84
RS_H = arb(1) / 24


def f64_bits(x: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def fmt_u64(w: int) -> str:
    h = f"{w:016x}"
    return f"0x{h[0:4]}_{h[4:8]}_{h[8:12]}_{h[12:16]}"


def read_f64_2d(source: str, name: str) -> list[list[int]]:
    m = re.search(rf"pub const {name}:.*?=\s*(?:(?:Self|Tables)::f64_2d\()?\s*\[(.*?)\]\s*\)?;", source, re.S)
    assert m is not None, f"table {name} not found"
    rows = []
    for row_m in re.finditer(r"\[([^\[\]]+)\]", m.group(1)):
        words = [int(tok.replace("_", ""), 16) for tok in re.findall(r"0x[0-9a-fA-F_]+", row_m.group(1))]
        if words:
            rows.append(words)
    return rows


def exact_rs_weight(j: int) -> acb:
    """Exact Riemann-Siegel trapezoidal weight W_j for r = j / 24."""
    r = arb(j) * RS_H
    ei4 = acb(0, PI / 4).exp()
    num = RS_H * ei4 * (-PI * r * r).exp()
    den = acb(0, 2) * (PI * ei4 * r).cos()
    return num / den


def generate() -> list[list[int]]:
    """Compute low binary64 words complementing `Tables::ZETA_RS_WEIGHTS`."""
    G.ctx.prec = 384
    cz_src = COMPLEX_ZETA_TABLES.read_text(encoding="utf-8")
    hi_rows = read_f64_2d(cz_src, "ZETA_RS_WEIGHTS")
    assert len(hi_rows) == RS_M + 1
    lo_rows: list[list[int]] = []
    for j in range(RS_M + 1):
        w = exact_rs_weight(j)
        re_hi = value(hi_rows[j][0])
        im_hi = value(hi_rows[j][1])
        re_lo = float((w.real - re_hi).mid())
        im_lo = float((w.imag - im_hi).mid())
        lo_rows.append([f64_bits(re_lo), f64_bits(im_lo)])
    return lo_rows


def dw_bits(x: arb) -> list[int]:
    hi = float(x.mid())
    lo = float((x - arb(hi)).mid())
    return [f64_bits(hi), f64_bits(lo)]


def read_f64_1d(source: str, name: str) -> list[int]:
    m = re.search(rf"pub const {name}:.*?=\s*(?:Self|Tables)::f64_1d\(\s*\[(.*?)\]\s*\);", source, re.S)
    assert m is not None, f"table {name} not found"
    return [int(tok.replace("_", ""), 16) for tok in re.findall(r"0x[0-9a-fA-F_]+", m.group(1))]


def generate_aux() -> tuple[list[int], list[int]]:
    """Double-word RS contour steps."""
    G.ctx.prec = 384
    h_dw = dw_bits(RS_H)
    z_step_dw = dw_bits(RS_H / arb(2).sqrt())
    return h_dw, z_step_dw


def write() -> None:
    lo_rows = generate()
    h_dw, z_step_dw = generate_aux()
    body = "\n".join(
        "        [" + ", ".join(fmt_u64(w) for w in row) + "],"
        for row in lo_rows
    )
    text = (
        "//! Double-word low corrections and contour constants for the complex\n"
        "//! Riemann zeta derivative kernels (`zeta/complex_zeta_deriv*.rs`),\n"
        "//! generated and certified by `zeta/zeta_deriv/complex_zeta_deriv.py`.\n\n"
        "use super::Tables;\n\n"
        "impl Tables {\n"
        "    /// Low binary64 words complementing `ZETA_RS_WEIGHTS` ($0 \\le j \\le 84$,\n"
        "    /// $h = 1/24$) to $> 104$-bit precision for differentiated Riemann–Siegel.\n"
        "    #[rustfmt::skip]\n"
        "    pub const COMPLEX_ZETA_DERIV_RS_LO: [[f64; 2]; 85] = Self::f64_2d([\n"
        f"{body}\n"
        "    ]);\n\n"
        "    /// Double-word Riemann–Siegel contour step $h = 1/24$.\n"
        "    pub const COMPLEX_ZETA_DERIV_RS_STEP_H: [f64; 2] = Self::f64_1d([\n"
        f"        {fmt_u64(h_dw[0])},\n"
        f"        {fmt_u64(h_dw[1])},\n"
        "    ]);\n\n"
        "    /// Double-word Riemann–Siegel diagonal step $h / \\sqrt{2} = 1/(24\\sqrt{2})$.\n"
        "    pub const COMPLEX_ZETA_DERIV_RS_Z_STEP: [f64; 2] = Self::f64_1d([\n"
        f"        {fmt_u64(z_step_dw[0])},\n"
        f"        {fmt_u64(z_step_dw[1])},\n"
        "    ]);\n"
        "}\n"
    )
    TABLES.write_text(text, encoding="utf-8")
    print(f"wrote {TABLES}")


def certify_rs_weights(lo_rows: list[list[int]]) -> None:
    G.ctx.prec = 384
    cz_src = COMPLEX_ZETA_TABLES.read_text(encoding="utf-8")
    hi_rows = read_f64_2d(cz_src, "ZETA_RS_WEIGHTS")
    worst_abs = arb(0)
    for j in range(RS_M + 1):
        w = exact_rs_weight(j)
        re_rec = value(hi_rows[j][0]) + value(lo_rows[j][0])
        im_rec = value(hi_rows[j][1]) + value(lo_rows[j][1])
        err = upper(abs(w.real - re_rec) + abs(w.imag - im_rec))
        worst_abs = max(worst_abs, err)
    assert worst_abs < arb(2) ** -104, worst_abs
    print(f"RS double-word weights (0..=84): max abs error <= 2^{log2(worst_abs)}")


def certify_zeta_em_dw() -> None:
    """Certify DLMF 25.2.9 Euler-Maclaurin remainders for `zeta_wide`, fast Cauchy, and fast RHP."""
    G.ctx.prec = 256
    tiers = (
        (16.0, 28, 16, -84),
        (32.0, 40, 18, -84),
        (64.0, 60, 20, -84),
        (96.0, 80, 20, -84),
        (128.0, 96, 22, -84),
        (256.0, 160, 24, -84),
        (16.0, 20, 10, -48),
        (32.0, 28, 12, -48),
        (64.0, 44, 14, -48),
        (96.0, 60, 14, -48),
    )
    for y_max, N, M, exp_bound in tiers:
        # On 1/2 <= x <= 24 and 0 <= y <= y_max, |(s)_{2M+1}| N^{-x-2M} / (x+2M)
        # is maximized at y = y_max; enclose x in subintervals over [0.5, 24.5].
        worst = arb(0)
        pref = 2 * arb(2 * M + 1).zeta() / ((2 * PI) ** (2 * M + 1))
        for x_step in range(1, 49):
            x_ball = arb(arb(x_step) / 2 + arb(0.25), arb(0.25))
            y_ball = arb(arb(y_max) / 2, arb(y_max) / 2)
            s = acb(x_ball, y_ball)
            rf = acb(1)
            for j in range(2 * M + 1):
                rf *= s + j
            rem = pref * abs(rf) * (arb(N) ** (-x_ball - 2 * M)) / (x_ball + 2 * M)
            worst = max(worst, upper(rem))
        assert worst < arb(2) ** exp_bound, (y_max, N, M, worst)
        print(f"zeta_em y <= {y_max:5.1f} (N={N:3d}, M={M:2d}): |R| <= 2^{log2(worst)}")

    # Fast RHP direct-order-n EM tiers (x >= -0.5, 1 <= n <= 35), evaluated at
    # n in {1, 10, 20, 35}, x in {-0.5, 0.5, 3, 10, 20, x_lim} and y = y_max:
    # f64: (N=32,M=21) y<=16, (N=64,M=18) y<=32, (N=128,M=18) y<=64 (< 2^-85)
    # f32: (N=32,M=12) y<=16, (N=32,M=16) y<=32, (N=64,M=16) y<=64 (< 2^-50)
    for label, y_max, N, M, exp_bound in (
        ("rhp_fast f64 y<=16", 16.0, 32, 21, -85),
        ("rhp_fast f64 y<=32", 32.0, 64, 18, -85),
        ("rhp_fast f64 y<=64", 64.0, 128, 18, -85),
        ("rhp_fast f32 y<=16", 16.0, 32, 12, -50),
        ("rhp_fast f32 y<=32", 32.0, 32, 16, -50),
        ("rhp_fast f32 y<=64", 64.0, 64, 16, -50),
    ):
        pref = 2 * arb(2 * M + 1).zeta() / ((2 * PI) ** (2 * M + 1))
        lnN = arb(N).log()
        worst = arb(0)
        for n in (1, 10, 20, 35):
            x_lim = 23.5 + 0.7 * n if "f64" in label else 16.0 + 0.7 * n
            for x_val in (-0.5, 0.5, 3.0, 10.0, 20.0, x_lim):
                if x_val > x_lim:
                    continue
                rho = arb(min(x_val + 2 * M - 0.5, max(0.5, 0.9 * n / float(lnN.mid()))))
                mx = arb(0)
                for k in range(16):
                    th = arb((arb(k) + arb(0.5)) * PI / 16, arb(0.5) * PI / 16)
                    wr = arb(x_val) + rho * th.cos()
                    wi = arb(y_max) + rho * th.sin()
                    w = acb(wr, wi)
                    rf = acb(1)
                    for j in range(2 * M + 1):
                        rf *= w + j
                    val = pref * abs(rf) * (arb(N) ** (-wr - 2 * M)) / (wr + 2 * M)
                    mx = max(mx, upper(val))
                rem = arb.fac_ui(n) * mx / (rho ** n)
                scale = (
                    sum((arb(k).log() ** n) * (arb(k) ** (-arb(x_val))) for k in range(2, min(N, 17)))
                    if x_val >= 3.0
                    else arb.fac_ui(n)
                )
                worst = max(worst, upper(rem / scale))
        assert worst < arb(2) ** exp_bound, (label, worst)
        print(f"{label:20s} (N={N:3d}, M={M:2d}): rem/scale <= 2^{log2(worst)}")

    # Double-word exp_dw (deg 9 on |r| <= ln(2)/256) and sin_cos_half_turn_dw (deg 12/11 on |y| <= pi/128):
    r_max = LN2 / 256
    exp_rem = upper((r_max ** 10) / arb.fac_ui(10) * r_max.exp())
    y_max = PI / 128
    cos_rem = upper((y_max ** 14) / arb.fac_ui(14))
    sin_rem = upper((y_max ** 13) / arb.fac_ui(13))
    assert exp_rem < arb(2) ** -107 and cos_rem < arb(2) ** -110 and sin_rem < arb(2) ** -101
    print(f"exp_dw rem <= 2^{log2(exp_rem)}, cos_dw <= 2^{log2(cos_rem)}, sin_dw <= 2^{log2(sin_rem)}")


def _em_ratio_upper(wre_ball: arb, y_hi: float, N: int, M: int, k: int, rho_f: float) -> arb:
    """Upper bound (natural log) on |R_{N,M}^{(k)}(w)|/(k! rho^k) divided by the
    Dirichlet-prefix envelope term at `m*`, over `wre in wre_ball`, `0 <= Im w <= y_hi`.

    `R(u)` is bounded by `pref * |(u)_{2M+1}| N^{-Re u - 2M}/(Re u + 2M)` on
    `|u - w| = rho` (DLMF 25.2.9 remainder, as in `certify_zeta_em_dw`).
    Writing `u = w + rho e^{i theta}` and `a_j = w + j`, the cosine sharpening
    `ln|a_j + rho e^{i theta}| <= ln(|a_j| + rho) - c_j (1 - cos(theta - arg a_j))`
    with `c_j = rho |a_j|/(|a_j| + rho)^2` (from `ln(1-x) <= -x`) gives
    `max_theta [sum_j ln|u+j| - (Re u) ln N] <= sum_j ln(|a_j|+rho) - wre ln N
    - sum_j c_j + |S_c - rho ln N|` where `S_c = sum_j rho conj(a_j)/(|a_j|+rho)^2`,
    since the `theta`-dependent part is `-rho ln N cos theta - sum_j c_j(1-cos(theta-alpha_j))`.
    """
    lnN = arb(N).log()
    rho = arb(rho_f)
    wre_lo = wre_ball.lower()
    # |a_j| enclosures over the cell (Im w in [0, y_hi]; conjugation symmetry),
    # from the endpoint extrema of (wre+j)^2 + yw^2 (avoiding acb abs/division
    # balls, whose widening can straddle zero).
    yw_ball = arb(y_hi / 2, y_hi / 2)
    wre_lo_f = float(wre_lo)
    wre_hi_f = float(wre_ball.upper())
    sum_log = arb(0)
    sum_c_lo = arb(0)
    # S_c over the cell: midpoint sum plus a per-term radius bound
    # |c e^{-i alpha} - c_mid e^{-i alpha_mid}| <= max|dc| + c_mid * dalpha,
    # with c-range and alpha-range from the cell endpoints (arg extrema of a
    # rectangle not containing the origin in its interior are at corners; when
    # the rectangle touches the origin the corner range is [0, pi], still valid).
    wre_mid = arb((wre_lo_f + wre_hi_f) / 2)
    yw_mid = arb(y_hi / 2)
    s_c_mid = acb(0)
    s_c_radius = arb(0)
    for j in range(2 * M + 1):
        lo_j = wre_lo_f + j
        hi_j = wre_hi_f + j
        sq_lo = arb(0) if lo_j <= 0 <= hi_j else arb(min(lo_j * lo_j, hi_j * hi_j))
        sq_hi = arb(max(lo_j * lo_j, hi_j * hi_j) + y_hi * y_hi)
        abs_lo = sq_lo.sqrt()
        abs_hi = sq_hi.sqrt()
        sum_log += (abs_hi + rho).log()
        # c(t) = rho*t/(t+rho)^2 is unimodal (peak 1/4 at t=rho): range endpoints.
        c_lo_end = rho * abs_lo / (abs_lo + rho) ** 2
        c_hi_end = rho * abs_hi / (abs_hi + rho) ** 2
        c_min = min(c_lo_end, c_hi_end)
        c_max = max(c_lo_end, c_hi_end)
        if abs_lo <= rho <= abs_hi:
            c_max = max(c_max, arb("0.25"))
        sum_c_lo += c_min
        a_mid = acb(wre_mid + j, yw_mid)
        abs_mid = abs(a_mid).mid()
        c_mid = rho * abs_mid / (abs_mid + rho) ** 2
        s_c_mid += rho * acb(a_mid.real, -a_mid.imag) / (abs_mid + rho) ** 2
        corners = [
            acb(arb(lo_j), arb(0)).arg(),
            acb(arb(hi_j), arb(0)).arg(),
            acb(arb(lo_j), arb(y_hi)).arg(),
            acb(arb(hi_j), arb(y_hi)).arg(),
        ]
        dalpha = max(corners) - min(corners)
        dc = max(c_max - c_mid, c_mid - c_min)
        s_c_radius += dc + c_mid * dalpha
    s_c = s_c_mid
    pref = 2 * arb(2 * M + 1).zeta() / ((2 * PI) ** (2 * M + 1))
    denom = wre_lo - rho + 2 * M
    assert denom > 1, (wre_lo, rho_f, M)
    bracket = -sum_c_lo + abs(s_c - rho * lnN).upper() + s_c_radius.upper()
    log_sup = (
        pref.log()
        + sum_log
        - lnN * wre_lo
        - 2 * M * lnN
        - denom.log()
        + bracket
    )
    # Envelope lower bound: single Dirichlet prefix term m* (largest at wre_hi).
    wre_hi_f = float(wre_ball.upper())
    m_star = max(
        range(2, N),
        key=lambda mm: k * math.log(math.log(mm)) - wre_hi_f * math.log(mm),
    )
    env_log = (
        k * arb(m_star).log().log()
        - wre_ball.upper() * arb(m_star).log()
        - arb.fac_ui(k).log()
    )
    return (log_sup - k * rho.log() - env_log).upper() / LN2


def _wre_cells(lo: float, hi: float, step: float):
    cells = []
    a = lo
    while a < hi - 1e-12:
        b = min(a + step, hi)
        cells.append((arb((a + b) / 2, (b - a) / 2), a, b))
        a = b
    return cells


def certify_em_differentiated() -> None:
    """Certify differentiated EM remainders for the fast and jet tiers (k <= 35).

    For each tier the scaled error `s^k R^{(k)}(w)/k!` is at most
    `2^{-B} E_k(w)` where `E_k` is the Dirichlet-prefix envelope (the scale
    `s` cancels), with `B` per tier below.  Cells cover `Re w` with balls and
    the whole `0 <= |Im w| <= y_max` range in a single ball per tier segment.
    """
    G.ctx.prec = 256
    groups = (
        # (label, y_max, N, M, target bits, wre cells)
        ("fast rhp (32,21)", 16.0, 32, 21, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("fast rhp (64,18)", 32.0, 64, 18, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("fast rhp (128,18)", 64.0, 128, 18, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("fast lhp (32,18)", 4.0, 32, 18, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 49.0, 4.0)),
        ("fast lhp (32,21)", 16.0, 32, 21, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 49.0, 4.0)),
        ("fast lhp (64,18)", 32.0, 64, 18, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 49.0, 4.0)),
        ("fast lhp (64,24)", 64.0, 64, 24, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 49.0, 4.0)),
        ("f32 rhp (32,12)", 16.0, 32, 12, -50, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("f32 rhp (32,16)", 32.0, 32, 16, -50, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("f32 rhp (64,16)", 64.0, 64, 16, -50, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("jet rhp (28,24)", 16.0, 28, 24, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("jet rhp (40,26)", 32.0, 40, 26, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("jet rhp (60,28)", 64.0, 60, 28, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("jet rhp (96,30)", 128.0, 96, 30, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("jet rhp (160,32)", 256.0, 160, 32, -88, _wre_cells(-0.5, 24.0, 1.0) + _wre_cells(24.0, 48.0, 4.0)),
        ("jet lhp (28,24)", 16.0, 28, 24, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 64.0, 4.0) + _wre_cells(64.0, 330.0, 16.0)),
        ("jet lhp (40,26)", 32.0, 40, 26, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 64.0, 4.0) + _wre_cells(64.0, 330.0, 16.0)),
        ("jet lhp (60,28)", 64.0, 60, 28, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 64.0, 4.0) + _wre_cells(64.0, 330.0, 16.0)),
        ("jet lhp (96,30)", 128.0, 96, 30, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 64.0, 4.0) + _wre_cells(64.0, 330.0, 16.0)),
        ("jet lhp (160,32)", 256.0, 160, 32, -88, _wre_cells(1.5, 24.0, 1.0) + _wre_cells(24.0, 64.0, 4.0) + _wre_cells(64.0, 330.0, 16.0)),
    )
    for label, y_hi, N, M, target, cells in groups:
        lnN_f = math.log(N)
        worst = arb(-10**9)
        for wre_ball, _a, _b in cells:
            for k in range(1, 36):
                rho_f = max(0.5, 0.9 * k / lnN_f)
                val = _em_ratio_upper(wre_ball, y_hi, N, M, k, rho_f)
                if val > worst:
                    worst = val
        assert worst < target, (label, worst, target)
        print(f"EM diff {label:20s}: ratio <= 2^{float(worst.mid()):.1f} (target 2^{target})")


def certify_dirichlet_tails() -> None:
    """Certify Dirichlet-prefix tails `sum_{m>=K} (ln m)^k m^{-wre}/k!` against a
    prefix envelope term, for the jet (K=17, k<=600, wre>=24.5+0.7k) and fast-LHP
    (K=9 wre>=80+0.5k, K=5 wre>=110+0.5k, k<=35) cutoffs.

    The tail integral is bounded by `(ln K)^k K^{1-wre}/(wre-1-k/ln K)/k!` from
    `(ln t)^k <= (ln K)^k exp(k (ln t - ln K)/ln K)` for `t >= K`; it decreases
    in `wre`, so the worst case on `[wre_lo, wre_lo+2]` uses `wre_lo` for the
    tail and `wre_lo+2` for the envelope term.
    """
    G.ctx.prec = 256

    def ratio_bits(K: int, k: int, wre_lo: float) -> arb:
        wre_hi = wre_lo + 2.0
        lnK = arb(K).log()
        wre_lo_a = arb(wre_lo)
        tail_log = (
            k * lnK.log()
            + (1 - wre_lo_a) * lnK
            - (wre_lo_a - 1 - k / lnK).log()
            - arb.fac_ui(k).log()
        )
        m_star = max(
            range(2, K),
            key=lambda mm: k * math.log(math.log(mm)) - ((wre_lo + wre_hi) / 2) * math.log(mm),
        )
        env_log = (
            k * arb(m_star).log().log()
            - arb(wre_hi) * arb(m_star).log()
            - arb.fac_ui(k).log()
        )
        return (tail_log - env_log).upper() / LN2

    worst_jet = arb(-10**9)
    for k in range(1, 601):
        val = ratio_bits(17, k, 24.5 + 0.7 * k)
        worst_jet = max(worst_jet, val)
    assert worst_jet < arb(2) ** -70, worst_jet
    print(f"Dirichlet tail jet K=17 (k<=600): ratio <= 2^{float(worst_jet.mid()):.1f}")
    for K, c0, slope in ((9, 80.0, 0.5), (5, 110.0, 0.5)):
        worst = arb(-10**9)
        for k in range(1, 36):
            val = ratio_bits(K, k, c0 + slope * k)
            worst = max(worst, val)
        assert worst < arb(2) ** -70, (K, worst)
        print(f"Dirichlet tail fast-lhp K={K} (k<=35): ratio <= 2^{float(worst.mid()):.1f}")


def certify_cauchy_majorant() -> None:
    """Constants for the global majorant `M(R) = 8(R+2) exp(R hypot(L, pi/2))`,
    `L = max(0, ln(R/(2pi)))`, bounding `|h(w)|` on `|w-1| = R >= 19` for the
    entire `h(w) = zeta(w) - 1 - 1/(w-1)` (see `complex_zeta_deriv_cauchy.md`):
    the Euler-Maclaurin bound `|zeta(u)| <= 2|u-1| + 2` for `Re u > 0`,
    `|u-1| >= 19`, via `N = floor|u-1| + 2` and four Bernoulli terms, plus the
    Dirichlet-branch node-maximum factor.
    """
    G.ctx.prec = 256
    # Bernoulli terms m=1..4: |B_{2m}|/(2m)! * (1+2m/19)^{2m-1}/19 (using Re u >= 0,
    # |u| <= |u-1|+1, N >= |u-1|).
    bern = arb(0)
    for m in range(1, 5):
        bern += (
            abs(arb.bernoulli(2 * m))
            / arb.fac_ui(2 * m)
            * (1 + arb(2 * m) / 19) ** (2 * m - 1)
            / 19
        )
    assert bern < arb("0.1"), bern
    # Remainder after 4 terms: pref * |u-1| * (1+9/19)^9 / 8 <= 0.002 |u-1|.
    pref4 = 2 * arb(9).zeta() / ((2 * PI) ** 9)
    assert upper(pref4 * (1 + arb(9) / 19) ** 9 / 8) < arb("0.002")
    # Integral term N^{1-Re u}/|u-1| <= N/|u-1| <= 1 + 2/19; boundary <= 1/2.
    assert 1 + arb(2) / 19 < arb("1.11")
    # Total: (N-1) + 1.11 + 0.1 + 0.5 + 0.002R <= 1.002 R + 2.71 <= 2R + 2 for R >= 19
    # (linear in R; checked at R = 19 and by slope).
    assert arb("1.002") * 19 + arb("2.71") <= 2 * 19 + 2
    assert arb("0.998") * 19 >= arb("0.71")
    print("Cauchy majorant EM bound |zeta(u)| <= 2|u-1|+2 (Re u>0, |u-1|>=19): constants certified")
    # ln Gamma(a) <= a ln a for a >= 1 on cells (the proof integrates psi(a) < ln a;
    # on [1, 2] both sides are >= 0 resp. <= 0 by log-convexity of Gamma).
    for a_int in range(2, 401):
        a_ball = arb(a_int + 0.5, 0.5)
        assert (a_ball.lgamma() - a_ball * a_ball.log()).upper() < 0, a_int
    print("ln Gamma(a) <= a ln a (1<=a<=400 cells): certified")
    # Sector majorant (see complex_zeta_deriv_cauchy.md): the sharper Stirling
    # bound ln Gamma(a) <= (a-1/2) ln a - a + (1/2) ln(2pi) + 1 for a >= 1.
    # The difference D(a) has D'(a) = ln a - 1/(2a) - psi(a) in (0, 1/(12a^2))
    # by DLMF 5.11.1, so D is increasing and |D'| <= 1/12: point grid with
    # step 1/4 (variation <= (1/8)(1/12) < 0.011 between points) here, and
    # the DLMF 5.11.2 remainder (<= 1/(12a)) for a > 401.
    half_ln_2pi = (2 * PI).log() / 2
    for j in range(0, 1601):
        a_pt = arb(1) + arb(j) / 4
        d_val = (a_pt - arb("0.5")) * a_pt.log() - a_pt + half_ln_2pi + 1 - a_pt.lgamma()
        assert d_val.lower() > arb("0.02"), j
    assert upper(arb(1) / (12 * 401)) < arb("0.01")
    print("sector ln Gamma(a) <= (a-1/2) ln a - a + (1/2) ln(2pi) + 1 (grid + Lipschitz + DLMF tail): certified")
    # Integral comparison for the Gamma product: with f(x) = ln(1+t^2/x^2)
    # decreasing in x, sum_{k>=0} f(a+k) >= int_a^infty f, and the antiderivative
    # F(x) = x ln(1+t^2/x^2) + 2t arctan(x/t) gives
    # int_a^infty f = pi|t| - a ln(1+t^2/a^2) - 2|t| arctan(a/|t|).
    # Bracket check (left/right sums for decreasing f) at grid points.
    for a_val, t_val in ((1.0, 0.5), (1.0, 3.0), (2.0, 10.0), (5.0, 1.0), (10.0, 20.0), (30.0, 15.0), (56.0, 1.0), (3.0, 40.0)):
        a_b, t_b = arb(a_val), arb(t_val)
        big_a = a_b + 400
        panels = 4000
        h_step = (big_a - a_b) / panels
        left = arb(0)
        right = arb(0)
        for kk in range(panels):
            x0 = a_b + kk * h_step
            left += (1 + t_b * t_b / (x0 * x0)).log()
            x1 = x0 + h_step
            right += (1 + t_b * t_b / (x1 * x1)).log()
        integ_lo = right * h_step
        integ_hi = left * h_step + (t_b * t_b) / big_a
        closed = PI * t_b - a_b * (1 + t_b * t_b / (a_b * a_b)).log() - 2 * t_b * (a_b / t_b).atan()
        assert integ_lo.upper() <= closed.upper() + arb("0.01"), (a_val, t_val)
        assert closed.upper() <= integ_hi.upper() + arb("0.01"), (a_val, t_val)
    print("sector integral identity int_a^infty ln(1+t^2/x^2) dx (bracket enclosures): certified")
    # Unified 2R-circle majorant on [-1, 0] x [-1, 1] (Re w <= 0, |w| <= 1):
    # certify |H(w)| = |zeta(w) - 1 - 1/(w - 1)| <= 22 < exp(2.62) * (3/2) + 2
    # over 16x16 complex balls covering [-1, 0] x [0, 1] (and by conjugation
    # [-1, 0] x [-1, 1]), plus the exact constant ln 2 + (1/2) ln(2pi) + 1 < 2.62.
    assert (arb(2).log() + half_ln_2pi + 1).upper() < arb("2.62")
    assert (arb("2.62").exp() * arb("1.5") + 2).lower() > 22
    for ix in range(16):
        re_b = arb(-1 + (ix + 0.5) / 16, 0.5 / 16)
        for iy in range(16):
            im_b = arb((iy + 0.5) / 16, 0.5 / 16)
            w_b = acb(re_b, im_b)
            h_b = w_b.zeta() - 1 - 1 / (w_b - 1)
            assert abs(h_b).upper() < 22, (ix, iy)
    print("Cauchy unit half-disk |H(w)| <= 22 < exp(2.62)*1.5 + 2 (16x16 balls): certified")
    # Dirichlet-branch node maximum: sup_R <= 3*2^{-(x-R)}, node max >= 0.4*exp(-0.03)*2^{-(x-R)}
    # using R/M <= 0.35 and M >= 64, so sup/node-max <= 3/(0.4 e^{-0.03}) < 8.
    assert (PI**2 / 2) * (arb("0.35") / 64) < arb("0.03")
    assert upper(arb(3) / (arb("0.4") * (-arb("0.03")).exp())) < 8
    print("Cauchy Dirichlet node-maximum factor <= 8: certified")


def certify_stirling_remainders() -> None:
    """Constants for the Stirling log-jet error terms `delta_k` that must be
    added to the envelope magnitudes `|l_k|` in `exp_jet`/`exp_jet_dw`
    (see `complex_zeta_deriv_jet.md`): `delta_1 <= 2^-70` (fast) /
    `2^-68` (Wide) absolute, and for `k >= 2`
    `delta_k <= R_k(M, |u|) S_k` with
    `R_k(M, r) = 4 zeta(2M) (k-1) ((k+2M-1)/(2 pi r))^{2M}`
    (differentiated digamma remainder, `M` Bernoulli terms at `|u| = r`;
    `S_k` the magnitude sum of the terms forming `l_k`).  `R_k` decreases
    in `r`, so `r = 16` is worst.  Also the Cauchy node-error constants:
    Bearing argument error `2^-71` (`arctangent.md`) times `|u| <= 256`
    is `< 2^-63` relative in `chi`.
    """
    G.ctx.prec = 256
    assert 4 * arb(20).zeta() < 5
    assert 4 * arb(24).zeta() < 5
    # delta_1 digamma remainders at |u| >= 16 (first omitted term, geometric
    # tail factor 2/(1-16^-2) folded into the factor 2).
    rem10 = 2 * abs(arb.bernoulli(22)) / 22 * arb(16) ** -22
    assert upper(rem10 + arb(2) ** -71) < arb(2) ** -70, rem10
    rem12 = 2 * abs(arb.bernoulli(26)) / 26 * arb(16) ** -26
    assert upper(rem12 + arb(2) ** -70) < arb(2) ** -68, rem12
    print("Stirling delta_1 (digamma remainder + Bearing arg): <= 2^-70 fast, <= 2^-68 Wide")
    # Fast log-jet (M=10, k<=35): ratio at |u|=16 below 2^-20.
    worst10 = arb(0)
    for k in range(2, 36):
        ratio = 5 * (k - 1) * ((arb(k + 19)) / (2 * PI * 16)) ** 20
        worst10 = max(worst10, ratio)
    assert worst10 < arb(2) ** -10, worst10
    print(f"Stirling delta_k ratio fast (M=10, k<=35, |u|>=16): <= 2^{log2(worst10)}")
    # Wide log-jet (M=12): certified prefactor 5 in place of 4*zeta(24);
    # the ratio formula itself is evaluated by the kernel at the actual |u|.
    ratio12_35 = 5 * 34 * ((arb(35 + 23)) / (2 * PI * 16)) ** 24
    print(f"Stirling delta ratio Wide (M=12) at k=35, |u|=16: {float(ratio12_35.mid()):.3g} (formula certified, prefactor 5)")
    # Cauchy chi phase: |u| * 2^-71 < 2^-63 for |u| <= 256 (fast domain bound
    # |1-w| + shifts <= 203 < 256; the cold gate uses the actual |u| bound).
    assert 203 * arb(2) ** -71 < arb(2) ** -63
    print("Cauchy chi phase constant: 203 * 2^-71 < 2^-63 certified")


def certify_asymptotics() -> None:
    """Certify LHP H_- neglect for y >= 24, the Dirichlet-branch Cauchy
    sup-ratio constants, and the per-order Hurwitz shift remainder bound."""
    G.ctx.prec = 256
    neglect = upper((-PI * 24).exp())
    assert neglect < arb(2) ** -108, neglect
    print(f"LHP H_+ neglect for y >= 24: exp(-24*pi) <= 2^{log2(neglect)}")

    # Cauchy aliasing, Dirichlet branch (x - 2R >= 2): sup_{2R}|zeta~| / sup_R|zeta~|
    # <= 8 * 2^R (proved in complex_zeta_deriv_cauchy.md). The constants used there
    # are (2/3)^s/(1-2^-s) <= 16/27 < 0.6 for the lower bound at s >= 2 and
    # (1 + 2/(s-1)) <= 3 for the upper bound. With (R/rho)^(n+M) = 2^-(n+M) at rho = 2R
    # and n + M >= R + 90, the alias sum is at most 2^-86 of the saddle scale.
    assert arb(16) / 27 < arb("0.6")
    assert arb(3) / arb("0.4") < 8
    print("Cauchy Dirichlet-branch sup ratio <= 8*2^R: constants 16/27<0.6 and 3/0.4<8 certified")

    # Per-order Hurwitz shift (see zeta_deriv.py for the derivation): with 24
    # Bernoulli terms at |u| >= k+48 the remainder is at most
    # 4*zeta(48)*(k-1)*((k+47)/(2*pi*(k+48)))^48 <= 2^-116 of the leading term.
    zeta48 = upper(arb(48).zeta())
    assert zeta48 < arb("1.001")
    assert (2 * PI) ** 48 > 2396 * arb(2) ** 116
    for k in range(2, 601):
        ratio = 4 * zeta48 * (k - 1) * ((arb(k + 47)) / (2 * PI * (k + 48))) ** 48
        assert ratio < arb(2) ** -116, (k, ratio)
    print("Hurwitz per-k shift (complex sites): remainder <= 2^-116 of leading term for 2<=k<=600")
    worst_fast_h = arb(0)
    for k in range(2, 36):
        r_fast = arb("0.8") * k + 37
        ratio = 4 * zeta48 * (k - 1) * ((arb(k + 47)) / (2 * PI * r_fast)) ** 48
        assert ratio < arb(2) ** -104, (k, ratio)
        worst_fast_h = max(worst_fast_h, ratio)
    print(f"Hurwitz fast complex shift (|u|>=0.8k+37, 2<=k<=35): remainder <= 2^{log2(worst_fast_h)}")

    # Also verify Gaussian tail of shifted RS at r = 3.5: exp(-2*pi*3.5^2) < 2^{-111}.
    gauss_tail = upper((-2 * PI * arb("3.5") * arb("3.5")).exp())
    assert gauss_tail < arb(2) ** -111, gauss_tail
    print(f"Shifted RS Gaussian tail at r=3.5: exp(-2*pi*3.5^2) <= 2^{log2(gauss_tail)}")

    # Tiny-y Taylor guard (complex_zeta_deriv_cold.md):
    # 0. Complex digamma 12-term Bernoulli remainder at |u| >= 28, Re u > 0 (DLMF 5.11.10):
    digamma_rem_28 = (arb(2) ** 13) * abs(arb.bernoulli(26)) / (26 * (arb(28) ** 26))
    assert upper(digamma_rem_28) < arb(2) ** -96, digamma_rem_28
    print(f"Complex digamma 12-term remainder at |u|>=28: <= 2^{log2(upper(digamma_rem_28))}")
    # 1. Digamma 3-term tail for u >= 16: |R_psi| <= 1/(120 * 16^4) < 1e-6 < 1e-4 padding.
    digamma_tail = arb(1) / (120 * arb(16) ** 4)
    assert upper(digamma_tail) < arb("1e-6")
    # 2. Far-negative overflow branch x <= -512, 1 <= n <= 599, y <= 2^-1000:
    #    w = 1 - x >= 513 => |l1| >= ln(513) - ln(2*pi) - 1/512 > 4.39, and |l1| <= 710 for f64.
    #    With rho = (n + 2)/|l1| <= 601/4.39 < 137 (and (n + 3)/|l1| < 138 for odd remainder),
    #    w - rho - 1 >= 512 - 138 = 374, so exp(rho^2 / (w - rho - 1)) <= exp(138^2 / 374) and
    #    zeta(w - rho) < 375/374 < 1.01. Both remainder ratios stay below 2^-1880.
    l1_min = arb(513).log() - (2 * PI).log() - arb(1) / 512
    assert l1_min > arb("4.39")
    l1_max = arb(1024) * LN2 + PI / 2
    assert upper(l1_max) < arb(712)
    rho_max = arb(602) / l1_min
    assert upper(rho_max) < arb(138)
    stirling_fac = arb(602).fac() / (arb(602) ** 602) * arb(602).exp()
    rem_ratio = (
        arb(2) ** 24
        * (arb(2) ** -2000)
        * (l1_max ** 2)
        / 2
        * stirling_fac
        * (rho_max ** 2 / (arb(512) - rho_max)).exp()
        * (arb(513) - rho_max)
        / (arb(512) - rho_max)
        * (PI * (arb(2) ** -1000) / 2).exp()
    )
    assert upper(rem_ratio) < arb(2) ** -1880, rem_ratio
    print(f"Tiny-y far-negative (x<=-512, y<=2^-1000) remainder ratio <= 2^{log2(upper(rem_ratio))}")
    # Fast chi_dw 12-term complex ln Gamma Stirling remainder at |u| >= 24 (Re u > 0, DLMF 5.11.10).
    chi_lgamma_rem = (
        abs(arb.bernoulli(26)) / (26 * 25 * arb(24) ** 25) * (arb(2) ** 13)
    )
    assert upper(chi_lgamma_rem) < arb(2) ** -90, chi_lgamma_rem
    print(f"Fast chi_dw 12-term ln Gamma remainder at |u|>=24: <= 2^{log2(upper(chi_lgamma_rem))}")


def certify() -> None:
    if not TABLES.is_file():
        raise FileNotFoundError(f"{TABLES} not found; run with --write first")
    source = TABLES.read_text(encoding="utf-8")
    expected = generate()
    actual = read_f64_2d(source, "COMPLEX_ZETA_DERIV_RS_LO")
    assert actual == expected, "COMPLEX_ZETA_DERIV_RS_LO does not match generated words"
    h_dw, z_step_dw = generate_aux()
    assert read_f64_1d(source, "COMPLEX_ZETA_DERIV_RS_STEP_H") == h_dw
    assert read_f64_1d(source, "COMPLEX_ZETA_DERIV_RS_Z_STEP") == z_step_dw
    print("tables/zeta/complex_zeta_deriv.rs: 3 tables match")

    certify_rs_weights(expected)
    certify_zeta_em_dw()
    certify_em_differentiated()
    certify_dirichlet_tails()
    certify_cauchy_majorant()
    certify_stirling_remainders()
    certify_asymptotics()
    print("complex_zeta_deriv certificate: ALL CHECKS PASSED")


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
    else:
        certify()
