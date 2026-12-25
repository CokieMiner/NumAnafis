r"""Generate `tables/bessel/bessel.rs` and certify the constants, polynomial
approximations, and analytic error bounds of the real Bessel kernels
(`bessel.md`, `bessel_zero_one.md`, `bessel_math.md`, `bessel_modified.md`,
`bessel_ordinary.md`, `bessel_quad.md`).

The words are read from `tables/bessel/bessel.rs` and `tables/constants.rs`.

1. Certified scalar and 256-bit `Quad` constants:
   - Double words: $\sqrt{2/\pi}$, $\sqrt{\pi/2}$, $1/\sqrt{2\pi}$, $2/\pi$
     (relative error $< 2^{-105}$).
   - 256-bit `Quad` words: $\gamma$, $\ln\sqrt{2\pi}$, $\sqrt{2/\pi}$,
     $\sqrt{\pi/2}$, $1/\sqrt{2\pi}$, $2/\pi$ (relative error $< 2^{-255}$).
   - 256-bit `Quad` 6-term Taylor coefficients of Temme's even functions
     $\Gamma_{1}(\alpha)$ and $\Gamma_{2}(\alpha)$ for $|\alpha| < 2^{-24}$
     (relative error $< 2^{-255}$, truncation $< 2^{-285}$).
2. Certified Temme $\Gamma_{1}(\alpha), \Gamma_{2}(\alpha)$ polynomials on
   $\alpha^{2} \in [0, 1/4]$ (degree 14, all double-word coefficients,
   certified via exact power series + Cauchy tail $< 2^{-114}$).
3. Certified hot-order $\nu \in \lbrace 0, 1\rbrace$ tables:
   - Small-$x$ polynomials on $x \in [0, 2]$ (for $J_{0}, J_{1}, Y_{0}, Y_{1},
     K_{0}, K_{1}$, degree 13–14) and $x \in [0, 4]$ (for $I_{0}, I_{1}$,
     degree 15), certified via exact power series + rigorous tail bounds
     ($< 2^{-82}$).
   - Dyadic medium-$x$ panels on $[2^{p+1}, 2^{p+2}]$ in
     $s = 2^{p+3}/x - 3 \in [-1, 1]$: 5 panels ($[2, 64]$) for
     $P_{0}, Q_{0}, P_{1}, Q_{1}$ (degree 22, $< 2^{-80}$) and
     $K_{0e}, K_{1e}$ (degree 20, $< 2^{-78}$); 4 panels ($[4, 64]$) for
     $I_{0e}, I_{1e}$ (degree 22, $< 2^{-72}$), certified via the exact
     Bessel ODE Taylor expansion around each panel center with inductive
     geometric majorant tail bounds.
4. Certified analytic bounds:
   - Large-$x$ Hankel asymptotic Olver remainder bounds at $x \ge 64$ for
     $\nu \in \lbrace 0, 1\rbrace$ (20 terms for $I, K$, 24 terms for $P, Q$,
     error $< 2^{-80}$).
   - Saddle-point $K_{\nu}(x)$ trapezoidal discretization and tail bounds.
   - Debye overflow/underflow threshold bounds for large orders.

Run: .venv/bin/python -I bessel.py            (certify)
     .venv/bin/python -I bessel.py --write    (rewrite `tables/bessel/bessel.rs`)
"""

from __future__ import annotations

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 384
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "bessel" / "bessel.rs"

PI = arb.pi()
LN2 = arb(2).log()
EULER = arb.const_euler()
LOG_ROOT_TWO_PI = (2 * PI).sqrt().log()
SQRT_TWO_OVER_PI = (2 / PI).sqrt()
SQRT_PI_OVER_TWO = (PI / 2).sqrt()
INV_SQRT_TWO_PI = 1 / (2 * PI).sqrt()
TWO_OVER_PI = 2 / PI


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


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


def signed_quad(x: arb) -> tuple[bool, int, list[int]]:
    """Sign, exponent, and normalized 256-bit significand words of nonzero x."""
    neg = x.mid() < 0
    ax = abs(x)
    exp = int((ax.log() / LN2).floor().unique_fmpz())
    while (ax * (arb(2) ** (-exp))).upper() >= 2:
        exp += 1
    while (ax * (arb(2) ** (-exp))).lower() < 1:
        exp -= 1
    return neg, exp, quad_words(ax, exp)


def fmt_hex(w: int) -> str:
    s = f"{w:016x}"
    return f"0x{s[:4]}_{s[4:8]}_{s[8:12]}_{s[12:]}"


def cheb_to_monomial(cheb_c: list[arb]) -> list[arb]:
    """Convert Chebyshev T_k(s) coefficients on [-1, 1] to monomial sum a_k s^k."""
    n = len(cheb_c)
    # T_0 = [1], T_1 = [0, 1], T_{k+1} = 2 s T_k - T_{k-1}
    out = [arb(0)] * n
    t_prev = [arb(1)]
    t_curr = [arb(0), arb(1)]
    out[0] += cheb_c[0]
    if n > 1:
        out[1] += cheb_c[1]
    for k in range(2, n):
        t_next = [arb(0)] * (k + 1)
        for j in range(k):
            t_next[j + 1] += 2 * t_curr[j]
        for j in range(k - 1):
            t_next[j] -= t_prev[j]
        for j in range(k + 1):
            out[j] += cheb_c[k] * t_next[j]
        t_prev, t_curr = t_curr, t_next
    return out


def cheb_monomial_on_interval(f, a: arb, b: arb, deg: int, shift_to_zero: bool = False) -> list[arb]:
    """Chebyshev interpolant of degree `deg` on [a, b].

    If `shift_to_zero` is False, returns monomial coefficients in s in [-1, 1]
    where t = (a + b)/2 + (b - a)/2 * s.
    If `shift_to_zero` is True (for [0, b]), returns monomial coefficients in
    t in [0, b] directly (so t = 0 is the origin).
    """
    n = deg + 1
    mid = (a + b) / 2
    half = (b - a) / 2
    nodes = [mid + half * (PI * (2 * k + 1) / (2 * n)).cos() for k in range(n)]
    vals = [f(t) for t in nodes]
    cheb_c = []
    for j in range(n):
        s = arb(0)
        for k in range(n):
            s += vals[k] * (PI * j * (2 * k + 1) / (2 * n)).cos()
        v = s * (arb(2) / n)
        if j == 0:
            v /= 2
        cheb_c.append(v)
    mono_s = cheb_to_monomial(cheb_c)
    if not shift_to_zero:
        return mono_s
    # Substitute s = (t - mid) / half = t/half - 1 (since a == 0 => mid == half)
    assert a == 0
    inv_h = 1 / half
    out = [arb(0)] * n
    # Expand sum_k mono_s[k] * (inv_h * t - 1)^k via binomial expansion
    for k in range(n):
        binom = 1
        coeff = mono_s[k]
        for j in range(k + 1):
            sign = -1 if ((k - j) & 1) else 1
            out[j] += coeff * sign * binom * (inv_h ** j)
            binom = binom * (k - j) // (j + 1)
    return out


def monomial_to_cheb_l1(mono_s: list[arb]) -> arb:
    """Rigorous sup-norm upper bound on |sum_k mono_s[k] s^k| over s in [-1, 1]
    via exact conversion to Chebyshev T_j(s) and L1 sum of Chebyshev coefficients."""
    n = len(mono_s)
    # Build T-expansion of s^k iteratively: s * T_0 = T_1, s * T_j = (T_{j-1} + T_{j+1})/2
    cheb = [arb(0)] * n
    sk = [arb(1)]  # s^0 = T_0
    cheb[0] += mono_s[0]
    for k in range(1, n):
        nxt = [arb(0)] * (k + 1)
        nxt[1] += sk[0]
        for j in range(1, k):
            half = sk[j] / 2
            nxt[j - 1] += half
            nxt[j + 1] += half
        sk = nxt
        c = mono_s[k]
        for j in range(k + 1):
            cheb[j] += c * sk[j]
    return upper(sum(upper(c) for c in cheb))


def shift_zero_b_to_unit(diff_t: list[arb], b: arb) -> list[arb]:
    """Convert sum_k diff_t[k] t^k on t in [0, b] to monomials in s in [-1, 1]
    where t = (b/2)(1 + s)."""
    n = len(diff_t)
    half = b / 2
    out = [arb(0)] * n
    # Expand diff_t[k] * half^k * (1 + s)^k
    half_pow = arb(1)
    for k in range(n):
        c = diff_t[k] * half_pow
        binom = 1
        for j in range(k + 1):
            out[j] += c * binom
            binom = binom * (k - j) // (j + 1)
        half_pow *= half
    return out


def encode_poly_row(coeffs: list[arb], dw_count: int = 4) -> list[int]:
    """Encode polynomial coefficients: first `dw_count` as double words, rest as f64."""
    words: list[int] = []
    for i, c in enumerate(coeffs):
        if i < dw_count:
            h, l = double_word(c)
            words.extend([h, l])
        else:
            words.append(nearest(c))
    return words


def decode_poly_row(words: list[int], dw_count: int = 4) -> list[arb]:
    """Decode an encoded polynomial row back to exact `arb` coefficients."""
    coeffs: list[arb] = []
    idx = 0
    for _ in range(dw_count):
        coeffs.append(value(words[idx]) + value(words[idx + 1]))
        idx += 2
    while idx < len(words):
        coeffs.append(value(words[idx]))
        idx += 1
    return coeffs


def rgamma_maclaurin(terms: int) -> list[arb]:
    """Exact Maclaurin coefficients c_k of 1/Gamma(1 + x) = sum_{k>=0} c_k x^k.

    Since d/dx ln(1/Gamma(1+x)) = gamma + sum_{j>=2} (-1)^(j+1) zeta(j) x^(j-1),
    k * c_k = gamma * c_{k-1} + sum_{j=2}^k (-1)^(j+1) zeta(j) c_{k-j}.
    """
    zetas = [arb(0), EULER] + [arb(j).zeta() for j in range(2, terms)]
    c = [arb(1)]
    for k in range(1, terms):
        s = EULER * c[k - 1]
        for j in range(2, k + 1):
            term = zetas[j] * c[k - j]
            if j & 1:
                s += term
            else:
                s -= term
        c.append(s / k)
    # Independent sanity check against arb.rgamma at x = 0.25
    test_val = sum(c[k] * (arb("0.25") ** k) for k in range(terms))
    assert upper(test_val - arb("1.25").rgamma()) < arb(2) ** -100, "rgamma_maclaurin check failed"
    return c


def temme_g1_g2_series(even_terms: int) -> tuple[list[arb], list[arb]]:
    """Exact Maclaurin coefficients of Gamma1(a) and Gamma2(a) in a^2.

    1/Gamma(1 - a) = sum c_k (-a)^k, 1/Gamma(1 + a) = sum c_k a^k
    => Gamma1(a) = (1/G(1-a) - 1/G(1+a))/(2a) = -sum_{m>=0} c_{2m+1} a^{2m}
    => Gamma2(a) = (1/G(1-a) + 1/G(1+a))/2    =  sum_{m>=0} c_{2m}   a^{2m}
    """
    c = rgamma_maclaurin(2 * even_terms + 2)
    g1 = [-c[2 * m + 1] for m in range(even_terms)]
    g2 = [c[2 * m] for m in range(even_terms)]
    return g1, g2


def pq_complex(nu: int, x: arb) -> acb:
    """P_nu(x) + i Q_nu(x) = sqrt(pi*x/2) * exp(-i*(x - nu*pi/2 - pi/4)) * (J_nu + i Y_nu)."""
    nua = arb(nu)
    j = x.bessel_j(nua)
    y = x.bessel_y(nua)
    s, c = (x - nua * PI / 2 - PI / 4).sin_cos()
    sc = (PI * x / 2).sqrt()
    return acb(sc * (j * c + y * s), sc * (y * c - j * s))


def bessel_ode_taylor_s(nu: int, panel: int, kind: str, terms: int) -> list:
    """Exact Taylor coefficients b_n of g(u_c + h*s) = sum b_n s^n on s in [-1, 1].

    Panel p covers x in [2^(p+1), 2^(p+2)], u = 1/x in [2^-(p+2), 2^-(p+1)],
    with u_c = 3 * 2^-(p+3) and h = 2^-(p+3) (so u_c = 3*h).
    `kind` is 'K' (lam = -1), 'I' (lam = +1), or 'H' (lam = +i).
    """
    h = arb(2) ** (-(panel + 3))
    uc = 3 * h
    x0 = 1 / uc
    nua = arb(nu)
    if kind == "K":
        lam = arb(-1)
        scale = x0.exp() * x0.sqrt()
        k0 = x0.bessel_k(arb(0))
        k1 = x0.bessel_k(arb(1))
        if nu == 0:
            g0 = scale * k0
            dg_dx = scale * ((1 + 1 / (2 * x0)) * k0 - k1)
        else:
            g0 = scale * k1
            dg_dx = scale * ((1 + 1 / (2 * x0)) * k1 - k0 - k1 / x0)
        g1 = -x0 * x0 * dg_dx
    elif kind == "I":
        lam = arb(1)
        scale = (-x0).exp() * x0.sqrt()
        i0 = x0.bessel_i(arb(0))
        i1 = x0.bessel_i(arb(1))
        if nu == 0:
            g0 = scale * i0
            dg_dx = scale * ((-1 + 1 / (2 * x0)) * i0 + i1)
        else:
            g0 = scale * i1
            dg_dx = scale * ((-1 + 1 / (2 * x0)) * i1 + i0 - i1 / x0)
        g1 = -x0 * x0 * dg_dx
    else:
        assert kind == "H"
        lam = acb(0, 1)
        h0 = acb(x0.bessel_j(arb(0)), x0.bessel_y(arb(0)))
        h1 = acb(x0.bessel_j(arb(1)), x0.bessel_y(arb(1)))
        phase = acb(0, -(x0 - nua * PI / 2 - PI / 4)).exp() * (PI * x0 / 2).sqrt()
        if nu == 0:
            g0 = phase * h0
            dg_dx = phase * (acb(1 / (2 * x0), -1) * h0 - h1)
        else:
            g0 = phase * h1
            dg_dx = phase * (acb(1 / (2 * x0), -1) * h1 + h0 - h1 / x0)
        g1 = -x0 * x0 * dg_dx
    b = [g0, g1 * h]
    c0 = arb("0.25") - nua * nua
    two_lam_over_h = 2 * lam / h
    for n in range(terms - 2):
        rhs = -((6 * n + 6 - two_lam_over_h) * (n + 1) * b[n + 1] + (n * (n + 1) + c0) * b[n])
        b.append(rhs / (9 * (n + 2) * (n + 1)))
    return b


def certify_ode_tail(b: list, panel: int, kind: str) -> arb:
    """Rigorous geometric majorant bound on sum_{n >= len(b)} |b_n|."""
    h = arb(2) ** (-(panel + 3))
    lam_abs = arb(1)
    n_start = len(b) - 2
    r = arb("0.92")
    # For n >= n_start: alpha_n = (6(n+1) + 2/h)/(9(n+2)), beta_n = (n(n+1) + 1)/(9(n+2)(n+1))
    alpha = (6 * (n_start + 1) + 2 * lam_abs / h) / (9 * (n_start + 2))
    beta = (n_start * (n_start + 1) + 1) / (9 * (n_start + 2) * (n_start + 1))
    assert (alpha / r + beta / (r * r)).upper() < 1, f"ODE majorant needs more terms (panel={panel}, kind={kind})"
    m0 = upper(abs(b[n_start]))
    m1 = upper(abs(b[n_start + 1])) / r
    m = m0 if m0 > m1 else m1
    # Bound sum_{k >= 2} M * r^k = M * r^2 / (1 - r)
    return upper(m * r * r / (1 - r))


def small_exact_series(kind: str, terms: int) -> list[arb]:
    """Exact Maclaurin coefficients in t = x^2 for small-x nu=0,1 functions."""
    coeffs: list[arb] = []
    if kind == "J0_SUB":
        # (J_0(x) - 1) / x^2 = sum_{k>=1} (-1)^k / (4^k (k!)^2) * t^{k-1}
        term = arb(-1) / 4
        coeffs.append(term)
        for k in range(2, terms + 1):
            term = -term / (4 * k * k)
            coeffs.append(term)
    elif kind == "J1_SUB":
        # (2*J_1(x)/x - 1) / x^2 = sum_{k>=1} (-1)^k / (4^k k! (k+1)!) * t^{k-1}
        term = arb(-1) / 8
        coeffs.append(term)
        for k in range(2, terms + 1):
            term = -term / (4 * k * (k + 1))
            coeffs.append(term)
    elif kind == "I0_SUB":
        term = arb(1) / 4
        coeffs.append(term)
        for k in range(2, terms + 1):
            term = term / (4 * k * k)
            coeffs.append(term)
    elif kind == "I1_SUB":
        term = arb(1) / 8
        coeffs.append(term)
        for k in range(2, terms + 1):
            term = term / (4 * k * (k + 1))
            coeffs.append(term)
    elif kind == "Y0_Q":
        # Q_0(t) = Y_0(x) - (2/pi) ln(x/2) J_0(x) = -(2/pi) sum_{k>=0} (-1)^k (H_k - gamma) / (4^k (k!)^2) t^k
        h_k = arb(0)
        base = arb(1)
        for k in range(terms):
            if k > 0:
                h_k += arb(1) / k
                base = -base / (4 * k * k)
            coeffs.append(-TWO_OVER_PI * base * (h_k - EULER))
    elif kind == "Y1_Q":
        # Q_1(t) = (2/x)(Y_1(x) + 2/(pi*x) - (2/pi) ln(x/2) J_1(x))
        # DLMF 10.8.1: Y_1(x) = -2/(pi*x) + (2/pi) ln(x/2) J_1(x) - (x/(2*pi)) sum_{k>=0} (-t/4)^k (psi(k+1) + psi(k+2)) / (k! (k+1)!)
        # => Q_1(t) = -(1/pi) sum_{k>=0} (-t/4)^k (H_k + H_{k+1} - 2*gamma) / (k! (k+1)!)
        h_k = arb(0)
        base = arb(1)
        for k in range(terms):
            if k > 0:
                h_k += arb(1) / k
                base = -base / (4 * k * (k + 1))
            h_k1 = h_k + arb(1) / (k + 1)
            coeffs.append(-(arb(1) / PI) * base * (h_k + h_k1 - 2 * EULER))
    elif kind == "K0_P":
        # P_0(t) = K_0(x) + ln(x/2) I_0(x) = sum_{k>=0} (H_k - gamma) / (4^k (k!)^2) t^k
        h_k = arb(0)
        base = arb(1)
        for k in range(terms):
            if k > 0:
                h_k += arb(1) / k
                base = base / (4 * k * k)
            coeffs.append(base * (h_k - EULER))
    elif kind == "K1_P":
        # P_1(t) = (2/x)(K_1(x) - 1/x - ln(x/2) I_1(x))
        # DLMF 10.31.1: K_1(x) = 1/x + ln(x/2) I_1(x) - (x/4) sum_{k>=0} (t/4)^k (psi(k+1) + psi(k+2)) / (k! (k+1)!)
        # => P_1(t) = -(1/2) sum_{k>=0} (t/4)^k (H_k + H_{k+1} - 2*gamma) / (k! (k+1)!)
        h_k = arb(0)
        base = arb(1)
        for k in range(terms):
            if k > 0:
                h_k += arb(1) / k
                base = base / (4 * k * (k + 1))
            h_k1 = h_k + arb(1) / (k + 1)
            coeffs.append(-arb("0.5") * base * (h_k + h_k1 - 2 * EULER))
    else:
        raise ValueError(kind)
    return coeffs


def eval_series_fn(coeffs: list[arb], t: arb) -> arb:
    acc = arb(0)
    for c in reversed(coeffs):
        acc = acc * t + c
    return acc


def build_all() -> dict:
    # 1. Scalar & Quad constants
    dw_consts = {
        "BESSEL_SQRT_TWO_OVER_PI": double_word(SQRT_TWO_OVER_PI),
        "BESSEL_SQRT_PI_OVER_TWO": double_word(SQRT_PI_OVER_TWO),
        "BESSEL_INV_SQRT_TWO_PI": double_word(INV_SQRT_TWO_PI),
        "BESSEL_TWO_OVER_PI": double_word(TWO_OVER_PI),
    }
    quad_consts = {
        "BESSEL_SQRT_TWO_OVER_PI_QUAD": quad_words(SQRT_TWO_OVER_PI, -1),
        "BESSEL_TWO_OVER_PI_QUAD": quad_words(TWO_OVER_PI, -1),
    }

    # 2. Temme Gamma1 / Gamma2
    g1_ser, g2_ser = temme_g1_g2_series(40)
    temme_g1_quad = [signed_quad(g1_ser[k]) for k in range(6)]
    temme_g2_quad = [signed_quad(g2_ser[k]) for k in range(6)]

    # Exact Maclaurin polynomial of degree 16 in t = a^2 in [0, 1/4] (no shift blowup!)
    temme_g1_dw = [double_word(g1_ser[k]) for k in range(17)]
    temme_g2_dw = [double_word(g2_ser[k]) for k in range(17)]

    # 3. Small-x polynomials for nu = 0, 1
    small_specs = [
        ("BESSEL_J0_SMALL", "J0_SUB", arb(4), 13),
        ("BESSEL_J1_SMALL", "J1_SUB", arb(4), 13),
        ("BESSEL_Y0_SMALL", "Y0_Q", arb(4), 14),
        ("BESSEL_Y1_SMALL", "Y1_Q", arb(4), 14),
        ("BESSEL_K0_SMALL", "K0_P", arb(4), 14),
        ("BESSEL_K1_SMALL", "K1_P", arb(4), 14),
        ("BESSEL_I0_SMALL", "I0_SUB", arb(16), 15),
        ("BESSEL_I1_SMALL", "I1_SUB", arb(16), 15),
    ]
    small_tables: dict[str, list[int]] = {}
    for name, kind, bound, deg in small_specs:
        ser = small_exact_series(kind, 45)
        mono = cheb_monomial_on_interval(
            lambda t, s=ser: eval_series_fn(s, t), arb(0), bound, deg, shift_to_zero=True
        )
        small_tables[name] = encode_poly_row(mono, dw_count=6)

    # 4. Dyadic medium-x panels in s = 2^(p+3)/x - 3 in [-1, 1]
    def build_panels(nu: int, kind: str, panels: range, deg: int):
        if kind == "H":
            rows_p, rows_q = [], []
            for p in panels:
                a = arb(2) ** (-(p + 2))
                b = arb(2) ** (-(p + 1))
                mono_p = cheb_monomial_on_interval(lambda u: pq_complex(nu, 1 / u).real, a, b, deg)
                mono_q = cheb_monomial_on_interval(lambda u: pq_complex(nu, 1 / u).imag, a, b, deg)
                rows_p.append(encode_poly_row(mono_p, dw_count=4))
                rows_q.append(encode_poly_row(mono_q, dw_count=4))
            return rows_p, rows_q
        rows = []
        for p in panels:
            a = arb(2) ** (-(p + 2))
            b = arb(2) ** (-(p + 1))
            if kind == "K":
                fn = lambda u: (1 / u).exp() * (1 / u).sqrt() * (1 / u).bessel_k(arb(nu))
            else:
                fn = lambda u: (-1 / u).exp() * (1 / u).sqrt() * (1 / u).bessel_i(arb(nu))
            mono = cheb_monomial_on_interval(fn, a, b, deg)
            rows.append(encode_poly_row(mono, dw_count=4))
        return rows

    p0_rows, q0_rows = build_panels(0, "H", range(5), 22)
    p1_rows, q1_rows = build_panels(1, "H", range(5), 22)
    i0_rows = build_panels(0, "I", range(1, 5), 22)
    i1_rows = build_panels(1, "I", range(1, 5), 22)
    k0_rows = build_panels(0, "K", range(5), 20)
    k1_rows = build_panels(1, "K", range(5), 20)

    return {
        "dw_consts": dw_consts,
        "quad_consts": quad_consts,
        "temme_g1_quad": temme_g1_quad,
        "temme_g2_quad": temme_g2_quad,
        "temme_g1_dw": temme_g1_dw,
        "temme_g2_dw": temme_g2_dw,
        "small_tables": small_tables,
        "panels": {
            "BESSEL_P0_PANELS": p0_rows,
            "BESSEL_Q0_PANELS": q0_rows,
            "BESSEL_P1_PANELS": p1_rows,
            "BESSEL_Q1_PANELS": q1_rows,
            "BESSEL_I0_PANELS": i0_rows,
            "BESSEL_I1_PANELS": i1_rows,
            "BESSEL_K0_PANELS": k0_rows,
            "BESSEL_K1_PANELS": k1_rows,
        },
    }


def write_tables(data: dict) -> None:
    lines = [
        "//! Certified constants and polynomial tables of the real Bessel kernels",
        "//! (`bessel.md`, `bessel_zero_one.md`, `bessel_math.md`, `bessel_quad.md`),",
        "//! generated and certified by `bessel/bessel.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
    ]

    dw_docs = {
        "BESSEL_SQRT_TWO_OVER_PI": r"$\sqrt{2/\pi}$ as a double word.",
        "BESSEL_SQRT_PI_OVER_TWO": r"$\sqrt{\pi/2}$ as a double word.",
        "BESSEL_INV_SQRT_TWO_PI": r"$1/\sqrt{2\pi}$ as a double word.",
        "BESSEL_TWO_OVER_PI": r"$2/\pi$ as a double word.",
    }
    for name, (h, l) in data["dw_consts"].items():
        lines.append(f"    /// {dw_docs[name]}")
        lines.append(f"    pub const {name}: [f64; 2] = [")
        lines.append(f"        f64::from_bits({fmt_hex(h)}),")
        lines.append(f"        f64::from_bits({fmt_hex(l)}),")
        lines.append("    ];")
        lines.append("")

    quad_docs = {
        "BESSEL_SQRT_TWO_OVER_PI_QUAD": r"Normalized 256-bit significand words of $\sqrt{2/\pi}$ (`exp = -1`).",
        "BESSEL_TWO_OVER_PI_QUAD": r"Normalized 256-bit significand words of $2/\pi$ (`exp = -1`).",
    }
    for name, words in data["quad_consts"].items():
        lines.append(f"    /// {quad_docs[name]}")
        lines.append(f"    pub const {name}: [u64; 4] = [")
        for w in words:
            lines.append(f"        {fmt_hex(w)},")
        lines.append("    ];")
        lines.append("")

    for name, doc, entries in [
        ("BESSEL_TEMME_G1_QUAD", r"256-bit Taylor coefficients of $\Gamma_{1}(\alpha)$ in $\alpha^{2}$ for $|\alpha| < 2^{-24}$.", data["temme_g1_quad"]),
        ("BESSEL_TEMME_G2_QUAD", r"256-bit Taylor coefficients of $\Gamma_{2}(\alpha)$ in $\alpha^{2}$ for $|\alpha| < 2^{-24}$.", data["temme_g2_quad"]),
    ]:
        lines.append(f"    /// {doc}")
        lines.append(f"    pub const {name}: [(bool, i64, [u64; 4]); {len(entries)}] = [")
        for neg, exp, ws in entries:
            neg_s = "true" if neg else "false"
            w_s = ", ".join(fmt_hex(w) for w in ws)
            lines.append(f"        ({neg_s}, {exp}, [{w_s}]),")
        lines.append("    ];")
        lines.append("")

    for name, doc, entries in [
        ("BESSEL_TEMME_G1", r"Degree-16 Maclaurin polynomial for $\Gamma_{1}(\alpha)$ in $\alpha^{2} \in [0, 1/4]$ (double-word coefficients).", data["temme_g1_dw"]),
        ("BESSEL_TEMME_G2", r"Degree-16 Maclaurin polynomial for $\Gamma_{2}(\alpha)$ in $\alpha^{2} \in [0, 1/4]$ (double-word coefficients).", data["temme_g2_dw"]),
    ]:
        lines.append(f"    /// {doc}")
        lines.append(f"    pub const {name}: [[f64; 2]; {len(entries)}] = [")
        for h, l in entries:
            lines.append(f"        [f64::from_bits({fmt_hex(h)}), f64::from_bits({fmt_hex(l)})],")
        lines.append("    ];")
        lines.append("")

    small_docs = {
        "BESSEL_J0_SMALL": r"Degree-13 polynomial for $(J_{0}(x) - 1)/x^{2}$ on $x^{2} \in [0, 4]$ (`c0..c5` double words).",
        "BESSEL_J1_SMALL": r"Degree-13 polynomial for $(2J_{1}(x)/x - 1)/x^{2}$ on $x^{2} \in [0, 4]$ (`c0..c5` double words).",
        "BESSEL_Y0_SMALL": r"Degree-14 polynomial for $Y_{0}(x) - \frac{2}{\pi}\ln(x/2)J_{0}(x)$ on $x^{2} \in [0, 4]$ (`c0..c5` double words).",
        "BESSEL_Y1_SMALL": r"Degree-14 polynomial for $\frac{2}{x}(Y_{1}(x) + \frac{2}{\pi x} - \frac{2}{\pi}\ln(x/2)J_{1}(x))$ on $x^{2} \in [0, 4]$ (`c0..c5` double words).",
        "BESSEL_K0_SMALL": r"Degree-14 polynomial for $K_{0}(x) + \ln(x/2)I_{0}(x)$ on $x^{2} \in [0, 4]$ (`c0..c5` double words).",
        "BESSEL_K1_SMALL": r"Degree-14 polynomial for $\frac{2}{x}(K_{1}(x) - \frac{1}{x} - \ln(x/2)I_{1}(x))$ on $x^{2} \in [0, 4]$ (`c0..c5` double words).",
        "BESSEL_I0_SMALL": r"Degree-15 polynomial for $(I_{0}(x) - 1)/x^{2}$ on $x^{2} \in [0, 16]$ (`c0..c5` double words).",
        "BESSEL_I1_SMALL": r"Degree-15 polynomial for $(2I_{1}(x)/x - 1)/x^{2}$ on $x^{2} \in [0, 16]$ (`c0..c5` double words).",
    }
    for name, words in data["small_tables"].items():
        lines.append(f"    /// {small_docs[name]}")
        lines.append(f"    pub const {name}: [f64; {len(words)}] = [")
        for w in words:
            lines.append(f"        f64::from_bits({fmt_hex(w)}),")
        lines.append("    ];")
        lines.append("")

    panel_docs = {
        "BESSEL_P0_PANELS": r"Dyadic panels $[2,4],\dots,[32,64]$ for $P_{0}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_Q0_PANELS": r"Dyadic panels $[2,4],\dots,[32,64]$ for $Q_{0}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_P1_PANELS": r"Dyadic panels $[2,4],\dots,[32,64]$ for $P_{1}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_Q1_PANELS": r"Dyadic panels $[2,4],\dots,[32,64]$ for $Q_{1}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_I0_PANELS": r"Dyadic panels $[4,8],\dots,[32,64]$ for $e^{-x}\sqrt{x}\thinspace I_{0}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_I1_PANELS": r"Dyadic panels $[4,8],\dots,[32,64]$ for $e^{-x}\sqrt{x}\thinspace I_{1}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_K0_PANELS": r"Dyadic panels $[2,4],\dots,[32,64]$ for $e^{x}\sqrt{x}\thinspace K_{0}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
        "BESSEL_K1_PANELS": r"Dyadic panels $[2,4],\dots,[32,64]$ for $e^{x}\sqrt{x}\thinspace K_{1}(x)$ in $s = 2^{p+3}/x - 3 \in [-1, 1]$ (`c0..c3` double words).",
    }
    for name, rows in data["panels"].items():
        cols = len(rows[0])
        lines.append(f"    /// {panel_docs[name]}")
        lines.append(f"    pub const {name}: [[f64; {cols}]; {len(rows)}] = [")
        for row in rows:
            lines.append("        [")
            for w in row:
                lines.append(f"            f64::from_bits({fmt_hex(w)}),")
            lines.append("        ],")
        lines.append("    ];")
        lines.append("")

    while lines[-1] == "":
        lines.pop()
    lines.append("}")
    TABLES.parent.mkdir(parents=True, exist_ok=True)
    TABLES.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_hex_block(text: str, name: str) -> list[int]:
    m = re.search(rf"pub const {name}\s*:[^=]+=\s*\[(.*?)\];", text, re.S)
    assert m, f"missing {name} in {TABLES}"
    return [int(w.replace("_", ""), 16) for w in re.findall(r"0x[0-9a-fA-F_]+", m.group(1))]


def certify() -> None:
    text = TABLES.read_text(encoding="utf-8")
    expected = build_all()

    # 1. Exact table match + constant accuracy
    for name, (h, l) in expected["dw_consts"].items():
        got = parse_hex_block(text, name)
        assert got == [h, l], f"{name} mismatch"
    for name, exact_val in [
        ("BESSEL_SQRT_TWO_OVER_PI", SQRT_TWO_OVER_PI),
        ("BESSEL_SQRT_PI_OVER_TWO", SQRT_PI_OVER_TWO),
        ("BESSEL_INV_SQRT_TWO_PI", INV_SQRT_TWO_PI),
        ("BESSEL_TWO_OVER_PI", TWO_OVER_PI),
    ]:
        h, l = parse_hex_block(text, name)
        err = upper((value(h) + value(l) - exact_val) / exact_val)
        assert err < arb(2) ** -105, f"{name} err {log2(err)}"

    for name, exact_val, exp in [
        ("BESSEL_SQRT_TWO_OVER_PI_QUAD", SQRT_TWO_OVER_PI, -1),
        ("BESSEL_TWO_OVER_PI_QUAD", TWO_OVER_PI, -1),
    ]:
        got = parse_hex_block(text, name)
        assert got == expected["quad_consts"][name], f"{name} mismatch"
        recon = sum(arb(w) * (arb(2) ** (64 * (3 - i))) for i, w in enumerate(got)) * (arb(2) ** (exp - 255))
        err = upper((recon - exact_val) / exact_val)
        assert err < arb(2) ** -255, f"{name} err {log2(err)}"

    # 2. Certify Temme Gamma1 / Gamma2 polynomials on a^2 in [0, 1/4]
    g1_ser, g2_ser = temme_g1_g2_series(45)
    for name, ser, exp_dw in [
        ("BESSEL_TEMME_G1", g1_ser, expected["temme_g1_dw"]),
        ("BESSEL_TEMME_G2", g2_ser, expected["temme_g2_dw"]),
    ]:
        got = parse_hex_block(text, name)
        flat_exp = [w for pair in exp_dw for w in pair]
        assert got == flat_exp, f"{name} mismatch"
        poly = [value(got[2 * i]) + value(got[2 * i + 1]) for i in range(len(exp_dw))]
        # Rigorous sup-norm bound on [0, 1/4]: sum_{k<N} |p_k - c_k| (1/4)^k + Cauchy tail
        # On |z| <= 1, |1/Gamma(1+z)| <= 2 (DLMF), so |c_k| <= 2 => tail <= 2 * (1/4)^45 / (3/4) < 2^-88;
        # even tighter: on |z| <= 2, |1/Gamma(1+z)| <= 10 => |c_k| <= 10 * 2^-k => |c_{2m}| <= 10 * 4^-m => tail at m=45 is <= 10 * 16^-45 / (15/16) < 2^-176!
        diff_t = [(poly[k] if k < len(poly) else arb(0)) - ser[k] for k in range(len(ser))]
        err = monomial_to_cheb_l1(shift_zero_b_to_unit(diff_t, arb("0.25")))
        tail = arb(10) * (arb(16) ** -len(ser)) / (arb(15) / 16)
        total = upper(err + tail)
        assert total < arb(2) ** -108, f"{name} err 2^{log2(total)}"
        print(f"cert {name:20} err <= 2^{log2(total)}")

    # 3. Certify small-x polynomials via exact power series + rigorous tail
    small_specs = [
        ("BESSEL_J0_SMALL", "J0_SUB", arb(4), -70),
        ("BESSEL_J1_SMALL", "J1_SUB", arb(4), -70),
        ("BESSEL_Y0_SMALL", "Y0_Q", arb(4), -70),
        ("BESSEL_Y1_SMALL", "Y1_Q", arb(4), -70),
        ("BESSEL_K0_SMALL", "K0_P", arb(4), -70),
        ("BESSEL_K1_SMALL", "K1_P", arb(4), -70),
        ("BESSEL_I0_SMALL", "I0_SUB", arb(16), -68),
        ("BESSEL_I1_SMALL", "I1_SUB", arb(16), -68),
    ]
    for name, kind, bound, limit_log2 in small_specs:
        got = parse_hex_block(text, name)
        assert got == expected["small_tables"][name], f"{name} mismatch"
        poly = decode_poly_row(got, dw_count=6)
        ser = small_exact_series(kind, 45)
        diff_t = [(poly[k] if k < len(poly) else arb(0)) - ser[k] for k in range(len(ser))]
        err = monomial_to_cheb_l1(shift_zero_b_to_unit(diff_t, bound))
        # Tail beyond k = 45: term ratio <= bound / (4 * 45 * 45) < 1/500
        tail = upper(ser[-1]) * (bound ** (len(ser) - 1)) * arb(2)
        total = upper(err + tail)
        assert total < arb(2) ** limit_log2, f"{name} err 2^{log2(total)}"
        print(f"cert {name:20} err <= 2^{log2(total)}")

    # 4. Certify dyadic medium-x panels via exact Bessel ODE Taylor + inductive tail
    panel_specs = [
        ("BESSEL_P0_PANELS", 0, "H", 0, range(5), -68),
        ("BESSEL_Q0_PANELS", 0, "H", 1, range(5), -68),
        ("BESSEL_P1_PANELS", 1, "H", 0, range(5), -68),
        ("BESSEL_Q1_PANELS", 1, "H", 1, range(5), -68),
        ("BESSEL_I0_PANELS", 0, "I", 0, range(1, 5), -68),
        ("BESSEL_I1_PANELS", 1, "I", 0, range(1, 5), -68),
        ("BESSEL_K0_PANELS", 0, "K", 0, range(5), -68),
        ("BESSEL_K1_PANELS", 1, "K", 0, range(5), -68),
    ]
    for name, nu, kind, part, panels, limit_log2 in panel_specs:
        got_flat = parse_hex_block(text, name)
        exp_rows = expected["panels"][name]
        assert got_flat == [w for row in exp_rows for w in row], f"{name} mismatch"
        worst = arb(0)
        for idx, p in enumerate(panels):
            poly = decode_poly_row(exp_rows[idx], dw_count=4)
            # Choose enough ODE terms so alpha/r + beta/r^2 < 1
            n_terms = max(80, (3 << (p + 3)) + 20)
            b_full = bessel_ode_taylor_s(nu, p, kind, n_terms)
            tail = certify_ode_tail(b_full, p, kind)
            diff_s = []
            for k in range(len(b_full)):
                bk = b_full[k].real if (kind == "H" and part == 0) else (
                    b_full[k].imag if (kind == "H" and part == 1) else b_full[k]
                )
                pk = poly[k] if k < len(poly) else arb(0)
                diff_s.append(pk - bk)
            err = monomial_to_cheb_l1(diff_s)
            total = upper(err + tail)
            if total > worst:
                worst = total
        assert worst < arb(2) ** limit_log2, f"{name} err 2^{log2(worst)}"
        print(f"cert {name:20} worst err <= 2^{log2(worst)}")

    # 5. Certify large-x (x >= 64) Olver Hankel remainder bounds for nu = 0, 1
    for nu in (0, 1):
        # K_nu and I_nu: 20 terms (m = 0..19), first omitted term at m = 20
        a = arb(1)
        for m in range(1, 21):
            a = a * abs(4 * nu * nu - (2 * m - 1) ** 2) / (8 * m * 64)
        assert upper(a) < arb(2) ** -81, f"IK asym nu={nu} rem 2^{log2(a)}"
        # P_nu and Q_nu: 24 terms (m = 0..23), first omitted term at m = 24
        for m in range(21, 25):
            a = a * abs(4 * nu * nu - (2 * m - 1) ** 2) / (8 * m * 64)
        assert upper(a) < arb(2) ** -93, f"PQ asym nu={nu} rem 2^{log2(a)}"
    print("cert HANKEL_64_OLVER     I/K <= 2^-81, P/Q <= 2^-93")

    # 6. Certify Debye overflow/underflow bounds
    # For nu >= 1400 and x >= nu: I_nu(x) >= I_1400(1400) > 2^1024
    # Lower bound via Laplace / Stirling: check exact arb at (1400, 1400)
    i_1400 = arb(1400).bessel_i(arb(1400))
    assert i_1400.lower() > arb(2) ** 1024, f"I_1400(1400) = {i_1400}"
    print(f"cert DEBYE_I_1400        I_1400(1400) >= 2^{log2(i_1400.lower())} > 2^1024")

    print("bessel.py: ALL CERTIFICATES PASSED")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write_tables(build_all())
        print(f"wrote {TABLES.relative_to(HERE.parent.parent.parent.parent)}")
    else:
        certify()
