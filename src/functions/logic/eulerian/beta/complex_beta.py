"""Certify the constants, fixed-point accumulation budget, series remainders,
and mixed ULP bounds of `complex_beta.rs` and `complex_beta_series.rs`
(`complex_beta.md`, `complex_beta_series.md`).

The words are read from `tables/eulerian/gamma.rs`, `tables/eulerian/beta.rs`,
`complex_beta.rs`, and `complex_beta_series.rs`; the complex log-gamma error
model is loaded from `complex_gamma.py`.

1. Constants and domain thresholds: `TINY = 2^-400`, `POLE = 2^-60`,
   `LIMIT = 64.0`, `STIRLING = 128.0`, `STIRLING_HEIGHT = 32.0`,
   `EXPONENT = 700.0`.
2. Series remainders and accumulation budget in `ComplexGamma::cold_beta`:
   `stirling_mu` at |z| >= 128, `push_pi_over_sin` cutoffs at 2^-60 and 24,
   `sin_cos_pi_wide` and `sinh_cosh_pi_wide` Taylor remainders, `push_ratio`
    remainder for e_p >= 200 and 2 e_q <= e_p - 60, and the factor and term
    counts for the fixed-point windows (`complex_power_fixed.md`).
3. Double-word error sums on `(-64, 64)^4` (`fast`) across `Fma` and `Dekker`
   together with the cold fixed-point bound, certifying <= 0.5 + 2^-1 ULP(S)
   (subnormal <= 0.75 + 2^-2 ULP(S)).

Every certified quantity is a ball of python-flint `arb`.

Run: .venv/bin/python -I complex_beta.py
"""

import contextlib
import importlib.util
import io
import math
from pathlib import Path

from flint import arb

HERE = Path(__file__).parent


def load_module(name: str, directory: Path = HERE):
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CG = load_module("complex_gamma", HERE.parent / "gamma")
G = CG.G
U, PI, LN2 = G.U, G.PI, G.LN2
upper, log2 = G.upper, G.log2


def constants_and_cold_remainders() -> arb:
    """Verify thresholds, cold 106-bit series remainders, and accumulation budget."""
    assert G.constant("TINY") == arb(2) ** -400
    assert G.constant("POLE") == arb(2) ** -60
    assert G.literal("LIMIT", "64.0") == 64
    assert G.literal("STIRLING", "128.0") == 128
    assert G.literal("STIRLING_HEIGHT", "32.0") == 32
    assert G.literal("EXPONENT", "700.0") == 700
    # Reflection remainder at |y| >= 32 (allowing 1 unit of low-word slack to 31):
    refl31 = (-2 * PI * 31).exp()
    assert refl31 / (1 - refl31) < arb(2) ** -280
    # Asymptotic sine cutoff at |y| >= 24:
    refl24 = (-2 * PI * 24).exp()
    assert refl24 / (1 - refl24) < arb(2) ** -215
    # Near-pole sine Taylor omitted pi^4/180 * |zeta|^4 for |g|, |y| < 2^-60 (|zeta| < sqrt(2)*2^-60):
    zeta_max = arb(2).sqrt() * arb(2) ** -60
    assert PI**4 / 180 * zeta_max**4 < arb(2) ** -235
    # sin_cos_pi_wide (|r| <= pi/128 + pi*u, k=1..7 => r^14/14!) and sinh_cosh_pi_wide (t <= pi/8 => t^26/26!, |r| <= ln 2 / 256 => r^10/10!):
    r_circ = PI / 128 + PI * U
    t_hyp = PI / 8 + PI * U
    r_hyp = LN2 / 256 + U
    assert r_circ**14 / math.factorial(14) < arb(2) ** -108
    assert t_hyp**26 / math.factorial(26) < arb(2) ** -120
    assert r_hyp**10 / math.factorial(10) < arb(2) ** -107
    # stirling_mu on |z| >= 128: |c_3| * 128^-7 * u (single-word tail) and Stieltjes |c_12| * 128^-25 * 2^13:
    c3_tail = abs(G.stirling_coefficient(3)) * arb(128) ** -7 * 8 * U
    stieltjes_128 = abs(G.stirling_coefficient(12)) * arb(128) ** -25 * arb(2) ** 13
    assert c3_tail < arb(2) ** -108 and stieltjes_128 < arb(2) ** -150
    # push_ratio on e_p >= 200, 2 e_q <= e_p - 60 (|r| < sqrt(2)*2^-129, |a| < 2^1025):
    order = 48
    assert f"const RATIO_ORDER: i32 = {order};" in G.SOURCE
    r_sep = arb(2) ** arb("-128.5")
    assert r_sep / (360 * arb(2) ** 600) < arb(2) ** -735
    # |a| < 2^(e_p + 1.5) and |r| < 2^(-e_p/2 - 28.5), so the product
    # |a|*|r|^(order+1) is bounded at e_p = 200.
    assert arb(2) ** arb("201.5") * r_sep**(order + 1) / ((order + 1) * order * (1 - r_sep)) < arb(2) ** -5290
    # A log gamma has at most 7 factors (3 sine, 1 recurrence, 3 Stirling)
    # and 14 terms (4 sine plus the larger of 2 constant + 8 Laurent or 8 Stirling).
    # The general path calls log gamma three times. The separated path calls it
    # once, adds up to two sine bases (three factors each), and one ratio base.
    # The ratio has two initial Wide pairs and three per power from 2 to RATIO_ORDER.
    saved = G.ctx.prec
    fixed = load_module("complex_power_fixed", HERE.parent.parent / "exponential")
    G.ctx.prec = saved
    factors = max(3 * 7, 7 + 2 * 3 + 1)
    terms = max(3 * 14, 14 + 8 + 4 * (2 + (order - 1) * 3))
    assert factors <= fixed.MAX_FACTORS and terms <= fixed.MAX_TERMS
    cold_eta = upper(3 * (c3_tail + stieltjes_128 + arb(2) ** -97) + arb(2) ** -1070)
    print(f"constants and cold series certified: {factors} factors, {terms} terms, cold_eta <= 2^{log2(cold_eta)}")
    return cold_eta


def one_log_gamma(cap: arb, dekker: bool, corr: arb) -> tuple[arb, arb]:
    """Error of one `ComplexGamma::exponent` call on |x|, |y| <= cap."""
    def stirl(w_max: arb) -> tuple[arb, arb]:
        lnw = w_max.log()
        mod_rel = (6 if dekker else 4) * U * U
        rad_err = arb("0.5") * (G.EXTENDED_SUM[dekker] * 2 * lnw + mod_rel)
        ang_err = CG.BEARING_ERR + 6 * U * U
        re_e = w_max * rad_err + w_max * ang_err + corr + 12 * U * U * (w_max * lnw + w_max) * (2 if dekker else 1)
        im_e = w_max * ang_err + w_max * rad_err + corr + 12 * U * U * (w_max * PI + w_max) * (2 if dekker else 1)
        return re_e, im_e

    s_big = stirl((2 * cap * cap).sqrt() + 1)
    s_rec = stirl(arb(14))
    rec_rel = (120 if dekker else 75) * U * U
    right_re = max(s_big[0], s_rec[0] + arb("0.5") * G.EXTENDED_SUM[dekker] * 40 + rec_rel + 6 * U * U * 20)
    right_im = max(s_big[1], s_rec[1] + CG.BEARING_ERR + rec_rel + 6 * U * U * PI)
    max_trig = max(CG.HALF_TURNS_DW, CG.HYP_REL[dekker] * U) + 40 * arb(2) ** -105
    s_pole = stirl(cap + 2)
    refl_re = max(s_pole[0] + max_trig + G.EXTENDED_SUM[dekker] * 280 + 8 * U * U * 280,
                  right_re + max_trig + G.EXTENDED_SUM[dekker] * (PI * cap + 2) + 8 * U * U * (PI * cap + 2))
    refl_im = right_im + CG.BEARING_ERR + 2 * max_trig + 8 * U * U * PI
    return refl_re, refl_im


def error_sums(stieltjes: arb, cold_eta: arb) -> tuple[arb, arb]:
    """Certify the mixed ULP(S) bound of `complex_beta` across `Fma` and `Dekker`."""
    worst_ulp = arb(0)
    worst_fast_sub = arb(0)
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        corr = CG.correction_error(dekker, stieltjes)
        ab_re, ab_im = one_log_gamma(arb(64), dekker, corr)
        s_re, s_im = one_log_gamma(arb(128), dekker, corr)
        alpha = 2 * ab_re + s_re + 12 * U * U * 900
        beta = 2 * ab_im + s_im + 12 * U * U * 800
        eta = upper((alpha * alpha + beta * beta).sqrt())
        delta = CG.ROTATE_REL[dekker] * U
        ulp_k = upper(arb("1.5") * (delta + (1 + delta) * eta * (1 + eta)) / U)
        worst_ulp = max(worst_ulp, ulp_k)
        # On a subnormal component from `fast`, `rotate` scales |c| (subnormal) and `eta` scales S.
        worst_fast_sub = max(worst_fast_sub, upper(arb("0.75") + arb("1.5") * eta / U))
        print(f"binary64 fast {label}: eta <= 2^{log2(eta)}, beta <= 0.5 + 2^{log2(ulp_k)} ULP(S)")
    cold_delta = CG.ROTATE_REL[True] * U
    cold_ulp = max(arb(2) ** arb("-4.40"), upper(arb("1.5") * (cold_delta + cold_eta) / U))
    worst_ulp = max(worst_ulp, cold_ulp)
    subnormal = max(worst_fast_sub, upper(arb("0.75") + cold_ulp / arb("1.5")))
    print(f"binary64 cold (FixedPower): beta <= 0.5 + 2^{log2(cold_ulp)} ULP(S), subnormal <= {subnormal.str(5, radius=False)} ULP(S)")
    return worst_ulp, subnormal


def main() -> None:
    G.SOURCE = (
        (HERE.parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + (HERE.parent.parent / "tables" / "eulerian" / "gamma.rs").read_text(encoding="utf-8")
        + (HERE / "complex_beta.rs").read_text(encoding="utf-8")
        + (HERE / "complex_beta_series.rs").read_text(encoding="utf-8")
        + (HERE.parent / "gamma" / "complex_gamma_series.rs").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        G.extended_errors()
        stieltjes = CG.stieltjes_bound()
    cold_eta = constants_and_cold_remainders()
    worst, subnormal = error_sums(stieltjes, cold_eta)
    assert worst < arb(2) ** -2
    assert subnormal < arb("0.75") + arb(2) ** -2
    print(f"complex_beta certified: <= 0.5 + 2^{log2(worst)} ULP(S), subnormal <= {subnormal.str(5, radius=False)} ULP(S)")


if __name__ == "__main__":
    main()
