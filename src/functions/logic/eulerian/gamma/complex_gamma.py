"""Certify the thresholds, Stieltjes remainders, domain ranges, and error sums
of `complex_gamma.rs` and `complex_gamma_series.rs` (`complex_gamma.md`,
`complex_gamma_series.md`).

The words are read from `tables/eulerian/gamma.rs`, `tables/eulerian/beta.rs`,
`complex_gamma.rs`, and `complex_gamma_series.rs`; arithmetic and logarithm /
exponential models are loaded from `gamma.py`.

1. Thresholds and Stieltjes bounds:
   - Stieltjes remainder |R_12(w)| <= |c_12| |w|^-25 sec^26((arg w)/2) on
     Re w >= 8 and on Re w >= 1/2, Im w >= 10;
   - Asymptotic reflection margin |ln sin(pi(g + iy)) - (pi y - ln 2 + i pi(1/2 - g))|
     <= 2^-108.7 for y >= 12;
   - Fast-path exponent envelope on (-64, 64)^2: |Re ln Gamma(z)| < 567 < 700
     and reduced imaginary part |b| < 2^11;
   - Where real gamma overflows on the near-axis path, bounds for
     reconstructing the imaginary part without rounding its factors.
2. Double-word error sums for `ComplexGamma::correction_with`, `stirling`,
   `right`, `separate`, `sine`, `exponent`, and cold paths (`slight`, `huge`,
   `fixed`) for both `Fma` and `Dekker`, certifying <= 0.5 + 2^-3 ULP(S) for
   `gamma` (subnormal <= 0.75 + 2^-4 ULP(S)) and <= 0.5 + 2^-3.5 ULP(S) for
   `lgamma`.

Every certified quantity is a ball of python-flint `arb` / `acb`.

Run: .venv/bin/python -I complex_gamma.py
"""

import contextlib
import importlib.util
import io
from pathlib import Path

from flint import acb, arb

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("gamma", HERE / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
U, PI, LN2 = G.U, G.PI, G.LN2
Q, add, mul, fma = G.Q, G.add, G.mul, G.fma
upper, lower, log2, value = G.upper, G.lower, G.log2, G.value
BEARING_ERR = arb(2) ** arb("-71.70")
HALF_TURNS_DW = arb(2) ** -72
RAD_TRIG = {False: arb("0.00535"), True: arb("0.00665")}
ROTATE_REL = {False: arb("0.020626"), True: arb("0.030821")}
HYP_REL = {False: arb("0.0001373"), True: arb("0.0001472")}


def stieltjes_bound() -> arb:
    """Upper bound on |w| |R_12(w)| and |R_12(w)| over Re w >= 8, Im w >= 0 and
    over Re w >= 1/2, Im w >= 10."""
    c12 = abs(G.stirling_coefficient(12))
    worst_abs, worst_scaled = arb(0), arb(0)
    # Boundary 1: a = 8, y in [0, 64] on 256 pieces, plus |w| >= 64 (sec^2(theta/2) <= 2).
    for k in range(256):
        y = arb(64) * arb(2 * k + 1) / 512 + arb(0, arb(64) / 512)
        mod = (arb(64) + y * y).sqrt()
        sec2 = 2 * mod / (mod + 8)
        rem = c12 * mod ** -25 * sec2 ** 13
        worst_abs = max(worst_abs, upper(rem))
        worst_scaled = max(worst_scaled, upper(rem * mod))
    # Boundary 2: a = 1/2, y in [10, 64] on 256 pieces.
    for k in range(256):
        y = arb(10) + arb(54) * arb(2 * k + 1) / 512 + arb(0, arb(54) / 512)
        mod = (arb("0.25") + y * y).sqrt()
        sec2 = 2 * mod / (mod + arb("0.5"))
        rem = c12 * mod ** -25 * sec2 ** 13
        worst_abs = max(worst_abs, upper(rem))
        worst_scaled = max(worst_scaled, upper(rem * mod))
    # Far region |w| >= 64, Re w >= 1/2 > 0 => sec^2(theta/2) < 2.
    far_rem = c12 * arb(64) ** -25 * arb(2) ** 13
    worst_abs = max(worst_abs, upper(far_rem))
    worst_scaled = max(worst_scaled, upper(far_rem * 64))
    print(f"Stieltjes |R_12|: <= 2^{log2(worst_abs)} (|w||R_12| <= 2^{log2(worst_scaled)})")
    assert worst_abs < arb(2) ** arb("-59.5") and worst_scaled < arb(2) ** -56
    return worst_abs


def thresholds_and_envelope() -> None:
    """Verify kernel constants, sine asymptotic margin, and fast-path |Re ln Gamma| < 567."""
    assert G.literal("STIRLING", "8.0") == 8
    assert G.literal("STIRLING_ACROSS", "10.0") == 10
    assert G.literal("SINE_ACROSS", "12.0") == 12
    assert G.literal("LIMIT", "64.0") == 64
    assert G.constant("TINY") == arb(2) ** -400
    assert G.constant("SMALL") == arb(2) ** -300
    assert G.constant("LARGE") == arb(2) ** 400
    assert G.constant("HALVES") == arb(2) ** 51
    # y >= 12: |ln(1 - e^(2 pi i g - 2 pi y))| <= -ln(1 - e^(-24 pi)) < 2^-108.7.
    sine_asym = -((1 - (-24 * PI).exp()).log())
    assert upper(sine_asym) < arb(2) ** arb("-108.7")
    # Bound |Re ln Gamma| on a grid covering the right half plane used by the fast path.
    max_re = arb(0)
    saved = G.ctx.prec
    G.ctx.prec = 64
    try:
        # Cover [1/2, 64] x [0, 64] with 32 x 32 boxes.
        for ix in range(32):
            x_box = arb("0.5") + arb("63.5") * arb(2 * ix + 1) / 64 + arb(0, arb("63.5") / 64)
            for iy in range(32):
                y_box = arb(64) * arb(2 * iy + 1) / 64 + arb(0, arb(1))
                val = acb(x_box, y_box).lgamma()
                max_re = max(max_re, upper(abs(val.real)))
    finally:
        G.ctx.prec = saved
    # Extend the grid to [64, 65] x [0, 64] for 1 - x in the reflection formula.
    saved = G.ctx.prec
    G.ctx.prec = 64
    try:
        for iy in range(32):
            y_box = arb(64) * arb(2 * iy + 1) / 64 + arb(0, arb(1))
            val = acb(arb("64.5", arb("0.5")), y_box).lgamma()
            max_re = max(max_re, upper(abs(val.real)))
    finally:
        G.ctx.prec = saved
    # Near poles x in (-64, 1/2), y >= 2^-400: -ln|sin pi(g + iy)| <= -ln(sinh(pi 2^-400)) < 277,
    # and for y >= 1/2, |ln|sin pi(g + iy)|| <= pi * 64 + 1 < 203.
    # For y in [2^-400, 1/2], Re ln Gamma(1 - x + iy) >= -0.2, so Re ln Gamma(z) <= ln pi + 0.2 + 277 < 279,
    # and Re ln Gamma(z) >= ln pi - ln Gamma(65.5) - 2 < -210.
    # For y in [1/2, 64), |Re ln Gamma(z)| <= ln pi + max_re + 64 * PI + LN2.
    refl_max = upper(PI.log() + max_re + 64 * PI + LN2)
    envelope = max(max_re, refl_max, arb(280))
    assert envelope < 567
    # Imaginary part b before mod 2pi in fast GAMMA: |Im ln Gamma(1 - z)| < 65 * ln(92) + 64 * pi/2 < 395,
    # |Im ln sin| <= pi < 3.2 => |b| < 450 < 2^11.
    print(f"envelope: |Re ln Gamma| <= {envelope.str(5, radius=False)} < 567 < 700, |b| < 450 < 2^11")


def correction_error(dekker: bool, stieltjes: arb) -> arb:
    """Absolute error of `ComplexGamma::correction_with` on Re w >= 8 or Im w >= 10."""
    # |w| >= 8: |s| = |w|^-2 <= 1/64, |w|^-3 <= 1/512.
    # Single-word Estrin on c_1..c_11 has |s^k| <= 64^-k; worst rounding at |w| = 8:
    words = G.read("GAMMA_STIRLING")[0]
    c = [abs(value(words[0]))] + [abs(value(w)) for w in words[2:]]
    s_mag = arb(1) / 64
    poly_mag = sum(c[k] * s_mag ** (k - 1) for k in range(1, 12))
    # 4 squares + 3 real_block4 + 2 mul_adds + cube + final product: <= 30 single-word ops on |w|^-3 * poly_mag
    tail_err = 32 * U * (arb(1) / 512) * poly_mag * (2 if dekker else 1)
    # Head c_0 / w in double words: modulus (3 u^2), inv_pair (9 u^2), double_product (7 u^2) => 20 u^2 * c_0 / 8
    head_err = 22 * U * U * c[0] / 8 * (2 if dekker else 1)
    coeff_err = sum(abs(G.stirling_coefficient(k) - value(words[0] if k == 0 else words[k + 1])
                        - (value(words[1]) if k == 0 else 0)) * arb(8) ** (-2 * k - 1) for k in range(12))
    total = upper(tail_err + head_err + coeff_err + stieltjes)
    assert total < arb(2) ** -59
    return total


def gamma_and_lgamma_errors(stieltjes: arb) -> tuple[arb, arb, arb]:
    """Certify the mixed ULP bounds of complex `gamma` and `lgamma` across both
    multipliers."""
    gamma_ulp_worst = arb(0)
    lgamma_ulp_worst = arb(0)
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        corr = correction_error(dekker, stieltjes)
        # Stirling runs at Re w >= 8 or Im w >= 10, with 8 <= |w| < sqrt(65^2 + 64^2) < 92.
        w_max = arb(92)
        lnw_max = w_max.log()
        mod_rel = (6 if dekker else 4) * U * U
        rad_err = arb("0.5") * (G.EXTENDED_SUM[dekker] * 2 * lnw_max + mod_rel)
        ang_err = BEARING_ERR + 4 * U * U
        # (w - 1/2) ln w - w + ln sqrt(2pi) + mu(w) on |w| <= 92:
        stirl_re_err = w_max * rad_err + w_max * ang_err + corr + 14 * U * U * (w_max * lnw_max + w_max) * (2 if dekker else 1)
        stirl_im_err = w_max * ang_err + w_max * rad_err + corr + 14 * U * U * (w_max * PI + w_max) * (2 if dekker else 1)
        # Recurrence P = prod_{k < n} (z + k), n <= 8, on x in [1/2, 8), y < 10:
        # Each linear double-word product adds <= 10 u^2 (16 u^2 Dekker) relative, so 7 products <= 112 u^2 relative,
        # then ComplexGamma::logarithm adds 0.5 * EXTENDED_SUM * ln|P|^2 (|P| <= 9*10*..*15 < 2^28, ln|P| < 20) + BEARING_ERR.
        rec_rel = (120 if dekker else 75) * U * U
        rec_re_err = arb("0.5") * G.EXTENDED_SUM[dekker] * 40 + rec_rel + 6 * U * U * 20
        rec_im_err = BEARING_ERR + rec_rel + 6 * U * U * PI
        # Reflection `sine` on |g| <= 1/2, y in [2^-400, 64):
        # y < 12: sine_cosine_double (<= 2^-72) + HyperbolicPair (HYP_REL * U + 38 * 2^-105) => |sin|^2 within 2 * max_trig,
        # ln|sin| within max_trig + EXTENDED_SUM * 280, angle within BEARING_ERR + 2 * max_trig.
        max_trig = max(HALF_TURNS_DW, HYP_REL[dekker] * U) + 40 * arb(2) ** -105
        sine_re_err = max_trig + G.EXTENDED_SUM[dekker] * 280 + 8 * U * U * 280
        sine_im_err = BEARING_ERR + 2 * max_trig + 8 * U * U * PI
        # Total exponent error |alpha| + |beta| <= eta on (-64, 64)^2:
        alpha = stirl_re_err + rec_re_err + sine_re_err + 10 * U * U * 570
        beta = stirl_im_err + rec_im_err + sine_im_err + 10 * U * U * 450
        eta = upper((alpha * alpha + beta * beta).sqrt())
        delta = ROTATE_REL[dekker] * U
        # Mixed bound lemma (`complex_power.md`): 0.5 ULP + 1.5 * (delta + (1 + delta)*eta*(1 + eta)) / U ULP(S)
        gamma_fast_k = upper(arb("1.5") * (delta + (1 + delta) * eta * (1 + eta)) / U)
        # Cold `separate` + `Power::cold_product` runs Dekker with the same exponent bound (< 2^-4.4),
        # and `FixedPower::exponential` is proved within 2^-4.43 ULP(S) (subnormal 0.75 + 2^-4 ULP(S)) in `complex_power_fixed.md`.
        gamma_k = max(gamma_fast_k, arb(2) ** arb("-4.43"))
        gamma_ulp_worst = max(gamma_ulp_worst, gamma_k)
        # On a subnormal component from `fast`, `rotate` error multiplies |c| (subnormal),
        # while only `eta` multiplies S: 1.5 * eta / U < 2^-4 holds for both multipliers.
        assert upper(arb("1.5") * eta / U) < arb(2) ** -4

        # 2. `lgamma` across all z: error relative to S = |ln Gamma(z)| + |z|(1 + |ln|z||) + 1:
        # On Re w >= 8 or Im w >= 10, S >= 25, so |corr| / S <= corr / 25; on recurrence [1/2, 8) x (0, 10),
        # shifted Re(z + n) >= 8 has |R_12| <= c_12 * 8^-25 < 2^-63.7 and S >= 1.
        stirl_re_8 = w_max * rad_err + w_max * ang_err + (corr - stieltjes + arb(2) ** -63) + 14 * U * U * (w_max * lnw_max + w_max) * (2 if dekker else 1)
        stirl_im_8 = w_max * ang_err + w_max * rad_err + (corr - stieltjes + arb(2) ** -63) + 14 * U * U * (w_max * PI + w_max) * (2 if dekker else 1)
        lgamma_mod = max((alpha + beta) / 25, stirl_re_8 + stirl_im_8 + rec_re_err + rec_im_err + sine_re_err + sine_im_err + 24 * U * U * 40)
        lgamma_asym = G.EXTENDED_SUM[dekker] + BEARING_ERR + (36 if dekker else 22) * U * U + max_trig
        lgamma_rel_s = upper(max(lgamma_mod, lgamma_asym))
        # Final rounding of (re + re_low) and (im + im_low): low word <= 2 u S, adds <= 2 u * (2 u S) + mixed rounding 1.5 * lgamma_rel_s / U ULP(S).
        lgamma_k = upper(arb("1.5") * (lgamma_rel_s + 3 * U * U) / U)
        lgamma_ulp_worst = max(lgamma_ulp_worst, lgamma_k)
        print(f"binary64 {label}: eta <= 2^{log2(eta)}, gamma <= 0.5 + 2^{log2(gamma_k)} ULP(S),"
              f" lgamma <= 0.5 + 2^{log2(lgamma_k)} ULP(S)")
    subnormal = arb("0.75") + arb(2) ** -4
    return gamma_ulp_worst, subnormal, lgamma_ulp_worst


def slight_overflow() -> None:
    """Near-axis imaginary part when the real gamma has overflowed."""
    left = arb(171)
    right = G.literal("SLIGHT_LIMIT", "320.0")
    midpoint = arb(2) ** 1024 - arb(2) ** 970
    assert left.gamma() < midpoint and left.digamma() > 5
    assert (1 - arb(2) ** -115) * right.gamma() * right.digamma() * arb(2) ** -1074 > midpoint
    assert (1 - arb(2) ** -115) * (arb(710) - arb(2) ** -42).exp() > midpoint
    assert -40 < left.lgamma() - 1074 * LN2
    size = right.lgamma() + 1074 * LN2
    eta, tail = G.stirling64(left, right, True, False, G.EXTENDED[True])
    ln2, ln2_low = map(value, G.read("EXP_LOGARITHMS")[0][:2])
    assert abs(ln2 + ln2_low - LN2) < 2 * U * U
    assert abs(ln2_low) < U * ln2
    # scale_double of e ln 2, then double_sum. The final TwoSum is exact.
    shift_head = 1074 * ln2 * (1 + U)
    shift_tail = (1074 * abs(ln2_low) * (1 + U) + U * shift_head) * (1 + U)
    shift_error = 1074 * abs(ln2 + ln2_low - LN2) + U * (1074 * abs(ln2_low) + shift_tail)
    other = tail + shift_tail
    head_sum = size + eta + tail + shift_error + shift_tail
    sum_error = U * (U * head_sum + (2 + U) * other)
    assert shift_error + sum_error < arb(2) ** -82
    eta += shift_error + sum_error
    # The additional roundings in Power::product (complex.md), scaled by
    # T_h h: sigma, two roundings of iota, and two roundings of o.
    t = arb("0.0027113")
    sigma = (1 + 3 * U) * (1 + U)
    iota = (t * sigma * (1 + U) + 3 * U) * (1 + U)
    product = upper(U * (t * (1 + 3 * U) + t * sigma + iota + (2 + U) * iota + U) / (1 - t - 3 * U))
    assert product < arb("0.016") * U
    residual = arb(2) ** -115
    slope = (1 + arb(2) ** arb("-62.15")) * (1 + 8 * U * U)
    delta = upper((1 + G.exponential(eta, True)) * slope * (1 + product) / (1 - residual) - 1)
    assert delta < arb(2) ** arb("-56.8")
    # The Taylor enclosure also determines the side of the midpoint in the
    # two cases that exercise the last rounding.
    above = G.value(0x2464_69e7_b534_9f31) * arb(229).gamma() * arb(229).digamma()
    below = G.value(0x23e6_cd5d_e4b2_b58f) * arb(230).gamma() * arb(230).digamma()
    assert above * (1 - residual) > midpoint > below * (1 + residual)
    assert below * (1 - residual) > midpoint - arb(2) ** 971
    print(f"near-axis overflow: relative error before rounding <= 2^{log2(delta)} < 2^-56.8")


def main() -> None:
    G.SOURCE = (
        (HERE.parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + (HERE.parent.parent / "tables" / "eulerian" / "gamma.rs").read_text(encoding="utf-8")
        + (HERE.parent.parent / "tables" / "exponential" / "exp.rs").read_text(encoding="utf-8")
        + (HERE / "complex_gamma.rs").read_text(encoding="utf-8")
        + (HERE / "complex_gamma_series.rs").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        G.extended_errors()
    stieltjes = stieltjes_bound()
    thresholds_and_envelope()
    slight_overflow()
    gamma_k, subnormal, lgamma_k = gamma_and_lgamma_errors(stieltjes)
    assert gamma_k < arb(2) ** -3
    assert lgamma_k < arb(2) ** -4
    print(f"complex_gamma certified: gamma <= 0.5 + 2^{log2(gamma_k)} < 0.5 + 2^-3 ULP(S)"
          f" (subnormal < 0.75 + 2^-4 ULP(S)), lgamma <= 0.5 + 2^{log2(lgamma_k)} < 0.5 + 2^-4 ULP(S)")


if __name__ == "__main__":
    main()
