"""Certify the thresholds, right-half-plane Euler-Maclaurin envelopes,
Fourier q-series tails, high-order Hurwitz tails, and double-word / single-word
error sums of `complex_polygamma_higher.rs`, `complex_polygamma_higher_wide.rs`,
and `complex_polygamma_higher_cold.rs` (`complex_polygamma_higher.md`,
`complex_polygamma_higher_wide.md`, `complex_polygamma_higher_cold.md`).

The words are read from `tables/eulerian/polygamma_higher.rs`,
`complex_polygamma_higher.rs`, `complex_polygamma_higher_wide.rs`, and
`complex_polygamma_higher_cold.rs`; helpers are loaded from
`polygamma_higher.py`, `polygamma.py`, and `gamma.py`.

1. Domain thresholds and super-overflow wedge bound (`n >= 16384` with
   `|w| < R_n` has `log2(n! |w|^-(n + 1)) > 1130`).
2. Right-half-plane Euler-Maclaurin remainders (`J = 15` fast, `J = 10`
   binary32, `J = 32` general across `3 <= n <= 2^63 - 1`) and lower bounds
   on bracket magnitudes using the fast coefficient envelopes and a ball cover for `E_32`.
3. Fourier q-series relative tails: 3-term fast on `y >= 2.5 + 0.08 * n`
   (`<= 2^-68`), 2-term binary32 on `y >= 2 + 0.08 * n` (`<= 2^-31`), and 1-term
   cold on `y >= n / 8 + 9` (`<= 2^-81`), plus high-order Hurwitz bounds on
   `|z| <= 0.5 * sqrt(n + 1)` (`|U| > 0.981`, `k >= 6` tail `<= 2^-120`).
4. Combined `Fma`, `Dekker`, and `binary32` ULP(S_n) error sums.

Every certified quantity is a ball of python-flint `arb` / `acb`.

Run: .venv/bin/python -I complex_polygamma_higher.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
from pathlib import Path

from flint import acb, arb, fmpq

HERE = Path(__file__).parent
TABLES = HERE.parent.parent / "tables" / "eulerian" / "polygamma_higher.rs"
SPEC = importlib.util.spec_from_file_location(
    "polygamma_higher", HERE / "polygamma_higher.py"
)
PH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PH)
G = PH.G
U, U32, PI, LN2 = G.U, G.U32, G.PI, G.LN2
upper, lower, log2 = G.upper, G.lower, G.log2


def thresholds_and_series() -> tuple[arb, arb, arb, arb, arb, arb, arb]:
    """Certify complex domain constants, Euler-Maclaurin envelopes, q-series
    tails, and high-order Hurwitz bounds."""
    assert G.literal("FAST_LIMIT", "64.0") == 64
    assert "const WIDE_ORDER: u64 = 320;" in G.SOURCE
    assert "const BRIDGED_ORDER: u64 = 16_384;" in G.SOURCE
    s_wide = arb(322)
    lg_low_y = (s_wide.lgamma() - arb("0.5") * s_wide * (arb("2.25") + arb("0.25") * s_wide).log()) / LN2
    assert lower(lg_low_y) > 1185
    assert G.constant("MIN_FAST_Y") == arb(2) ** -60
    assert G.constant("NEAR") == arb(2) ** -24
    assert G.constant("TINY32") == arb(2) ** -20
    assert G.constant("NEAR32") == arb(2) ** -14

    s_wedge = arb(16385)
    r_wedge = 9 + arb(11) / 32 * s_wedge
    lg_wedge = (s_wedge.lgamma() - s_wedge * r_wedge.log()) / LN2
    assert lower(lg_wedge) > 1130
    # Wedge overflow signs: the right-half-plane diagonal shift adds one to x.
    a = arb("0.3445")
    sqrt_two = arb(2).sqrt()
    assert upper((r_wedge + 1) / s_wedge) < a
    denom = 1 - 2 / s_wedge
    assert upper(sqrt_two * (a + 64 / s_wedge)) < denom / 2
    assert upper(arb(257).sqrt() * (a + 256 / s_wedge)) < 6 * denom
    assert upper((1 + 4 / s_wedge) ** (-s_wedge / 2) * arb(3) / 2) < arb(1) / 4
    y_sq = s_wedge / (4 * (1 - arb(2) ** -50))
    assert upper(2 * (1 + 1 / y_sq) ** (-s_wedge / 2) * (1 + (y_sq + 1) / (s_wedge - 2))) < arb(1) / 2
    pole_radius_sq = y_sq + arb(1) / 4
    assert upper(4 * (1 + 30 / pole_radius_sq) ** (-s_wedge / 2)) < arb(2) ** -80
    assert upper(2 + a * (32768 * PI).sqrt() + a * 32768 * arb(2) ** -8192) < 128
    assert upper(1 + a * arb(65537).sqrt() / denom) < 128
    assert upper(2 + 64 * (arb(257) / 256 * PI).sqrt() + a * arb(2) ** (63 - 8192)) < 128
    assert upper((G.EXPONENTIAL[True] + G.HALF_TURNS[True]) * U + arb(2) ** -81) < arb(2) ** -55
    assert upper(128 * arb(2) ** -54 + 2048 * 128 * 64 * U ** 2 + 256 * U) < arb(2) ** -44
    assert G.constant("WEDGE_MARGIN") == arb(2) ** -43
    assert upper(1 + a * arb(1_048_577).sqrt() / denom) < 512
    assert upper(2 + 256 * (arb(257) / 256 * PI).sqrt() + a * arb(2) ** (63 - 8192)) < 512
    assert upper(512 * arb(2) ** -54 + 8192 * 512 * 64 * U ** 2 + 1024 * U) < arb(2) ** -42
    assert G.constant("LONG_SUM_MARGIN") == arb(2) ** -41
    assert G.constant("ORIENTED_MARGIN") == arb(2) ** -88
    max_terms = 65_520
    assert upper(8192 * arb(2) ** -106 + max_terms * arb(2) ** -1400) < arb(2) ** -92
    assert upper(arb(2) ** -52 + max_terms * 64 * U ** 2 + 2 * U) < arb(2) ** -50
    # Absolute errors after scaling the largest leading coordinate into [1, 2).
    assert upper(64 * (arb(2) ** 40) * U ** 2) < arb(2) ** -59
    integer_power_error = 3 * 8192 * (64 * s_wedge + 2 * max_terms) * U ** 2 + arb(2) ** -97
    assert upper(integer_power_error) < s_wedge * arb(2) ** -85
    assert lower((s_wedge.lgamma() - s_wedge * (a * s_wedge).log()) / LN2) > 1546
    s_max = arb(2) ** 63
    assert upper(1 + a * (s_max * PI).sqrt() + a * s_max * arb(2) ** -8192) < arb(2) ** 32
    # Steep-angle wedge: use the same EM factor at a smaller radius, with
    # a separate remainder budget for sign certification only.
    s_steep = arb(32769)
    p = (1 + 65 / s_steep) / (arb(3) / 16 * (1 - arb(2) ** -50))
    assert upper((p / (2 * PI)) ** 2) < arb("0.73")
    assert upper(a * (1 + 1 / (s_steep - 1)) * 2 * arb(66).zeta() * (1 + p * PI / 2)) < 8
    assert upper((1 - 256 * U) * (1 + 70 * U)) < 1
    assert G.literal("EM_HEIGHT", "0.1875") == arb(3) / 16
    extended_p = (1 + 322 / s_steep) / (arb(3) / 16 * (1 - 256 * U))
    geom = arb("0.74")
    assert upper((extended_p / (2 * PI)) ** 2) < geom
    assert upper(a * (1 + 1 / (s_steep - 1)) * 2 * arb(322).zeta() * (1 + extended_p * PI / 2)) < 8
    assert upper(8 * geom ** 161) < arb(2) ** -66
    assert upper(4 * (arb(66).zeta() - 1) * geom ** 33 / (1 - geom)) < arb(2) ** -76
    assert upper((160 * 256 / (1 - geom) + 160 ** 2 * 64) * U ** 2) < arb(2) ** -80
    em_modulus = 1 + 2 * arb(2).zeta() * geom + 2 * arb(4).zeta() * geom ** 2 / (1 - geom)
    assert upper(a * (1 + 1 / (s_steep - 1)) * em_modulus + arb("0.5")) < arb("3.5")
    # Steep angles below the EM cutoff: normalized moments after removing
    # the phase advance. The Gaussian integrals give sqrt(pi) and 2 sqrt(pi).
    radius_factor = (1 + arb(2) ** -19).sqrt()
    assert upper(radius_factor * (PI.sqrt() + arb(2) ** -100)) < arb("1.78")
    assert upper(radius_factor ** 2 * (2 + arb(2) ** -100)) < arb("2.01")
    assert upper(radius_factor ** 3 * (2 * PI.sqrt() + arb(2) ** -100)) < arb("3.55")
    rate = arb(1) / 255
    growth = (rate ** 2).exp()
    assert upper(growth * (arb("1.78") + rate / 2)) < 2
    assert upper(growth * (arb("3.55") + arb("2.01") * rate + arb("1.78") * rate ** 2 / 4 + rate ** 3 / 24)) < 4
    assert upper(6 * growth + growth ** 2 * rate / 2) < arb("6.01")
    assert upper((1 + growth) ** 2) < 5
    # Sixteenth-order steep-angle difference expansion (steep_differences).
    bell: list[dict[int, arb]] = [{0: arb(1)}]
    for k in range(16):
        nxt: dict[int, arb] = {}
        for i in range(k + 1):
            binom = arb(math.comb(k, i))
            for p, c in bell[k - i].items():
                if i == 0:
                    nxt[p + 1] = nxt.get(p + 1, arb(0)) + binom * c
                elif i == 1:
                    nxt[p] = nxt.get(p, arb(0)) + binom * c
                else:
                    fac = arb(math.factorial(i)) * (s_steep ** (-arb(i - 1) / 2))
                    nxt[p] = nxt.get(p, arb(0)) + binom * fac * c
        bell.append(nxt)
    beta_moments = [
        (
            (arb(q + 1) / 2) * s_steep.log()
            + (arb(q + 1) / 2).lgamma()
            + ((s_steep - q - 1) / 2).lgamma()
            - (s_steep / 2).lgamma()
            - LN2
        ).exp()
        for q in range(17)
    ]
    assert upper((arb(1) / (2 * (1 - 1 / s_steep.sqrt()))).exp() - 1) < 1
    for l_min, cap in ((255, 2 ** 44), (3071, 2 ** 31)):
        r_max = arb(1) / l_min
        shift_growth = (r_max ** 2 / 8).exp()
        moment_sum = arb(0)
        for p, coeff in bell[16].items():
            head = (r_max / 2) ** (p + 1) / (p + 1)
            tail = sum(
                arb(math.comb(p, q)) * ((r_max / 2) ** (p - q)) * (radius_factor ** (q + 1)) * beta_moments[q]
                for q in range(p + 1)
            )
            moment_sum += coeff * shift_growth * (head + tail)
        c16 = (8 * r_max ** 2).exp() * moment_sum
        q_max = (arb("0.5") * r_max ** 2).exp()
        # j differences of t^d are bounded by d falling j times j^(d-j).
        # The ratio of consecutive terms is greatest at the first omitted d=19.
        rho_in_r15 = sum(
            arb(math.factorial(19) // math.factorial(19 - j)) * j ** (19 - j)
            * q_max ** j * (1 + q_max) ** (15 - j) * r_max ** 4
            / (1 - arb(20) * j * r_max / (20 - j))
            for j in range(1, 16)
        )
        assert upper((c16 + rho_in_r15) * (1 + 64 * U)) < cap
    # Rounding the quotient used for the harmonic can place delta just outside [-pi, pi].
    assert upper(4 * U * s_max.sqrt() / 255) < arb(2) ** -25
    exp_argument = (1 + (PI + arb(2) ** -25) ** 2).sqrt() * (1 + 8 * U) / 16
    assert upper(exp_argument.exp() - 1) < arb(1) / 4
    exp_tail = exp_argument ** 21 / (arb.fac_ui(21) * (1 - exp_argument / 22))
    assert upper(17 * (256 * U ** 2 + exp_tail) + 256 * U ** 2) < arb(2) ** -91
    assert lower(1 - (-1 + 8 * U).exp()) > arb("0.63")
    r_wedge_min = 1 / ((arb(3) / 16) * s_max.sqrt() * (1 + 8 * U))
    assert lower(20 * r_wedge_min) > arb(2) ** -25
    angle_max = s_max.sqrt() / 255
    exponent_err = 128 * (1 + angle_max) * U ** 2
    assert upper(exponent_err) < arb(2) ** -75
    q_err = 2 * exponent_err + arb(2) ** -91
    u_rel_err = max(arb(2) ** -54 / arb("0.63"), q_err / (arb(2) ** -25))
    assert upper(u_rel_err) < arb(2) ** -48
    q_max_255 = (arb("0.5") / (255 * 255)).exp()
    inner_terms = []
    for j in range(1, 16):
        weight = arb(0)
        for d in range(max(2, j), 19):
            surj = sum(((-1) ** m) * math.comb(j, m) * ((j - m) ** d) for m in range(j + 1))
            assert 0 < surj < 2 ** 60
            weight += surj * (arb(1) / 255) ** (d - j)
        inner_terms.append(weight * (q_max_255 * (1 + 16 * U) / (20 * (1 - arb(2) ** -46))) ** j)
    assert upper(sum(inner_terms)) < arb("0.01")
    # Perturbing q perturbs 1-q by the opposite amount. Bound the derivative
    # of (1 + sum_j a_j (q/(1-q))^j)/(1-q) on the segment of perturbed q.
    derivative_weights = sum(
        term * (j + 1 + j * (1 + q_max_255 + arb(2) ** -73) * arb("1.01").exp())
        for j, term in enumerate(inner_terms, 1)
    )
    assert upper(1 + derivative_weights) < 2
    assert upper(4096 * 64 * arb("1.02") * U ** 2) < arb(2) ** -77
    assert upper(arb("1.05") * u_rel_err + arb("1.02") * (arb(2) ** -55 + 2 * U)) < arb(2) ** -40
    # Overlap with resonant_hurwitz when width > 3072 and variation > 64.
    assert lower((1 - (-arb(1) / 4).exp()) * 4 * 64 * (1 - arb(2) ** -19)) > 56
    assert lower(2 * (-arb(1) / 8).exp() * (64 / PI)) > 35
    assert lower((1 - (-arb(1) / 4).exp()) * 2048) > 450
    # Near-real LHP off-axis Taylor overflow for n >= 321, 0 < |g| < 1/2, s*y <= 2^-24*|g|.
    h_min = arb(2) ** -54
    t_near = arb(2) ** -24 * (1 + 8 * U)
    for n_near in (321, 322):
        s_near = arb(n_near + 1)
        gap_re = (arb("0.5") - h_min) ** (-s_near) - (arb("0.5") + h_min) ** (-s_near)
        gap_im = (arb("0.5") - h_min) ** (-(s_near + 1)) - (arb("0.5") + h_min) ** (-(s_near + 1))
        cond_re = 3 * ((arb("0.5") - h_min) ** (-s_near)) / gap_re
        cond_im = 3 * ((arb("0.5") - h_min) ** (-(s_near + 1))) / gap_im
        assert upper(cond_re * arb("0.51") * t_near ** 2) < arb("0.1")
        assert upper(cond_im * arb("0.17") * t_near ** 2) < arb("0.1")
        assert lower((arb.fac_ui(n_near + 1).log() + gap_im.log()) / LN2 - 1074) > 1400
    assert upper(1024 * arb(2) ** -54 + 16384 * 1024 * 64 * U ** 2 + 2048 * U) < arb(2) ** -41
    assert G.literal("DIRECT_WIDTH", "3072.0") == 3072
    gaussian_integral = (s_steep * PI).sqrt() / 2 * (
        ((s_steep - 1) / 2).lgamma() - (s_steep / 2).lgamma()
    ).exp()
    negative_shift = (arb(1) / (8 * 255**2)).exp()
    assert upper(2 + 3072 * (1 + 8 * U) * radius_factor * gaussian_integral * negative_shift) < 4096
    fine_width = G.literal("FINE_WIDTH", "32768.0") * (1 + 8 * U)
    fine_shifts = 393_216
    assert "const FINE_SHIFTS: i32 = 393_216;" in G.SOURCE
    fine_envelope = 2 + fine_width * radius_factor * gaussian_integral * negative_shift
    assert upper(fine_envelope) < 65536
    fine_error = 3 * fine_envelope * (64 * s_steep + 2 * fine_shifts) * U ** 2 + arb(2) ** -97
    assert upper(fine_error) < s_steep * arb(2) ** -82
    fine_distance = fine_shifts - arb("0.5")
    fine_term = 3 * negative_shift * (1 + (fine_distance / (fine_width * radius_factor)) ** 2 / s_steep) ** (-s_steep / 2)
    fine_tail = 5 * (1 + a + fine_shifts / s_steep + fine_width ** 2 / fine_distance) * fine_term
    assert upper(fine_tail) < s_steep * arb(2) ** -83
    assert upper(8192 * arb(2) ** -54 + max_terms * 8192 * 64 * U ** 2 + 16384 * U
                  + arb(2) ** -41) < arb(2) ** -38
    for k, row in enumerate(G.read("POLYGAMMA_HIGHER_GAUSS12")):
        exact = arb.legendre_p_root(12, k, weight=True)
        rh, rl, wh, wl = map(G.value, row)
        assert all(upper(abs(approx - value)) < lower(2 * U ** 2 * abs(value))
                   for approx, value in zip((rh + rl, wh + wl), exact, strict=True))
    width_min = arb(3072)
    width_max = (arb(3) / 16) * s_max.sqrt() * (1 + 8 * U)
    phase_slope_error = 8 * (width_max + s_max.sqrt() * (1 + 8 * U)) * U ** 2
    assert upper(16 * phase_slope_error) < arb(2) ** -63
    derivative_increment = (16 + 1 / width_min + arb(1) / 4) * (1 + 8 * U) / (1 - 1 / (4 * s_steep.sqrt()))
    for limit, disk in ((16, arb(1) / 4), (64, arb(1) / 8)):
        slope_max = limit * arb(2).sqrt() * (1 + 8 * U) + phase_slope_error
        assert upper(slope_max) < (23 if limit == 16 else 91)
        assert upper((slope_max + derivative_increment) * disk + 1 / (8 * width_min ** 2)) < 14
    cauchy = arb(14).exp()
    length = 16 + 1 / width_min
    em = cauchy * (math.factorial(7) * 8 ** 7 + length * math.factorial(8) * 8 ** 8) / 1209600
    assert upper(em * (1 + 32 * U)) < arb(2048) ** 7 * arb(2) ** -32
    endpoint = (1 + (256 - 16 / width_min) / (radius_factor ** 2 * s_steep * (1 + 8 * U))) ** (-s_steep / 2)
    assert upper(endpoint) < arb(-126).exp()
    assert upper(endpoint * (cauchy + 2) * (1 + width_max)) < arb(2) ** -120
    w_max = 16 * (1 + 8 * U) / s_steep.sqrt()
    log_tail = s_steep * w_max ** 33 / (33 * (1 - w_max))
    log_sum = s_steep * w_max ** 2 / (2 * (1 - w_max))
    log_rounding = 1024 * log_sum + 256 * (91 + 16 / (1 - w_max))
    assert upper(log_rounding) < 2 ** 22
    exponent_error = 16 * phase_slope_error + log_tail + 2 ** 22 * U ** 2
    assert upper(exponent_error) < arb(2) ** -62
    exp_argument = (16 * 91 + log_sum + exponent_error) / 8192
    assert upper(exp_argument.exp() - 1) < arb(1) / 4
    exp_tail = exp_argument ** 21 / (arb.fac_ui(21) * (1 - exp_argument / 22))
    exp_error = 8194 * (256 * U ** 2 + exp_tail) + 16384 * 128 * U ** 2
    node_rounding = 2 * (log_tail + 2 ** 22 * U ** 2) + exp_error
    quadrature = 32 * cauchy * (arb(1) / 16) ** 24 / (1 - arb(1) / 16)
    assert upper((16 * node_rounding + quadrature + 16 * 2 ** 19 * U ** 2) * (1 + 32 * U)) < arb(2) ** -69
    phase_reduction = arb(2) ** -108 + 20 * U ** 2
    assert upper(phase_reduction) < arb(2) ** -100
    phase_argument = (33 * PI / 128 + phase_reduction) / 16
    assert upper(phase_argument) < lower((1 + PI ** 2).sqrt() / 16)
    phase = arb(2) ** -91 + 2 * phase_reduction + 64 * U ** 2
    assert upper(phase * (1 + 32 * U)) < arb(2) ** -89
    em_margin = (arb("3.5") * phase + arb(2) ** -76 + arb(2) ** -80 + 256 * U ** 2) * (1 + 32 * U)
    assert upper(em_margin) < arb(2) ** -75
    assert G.constant("TIGHT_EM_MARGIN") == arb(2) ** -74
    assert upper((arb("1.02") * phase + arb(2) ** -77) * (1 + 32 * U)) < arb(2) ** -76
    panel = arb(1) / 32
    gaussian = (1 - 1 / (width_min * panel)) / (radius_factor ** 2 * (1 + 8 * U))
    assert lower(gaussian / (1 + 256 / s_steep)) > arb(2) / 3
    moment = (1 / (8 * width_min ** 2)).exp() * (4 * panel ** 2 + arb(3) / 2 + 3 * panel * (3 * PI).sqrt() / 2)
    assert upper((2 * moment + 1 / width_min ** 2) * (1 + 32 * U)) < 4
    # Cancel s against 2*pi*m*y before division; express errors in units of angle*u^2.
    tau_words = tuple(map(G.value, G.read("TWO_PI_TRIPLE")[0]))
    tau_error = abs(sum(tau_words) - 2 * PI)
    assert upper(tau_error) < arb(2) ** -155
    assert upper((abs(tau_words[2]) + tau_error) / (2 * PI)) < arb(2) ** -100
    aspect = arb(1) / 1023
    assert lower(arb(16) / 3 / (1 + aspect ** 2) * (1 - 8 * U)) > 5
    assert upper(64 / width_min * (1 + 8 * U)) < arb(1) / 32
    detuning = (arb(1) / 32 + arb(2) ** -74) / 5
    turn_magnitude = (1 + detuning) * (1 + arb(2) ** -100)
    reduced = detuning + aspect ** 2 + arb(2) ** -94
    sum_error = 3 * turn_magnitude + 2 * (1 + aspect ** 2 + turn_magnitude) + 2 * reduced
    divide_error = 20 * reduced + 2 * (reduced + aspect ** 2)
    decay_error = 56 * aspect ** 2 + 29 * aspect
    assert upper((sum_error + divide_error + decay_error + 2 * tau_error / U ** 2) * (1 + 32 * U)) < 8
    assert lower(1 / (a * (arb(2) ** 63).sqrt())) > arb(2) ** -30
    # Stirling lower bound, increasing for s >= 16385.
    slope = -1 - a.log()
    assert (slope - 1 / (2 * s_wedge)).lower() > 0
    for s, bits in ((s_wedge, 1546), (arb(32769), 3098)):
        assert lower((s * slope + (2 * PI / s).log() / 2) / LN2) > bits
    # The maximum Fourier-to-Hurwitz ratio decreases for s >= 16385.
    tau = 2 * PI
    assert upper((1 / (PI * (1 - arb(2) ** -50)) + 9 / (s_wedge - 1).sqrt()) ** 2) < arb(1) / 6
    assert lower((s_wedge - 1) * (tau.log() - arb("0.126") * tau) / LN2) > 24_000
    assert upper(2 * arb(-125).exp()) < arb(2) ** -175
    assert G.constant("FOURIER_MARGIN") == arb(2) ** -49
    assert upper(13 * arb(2) ** -54 + 13 ** 2 * 64 * U ** 2 + 2 * arb(2) ** -175) < arb(2) ** -50
    assert upper(5 * (arb(2) ** -50 + 32 * arb(2) ** -54) + 32 * arb(2) ** -55) < arb(2) ** -40
    assert lower(1 / (arb("0.126") * tau)) > arb(5) / 4
    fourier_gain = (1 + (arb(7) / 16 * (1 - arb(2) ** -50)) ** 2).log() / 2
    for alpha in (arb(2) / 3, arb(4) / 3):
        assert lower((s_wedge - 1) * (fourier_gain + alpha.log() + 1 - alpha - arb("0.014"))) > 2
    assert lower(arb("0.014") * (s_wedge - 1) / LN2) > 330
    quarter_gain = (1 + (arb(3) / 4 * (1 - arb(2) ** -50)) ** 2).log() / 2
    for alpha in (arb(1) / 2, arb(8) / 5):
        assert lower((s_wedge - 1) * (quarter_gain + alpha.log() + 1 - alpha - arb("0.02"))) > 2
    assert upper((1 / (PI * (1 - arb(2) ** -50)) + 17 / (s_wedge - 1).sqrt()) ** 2) < arb(1) / 4
    assert ((s_wedge - 1) * (arb("0.1249") * tau - LN2)).lower() > 2100 * LN2
    assert upper(arb(2) ** -60.6 / s_wedge + arb(2) ** -82 + G.EXPONENTIAL[True] * U
                 + G.HALF_TURNS[True] * U + arb(2) ** -2000) < arb(2) ** -54
    q_slope = tau.log() - arb("0.2851") * tau - slope
    assert (q_slope + 1 / (2 * s_wedge)).upper() < 0
    assert (LN2 + (s_wedge / tau).log() / 2 + s_wedge * q_slope).upper() < -200 * LN2

    b66 = abs(arb(fmpq.bernoulli(66).p) / arb(fmpq.bernoulli(66).q))
    fast_rem = arb(0)
    tail_bound = arb(0)
    fast32_rem = arb(0)
    for n, (word64, word32, *_) in enumerate(G.read("POLYGAMMA_HIGHER_EM"), 3):
        r64, r32 = [G.value(word) * (1 - arb(2) ** -44) for word in (word64, word32)]
        rem15 = PH.em_remainder(n, 15, r64, complex_arg=True)
        rem10 = PH.em_remainder(n, 10, r32, complex_arg=True)
        w64 = [abs(PH.em_coefficient(n, j)) / r64 ** (2 * j) for j in range(1, 16)]
        w32 = [abs(PH.em_coefficient(n, j)) / r32 ** (2 * j) for j in range(1, 11)]
        # Re(1 + n/(2w)) >= 1 throughout the right half-plane.
        assert upper(sum(w64) + rem15) < arb(1) / 8
        assert upper(sum(w32) + rem10) < arb(1) / 4
        assert upper(sum(j * w for j, w in enumerate(w32, 1))) < arb(1) / 4
        assert upper(1 + n / (2 * r64) + sum(w64) + rem15) < 2
        assert upper(1 + n / (2 * r32) + sum(w32) + rem10) < 2
        for k in range(3):
            assert upper(sum(w64[k + 1:])) < lower(w64[k]) / 3
        tail_bound = max(tail_bound, upper(sum(w64[3:])))
        fast_rem = max(fast_rem, upper(rem15))
        fast32_rem = max(fast32_rem, upper(rem10))

        # Convert the fast decomposition to the published mixed scale.
        canon = 9 + arb(11) / 32 * (n + 1)
        y0 = 9 + arb(n) / 8
        integral = PI.sqrt() * (arb(n) / 2).gamma() / (2 * (arb(n + 1) / 2).gamma())
        bracket_min = []
        for radius in (canon, y0):
            envelope = sum(abs(PH.em_coefficient(n, j)) / radius ** (2 * j) for j in range(1, 16))
            bracket_min.append(lower(1 - envelope - PH.em_remainder(n, 15, radius, complex_arg=True)))
        canon_min, shift_min = bracket_min
        assert canon_min > arb(3) / 4
        assert upper(n * (1 / canon + integral) / canon_min) < 13
        assert upper((1 + arb(9) / (4 * y0**2)) ** (arb(n) / 2)
                     * (n * (2 / y0 + integral) + 2) / shift_min) < 64
        assert upper(G.value(word64) + 1) < 4 * y0  # No suppressed shifts on the high central strip.
        for radius in (r64, r32):
            assert upper((1 + arb(9) / (4 * max(y0, radius)**2)) ** (arb(n) / 2)
                         / shift_min) < arb(7) / 2
    assert fast_rem < arb(2) ** -60 and fast32_rem < arb(2) ** -33

    gen_rem = arb(0)
    min_e32 = arb(10)
    for n in list(range(3, 160)) + [500, 4096, 16384, 10**9, 2**63 - 1]:
        s = arb(n + 1)
        r = 9 + arb(11) / 32 * s
        p66 = arb(1)
        for i in range(-1, 65):
            p66 *= (s + i) / r
        rem32 = upper(b66 / arb.fac_ui(66) * p66 * (1 + ((s + 65) / r) * (PI / 2)))
        gen_rem = max(gen_rem, rem32)
        if n in (3, 4, 12, 35, 156, 4096, 16384, 2**63 - 1):
            for k in range(32):
                theta = (PI / 2) * arb(2 * k + 1) / 64 + arb(0, (PI / 2) / 64)
                z = r * acb(theta.cos(), theta.sin())
                acc = acb(1) + arb(n) / (2 * z)
                prod = acb(1)
                for j in range(1, 33):
                    bj = (-1) ** (j - 1) * 2 * arb(2 * j).zeta()
                    prod *= arb(n + 2 * j - 2) * arb(n + 2 * j - 1) / ((2 * PI * z) ** 2)
                    acc += bj * prod
                min_e32 = min(min_e32, lower(abs(acc)))
    assert gen_rem < arb(2) ** -65 and min_e32 > 1

    # 3-term Fourier q-series on y >= 2.5 + 0.08 * n, and 2-term binary32 on y >= 2 + 0.08 * n:
    q_fast = arb(0)
    q_fast32 = arb(0)
    for n in range(3, PH.FAST_MAX + 1):
        y64 = arb("2.5") + arb("0.08") * n - arb(2) ** -44
        y32 = arb("2.0") + arb("0.08") * n - arb(2) ** -44
        for start, y in ((4, y64), (3, y32)):
            q = (-2 * PI * y).exp()
            ratio = (arb(16) / 15) ** n * q
            tail = sum(arb(k) ** n * q ** (k - 1) for k in range(start, 15))
            tail += 15**n * q**14 / (1 - ratio)
            other = sum(arb(k) ** n * q ** (k - 1) for k in range(2, start)) + tail
            assert upper(other) < arb(1) / 256
            if start == 4:
                q_fast = max(q_fast, upper(tail))
            else:
                q_fast32 = max(q_fast32, upper(tail))
        assert upper(arb(2) ** n * (-2 * PI * y64).exp()) < arb(2) ** -13
    assert q_fast < arb(2) ** -68 and q_fast32 < arb(2) ** -31

    q_cold = arb(0)
    for k in range(2, 12):
        step_base = k * (-PI * (k - 1) / 4).exp()
        assert upper(step_base) < arb("0.912")
        q_cold += (step_base**3) * (-18 * PI * (k - 1)).exp()
    q_cold = upper(q_cold)
    assert q_cold < arb(2) ** -81

    tau_words = [
        G.value(0x4019_21FB_5444_2D18),
        G.value(0x3CB1_A626_3314_5C07),
        G.value(0xB93F_1976_B7ED_8FBC),
    ]
    ln2_words = [
        G.value(0x3FE6_2E42_FEFA_0000),
        G.value(0x3D7C_F79A_BC9E_3B3A),
        G.value(0xBA1F_F034_2542_FC33),
    ]
    assert "0x4019_21fb_5444_2d18" in G.SOURCE and "0x3fe6_2e42_fefa_0000" in G.SOURCE
    assert upper(abs(sum(tau_words) - 2 * PI)) < arb(2) ** -160
    log_correction = G.constant("POLYGAMMA_HIGHER_LOG_TAU_CORRECTION")
    assert upper(abs((2 * PI / sum(tau_words[:2])).log() - log_correction)) < arb(2) ** -162
    assert upper(abs(log_correction)) < arb(2) ** -109
    low_q = 4 * (-18 * PI).exp()
    assert upper(low_q / (1 - low_q)) < arb(2) ** -79
    assert upper(abs(sum(ln2_words) - LN2)) < arb(2) ** -149
    # On y > 0.5 * sqrt(n + 1), -d^2/dk^2 (n ln k - 2 pi k y) at k_0 = n/(2 pi y) exceeds pi^2,
    # so offsets |k - k_0| >= 6.5 lie below exp(-0.5 * pi^2 * 36) < 2^-120 of the peak harmonic.
    assert upper((-arb("0.5") * PI * PI * 36).exp()) < arb(2) ** -120

    s_hi = arb(16385)
    sum_r = arb(0)
    tail6 = arb(0)
    skip1 = arb(0)
    for k in range(1, 30):
        term_k = (1 + 4 * arb(k + k * k) / s_hi) ** (-s_hi / 2)
        sum_r += term_k
        if k >= 6:
            tail6 += term_k
        skip1 += (1 + 64 * arb(k + k * k) / s_hi) ** (-s_hi / 2)
    assert upper(sum_r) < arb("0.0186")
    assert upper(tail6) < arb(2) ** -120 and upper(skip1) < arb(2) ** -91

    # The diagonal tail is anchored at w = z + 1, with Re w >= 3/2 and |w|^2 <= s/3.
    # The envelope decreases with s. For k >= 30 use k(k+3) >= 33k and integrate.
    diagonal_tail = sum(
        (1 + 3 * arb(k * (k + 3)) / s_hi) ** (-s_hi / 2) for k in range(6, 30)
    )
    diagonal_tail += s_hi / (99 * (s_hi / 2 - 1)) * (
        1 + 99 * arb(29) / s_hi
    ) ** (1 - s_hi / 2)
    assert upper(diagonal_tail) < arb(2) ** -110

    print(
        f"complex series certified: fast EM 2^{log2(fast_rem)} (|E_15|>7/8), "
        f"gen EM 2^{log2(gen_rem)} (|E_32|>={float(min_e32):.3f}), q_fast 2^{log2(q_fast)}, q_cold 2^{log2(q_cold)}"
    )
    return fast_rem, tail_bound, fast32_rem, q_fast, q_fast32, gen_rem, q_cold


def error_sums(
    fast_rem: arb,
    tail_bound: arb,
    fast32_rem: arb,
    q_fast: arb,
    q_fast32: arb,
    gen_rem: arb,
    q_cold: arb,
) -> None:
    """Certify ULP(S_n) bounds for `Fma`, `Dekker`, and `Complex<f32>`."""
    worst64 = arb(0)
    for dekker in (False, True):
        cmul = arb(10 if dekker else 6) * U * U
        rmul = arb(6 if dekker else 4) * U * U
        # The power amplifies the norm-inversion and reciprocal errors by at most 36.
        cpow_rel = 4096 * (rmul + cmul)
        em15_abs = (fast_rem + 256 * U * U + tail_bound * 128 * U) * (1 + cpow_rel)
        fast_rhp = 16 * (cpow_rel + 4 * cmul) + 13 * arb(2) ** -14 * 60 * U + arb(4) / 3 * em15_abs
        central_shift = 64 * (cpow_rel + 4 * cmul) + arb(7) / 2 * em15_abs
        q_arithmetic = (G.EXPONENTIAL[dekker] + G.HALF_TURNS[dekker]) * U + 36 * rmul + 12 * cmul
        fast_q = (q_fast + q_arithmetic) * arb(256) / 255
        fast_split = max(fast_rhp, cpow_rel) + 8 * U * U
        cold_wide = gen_rem + 400 * arb(10) * U * U
        cold_fixed = G.EXPONENTIAL[dekker] * U + q_cold + gen_rem + 64 * arb(2) ** -86 + arb(2) ** -78

        pre_round = upper(max(fast_rhp, central_shift, fast_q, fast_split, cold_wide, cold_fixed) + 4 * U * U)
        ulp_k = upper(arb("1.5") * pre_round / U)
        worst64 = max(worst64, ulp_k)
        label = "Dekker" if dekker else "Fma"
        print(f"Complex<f64> {label}: <= 0.5 + 2^{log2(ulp_k)} ULP(S)")
    assert worst64 < arb(2) ** -3

    fourier_component = G.EXPONENTIAL[True] * U + arb(2) ** -79 + arb(2) ** -82 + arb(2) ** -96
    assert upper(fourier_component) < arb(2) ** -59

    fast32_pre = upper(max(fast32_rem * 7 / 2, q_fast32 * arb(256) / 255) + 64 * 4096 * U)
    fast32_ulp = upper(arb("1.5") * (fast32_pre + U) / U32)
    narrow_ulp = upper((arb("0.6") * U + worst64 * U) / U32)
    worst32 = max(fast32_ulp, narrow_ulp)
    assert worst32 < arb(2) ** -6
    print(f"Complex<f32>: <= 0.5 + 2^{log2(worst32)} ULP(S)")


def main() -> None:
    G.SOURCE = (
        (HERE.parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + TABLES.read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_higher.rs").read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_higher_wide.rs").read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_higher_cold.rs").read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_fourier.rs").read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_overflow.rs").read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_steep.rs").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        G.extended_errors()
    series = thresholds_and_series()
    error_sums(*series)


if __name__ == "__main__":
    main()
