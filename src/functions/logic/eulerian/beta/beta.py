"""Certify the constant, the invariants, the thresholds, and the error sums of
`beta.rs` and `beta_reflection.rs` (`beta.md`, `beta_reflection.md`).

The words are read from `tables/constants.rs`, `beta.rs`, and
`beta_reflection.rs`; the gamma, Stirling, logarithm, and exponential error
models are loaded from `gamma.py`.

1. `LOG_PI` equals the leading double word of ln pi within 2^-106 ln pi.
2. Exact-step and range invariants:
   - `Beta::growth`: cubic series below 2^-29 and `Reduction::extended_sum`
     from 2^-29 on keep ln(1 + n/d) within 2^-68.30 relative across (0, inf);
   - `Beta::difference` (u < 8 <= v): |-sum| > 500 |gap| whenever w != v (and
     gap = 0 when w = v), so Fast2Sum(-sum, gap) is exact;
   - `Beta::symmetric` (8 <= u <= v): negative >= 17 ln 2 > 12 |positive|, so
     Fast2Sum(-negative, positive) is exact;
   - Active-exponent bound: whenever B(a, b) lies above binary64 underflow and
     below overflow (-746 <= ln|B(a, b)| <= 710), every call to `Beta::positive`
     satisfies |ln B(u, v)| <= 1405 (<= 790 on the fast path).
3. Binary64 error sums across positive (v < 8, u < 8 <= v, 8 <= u <= v, and
   cold v >= 2^996) and reflection (p < 0 < q with s > 0 or s < 0, p <= q < 0,
   negative-integer binomial ratios, and tiny operands) for `Fma` and `Dekker`,
   plus subnormal scaling.
4. Binary32 error sums on `fast32` (±[2^-14, 2^14)), including the -105
   underflow, 89 overflow, and `F32_CLIFF` guards.

Every certified quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I beta.py
"""

import contextlib
import importlib.util
import io
from pathlib import Path

from flint import arb

HERE = Path(__file__).parent
TABLES = HERE.parent.parent / "tables" / "constants.rs"
SPEC = importlib.util.spec_from_file_location("gamma", HERE.parent / "gamma" / "gamma.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)
U, U32, PI, LN2 = G.U, G.U32, G.PI, G.LN2
upper, lower, log2, value, nearest = G.upper, G.lower, G.log2, G.value, G.nearest


def tables() -> arb:
    """Certify `LOG_PI` in `tables/constants.rs`."""
    w0, w1 = G.read("LOG_PI")[0]
    target = PI.log()
    assert w0 == nearest(target) and w1 == nearest(target - value(w0))
    err = upper(abs(target - (value(w0) + value(w1))))
    assert err < arb(2) ** -106 * target
    print(f"LOG_PI: error <= 2^{log2(err / target)} ln pi")
    return err


def growth_error(dekker: bool) -> arb:
    """Relative error of `Beta::growth` across all positive double words."""
    # Quotient with exact remainder: ratio + ratio_low within 6 u^2 (8 u^2 Dekker) of rho.
    quot = (8 if dekker else 6) * U * U
    thresh = arb(2) ** -29
    # Below 2^-29: cubic series rho - rho^2/2 + rho^3/3, omitted rho^4/4 <= 2^-89 rho.
    cubic = quot + U * thresh / 2 + thresh**3 / 4 + 3 * U * (thresh / 2 + U)
    # From 2^-29 on: 1.0.two_sum(ratio) + extended_sum(sum_error + ratio_low).
    # Rounding sum_error + ratio_low adds at most u(2^-53 + u rho)/ln(1 + rho) <= 2^-75.
    low_join = U * (arb(2) ** -53 / (thresh * (1 - thresh / 2)) + U * (1 + thresh))
    reduced = G.EXTENDED_SUM[dekker] + quot + low_join
    worst = upper(max(cubic, reduced))
    assert worst < arb(2) ** arb("-68.30")
    return worst


def invariants() -> None:
    """Certify Fast2Sum preconditions and thresholds of `beta.rs` and
    `beta_reflection.rs`."""
    assert G.literal("STIRLING", "8.0") == 8
    assert G.constant("TINY") == arb(2) ** -960
    assert G.constant("BOUND") == arb(2) ** 996
    assert G.constant("HALVES") == arb(2) ** 51
    assert G.constant("INTEGERS") == arb(2) ** 52
    assert G.constant("F32_OVERFLOW") == G.OMEGA32
    assert G.literal("F32_CLIFF", "1.0e30") == arb("1e30")
    # Symmetric Fast2Sum: for 8 <= u <= v, negative >= 15 ln 2 + 0.5 ln 16 = 17 ln 2 > 12 |positive|.
    min_negative = 17 * LN2
    max_positive = (2 * PI).log() / 2 + arb(2) / 96
    assert lower(min_negative / max_positive) > 12
    # Difference Fast2Sum: for v >= 8 and u >= 0.5 ulp(v) >= 2^-53 v,
    # sum >= u((v - 0.5)/(v + u) + ln v - 1) > 2 * 2^-53 v, while |gap| <= u/(12 v^2) + 2^-52/(12 v).
    min_sum = 2 * U * 8
    max_gap = (U * 8) / (12 * 64) + 2 * U / (12 * 8)
    assert lower(min_sum / max_gap) > 500
    # Binary32 fast32 underflow / overflow / cliff guards:
    # exp(-105 * (1 - 2^-35)) < 2^-150 (rounds to 0 in binary32);
    # exp(89 * (1 - 2^-35)) > Omega_32 (overflows to inf in binary32);
    # F32_CLIFF / Omega_32 > 2^-28 exceeds the relative error of fast32.
    assert (-arb(105) * (1 - arb(2) ** -35)).exp() < arb(2) ** -150
    assert (arb(89) * (1 - arb(2) ** -35)).exp() > G.OMEGA32
    assert arb("1e30") / G.OMEGA32 > arb(2) ** -29
    print("invariants: Fast2Sum ratios (>12, >500) and fast32 underflow/overflow/cliff verified")


def positive_abs_error(dekker: bool, active_cap: arb) -> tuple[arb, arb]:
    """Worst absolute error eta and low-word bound of `Beta::positive(u, v)`
    whenever |ln B(u, v)| <= active_cap and u, v < 2^996."""
    grow = growth_error(dekker)
    # 1. v < 8 (w < 16): ln Gamma(u) + ln Gamma(v) - ln Gamma(w).
    # For u in [2^-1021, 1/2), ln Gamma(u) = ln Gamma(1 + u) - ln u with |ln u| <= 708;
    # for [1/2, 8), bounded by central rows; for w in [8, 16), Stirling.
    gamma_table_abs = arb(0)
    for j in range(G.ROWS):
        c, h = G.row_interval(j)
        sigma = arb(2) ** (j // 16 - 54)
        rel, r_low, _ = G.row64(j, dekker, sigma)
        err = G.assembly(rel, r_low, 2 * U * (1 + U), 3 * U * U, dekker)
        gamma_table_abs = max(gamma_table_abs, upper(err * abs(arb(c, h).lgamma())))
    u_small_abs = gamma_table_abs + G.EXTENDED_SUM[dekker] * 708 + 4 * U * U * 708
    w_stirling_abs = max(G.stirling64(a, b, dekker, True, G.EXTENDED_SUM[dekker])[0]
                         for a, b in G.stirling_grid(arb(8), arb(16)))
    branch1 = u_small_abs + gamma_table_abs + max(gamma_table_abs, w_stirling_abs) + 6 * U * U * 740
    # 2. u < 8 <= v: ln Gamma(u) + difference(u, v, w).
    # (v - 0.5) ln(1 + u/v) < 8; for u < 1/2, u(ln w - 1) < 345, and for 1/2 <= u < 8,
    # ln Gamma(u) < 8.53 so u(ln w - 1) <= active_cap + 9.
    mu_err, _ = G.correction64(arb(8), dekker)
    weighted1_err = 8 * (grow + (8 if dekker else 5) * U * U) + arb(2) ** -78
    second_cap = max(arb(345), active_cap + 9)
    second_err = second_cap * (G.EXTENDED_SUM[dekker] + (8 if dekker else 5) * U * U)
    diff_err = weighted1_err + second_err + 2 * mu_err + 6 * U * U * second_cap
    branch2 = max(u_small_abs + 345 * (G.EXTENDED_SUM[dekker] + 8 * U * U) + weighted1_err + 2 * mu_err + 8 * U * U * 1055,
                  gamma_table_abs + diff_err + 4 * U * U * (second_cap + 9))
    # 3. 8 <= u <= v: symmetric(u, v, w).
    # negative = (u - 0.5) ln(1 + v/u) + (v - 0.5) ln(1 + u/v) + 0.5 ln w <= active_cap + 1.
    neg_cap = active_cap + 1
    sym_logs_err = neg_cap * (grow + G.EXTENDED_SUM[dekker] / 2 + (10 if dekker else 6) * U * U) + arb(2) ** -78
    const_words = G.read("LOG_ROOT_TWO_PI")[0]
    const_err = abs((2 * PI).log() / 2 - value(const_words[0]) - value(const_words[1]))
    branch3 = sym_logs_err + 3 * mu_err + const_err + 8 * U * U * neg_cap
    worst = upper(max(branch1, branch2, branch3))
    low_bound = upper(4 * U * (active_cap + 710))
    return worst, low_bound


def sine_log_error(dekker: bool, summed: bool) -> arb:
    """Absolute error of `Beta::sine_logarithm` on |ln|S|| <= 40."""
    # Angle::half_turns: HALF_TURNS[dekker] * U; with LOW, `scale_double(f_low, PI)`
    # times `(cosine, cosine_low)` summed in double words keeps sin(pi(f + f_low))
    # within HALF_TURNS[dekker] * U + 10 u^2 even when f in {-1, 0, 1} and sin(pi f) = 0.
    trig = G.HALF_TURNS[dekker] * U + (12 * U * U if summed else 2 * U * U)
    log_err = G.EXTENDED_SUM[dekker] * 40
    return upper(-(1 - trig).log() + log_err + 4 * U * U * 40)


def binary64() -> tuple[arb, arb]:
    """Worst binary64 relative error before last rounding and subnormal ULP bound."""
    log_pi_err = tables()
    worst = arb(0)
    cold_worst = arb(0)
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        pos_direct, _ = positive_abs_error(dekker, arb(746))
        pos_refl, _ = positive_abs_error(dekker, arb(790))
        s_plain = sine_log_error(dekker, False)
        s_sum = sine_log_error(dekker, True)
        # Positive path:
        e_pos = G.exponential(pos_direct, dekker)
        # Reflection fast paths (3 regimes):
        r1 = log_pi_err + s_plain + G.EXTENDED[dekker] * 37 + pos_refl + 8 * U * U * 790
        r2 = s_sum + s_plain + pos_refl + 6 * U * U * 790
        r3 = log_pi_err + s_sum + 2 * s_plain + G.EXTENDED_SUM[dekker] * 38 + pos_refl + 12 * U * U * 790
        e_refl = G.exponential(max(r1, r2, r3), dekker)
        # Cold paths (`Dekker`): sorted (either `positive` up to 1405 or `ln Gamma(u) - u ln v`
        # for v >= 2^996 where |ln B| <= 1405 => u <= 3, u ln v <= 2080) and reflected_cold.
        pos_cold, _ = positive_abs_error(True, arb(1405))
        sorted_far = arb(2) ** -58 + G.EXTENDED_SUM[True] * 2080 + 8 * U * U * 2080
        sorted_abs = max(pos_cold, sorted_far)
        cold_refl = log_pi_err + sine_log_error(True, True) + 2 * sine_log_error(True, False) + sorted_abs + 14 * U * U * 1450
        e_cold = G.exponential(max(sorted_abs, cold_refl), True)
        # Tiny path (`Dekker`): 1/small for |other| >= 2^-60 (omitted |small * psi(other)| < 2^-899),
        # or Wide (s + o)/(s * o) for |other| < 2^-60 (omitted gamma*(|s| + |o|) < 0.6 * 2^-59).
        e_tiny = arb("0.6") * arb(2) ** -59 + 10 * U * U
        top = max(e_pos, e_refl, e_cold, e_tiny)
        worst = max(worst, top)
        cold_worst = max(cold_worst, top if dekker else arb(0))
        print(f"binary64 {label}: pos 2^{log2(e_pos)}, refl 2^{log2(e_refl)}, cold 2^{log2(e_cold)}")
    subnormal = upper(arb(3) / 4 + cold_worst / U / 2)
    return worst, subnormal


def binary32() -> arb:
    """Worst binary64 relative error of `Beta::fast32` on ±[2^-14, 2^14)."""
    # `positive32(u, v)` uses three `lgamma32` values for v < 8. For
    # u < 8 <= v, the main terms have magnitudes at most 115 for
    # u * (ln w - 1) and 8 for (v - 0.5) * ln(1 + u/v).
    # For 8 <= u <= v, bound the logarithmic terms by the unsaturated window
    # (-105, 89), allowing for the sine logarithms (magnitude < 18) and the
    # real logarithm (magnitude < 11) in the three reflection formulas.
    logs_cap = arb(125)
    pos32_abs = logs_cap * (G.NARROW_LOG + 3 * U) + 3 * arb(2) ** arb("-42.46") * 9 + 12 * U * logs_cap
    # Reflection sines in `fast32`: up to 3 `sine_cosine_binary32` (2^-45.06) and 3 `evaluate32` logs (|ln|sin|| < 18).
    trig32 = 3 * arb(2) ** arb("-45.06") + 4 * G.NARROW_LOG * 18 + 10 * U * 130
    total_abs = pos32_abs + trig32
    rel32 = upper((total_abs.exp() - 1) * (1 + G.NARROW_EXP) + G.NARROW_EXP)
    print(f"binary32 fast32: |err(L)| <= 2^{log2(total_abs)}, rel <= 2^{log2(rel32)}")
    return rel32


def main() -> None:
    G.SOURCE = (
        TABLES.read_text(encoding="utf-8")
        + (HERE / "beta.rs").read_text(encoding="utf-8")
        + (HERE / "beta_reflection.rs").read_text(encoding="utf-8")
        + (HERE.parent.parent / "tables" / "eulerian" / "gamma.rs").read_text(encoding="utf-8")
        + (HERE.parent.parent / "tables" / "eulerian" / "polygamma.rs").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        G.tables()
        G.extended_errors()
    invariants()
    wide, subnormal = binary64()
    narrow = binary32()
    assert wide / U < arb(2) ** -3
    assert subnormal < arb(3) / 4 + arb(2) ** -4
    assert narrow / U32 < arb(2) ** -11
    print(f"beta bounds: binary64 <= 0.5 + 2^{log2(wide / U)} < 0.5 + 2^-3 ULP (subnormal {subnormal.str(5, radius=False)} < 0.75 + 2^-4),"
          f" binary32 <= 0.5 + 2^{log2(narrow / U32)} < 0.5 + 2^-11 ULP")


if __name__ == "__main__":
    main()
