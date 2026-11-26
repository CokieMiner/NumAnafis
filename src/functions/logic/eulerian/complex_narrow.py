"""Certify the thresholds, Stieltjes remainders, underflow/overflow cliff
guards, and binary32 mixed ULP bounds of `complex_narrow.rs`
(`complex_narrow.md`).

The words are read from `tables/eulerian/gamma.rs`, `tables/eulerian/beta.rs`,
`tables/eulerian/polygamma.rs`, `tables/eulerian/complex_polygamma.rs`, and
`complex_narrow.rs`; helpers are loaded from `polygamma.py` and `gamma.py`.

1. Window constants and guards: `TINY32 = 2^-20`, `BETA_MIN32 = 2^-14`,
   `LIMIT32 = 64.0`, `LARGE32 = 2^20`, `GUARD = 2^-200`, `F32_OVERFLOW`,
   `F32_CLIFF = 1e31`, `exp_cis32` underflow (-106), overflow (126), and trig
   sign margin (1e-6).
2. Stieltjes remainders of the truncated single-word series on Re w >= 8 or
   (Re w >= 1/2 and Im w >= 10):
   - `stirling32` (c_0..c_6): |R_7(w)| <= |c_7| |w|^-15 sec^16(arg(w)/2);
   - `polygamma_right32` (a_1..a_8): |R_9^(m)(w)| <= |a_9^(m)| |w|^(-18 - m) sec^(20 + m)(arg(w)/2).
3. Single-word binary64 error propagation narrowed to `Complex<f32>` across
   `fast_gamma32` (`gamma`, `lgamma`), `fast_polygamma32` (`m = 0, 1, 2`), and
   `fast_beta32`, for both `Fma` and `Dekker`.

Every certified quantity is a ball of python-flint `arb`.

Run: .venv/bin/python -I complex_narrow.py
"""

import importlib.util
from pathlib import Path

from flint import arb

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location(
    "polygamma", HERE / "polygamma" / "polygamma.py"
)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
G = P.G
U, U32, PI, LN2 = G.U, G.U32, G.PI, G.LN2
upper, log2 = G.upper, G.log2
NARROW_LOG = G.NARROW_LOG
NARROW_EXP = G.NARROW_EXP
NARROW_TRIG = arb(2) ** arb("-45.06")
NARROW_HYP = arb(2) ** arb("-45.14")
NARROW_ATAN = arb(2) ** arb("-45.80")


def guards_and_stieltjes() -> tuple[arb, list[arb]]:
    """Certify `complex_narrow.rs` constants, `exp_cis32` guards, and truncated
    Stieltjes remainders on Re w >= 8 or (Re w >= 1/2 and Im w >= 10)."""
    assert G.constant("TINY32") == arb(2) ** -20
    assert G.constant("BETA_MIN32") == arb(2) ** -14
    assert G.literal("LIMIT32", "64.0") == 64
    assert "const LARGE32: f64 = 1_048_576.0;" in G.SOURCE
    assert G.constant("GUARD") == arb(2) ** -200
    assert G.constant("F32_OVERFLOW") == G.OMEGA32
    assert G.literal("F32_CLIFF", "1.0e31") == arb("1e31")
    # exp_cis32 underflow / overflow / sign / cliff safety:
    # re <= -106 => e^re < 2^-152.9 < 0.5 * 2^-149 (both components round to ±0.0_f32);
    # re >= 126 with |cos|, |sin| > 1e-6 => e^126 * 1e-6 > Omega_32 (both overflow to ±inf);
    # 1e-6 >> NARROW_TRIG (2^-45.06), so sign of cos and sin is exact;
    # F32_CLIFF / Omega_32 > 2^-25.2 exceeds the worst relative error of fast_gamma32 / fast_beta32.
    assert (-arb(106) * (1 - arb(2) ** -30)).exp() < arb(2) ** -152
    assert (arb(126) * (1 - arb(2) ** -30)).exp() * arb("1e-6") > G.OMEGA32
    assert arb("1e-6") > 1000 * NARROW_TRIG
    assert arb("1e31") / G.OMEGA32 > arb(2) ** arb("-25.2")
    # log_sine32 and polygamma_reflection32 y >= 10 and y >= 24 cutoffs:
    q10 = (-20 * PI).exp()
    assert upper(2 * q10 / (1 - q10)) < arb(2) ** -89
    assert upper(8 * PI**3 * (-48 * PI).exp()) < arb(2) ** -208

    # Stieltjes |R_7(w)| for stirling32 (after c_6, so k = 7):
    c7 = abs(G.stirling_coefficient(7))
    gamma_stieltjes = arb(0)
    for k in range(256):
        y = arb(64) * arb(2 * k + 1) / 512 + arb(0, arb(64) / 512)
        mod = (arb(64) + y * y).sqrt()
        gamma_stieltjes = max(gamma_stieltjes, upper(c7 * mod**-15 * (2 * mod / (mod + 8)) ** 8))
    for k in range(256):
        y = arb(10) + arb(54) * arb(2 * k + 1) / 512 + arb(0, arb(54) / 512)
        mod = (arb("0.25") + y * y).sqrt()
        gamma_stieltjes = max(gamma_stieltjes, upper(c7 * mod**-15 * (2 * mod / (mod + arb("0.5"))) ** 8))
    gamma_stieltjes = max(gamma_stieltjes, upper(c7 * arb(64) ** -15 * arb(2) ** 8))
    assert gamma_stieltjes < arb(2) ** -43

    # Stieltjes |R_9^(m)(w)| relative to |w|^(-m) (and ln|w| for m = 0) after k = 8:
    poly_stieltjes = []
    for m in range(3):
        a9 = abs(P.coefficient(m, 9))
        worst = arb(0)
        for k in range(256):
            y = arb(64) * arb(2 * k + 1) / 512 + arb(0, arb(64) / 512)
            mod = (arb(64) + y * y).sqrt()
            rem = a9 * mod**-18 * (2 * mod / (mod + 8)) ** (10 + arb(m) / 2)
            if m == 0:
                rem /= mod.log()
            worst = max(worst, upper(rem))
        for k in range(256):
            y = arb(10) + arb(54) * arb(2 * k + 1) / 512 + arb(0, arb(54) / 512)
            mod = (arb("0.25") + y * y).sqrt()
            rem = a9 * mod**-18 * (2 * mod / (mod + arb("0.5"))) ** (10 + arb(m) / 2)
            if m == 0:
                rem /= mod.log()
            worst = max(worst, upper(rem))
        far = a9 * arb(64) ** -18 * arb(2) ** (10 + arb(m) / 2)
        worst = max(worst, upper(far))
        assert worst < arb(2) ** -38
        poly_stieltjes.append(worst)
    print(f"Stieltjes32: gamma <= 2^{log2(gamma_stieltjes)}, polygamma <= "
          + ", ".join(f"m={m}: 2^{log2(v)}" for m, v in enumerate(poly_stieltjes)))
    return gamma_stieltjes, poly_stieltjes


def error_sums(gamma_stieltjes: arb, poly_stieltjes: list[arb]) -> dict[str, arb]:
    """Certify binary32 ULP(S) bounds for `gamma`, `lgamma`, `polygamma` (0..2),
    and `beta`."""
    # 1. `fast_gamma32` (`GAMMA` on (-64, 64)^2; `fast_beta32` on (-64, 64)^4 with s in (-128, 128)^2):
    def exp32_eta(cap: arb) -> arb:
        w_max = (cap * cap + cap * cap).sqrt()
        lnw = w_max.log()
        rad_err = arb("0.5") * (NARROW_LOG * 2 * lnw + 4 * U)
        ang_err = NARROW_ATAN + 2 * U
        stirl_re = w_max * rad_err + w_max * ang_err + gamma_stieltjes + 24 * U * w_max * lnw
        stirl_im = w_max * ang_err + w_max * rad_err + gamma_stieltjes + 24 * U * w_max * PI
        rec_re = arb("0.5") * NARROW_LOG * 40 + 30 * U * 20
        rec_im = NARROW_ATAN + 30 * U * PI
        trig_err = max(NARROW_TRIG, NARROW_HYP + 32 * U)
        sine_re = trig_err + NARROW_LOG * 30 + 10 * U * 205
        sine_im = NARROW_ATAN + 2 * trig_err + 10 * U * PI
        a_err = stirl_re + rec_re + sine_re
        b_err = stirl_im + rec_im + sine_im
        return upper((a_err * a_err + b_err * b_err).sqrt())

    eta_gamma = exp32_eta(arb(65))
    eta_beta = 2 * exp32_eta(arb(65)) + exp32_eta(arb(129)) + 8 * U * 900
    delta_exp = NARROW_EXP + NARROW_TRIG + 4 * U
    # Check F32_CLIFF > (delta_exp + eta_beta) * Omega_32!
    assert arb("1e31") / G.OMEGA32 > 10 * (delta_exp + eta_beta)
    gamma_ulp = upper(arb("1.5") * (delta_exp + (1 + delta_exp) * eta_gamma * (1 + eta_gamma)) / U32)
    beta_ulp = upper(arb("1.5") * (delta_exp + (1 + delta_exp) * eta_beta * (1 + eta_beta)) / U32)

    # 2. `fast_gamma32` (`LOGARITHM` on (-2^20, 2^20)^2): error relative to S = |ln Gamma| + |z|(1 + |ln|z||) + 1:
    lgamma_rel = max(eta_gamma, NARROW_LOG + NARROW_ATAN + NARROW_TRIG + NARROW_HYP + 40 * U)
    lgamma_ulp = upper(arb("1.5") * lgamma_rel / U32)

    # 3. `fast_polygamma32` (orders 0, 1, 2 on (-2^20, 2^20)^2):
    poly_ulp = []
    for m in range(3):
        asym_rel = poly_stieltjes[m] + (NARROW_LOG + NARROW_ATAN if m == 0 else 0) + 40 * U
        rec_rel = 36 * U
        refl_rel = (2 * m + 3) * max(NARROW_TRIG, NARROW_HYP + 32 * U) + NARROW_EXP + 24 * U
        tot_rel = max(asym_rel, rec_rel, refl_rel) + 6 * U
        poly_ulp.append(upper(arb("1.5") * tot_rel / U32))

    out = {
        "gamma": gamma_ulp,
        "lgamma": lgamma_ulp,
        "digamma": poly_ulp[0],
        "trigamma": poly_ulp[1],
        "tetragamma": poly_ulp[2],
        "beta": beta_ulp,
    }
    print("complex_narrow certified ULP(S) excesses: "
          + ", ".join(f"{k}: 0.5 + 2^{log2(v)}" for k, v in out.items()))
    assert out["gamma"] < arb(2) ** -8
    assert out["lgamma"] < arb(2) ** -9
    assert out["digamma"] < arb(2) ** -16
    assert out["trigamma"] < arb(2) ** -16
    assert out["tetragamma"] < arb(2) ** -14
    assert out["beta"] < arb(2) ** -7
    return out


def main() -> None:
    G.SOURCE = (
        (HERE.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
        + (HERE.parent / "tables" / "eulerian" / "gamma.rs").read_text(encoding="utf-8")
        + (HERE.parent / "tables" / "eulerian" / "polygamma.rs").read_text(encoding="utf-8")
        + (HERE / "complex_narrow.rs").read_text(encoding="utf-8")
    )
    g_st, p_st = guards_and_stieltjes()
    error_sums(g_st, p_st)


if __name__ == "__main__":
    main()
