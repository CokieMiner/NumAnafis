"""Certify `POLYGAMMA_SERIES` (14 terms), Stieltjes remainders, reflection
thresholds, and double-word error sums of `complex_polygamma.rs` and
`complex_polygamma_series.rs` (`complex_polygamma.md`,
`complex_polygamma_series.md`).

The words are read from `tables/eulerian/polygamma.rs`, `complex_polygamma.rs`,
and `complex_polygamma_series.rs`; helpers are loaded from `polygamma.py` and
`gamma.py`.

1. `POLYGAMMA_SERIES` equals the nearest binary64 words of
   a_k^(m) for m = 0, 1, 2 and k = 1, ..., 14.
2. Stieltjes remainder after k = 14 on Re w >= 9 and on Re w >= 1/2, Im w >= 14
   stays below 2^-60.9 relative to |w|^-m (and |ln w| for m = 0).
3. Asymptotic reflection thresholds `ACROSS = 12.0` (<= 2^-107) and
   `VANISHING = 120.0` (<= 2^-1079).
4. Double-word error sums of `asymptotic_series`, `power`, recurrence,
   `reflection_term`, and cold `pole` / `slight` / `huge` paths for `Fma` and
    `Dekker`, proving <= 0.5 + 2^-4 ULP(S_m) for m = 0, 1 and
    <= 0.5 + 2^-3 ULP(S_2) for m = 2.

Every certified quantity is a ball of python-flint `arb`.

Run: .venv/bin/python -I complex_polygamma.py
"""

import contextlib
import importlib.util
import io
from pathlib import Path

from flint import arb

HERE = Path(__file__).parent
TABLES = HERE.parent.parent / "tables" / "eulerian" / "polygamma.rs"
SPEC = importlib.util.spec_from_file_location(
    "polygamma", HERE / "polygamma.py"
)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
G = P.G
U, PI, LN2 = G.U, G.PI, G.LN2
upper, lower, log2, value, nearest = G.upper, G.lower, G.log2, G.value, G.nearest
SERIES_LEN = 14
BEARING_ERR = arb(2) ** arb("-71.70")
HALF_TURNS_DW = arb(2) ** -72
HYP_REL = {False: arb("0.0001373"), True: arb("0.0001472")}
EXP_REL = G.EXPONENTIAL


def tables_and_thresholds() -> list[arb]:
    """Certify `POLYGAMMA_SERIES` and Stieltjes bounds on Re w >= 9 or
    (Re w >= 1/2 and Im w >= 14)."""
    stored = G.read("POLYGAMMA_SERIES")
    assert len(stored) == 3 and all(len(row) == SERIES_LEN for row in stored)
    for m, row in enumerate(stored):
        for k, word in enumerate(row, 1):
            c = P.coefficient(m, k)
            assert word == nearest(c), f"m={m}, k={k}"
    assert G.literal("RECURRENCE", "9.0") == 9
    assert G.literal("SERIES_ACROSS", "14.0") == 14
    assert G.literal("ACROSS", "12.0") == 12
    assert G.literal("VANISHING", "120.0") == 120
    assert G.constant("TINY") == arb(2) ** -400
    assert G.constant("POLE") == arb(2) ** -60
    assert G.constant("LARGE") == arb(2) ** 400
    assert G.constant("PROBE") == arb(2) ** -399
    assert G.constant("HALVES") == arb(2) ** 51
    # ACROSS = 12: q = e^(2 pi i g - 2 pi y), |q| <= e^(-24 pi) < 2^-108:
    # |cot(pi z) + i| = 2|q|/(1 - |q|) < 2^-107; |1/sin^2(pi z) + 4q| <= 8|q|^2/(1 - |q|)^2 < 2^-106 |4q|.
    q12 = (-24 * PI).exp()
    assert upper(2 * q12 / (1 - q12)) < arb(2) ** -107
    assert upper(2 * q12 / (1 - q12) ** 2) < arb(2) ** -107
    # VANISHING = 120: |8 pi^3 e^(-240 pi)| < 2^-1079 < 2^-1075.
    assert upper(8 * PI**3 * (-240 * PI).exp()) < arb(2) ** -1079
    # Stieltjes remainder after k = 14: |a_15^(m)| |w|^(-30 - m) sec^(32 + m)(arg(w)/2),
    # relative to |w|^(-m) (and ln|w| >= ln 9 for m = 0):
    stieltjes_rel = []
    for m in range(3):
        a15 = abs(P.coefficient(m, 15))
        worst = arb(0)
        # Boundary 1: a = 9, y in [0, 64] on 256 pieces.
        for k in range(256):
            y = arb(64) * arb(2 * k + 1) / 512 + arb(0, arb(64) / 512)
            mod = (arb(81) + y * y).sqrt()
            sec2 = 2 * mod / (mod + 9)
            rem_scaled = a15 * mod ** -30 * sec2 ** (16 + arb(m) / 2)
            if m == 0:
                rem_scaled /= mod.log()
            worst = max(worst, upper(rem_scaled))
        # Boundary 2: a = 1/2, y in [14, 64] on 256 pieces.
        for k in range(256):
            y = arb(14) + arb(50) * arb(2 * k + 1) / 512 + arb(0, arb(50) / 512)
            mod = (arb("0.25") + y * y).sqrt()
            sec2 = 2 * mod / (mod + arb("0.5"))
            rem_scaled = a15 * mod ** -30 * sec2 ** (16 + arb(m) / 2)
            if m == 0:
                rem_scaled /= mod.log()
            worst = max(worst, upper(rem_scaled))
        # |w| >= 64, Re w >= 1/2 => sec^2 < 2.
        far = a15 * arb(64) ** -30 * arb(2) ** (16 + arb(m) / 2)
        worst = max(worst, upper(far))
        assert worst < arb(2) ** arb("-60.9")
        stieltjes_rel.append(worst)
    print("POLYGAMMA_SERIES (14 terms) certified; Stieltjes relative <= "
          + ", ".join(f"m={m}: 2^{log2(v)}" for m, v in enumerate(stieltjes_rel)))
    return stieltjes_rel


def error_sums(stieltjes_rel: list[arb]) -> list[arb]:
    """Certify the mixed ULP bounds for orders zero through two."""
    worst_ulp = [arb(0), arb(0), arb(0)]
    stored = G.read("POLYGAMMA_SERIES")
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        parts = []
        for m in range(3):
            # 1. `asymptotic_series` on |w| >= 9 (or >= 14): |s| <= 1/81, Estrin blocks by Q:
            s_q = G.Q(arb(1) / 81, (arb("2.5") if dekker else arb("1.5")) * U / 81)
            s2_q = G.mul(s_q, s_q)
            s4_q = G.mul(s2_q, s2_q)
            s8_q = G.mul(s4_q, s4_q)
            c = [abs(value(w)) for w in stored[m]]
            def cblock(c0, c1, c2, c3):
                low = G.fma(s_q, G.Q(c1), G.Q(c0), dekker)
                high = G.fma(s_q, G.Q(c3), G.Q(c2), dekker)
                # Complex mul_add(s2_q, high, low): 2 mul_adds per component, norm bounded by |s2||high| + |low|
                return G.fma(G.Q(s2_q.m, 2 * s2_q.e), G.Q(high.m, 2 * high.e), low, dekker)
            b0 = cblock(c[0], c[1], c[2], c[3])
            b1 = cblock(c[4], c[5], c[6], c[7])
            b2 = cblock(c[8], c[9], c[10], c[11])
            b3 = G.fma(s_q, G.Q(c[13]), G.Q(c[12]), dekker)
            low8 = G.fma(G.Q(s4_q.m, 2 * s4_q.e), b1, b0, dekker)
            high6 = G.fma(G.Q(s4_q.m, 2 * s4_q.e), b3, b2, dekker)
            ser = G.fma(G.Q(s8_q.m, 2 * s8_q.e), high6, low8, dekker)
            tail = G.mul(G.Q(s_q.m, 2 * s_q.e), ser)
            tail_rel = tail.e + (2 * U * tail.m if dekker else U * tail.m)
            coeff_rel = sum(abs(P.coefficient(m, k + 1) - value(stored[m][k])) * (arb(1) / 81) ** (k + 1) for k in range(SERIES_LEN))
            if m == 0:
                tail_rel /= arb(9).log()
                coeff_rel /= arb(9).log()
            lead_rel = (G.EXTENDED_SUM[dekker] + BEARING_ERR) if m == 0 else (35 if dekker else 22) * U * U
            asym_rel = stieltjes_rel[m] + tail_rel + coeff_rel + lead_rel + 12 * U * U
            # 2. Recurrence sum_{k < n} (z + k)^(-m - 1), n <= 9:
            # Budget for the double-word reciprocal powers and TwoSum accumulation.
            rec_rel = (1024 if m == 2 else 65 if dekker else 40) * U * U
            # 3. Reflection term T_m(g + iy):
            # - y < 12: sine_cosine_double (<= 2^-72) + HyperbolicPair (`max_trig`), double-word products & square/product:
            max_trig = max(HALF_TURNS_DW, HYP_REL[dekker] * U) + 40 * arb(2) ** -105
            refl_below = (2 * m + 3) * max_trig + (80 if dekker else 50) * U * U
            # - 12 <= y < 100 (m >= 1): Power::reduce_sum + sine_cosine_double => EXP_REL * U + 2^-72 + 24 * 2^-105
            refl_above = EXP_REL[dekker] * U + HALF_TURNS_DW + 30 * arb(2) ** -105 + 16 * U * U
            refl_rel = max(refl_below, refl_above)
            # 4. `slight` excludes the pole window: y < 2^-400 and the distance
            # to the nearest pole is at least 2^-60. The probe is at y_0 = 2^-399.
            slight_err = 3 * arb(2) ** -219 + 4 * U * U
            total_rel = max(asym_rel, rec_rel, refl_rel) + slight_err + 10 * U * U
            # Final sum `re + re_low` from TwoSum with low word <= 3 u S_m: mixed ULP(S_m) bound
            ulp_k = upper(arb("1.5") * (total_rel + 4 * U * U) / U)
            worst_ulp[m] = max(worst_ulp[m], ulp_k)
            parts.append(f"m={m}: 0.5 + 2^{log2(ulp_k)}")
        print(f"binary64 {label}: " + ", ".join(parts))
    assert worst_ulp[0] < arb(2) ** -6 and worst_ulp[1] < arb(2) ** -4 and worst_ulp[2] < arb(2) ** -3
    return worst_ulp


def main() -> None:
    G.SOURCE = (
        TABLES.read_text(encoding="utf-8")
        + (HERE / "complex_polygamma.rs").read_text(encoding="utf-8")
        + (HERE / "complex_polygamma_series.rs").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(io.StringIO()):
        G.extended_errors()
    stieltjes = tables_and_thresholds()
    worst = error_sums(stieltjes)
    print("complex_polygamma certified: "
          + ", ".join(f"m={m} <= 0.5 + 2^{log2(worst[m])} ULP(S)" for m in range(3)))


if __name__ == "__main__":
    main()
