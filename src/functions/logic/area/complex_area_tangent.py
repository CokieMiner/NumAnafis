"""Certify the error sums of the complex inverse tangents in
`complex_area_tangent.rs` (`complex_area_tangent.md`).

The logarithm models `general` and `near` come from `complex.py` (with
`log.py`), and the angle model from `arctangent.py`, both loaded by path.

1. The double words of the fast path, for both multipliers: A = (1 - a)^2 + b^2
   (relative error eps_A, low word at most lambda_A A_h), t = 4a/A (low word
   at most lambda_t t, error at most eps_t t), the low word of 1 + t and its
   error, and D = 1 - a^2 - b^2 for |1 - n| >= 2^-30 (relative error eps_D).
2. The real part ln(1 + t)/4: `general` for t > 2^-20 and `near` (the series
   to t^3) for t in [2^-743, 2^-20], with the bounds of item 1.
3. The imaginary part: `Slope::of` (`arctangent.py`) for every row with the
   low word of D (|t_l| <= 3.03u t, the quotient within 8.5u^2 t) and the
   mirror pi - angle, plus eps_D (fast path) or 2u^2 (exact D).
4. The cold path: ln(b/2)/2 at the pole for |k| >= 249, the scaled quotients
   (relative 2^-98), and pi/2 and pi/4 at least 2^-55 from a rounding
   boundary, so that perturbations below 2^-190 keep RN(pi/2) and RN(pi/4).
5. Binary32: the cold path narrows the binary64 value; the fast path forms
   D and t in binary64 from the exact squares (relative errors eps_D and
   eps_t), takes ln(1 + t) from the binary32 `ln_1p` of `log.py` with
   0 <= k <= 301, and the angle from the binary32 `Slope::of32` of
   `arctangent.py`.

Every quantity is a ball of python-flint `arb`, which rounds outward; each
rounding adds u times the bound on its operand magnitude plus the propagated
error, as in `complex.py`.

Run: .venv/bin/python -I complex_area_tangent.py
"""

import contextlib
import importlib.util
import io
from pathlib import Path

from flint import arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
HERE = Path(__file__).parent


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def double_words(dekker: bool) -> dict:
    """The bounds of item 1, relative to the exact values; `Dekker` rounds each
    product of a fused operation first."""
    extra = 1 if dekker else 0
    # A = m^2 + 2 m m_l + m_l^2 + b^2 against P = m^2 + b^2, with
    # |m_l| <= u|m|, |g_e| <= u m^2, |f| <= u b^2, |e_A| <= u(g + q):
    # c1 = RN(g_e + f), c2 = RN(2 m m_l + c1), A_l = RN(e_A + c2).
    c1 = U * (1 + U)
    c2 = (2 * U + c1) * (1 + U)
    low_a = (U * (1 + U) + c2) * (1 + U)
    eps_a = (U * U + U * c1 + U * (2 * U + c1) + extra * U * 2 * U + U * low_a) / (1 - 2 * U)
    lambda_a = low_a / (1 - U) ** 2
    # tau = RN(4a RN(1/A_h)) within 2.01u tau of 4a/A_h; w = rho - tau A_l with
    # rho = 4a - tau A_h exact; tau_l = RN(RN(w) RN(1/A_h)).
    quotient = 2 * U + U * U
    w = (quotient + lambda_a) * (1 + quotient)
    lambda_t = w * (1 + U) ** 3 * (1 + extra * U)
    eps_t = w * (3 * U + extra * U + lambda_a) * (1 + 4 * U) + eps_a * (1 + lambda_t)
    # 1 + t = s + g exactly (|g| <= us), l = RN(g + tau_l).
    low = (U + lambda_t) * (1 + U)
    double_word = U * (U + lambda_t) + eps_t * (1 + lambda_t)
    # D: c = RN(e + f), rest = RN(e_n + c), low = RN(e_d - rest) for
    # S = p + q <= 1 + |d|(1 + u) and |d| >= 2^-30.
    d = arb(2) ** -30
    s = 1 + d * (1 + U)
    error_d = U * U * s + U * 2.01 * U * s + U * (U * d + 2.02 * U * s)
    eps_d = error_d / (d * (1 - U) - 2.02 * U * s)
    return {"eps_A": eps_a, "lambda_A": lambda_a, "lambda_t": lambda_t, "eps_t": eps_t,
            "low": low, "double_word": double_word, "eps_D": eps_d}


def bearing(arctangent, rows: list[dict], dekker: bool) -> arb:
    """The relative error of `Bearing::inside` with a low word |x_l| <= u|x|:
    `arctangent.angle64` with |t_l| <= 3.03u t and the quotient within
    8.5u^2 t."""
    return arctangent.angle64(rows, 3.03 * U, 8.5 * U * U, dekker)


def narrow_words(dekker: bool) -> dict:
    """The relative errors of D and t in the binary32 fast path. D is
    RN(RN(1 - L) - S): one rounding for L in [1/4, 4]; for L < 1/4,
    1 - L <= 1.5 D; for L > 4, L - 1 <= |D|. A is RN(m^2 + b^2) (`Dekker`
    rounds m^2 first) with m = RN(1 - a), and t = RN(4a/A)."""
    eps_d = max(U, 1.5 * U + U * (1 + 1.5 * U), U + U * (1 + U))
    square = (1 + U) ** 2 * (1 + (U if dekker else 0)) - 1
    eps_a = square * (1 + U) + U
    eps_t = (U + eps_a) / (1 - eps_a)
    return {"eps_D": eps_d, "eps_t": eps_t}


def pole(log, const, poly64) -> arb:
    """ln(b/2) by `Reduction` with `Dekker` for |k| >= 249, against
    |ln(b/2)| >= |k| ln 2 - max|ln z|."""
    rho = log.TABLE_DATA["rho"]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))
    worst = arb(0)
    for k in (249, 1076):
        error, _ = log.binary64(rho, k, None, 0, const, poly64, True)
        worst = max(worst, upper(error / (k * LN2 - lmax)))
    return worst


def boundary(value: arb, exponent: int) -> arb:
    """The distance of value in [2^e, 2^(e+1)) to the nearest midpoint of
    binary64, relative to value."""
    unit = arb(2) ** (exponent - 52)
    scaled = value / unit
    fraction = scaled - scaled.floor()
    return upper(abs(fraction - arb("0.5")) * unit / value)


def main() -> None:
    complex_logarithm = load("logarithm/complex.py")
    arctangent = load("circular/arctangent.py")
    with contextlib.redirect_stdout(io.StringIO()):
        log, const, poly64, _ = complex_logarithm.setup()
        rows = arctangent.tables()
    claims = {"re": 7, "im": 8}
    top = arb(2) ** -20 * (1 + arb(2) ** -30)
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        bounds = double_words(dekker)
        assert bounds["lambda_A"] < 4.02 * U and bounds["lambda_t"] < 6.1 * U
        assert bounds["eps_t"] < 60 * U * U and bounds["double_word"] < 67 * U * U
        assert bounds["low"] < 7.11 * U and bounds["eps_D"] < arb(2) ** -73.6
        angle = bearing(arctangent, rows, dekker)
        # A subnormal RN(t^2) moves the series by 2^-1076 against t >= 2^-743.
        series = complex_logarithm.near(
            log, 0, dekker,
            [(d, bounds["eps_t"] * d) for d in (arb(2) ** -743, arb(2) ** -40, top)],
            low_word=bounds["lambda_t"]) + arb(2) ** -332
        cases = {
            "re, 1 + t": complex_logarithm.general(log, const, poly64, 0, dekker,
                                                   bounds["low"], bounds["double_word"]),
            "re, series": series,
            "im": angle + bounds["eps_D"] * (1 + angle),
            "im, exact D": angle + 2 * U * U * (1 + angle),
        }
        if dekker:
            cases["re, pole"] = pole(log, const, poly64) + arb(2) ** -500
        for case, delta in cases.items():
            excess = delta / U
            claim = claims[case[:2]]
            assert excess < arb(2) ** -claim, (case, label, log2(excess))
            print(f"binary64 {case:>12} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")
    # The scaled quotients: q = RN(p/q_h), the exact remainder, w = rho - q q_l
    # with two roundings, RN(w/q_h), and the dropped (q_l/q_h)^2 term.
    w = 3.11 * U
    quotient = w * 3 * U * (1 + 3 * U) + w * 2.1 * U * (1 + 2.1 * U)
    assert quotient < arb(2) ** -98, log2(quotient)
    print(f"scaled quotient: relative 2^{log2(quotient)} < 2^-98")
    # pi/2 and pi/4 lie at least 2^-55 (relative) from a rounding boundary.
    for name, value, exponent in (("pi/2", arb.pi() / 2, 0), ("pi/4", arb.pi() / 4, -1)):
        distance = boundary(value, exponent)
        assert distance > arb(2) ** -56, (name, log2(distance))
        print(f"{name}: a rounding boundary is 2^{log2(distance)} away")
    # Binary32, cold path: a binary64 value within (0.5 + 2^-7) ulp_53 = (0.5 + 2^-7) * 2^-29 ulp_24.
    narrow = (arb(1) / 2 + arb(2) ** -7) * arb(2) ** -29
    assert narrow < arb(2) ** -29
    print(f"binary32    cold: bound 0.5 + 2^{log2(narrow)} < 0.5 + 2^-29")
    # Binary32, fast path: 1 + t <= 2^300 (1 + u), so 0 <= k <= 301.
    with contextlib.redirect_stdout(io.StringIO()):
        log.POLY32 = [log.floats("LOG_POLYNOMIALS32")[4 * j : 4 * j + 4] for j in range(3)]
        _, poly32 = log.polynomials(log.TABLE_DATA["rho"])
        logarithm32 = log.binary32(const, poly32, 301)
    claims32 = {"re": 18, "im": 20}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        bounds = narrow_words(dekker)
        # A relative error eps in t or D moves ln(1 + t) or the angle by at
        # most eps/(1 - eps) of it (`complex_area_tangent.md`, Formulas).
        moved_t = bounds["eps_t"] / (1 - bounds["eps_t"])
        moved_d = bounds["eps_D"] / (1 - bounds["eps_D"])
        # A subnormal t^2 moves the polynomial by 2^-1075 against t >= 2^-405.
        real = logarithm32[("ln_1p", dekker)] * (1 + moved_t) + moved_t + arb(2) ** -670
        angle = arctangent.angle32(rows, dekker)
        cases = {"re": real, "im": angle * (1 + moved_d) + moved_d}
        for case, delta in cases.items():
            excess = delta * 2 ** 24
            claim = claims32[case]
            assert excess < arb(2) ** -claim, (case, label, log2(excess))
            print(f"binary32 {case:>7} {label:>6}: delta <= 2^{log2(delta)},"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")


if __name__ == "__main__":
    main()
