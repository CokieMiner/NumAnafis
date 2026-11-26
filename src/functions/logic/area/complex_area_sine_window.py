"""Certify the error sums of the fast path of the complex inverse sines in
`complex_area_sine_window.rs` (`complex_area_sine_window.md`).

The logarithm models `general` and `near` come from `complex.py` (with
`log.py`) and the angle model from `arctangent.py`, all loaded by path.

1. E = k - a^2 + b^2 (k = 1, or |z|^4 at 1/z): the rounding errors of its low
   terms and the error of k, against H = |1 - z^2| (or |z|^2 |1 - z^2|), next
   to the branch point (delta = |z - 1| < tau) and away from it.
2. The double words, for both multipliers: k, H^2, H, the larger root X,
   sqrt(X), the smaller root ab/sqrt(X), M, and t = 2M or 2M/k, with
   relative errors and low-word ratios.
3. The real part ln(1 + t)/2: `general` for t > 2^-20 and `near` for t in
   [2^-480, 2^-20].
4. The angle: `Bearing::inside` with a renormalized low word (as in
   `complex_area_tangent.py`) and the relative error of the root.
5. Binary32 (`parts32`), for both multipliers: E within eta H from the exact
   squares, then H, the larger root X, both roots, M, and t in one word each;
   the logarithm from the binary32 `ln_1p` of `log.py` with k <= 302, and the
   angle from the binary32 angle of `arctangent.py`.

Every quantity is a ball of python-flint `arb`, which rounds outward; each
rounding adds u times the bound on its operand magnitude plus the propagated
error, as in `complex.py`.

Run: .venv/bin/python -I complex_area_sine_window.py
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
# The split of the operands at delta = |z - 1| = 2^-25.
TAU = arb(2) ** -25


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shift(dekker: bool) -> dict:
    """Item 1: the bound eta on |E' - E|/H for both forms of E."""
    extra = 1 if dekker else 0
    # k = |z|^4 as k + k_l: n + n_e = s + o, n_l = RN(n_e + RN(e + f)),
    # n^2 = k + k_e, k_l = RN(2 n n_l + k_e); every low term is relative to n.
    n_l = 2 * U * (1 + U) ** 2
    n_l_error = U * U * (1 + U) + U * n_l
    k_l = (2 * n_l + U) * (1 + U)
    k_error = 2 * n_l_error + (2 * U * (1 + U)) ** 2 + U * k_l + extra * U * 2 * n_l
    # Away from the branch point (delta >= tau): the low terms of `rest` are
    # at most u(2 + 3r^2)(1 + 3u) (k = 1) or u(c4 r^4 + 4r^2)(1 + 8u) with
    # c4 = 2 + |k_l|/(u n^2) (k = |z|^4), and the error of k is at most its
    # relative bound times r^4. With H = |1 - z|·|1 + z|, H >= 1/2 for r <= 1/2,
    # H >= r^2/2 for r >= 2, and H >= tau otherwise (times r^2 at 1/z); the
    # middle range is the largest.
    c4 = 2 + k_l / U
    far = {
        "direct": 2.01 * U * U * (2 + 3 * 4) * (1 + 3 * U) / TAU,
        "reciprocal": 3.01 * U * U * (4 * c4 + 4) * (1 + 8 * U) / TAU
        + 4 * k_error * (1 + 6 * U) / TAU,
    }
    # Next to it: d_e = 0 (Sterbenz), |e| <= delta^2 and |f| <= u delta^2, the
    # low terms sum to u H + c delta^2 with H >= 1.99 delta, and for |z|^4 the
    # error of k is at most 18.2u delta^2 + min(4.05u^2, 4.05 delta^4).
    near = {
        "direct": 2.01 * U * (U * (1 + U) + 1.02 * TAU / arb("1.99")),
        "reciprocal": 3.01 * U * (U * (1 + U) + 9.07 * TAU / arb("1.99"))
        + (18.2 + 4.02 * extra) * U * TAU / arb("1.99")
        + arb("4.05") * U ** arb("1.5") / arb("1.99"),
    }
    return {
        "eta": {name: max(upper(far[name]), upper(near[name])) for name in far},
        "k": upper(k_error / (1 - 5 * U)),
        "k_low": upper(k_l / (1 - 5 * U)),
    }


def double_words(dekker: bool, reciprocal: bool, bounds: dict) -> dict:
    """Item 2: relative errors (eps) and low-word ratios (lambda)."""
    extra = 1 if dekker else 0
    name = "reciprocal" if reciprocal else "direct"
    eta = bounds["eta"][name]
    # H^2 = E^2 + 4a^2b^2: the dropped squares of the low words, the four
    # roundings of the low sum (two more for `Dekker`), and an underflow of
    # the exact square of E below 2^-1070 against H^2 >= 2^-958.
    eps_g = (U * U + U * U * (1 + 3 + 5 + 6) + extra * 4 * U * U) * (1 + 7 * U) + arb(2) ** -110
    lambda_g = 6.01 * U * (1 + U)
    # H: the square root, the exact residual, one sum, and multiplication by 0.5 / H.
    x = (2.01 * U + lambda_g) * (1 + U)
    eps_h = eps_g / 2 + (x * x / 8 + 3 * U * x / 2) * (1 + 4 * U)
    lambda_h = x / 2 * (1 + 3 * U)
    # X = (|E| + H)/2: Fast2Sum, two roundings, and |X(E') - X(E)| <= eta H.
    eps_x = eps_h + (U * (lambda_h + U) + U * (lambda_h + 2 * U)) * (1 + 2 * U) + 2 * eta
    lambda_x = (U + lambda_h + U) * (1 + 2 * U)
    # sqrt(X) through the residual and RN(1/sqrt(X)).
    y = (2.01 * U + lambda_x) * (1 + U)
    eps_first = eps_x / 2 + (y * y / 8 + 3 * U * y / 2) * (1 + 4 * U)
    lambda_first = y / 2 * (1 + 3 * U)
    # ab/sqrt(X): RN(p RN(1/first)) within 2.01u, the exact remainder, and
    # the correction of the low words.
    w1 = 2.01 * U + U
    w2 = (w1 + lambda_first * (1 + 2.01 * U)) * (1 + U)
    eps_second = eps_first + (U * w1 + U * w2 + extra * U * lambda_first + 2 * U * w2
                              + w2 * lambda_first * (1 + lambda_first)) * (1 + 4 * U)
    lambda_second = w2 * (1 + 3 * U) / (1 - 2.01 * U)
    eps_root = max(eps_first, eps_second)
    lambda_root = max(lambda_first, lambda_second)
    # M = sqrt(P)(sqrt(P) + a) + b(b + sqrt(Q)): two sums, two products, and
    # their sum, all of nonnegative terms.
    lambda_sum = (U + lambda_root) * (1 + U)
    eps_sum = U * (U + lambda_root) + eps_root
    left = (U * (lambda_root + U) + U * (lambda_sum + lambda_root + U) + lambda_root * lambda_sum
            + extra * U * (lambda_root + lambda_sum))
    right = U * (lambda_sum + U) + extra * U * lambda_sum
    lambda_left = (lambda_sum + lambda_root + U) * (1 + 2 * U)
    lambda_right = (lambda_sum + U) * (1 + 2 * U)
    lambda_pair = max(lambda_left, lambda_right)
    eps_m = (eps_root + eps_sum + max(left, right) + U * lambda_pair + U * (U + lambda_pair)) * (1 + 2 * U)
    lambda_m = (U + lambda_pair) * (1 + 2 * U)
    if reciprocal:
        # 2M/k: as for ab/sqrt(X), with k + k_l.
        lambda_k, eps_k = bounds["k_low"], bounds["k"]
        v1 = (2.01 * U + lambda_m) * (1 + U)
        v2 = (v1 + lambda_k * (1 + 2.01 * U)) * (1 + U)
        eps_t = eps_m + eps_k + (U * v1 + U * v2 + extra * U * lambda_k + 2 * U * v2
                                 + v2 * lambda_k * (1 + lambda_k)) * (1 + 4 * U)
        lambda_t = v2 * (1 + 3 * U) / (1 - 2.01 * U)
    else:
        eps_t, lambda_t = eps_m, lambda_m
    # 1 + t' = s + g exactly (|g| <= us) for the computed t' = t + t_l, and
    # l = RN(g + t_l); the relative error of t' joins the logarithm's.
    return {
        "eta": eta, "eps_root": eps_root, "lambda_root": lambda_root, "eps_t": eps_t,
        "lambda_t": lambda_t, "low": (U + lambda_t) * (1 + U),
        "double_word": U * (U + lambda_t),
    }


def bearing(arctangent, rows: list[dict], dekker: bool) -> arb:
    """The relative error of `Bearing::inside` with a low word |x_l| <= u|x|:
    `arctangent.angle64` with |t_l| <= 3.03u t and the quotient within
    8.5u^2 t."""
    return arctangent.angle64(rows, 3.03 * U, 8.5 * U * U, dekker)


def binary32(dekker: bool, reciprocal: bool) -> dict:
    """Item 5: the relative errors of t and of the roots in `parts32`."""
    gamma3 = (1 + U) ** 3 - 1
    if reciprocal:
        # T1 = a^2 RN(a^2 - 1), T2 = b^2 RN(RN(2a^2 + 1) + b^2), with
        # |T1| + |T2| <= H against at most (2u + u^2)H + 2 gamma3 H.
        eta = (2 * U + U * U + 2 * gamma3 + U) / (1 - U)
    else:
        # RN(1 - a^2) exact for a in [1/2, 2], within (4/3)uH or uH otherwise.
        eta = (arb(7) / 3) * U / (1 - U)
    # G = E^2 + 4a^2b^2: |E'^2 - E^2| <= eta(2 + eta)H^2, RN((ab)^2), the
    # rounding of E'^2 with `Dekker`, the sum, and an underflow of E'^2.
    squared = eta * (2 + eta) + U + (U * (1 + eta) ** 2 if dekker else 0) + arb(2) ** -480
    eps_g = (1 + squared) * (1 + U) - 1
    eps_h = (1 + eps_g).sqrt() * (1 + U) - 1
    # X = (H + |E|)/2 >= H/2, its root, and ab over that root.
    eps_x = (1 + 2 * (eps_h + eta)) * (1 + U) - 1
    eps_first = (1 + eps_x).sqrt() * (1 + U) - 1
    eps_second = (1 + U) / (1 - eps_first) - 1
    eps_root = max(eps_first, eps_second)
    # M = sqrt(P)(sqrt(P) + a) + b(b + sqrt(Q)), every term nonnegative.
    eps_m = (1 + eps_root) ** 2 * (1 + U) ** 3 - 1
    # t = 2M, or RN(2M * RN(1 / RN(RN(a^2 + b^2)^2))).
    eps_t = (1 + eps_m) * (1 + U) ** 2 / (1 - gamma3) - 1 if reciprocal else eps_m
    return {"eta": upper(eta), "eps_root": upper(eps_root), "eps_t": upper(eps_t)}


def main() -> None:
    complex_logarithm = load("logarithm/complex.py")
    arctangent = load("circular/arctangent.py")
    with contextlib.redirect_stdout(io.StringIO()):
        log, const, poly64, _ = complex_logarithm.setup()
        rows = arctangent.tables()
    claims64 = {"log, 1 + t": 7, "log, series": 7, "angle": 8}
    top = arb(2) ** -20 * (1 + arb(2) ** -30)
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        bounds = shift(dekker)
        for name, eta in bounds["eta"].items():
            assert eta < arb(2) ** -70, (name, log2(eta))
            print(f"E {name:>10} {label:>6}: |E' - E| <= 2^{log2(eta)} H")
        angle = bearing(arctangent, rows, dekker)
        for reciprocal in (False, True):
            words = double_words(dekker, reciprocal, bounds)
            assert words["eps_root"] < arb(2) ** -73 and words["lambda_root"] < 7.03 * U
            assert words["eps_t"] < arb(2) ** -72 and words["lambda_t"] < 24.1 * U
            series = complex_logarithm.near(
                log, 0, dekker,
                [(d, words["eps_t"] * d) for d in (arb(2) ** -480, arb(2) ** -40, top)],
                low_word=words["lambda_t"])
            general = complex_logarithm.general(log, const, poly64, 0, dekker,
                                                words["low"], words["double_word"])
            cases = {
                "log, 1 + t": general + words["eps_t"] * (1 + general),
                "log, series": series,
                "angle": angle + words["eps_root"] * (1 + angle),
            }
            kind = "1/z" if reciprocal else "z"
            for case, delta in cases.items():
                excess = delta / U
                claim = claims64[case]
                assert excess < arb(2) ** -claim, (case, kind, label, log2(excess))
                print(f"binary64 {kind:>3} {case:>11} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                      f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")
    # Binary32: 1 + t <= 2^300 (1 + 2^-20) at 1/z and below 2^261 at z.
    with contextlib.redirect_stdout(io.StringIO()):
        log.POLY32 = [log.floats("LOG_POLYNOMIALS32")[4 * j : 4 * j + 4] for j in range(3)]
        _, poly32 = log.polynomials(log.TABLE_DATA["rho"])
        logarithm32 = log.binary32(const, poly32, 302)
    claims32 = {"logarithm": 18, "angle": 20}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        angle = arctangent.angle32(rows, dekker)
        for reciprocal in (False, True):
            words = binary32(dekker, reciprocal)
            moved_t = words["eps_t"] / (1 - words["eps_t"])
            moved_root = words["eps_root"] / (1 - words["eps_root"])
            cases = {
                "logarithm": logarithm32[("ln_1p", dekker)] * (1 + moved_t) + moved_t,
                "angle": angle * (1 + moved_root) + moved_root,
            }
            kind = "1/z" if reciprocal else "z"
            print(f"binary32 {kind:>3} {label:>6}: eta <= {(words['eta'] / U).str(5, radius=False)}u,"
                  f" roots <= 2^{log2(words['eps_root'])}, t <= 2^{log2(words['eps_t'])}")
            for case, delta in cases.items():
                excess = delta * 2 ** 24
                claim = claims32[case]
                assert excess < arb(2) ** -claim, (case, kind, label, log2(excess))
                print(f"binary32 {kind:>3} {case:>9} {label:>6}: delta <= 2^{log2(delta)},"
                      f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")


if __name__ == "__main__":
    main()
