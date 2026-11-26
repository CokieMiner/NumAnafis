"""Certify the error sums of `complex_power.rs` (`complex_power.md`).

1. The fast path: the relative error of lambda = ln(n + l)/2 from
   `Reduction::extended_sum` (the model of `pow.py` with the addend), the
   absolute error of `Bearing::extended` (`arctangent.py`), the exponent and
   the angle reduction, and the evaluation of `complex.md` with the tail of
   `pow.md`: the mixed bound 0.5 ULP + 2^-4 ULP(S), and on an axis with a real
   exponent the relative bound 0.5 + 2^-4 ULP.
2. The cold path: the relative errors of lambda and theta' in `Wide`
   arithmetic (products within 3u^2, sums within 2u^2 of the sum of the
   magnitudes, quotients within 20u^2, `scaled.md`), below the margin 2^-98
   of the terms of the exponent; the bound within 2^36 of them.
3. Binary32: the single-word binary64 evaluation and the mixed bound
   0.5 ULP + 2^-16 ULP(S).

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I complex_power.py
"""

import contextlib
import importlib.util
import io
from pathlib import Path

from flint import arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
PI = arb.pi()
HERE = Path(__file__).parent


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


# The rotation errors of `sine.md` (radians or Payne-Hanek, and half turns)
# and the tails of the exponential: `pow.md` (`reduce_sum`) and `exp.md`
# with the shift of the cold path (`complex.md`).
ROTATION = {False: arb("0.00535"), True: arb("0.00665")}
HALF_TURNS = {False: arb("0.00613"), True: arb("0.00743")}
SUM_TAIL = {False: arb("0.005665"), True: arb("0.008403")}
COLD_TAIL = arb("0.0056628") + arb("0.000015") + arb("0.0027115")


def evaluation(rotation: arb, tail: arb, dekker: bool) -> arb:
    """delta/u of the products 2^m T_h (1 + t)(h + l) of `complex.md`, with
    the rotation error and the tail error of the exponential."""
    lower = arb("0.99728")
    t_max = arb("0.0027114")
    low = arb("0.000703")
    sigma = t_max * (1 + rotation * U)
    inner = t_max * (1 + arb(2) ** -52) + low
    outer = inner * (1 + arb(2) ** -51) + arb("1.0008") * U
    factors = rotation * (1 + t_max) + tail * (1 + rotation * U)
    roundings = sigma + inner + outer + ((t_max * (1 + arb(2) ** -52) + outer) if dekker else 0)
    return upper((factors + roundings) / lower)


def logarithm(pow_module, dekker: bool) -> arb:
    """The relative error of lambda: the extended logarithm of an axis, and
    of the double word n + l of |z|^2 with the addend
    ell (1 - r + r^2 - r^3), ell = RN(l 2^-k v), for |n - 1| >= 2^-30."""
    with contextlib.redirect_stdout(io.StringIO()):
        poly = pow_module.polynomial()
        log, const, _ = pow_module.load_log()
    plain = pow_module.extended(log, const, poly, dekker)

    def addend(t: arb) -> tuple[arb, arb]:
        # |l| <= 2.02u n and n 2^-k v = 1 + r: |ell| <= 2.02u (1 + t)(1 + u).
        ell = arb("2.02") * U * (1 + t) * (1 + U)
        size = ell * (1 + t + t * t)
        # Against ln(1 + l*/n), l* the exact rest: the rounding of l (u^2 n),
        # of ell and of its factor and product (5u), the truncation
        # ell r^4/(1 - r), and (l/n)^2/2.
        error = U * U * (1 + t) + 5 * U * size + ell * t**4 / (1 - t) + ell * ell / 2
        return upper(size), upper(error)

    floor = arb(2) ** -30 * (1 - arb(2) ** -50)
    with_addend = pow_module.extended(log, const, poly, dekker, addend, floor)
    # ln(n + l) and ln n differ by 2.02u in relative terms of at least 2^-31.
    return upper(max(plain, with_addend * (1 + arb(2) ** -20)))


def fast(pow_module, angles: dict) -> dict:
    """The fast path for both multipliers."""
    out = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        lam = logarithm(pow_module, dekker)
        theta = angles[("extended", label)]
        # N (|lambda_h| + 1/8) < 128 rounded twice: N |lambda| <= 128 (1 + 5u),
        # N <= 1024 (1 + 5u). The error N(eps |lambda|) + N theta is linear in
        # (N |lambda|, N): largest at a corner.
        slack = 1 + 5 * U
        exponent = max(128 * lam, 1024 * theta) * slack
        # Products of low words and the sums of each part (6u^2 of its terms,
        # at most 128 + 1024 pi), and the angle: the radians reduction and the
        # rounding of its low word with B_l.
        terms = (128 + 1024 * PI) * slack
        roundings = 2 * 6 * U * U * terms + arb(2) ** arb("-92")
        eta = upper(exponent + roundings)
        # |A_l| <= 2u |A| + 6u^2 terms stays inside the margin 2^-38.5 of the
        # polynomial domain of `exp.md`.
        assert 2 * U * terms + arb(2) ** -77 < arb(2) ** arb("-38.5")
        delta = evaluation(ROTATION[dekker], SUM_TAIL[dekker], dekker) * U
        # |x - y| <= delta |y| + (1 + delta) S |e^(alpha + i beta) - 1|.
        moved = eta * (1 + eta) * (1 + delta)
        excess = upper(arb("1.5") * (delta + moved) / U)
        assert excess < arb(2) ** -4, (label, log2(excess))
        # On an axis: A = c lambda with |A| < 700, relative.
        alpha = 700 * (lam + 2 * U * U)
        relative = evaluation(HALF_TURNS[dekker], SUM_TAIL[dekker], dekker) * U
        axis = upper((((alpha.exp() - 1) * (1 + relative)) + relative) / U)
        assert axis < arb(2) ** -4, (label, log2(axis))
        # Subnormal components: the product rounds to the normal grid, within
        # a quarter of the subnormal spacing after the scaling, and the scaling
        # rounds to the subnormal grid: 0.75 plus (delta + eta)/u ULP(S), and
        # on an axis 0.75 plus delta/(2u), |y| being below 2^52 subnormal ulps.
        subnormal = upper((delta + moved) / U)
        assert subnormal < arb(2) ** -4
        assert axis / 2 < arb(2) ** -5
        print(f"fast {label:>6}: lambda within 2^{log2(lam)}, theta within 2^{log2(theta)},"
              f" eta <= 2^{log2(eta)}, delta <= {(delta / U).str(5, radius=False)}u;"
              f" 0.5 ULP + 2^{log2(excess)} ULP(S) < 0.5 ULP + 2^-4 ULP(S);"
              f" axis 0.5 + 2^{log2(axis)} < 0.5 + 2^-4")
        out[dekker] = (lam, eta)
    return out


def horner(sigma: arb, sigma_error: arb, terms: int, alternating: bool) -> arb:
    """The relative error of sum_k (+-sigma)^k/(2k + 1) by Horner's rule in
    `Wide`, each coefficient a quotient (20u^2), each step a product (3u^2)
    and a sum (2u^2 of the magnitudes, which do not cancel for sigma <= 1/3),
    plus the truncation of the series."""
    value, error = arb(1) / (2 * terms - 1), 20 * U * U
    for k in reversed(range(terms - 1)):
        coefficient = arb(1) / (2 * k + 1)
        product = sigma * value
        product_error = error + sigma_error + 3 * U * U
        magnitude = coefficient + product
        total = coefficient - product if alternating else magnitude
        error = (coefficient * 20 * U * U + product * product_error + 2 * U * U * magnitude) / total
        value = total
    truncation = sigma**terms / ((2 * terms + 1) * (1 - sigma)) / (1 - sigma)
    return upper(error + truncation)


def cold() -> arb:
    """The relative error of lambda and theta' in `Wide`, and of the exponent
    against its terms."""
    w = U * U
    # lambda, |z|^2 = 1 + D with D in [-0.29, 0.41]: D within w, 2 + D within
    # 2w(2 + |D|), s = D/(2 + D) within 20w; |s| <= 0.41/2.41.
    s_max = arb("0.41") / arb("2.41")
    s_error = w + 2 * w * arb("2.41") / arb("1.71") + 20 * w
    series = horner(s_max**2, 2 * s_error + 3 * w, 20, False)
    near = s_error + series + 2 * 3 * w + 3 * w
    # lambda otherwise: m in [1/sqrt 2, sqrt 2) within 3.2w, m - 1 and m + 1
    # within 2w of their magnitudes; ln m' = 2 atanh(s) within an absolute
    # error A_m; (2h + k) ln 2 within 2^-106 + 3w relative; the sum within 2w
    # of the magnitudes, against |K + ln m'| >= 0.342 with |ln m'| <= 0.3466.
    m_max = arb(2).sqrt()
    spread = (2 * (m_max + 1) + arb("3.2") * m_max) / (m_max + 1)
    s_far = arb("0.1716")
    s_absolute = spread * w + s_far * (spread + 20) * w
    series_far = horner(s_far**2, 2 * s_absolute / s_far + 3 * w, 20, False)
    atanh_absolute = 2 * s_absolute / (1 - s_far**2) + 2 * arb("0.3466") * (series_far + 6 * w)
    worst = arb(0)
    for count in range(0, 3300):
        k = arb(count) * LN2
        least = max(k - arb("0.3466"), arb("0.342"))
        error = atanh_absolute + k * (arb(2) ** -106 + 3 * w) + 2 * w * (k + arb("0.3466"))
        worst = max(worst, upper(error / least))
    far = worst
    # theta' = +-arctan t for t <= 0.4142 or |u| <= 0.4142: t (or u) within
    # 20w; t - c within 2w(t + c) <= 6w t; 1 + ct within 27w; s within 20w;
    # |s| <= t for the rows i >= 1 (t >= 1/128), s = t for i = 0. Relative to
    # t, with arctan t >= 0.785 t.
    t_error = 20 * w
    numerator = t_error + 6 * w
    s_relative = numerator + (3 + 20 + 2 + 20) * w
    arc_series = horner(arb(1) / 128 ** 2, 2 * s_relative + 3 * w, 8, True)
    arc = (s_relative + arc_series + 3 * w + w + 2 * w * 3) / arb("0.785")
    # theta = q pi + theta' for A (pi within 2^-106, a product and a sum),
    # and the exponent: two products (3w) and a sum (2w of the terms).
    total = upper(max(near, far, arc) + 5 * w + 5 * w)
    margin = arb(2) ** -98
    assert total * (1 + 8 * U) < margin, log2(total)
    print(f"cold: lambda within 2^{log2(near)} (near 1), 2^{log2(far)} (otherwise),"
          f" theta' within 2^{log2(arc)}; the exponent within 2^{log2(total)} of its terms"
          f" < 2^-98")
    # Within 2^36 of the terms: |alpha|, |beta| <= 2^-62 each, the angle
    # split (half turns, Payne-Hanek, the steps of pi/64) below 2^-99, and
    # e^(A + e ln 2) within 5w(1500 + 3300 ln 2). The evaluation of
    # `cold_product` with the shift (`complex.md`, Dekker).
    eta = 2 * arb(2) ** -62 + arb(2) ** -99 + 5 * w * (1500 + 3300 * LN2)
    delta = evaluation(ROTATION[True], COLD_TAIL, True) * U
    moved = eta * (1 + eta) * (1 + delta)
    excess = upper(arb("1.5") * (delta + moved) / U)
    assert excess < arb(2) ** -4, log2(excess)
    # On an axis with a real exponent: |A| <= 746 for a finite nonzero
    # component, the extended logarithm with `Dekker`, the Wide product.
    print(f"cold: delta <= {(delta / U).str(5, radius=False)}u, eta <= 2^{log2(eta)};"
          f" 0.5 ULP + 2^{log2(excess)} ULP(S) < 0.5 ULP + 2^-4 ULP(S)")
    return total


def cold_axis(lam: arb) -> None:
    """The cold half-turn path: A = c lambda in `Wide` (3u^2), |A| <= 746."""
    alpha = 746 * (lam + 3 * U * U)
    relative = evaluation(HALF_TURNS[True], COLD_TAIL, True) * U
    axis = upper((((alpha.exp() - 1) * (1 + relative)) + relative) / U)
    assert axis < arb(2) ** -4, log2(axis)
    print(f"cold axis: 0.5 + 2^{log2(axis)} < 0.5 + 2^-4")


def binary32() -> None:
    """The single-word binary64 evaluation of binary32 operands."""
    # lambda: ln_1p(RN(D)) for |D| < 1/2 (D's rounding amplified by at most
    # 1.45, and ln_1p within 0.5 + 2^-7 ULP), or ln of the rounded sum
    # against |ln s| >= ln 1.5 (relative 0.006020u, and the rounding of H + T).
    near = arb("1.45") * U + (1 + arb(2) ** -6) * U
    far = U / arb("1.5").log() + arb("0.006020") * U + U
    lam = upper(max(near, far) * (1 + U))
    # theta: `Bearing::of` within 0.002401u and the rounding of H + L.
    theta = upper(arb("0.002401") * U + U)
    # The exponent: a product and a fused product, each part within 2u of its
    # terms; the terms below 512 (1 + 5u).
    terms = 512 * (1 + 5 * U)
    eta = upper((max(lam, theta) + 2 * U) * terms)
    # e^a within 2^-42.1, the rotation within 2^-45.06, the product rounded
    # (`complex.md`); y_l dropped moves the angle by u pi/128.
    delta = upper(arb(2) ** arb("-41.9"))
    moved = (eta + U * PI / 128) * (1 + eta) * (1 + delta)
    excess = upper(arb("1.5") * (delta + moved) * 2**24)
    assert excess < arb(2) ** -16, log2(excess)
    print(f"binary32: eta <= 2^{log2(eta)}, 0.5 ULP + 2^{log2(excess)} ULP(S) < 0.5 ULP + 2^-16 ULP(S)")
    # The binary64 kernel narrowed: 0.5 ULP + 2^-4 ULP(S) in binary64.
    narrowed = arb("1.5") * (arb(2) ** -53 + arb(2) ** -57) * 2**24
    assert narrowed < arb(2) ** -16
    print(f"binary32 narrowed: 0.5 ULP + 2^{log2(narrowed)} ULP(S) < 0.5 ULP + 2^-16 ULP(S)")


def main() -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        pow_module = load(HERE / "pow.py")
        angles = load(HERE.parent / "circular" / "arctangent.py").main()
    out = fast(pow_module, angles)
    cold()
    cold_axis(out[True][0])
    binary32()


if __name__ == "__main__":
    main()
