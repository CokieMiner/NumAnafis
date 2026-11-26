"""Certify the error sums of the complex `log(z, b)` in `complex_base.rs`
(`complex_base.md`).

The relative errors of the parts of ln z come from `complex.py` (`general`,
`near`, `correction`, with `log.py`) and `arctangent.py`, all loaded by path;
the split of ln 2 is read from `tables/log.rs`.

1. The parts of the fast path, per multiplier: the real part away from 1
   (`general`), near 1 (`near`, |D| from 2^-449 with an exact or Fast2Sum
   double word), on an axis (`log.py`, base e), and the angle of `Bearing`
   or the double words of pi and pi/2.
2. The parts of the cold path (`Dekker`, `Wide`): the real part inside the
   window (`general`, with squares that underflow), the series near 1 in
   `Wide` with the exact D, ln m + 2h ln 2 beyond the window, and the angle
   of `Bearing` or |y|/x.
3. The arithmetic on normalized double words: `double_product`, `combine`,
   and `Multiplier::divide` (71u^2, `norm.md`); or `Wide` (`scaled.md`: 3u^2
   per product, 2u^2 per sum, 20u^2 per quotient). Each numerator and the
   norm are within eps of S |ln b|^2 and of |ln b|^2, and each component
   before its last rounding within eta S.
4. The bounds: 0.5 ULP + 1.5 eta/u ULP(S) (rounding lemma), 0.5 + eta/u ULP
   where a part of a logarithm vanishes (S = |y|), and binary32 by narrowing:
   0.5 ULP + 2^-28 ULP(S).

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I complex_base.py
"""

import contextlib
import importlib.util
import io
import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
HERE = Path(__file__).parent
SCALES = (HERE.parent / "tables" / "logarithm" / "log.rs").read_text(encoding="utf-8")


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def value(word: int) -> arb:
    field = (word >> 52) & 0x7FF
    sign = -1 if word >> 63 else 1
    return sign * arb((1 << 52) | (word & ((1 << 52) - 1))) * arb(2) ** (field - 1075)


def ln2_split() -> tuple[arb, arb]:
    """The words of ln 2 in `LOG_SCALES` (base e): K_h + K_l and |ln 2 - K_h - K_l|."""
    body = re.search(r"const LOG_SCALES:[^=]*=(.*?);\n", SCALES, re.S)
    assert body is not None
    high, low = (value(int(word.replace("_", ""), 16))
                 for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))[:2])
    return low, upper(LN2 - high - low)


def arithmetic(dekker: bool) -> tuple[arb, arb]:
    """(A, divide): a numerator of two `double_product`s joined by `combine` is
    within A of the sum of the magnitudes of the products of the parts; the
    division adds 71u^2 of the quotient (`norm.md`)."""
    # |x_l| <= u|x|, |y_l| <= u|y|, so RN(y + y_l) = y and x_l y_l is dropped.
    dropped = U * U
    inner = 2 * U + U * U  # |x_l y + e|
    inner_rounding = U * inner + (U * U if dekker else 0)
    c = (U + inner * (1 + U)) * (1 + U)  # |c|, the low word of a product
    outer_rounding = U * (U + inner * (1 + U)) + (U * U if dekker else 0)
    product = dropped + inner_rounding + outer_rounding
    # combine: RN(c1 + c2), then RN(e + .) with |e| <= u|s|.
    combine = U * c + U * (U * (1 + U) + c * (1 + U))
    # |xy| <= |(x + x_l)(y + y_l)|/(1 - u)^2.
    return upper((product + combine) / (1 - U) ** 2), 71 * U * U


def series_wide(complex_logarithm, top: arb) -> arb:
    """The relative error of (D - D^2/2 + D^3/3)/2 in `Wide` against
    ln(1 + D)/2 for |D| <= top, D within u^2 |D|: the error over |D| grows
    with |D|."""
    third = value(complex_logarithm.words("THIRD")[0])
    tau = upper(3 * third - 1)
    d = top
    e0 = U * U
    wide = 3 * U * U
    e_square = (1 + e0) ** 2 * (1 + wide) - 1
    e_half = (1 + e_square) * (1 + wide) - 1
    first = d * e0 + d * d / 2 * e_half + 2 * U * U * (d * (1 + e0) + d * d / 2 * (1 + e_half))
    e_cube = (1 + e_square) * (1 + e0) * (1 + wide) - 1
    e_third = (1 + e_cube) * (1 + tau) * (1 + wide) - 1
    magnitude = d + d * d / 2 + d ** 3 / 3
    second = first + d ** 3 / 3 * e_third + 2 * U * U * magnitude * (1 + U)
    total = second * (1 + wide) + wide * magnitude + d ** 4 / (4 * (1 - d))
    # Wide::new may drop a subnormal low word: 2^-1074 of a high word.
    return upper(total / (d * (1 - d / 2)) + arb(2) ** -1000)


def scaled_wide(complex_logarithm, log, const, poly64) -> arb:
    """ln m + 2h ln 2 for m in [1, 8) and 500 <= h <= 1075 or h <= -501: the
    absolute error of ln m (every subinterval, k = 1 to 3), the split of
    ln 2, the rounded correction, and the `Wide` sum and halving, against
    1000 ln 2 - ln 8."""
    low = arb("2.02") * U

    def total(t: arb, k: int, row) -> arb:
        correction, truncation = complex_logarithm.correction(log, t, 0, True, low * (1 + t))
        error, _ = log.binary64(t, k, row, 0, const, poly64, True, correction)
        return error + truncation + arb("4.1") * U * U

    absolute = max(upper(total(row["rho"], 0, row)) for row in log.TABLE_DATA["rows"])
    for k in (1, 2, 3):
        absolute = max(absolute, upper(total(log.TABLE_DATA["rho"], k, None)))
    k_low, split = ln2_split()
    count = arb(2150)
    # RN(RN(count K_l) + e) with |e| <= u count ln 2 (`Dekker`).
    rounding = U * count * abs(k_low) + U * (count * abs(k_low) + U * count * LN2) * (1 + U)
    magnitude = arb(8).log() + count * LN2
    error = absolute + count * split + rounding + 2 * U * U * magnitude + 3 * U * U * magnitude
    return upper(error / (1000 * LN2 - arb(8).log()))


def component(delta: arb, arith: arb, divide: arb) -> tuple[arb, arb]:
    """(eps, eta): a numerator or the norm within eps of its magnitude, and the
    component before its last rounding within eta S."""
    eps = 2 * delta + delta * delta + arith * (1 + delta) ** 2
    base = 2 * eps / (1 - eps)
    return upper(eps), upper(base + divide * (1 + base) + arb(2) ** -170)


def main() -> None:
    complex_logarithm = load("logarithm/complex.py")
    with contextlib.redirect_stdout(io.StringIO()):
        log, const, poly64, angles = complex_logarithm.setup()
        plain = log.errors64(const, poly64)
    top = arb(2) ** -20 * (1 + arb(2) ** -30)
    constant = arb(2) ** -107
    etas = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        parts = {
            "re away": complex_logarithm.general(log, const, poly64, 0, dekker,
                                                 arb("2.02") * U, arb("4.1") * U * U),
            "re near": complex_logarithm.near(log, 0, dekker, [
                (arb(2) ** -36, arb("3.1") * U * U), (top, arb("3.1") * U * U),
                (arb(2) ** -449, arb(0)), (arb(2) ** -36, arb(0))]),
            "re axis": upper(plain[("e", dekker)]),
            "im": upper(max(angles[("atan2", label)], constant)),
        }
        delta = max(parts.values())
        arith, divide = arithmetic(dekker)
        assert delta < arb("0.006783") * U and arith < (arb("15.01") if dekker else arb("13.01")) * U * U
        eps, eta = component(delta, arith, divide)
        etas[("fast", label)] = eta
        print(f"fast {label:>6}: " + ", ".join(f"{name} {(d / U).str(5, radius=False)}u"
                                                 for name, d in parts.items())
              + f"; A {(arith / U / U).str(4, radius=False)}u^2, eta {(eta / U).str(5, radius=False)}u")
    # The cold path, with `Dekker` throughout.
    cold = {
        # Squares below 2^-1000 lose 2^-1070 of |z|^2 >= 2^-1000, against
        # |ln |z|^2| >= 693 there (2^-79 relative at most).
        "re window": complex_logarithm.general(log, const, poly64, 0, True,
                                               arb("2.02") * U, arb("4.1") * U * U) + arb(2) ** -79,
        "re near": series_wide(complex_logarithm, top),
        "re beyond": scaled_wide(complex_logarithm, log, const, poly64),
        "im": upper(max(angles[("atan2", "Dekker")], arb(2) ** -998 + 20 * U * U)),
    }
    delta = max(cold.values())
    # Wide: 3u^2 per product, 2u^2 of the magnitudes per sum, 20u^2 per quotient.
    arith = 3 * U * U + 2 * U * U * (1 + 3 * U * U) + arb(2) ** -899
    eps, eta = component(delta, arith, 20 * U * U)
    etas[("cold", "Dekker")] = eta
    print("cold Dekker: " + ", ".join(f"{name} {(d / U).str(5, radius=False)}u" for name, d in cold.items())
          + f"; eta {(eta / U).str(5, radius=False)}u")
    assert cold["re near"] < arb("0.001954") * U and cold["re beyond"] < arb(2) ** arb("-23.7") * U
    for (path, label), eta in etas.items():
        assert eta < arb("0.02714") * U, (path, label)
        mixed = 3 * eta / 2 / U
        relative = eta / U
        assert mixed < arb(2) ** -4 and relative < arb(2) ** -5, (path, label)
        # Binary32 from the binary64 bound: 1.5 (2^-53 |y| + 1.5 eta S), with
        # ULP(y) <= ULP(S).
        narrow_relative = arb(3) / 2 * arb(2) ** -29
        narrow_mixed = arb(9) / 4 * relative * arb(2) ** -29
        assert narrow_relative + narrow_mixed < arb(2) ** -28
        print(f"binary64 {path} {label:>6}: 0.5 ULP + 2^{log2(mixed)} ULP(S) < 0.5 ULP + 2^-4 ULP(S);"
              f" relative 0.5 + 2^{log2(relative)} < 0.5 + 2^-5;"
              f" binary32 0.5 + 2^{log2(narrow_relative)} ULP + 2^{log2(narrow_mixed)} ULP(S)")


if __name__ == "__main__":
    main()
