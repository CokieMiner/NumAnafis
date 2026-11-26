"""Certify the error sums of the operands outside the fast path of the complex
inverse sines in `complex_area_sine.rs` (`complex_area_sine.md`).

The asymptotic logarithm comes from `log.py` through `complex.py`, loaded by
path.

1. The asymptotic logarithms, with `Dekker`.
2. pi/2 away from a rounding boundary.
3. The quotients next to the axes, rounded once.
4. Binary32 narrows the binary64 value.

Every quantity is a ball of python-flint `arb`, which rounds outward; each
rounding adds u times the bound on its operand magnitude plus the propagated
error, as in `complex.py`.

Run: .venv/bin/python -I complex_area_sine.py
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


def asymptotic(log, const, poly64) -> arb:
    """ln(2a) + ln(1 + q^2)/2 for k >= 241, and -ln(a/2) - ln(1 + q^2)/2 for
    |k| >= 182, with `Dekker`: the correction ln(1 + q^2)/2 <= 0.35 is within
    0.51u (ln_1p within 0.508u, the sum with the low word's term rounded once,
    the double words of q and q^2 within 3u^2), added by Fast2Sum to the
    logarithm with one rounding below 2u^2 times the value."""
    rho = log.TABLE_DATA["rho"]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))
    worst = arb(0)
    for k in (182, 241, 1076):
        error, _ = log.binary64(rho, k, None, 0, const, poly64, True)
        total = error + arb("0.51") * U + 2 * U * U * (k * LN2 + 1)
        worst = max(worst, upper(total / (k * LN2 - lmax - arb("0.35"))))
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
    with contextlib.redirect_stdout(io.StringIO()):
        log, const, poly64, _ = complex_logarithm.setup()
    claim = 7
    # The asymptotic logarithms (Dekker), with the approximation 1/(r^2 - 1).
    tail = asymptotic(log, const, poly64) + arb(2) ** -300
    assert tail / U < arb(2) ** -claim, log2(tail / U)
    print(f"asymptotic logarithm: delta <= {(tail / U).str(5, radius=False)}u,"
          f" bound 0.5 + 2^{log2(tail / U)}")
    # pi/2 lies at least 2^-55 (relative) from a rounding boundary, so any
    # perturbation below 2^-119 keeps RN(pi/2).
    distance = boundary(arb.pi() / 2, 0)
    assert distance > arb(2) ** -56, log2(distance)
    print(f"pi/2: a rounding boundary is 2^{log2(distance)} away")
    # The quotients next to the axes: |1 - a^2| or 1 + b^2 within a relative
    # 1.34 u^1.5 (the low word rounded once), the square root of the double
    # word from the residual (two roundings), the exact product by f with
    # its low word rounded twice, so that |q_l| <= 2.6u q, and
    # `Scaled::quotient` within 2^-101 for |q_l| <= 3u q (`scaled.md`).
    d = arb("1.34") * U ** arb("1.5")
    z = (2.01 * U + U) * (1 + U)
    root = d / 2 + z * z / 8 + U * z
    product_low = (z / 2 * (1 + 2 * U) + U) * (1 + 2 * U)
    assert product_low < 2.6 * U
    quotient = root + 2 * U * (z / 2 + U) + arb(2) ** -101 + arb(2) ** -300
    assert quotient < arb(2) ** -78, log2(quotient)
    print(f"quotients next to the axes: relative 2^{log2(quotient)} < 2^-78")
    # Binary32 narrows a binary64 value within (0.5 + 2^-7) ulp_53 = (0.5 + 2^-7) * 2^-29 ulp_24.
    narrow = (arb(1) / 2 + arb(2) ** -7) * arb(2) ** -29
    assert narrow < arb(2) ** -29
    print(f"binary32: bound 0.5 + 2^{log2(narrow)} < 0.5 + 2^-29")


if __name__ == "__main__":
    main()
