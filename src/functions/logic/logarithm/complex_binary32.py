"""Certify the error sums of the binary32 complex logarithms in
`complex_binary32.rs` (`complex_binary32.md`).

The binary32 logarithms and `ln_1p` come from `log.py` with |k| <= 300, and
the binary32 angle from `arctangent.py`, both loaded by path.

1. `ln`, `log2`, `log10`: the real part near 1 (the `ln_1p` polynomial at
   D = RN(D), times RN(1/ln b)) and away from 1 (the binary32 logarithm of
   RN(a^2 + c^2), with |ln(a^2 + c^2)| >= ln(1 + 2^-9/(1 + u))); the
   imaginary part, the angle times RN(1/ln b).
2. `ln_1p` off [-2, -1/2]: the real part from D within a relative
   65u/(1 - 65u), through the factor D/((1 + D) ln(1 + D)) <= 3/ln 4 for
   D >= -3/4; the angle of RN(1 + x).
3. `log` with a complex base: each part of ln z and ln b within a relative
   delta (the parts of `ln` from item 1, the binary32 logarithm on the axes,
   and RN(pi), RN(pi/2)); numerators and norm RN(RN(p) + RN(q)) within
   eps = 2 delta + delta^2 + (2u + u^2)(1 + delta)^2 of the sum T of the
   magnitudes of their terms; the rounded quotient within eta S, with
   eta = 2 eps/(1 - eps)(1 + u) + u.
4. The cold path of the logarithms narrows the binary64 value, within
   (0.5 + 2^-6)u.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I complex_binary32.py
"""

import contextlib
import importlib.util
import io
import math
from pathlib import Path

from flint import arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
HERE = Path(__file__).parent
BASES = (("e", arb(1).exp()), ("2", arb(2)), ("10", arb(10)))


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup():
    """The relative errors of the binary32 logarithms for |k| <= 300, the
    module `log.py`, and the rows of `arctangent.py`."""
    log = load("logarithm/log.py")
    arctangent = load("circular/arctangent.py")
    with contextlib.redirect_stdout(io.StringIO()):
        log.reduction()
        log.TABLE_DATA = log.table()
        const = log.constants()
        log.POLY32 = [log.floats("LOG_POLYNOMIALS32")[4 * j : 4 * j + 4] for j in range(3)]
        _, poly32 = log.polynomials(log.TABLE_DATA["rho"])
        narrow = log.binary32(const, poly32, 300)
        rows = arctangent.tables()
    return log, narrow, arctangent, rows


def inverse_error(log, base: int, b: arb) -> arb:
    """The relative error of RN(1/ln b), the high word of LOG_RECIPROCALS."""
    if base == 0:
        return arb(0)
    exact = 1 / b.log()
    return upper((log.floats("LOG_RECIPROCALS")[2 * base] - exact) / exact)


def scaled(delta: arb, inverse: arb) -> arb:
    """A value within a relative delta, times RN(1/ln b), rounded."""
    if inverse == 0:
        return delta
    return upper((1 + delta) * (1 + inverse) * (1 + U) - 1)


def main() -> None:
    log, narrow, arctangent, rows = setup()
    claims = {"re": 18, "im": 20}
    floor = (1 + arb(2) ** -9 / (1 + U)).log()
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        shifted = narrow[("ln_1p", dekker)]
        angle = arctangent.angle32(rows, dekker)
        cases = {}
        for base, (name, b) in enumerate(BASES):
            inverse = inverse_error(log, base, b)
            # Near 1: D = RN(D), |D| < 2^-9, through the factor
            # |D/((1 + D) ln(1 + D))| <= 1.001.
            moved = arb("1.001") * U / (1 - 3 * U)
            near = scaled(shifted * (1 + moved) + moved, inverse)
            # Away from 1: RN(a^2 + c^2) moves ln by at most u/(1 - u).
            away = narrow[(name, dekker)] * (1 + 2 * U / floor) + U / (1 - U) / floor
            cases[f"re log{name}"] = max(upper(near), upper(away))
            cases[f"im log{name}"] = scaled(angle, inverse)
        # ln(1 + z) off [-2, -1/2].
        eps_d = 65 * U / (1 - 65 * U)
        moved = 3 / arb(4).log() * eps_d / (1 - 3 * eps_d)
        cases["re ln_1p"] = upper(shifted * (1 + moved) + moved)
        moved = U / (1 - U)
        cases["im ln_1p"] = upper(angle * (1 + moved) + moved)
        for case, delta in cases.items():
            excess = delta * 2 ** 24
            claim = claims[case[:2]]
            assert excess < arb(2) ** -claim, (case, label, log2(excess))
            print(f"binary32 {case:>9} {label:>6}: delta <= 2^{log2(delta)},"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")
        # log with a complex base: the parts of both natural logarithms.
        angles = [upper((arb(value) - exact) / exact)
                  for value, exact in ((math.pi, arb.pi()), (math.pi / 2, arb.pi() / 2))]
        delta = max(cases["re loge"], cases["im loge"], narrow[("e", dekker)], *angles)
        eps = 2 * delta + delta ** 2 + (2 * U + U ** 2) * (1 + delta) ** 2
        eta = upper(2 * eps / (1 - eps) * (1 + U) + U)
        mixed = upper(arb(3) / 2 * eta * 2 ** 24)
        relative = upper(eta * 2 ** 24)
        assert mixed < arb(2) ** -15 and relative < arb(2) ** -16, (label, log2(mixed))
        print(f"binary32       log {label:>6}: delta <= 2^{log2(delta)}, eta <= 2^{log2(eta)},"
              f" bound 0.5 ULP + 2^{log2(mixed)} ULP(S) < 0.5 ULP + 2^-15 ULP(S),"
              f" 0.5 + 2^{log2(relative)} < 0.5 + 2^-16 where a part is zero")
    # The cold path: a binary64 value within (0.5 + 2^-6) ulp_53 = (0.5 + 2^-6) * 2^-29 ulp_24.
    cold = (arb(1) / 2 + arb(2) ** -6) * arb(2) ** -29
    assert cold < arb(2) ** -29
    print(f"binary32      cold: bound 0.5 + 2^{log2(cold)} < 0.5 + 2^-29")


if __name__ == "__main__":
    main()
