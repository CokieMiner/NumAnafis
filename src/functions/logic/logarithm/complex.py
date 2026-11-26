"""Certify the error sums of the complex logarithms in `complex.rs`
(`complex.md`).

The constant is read from `tables/constants.rs`; the error of the logarithm
comes from `log.py` and that of the angle from `arctangent.py`, both loaded by
path.

1. The real part away from 1, log_b(n + l)/2 with |n - 1| > 2^-20: the error of
   `Reduction::evaluate` (`log.py`), the correction l 2^-k v (1 - r + r^2)
   with its truncation, and the error of the double word n + l, over the
   lower bound of |log_b(n + l)| per subinterval, per cell of |r| on the
   subintervals with v = 1, and for |k| = 1 and 1074.
2. The real part near 1, (D - D^2/2 + D^3/3)/(2 ln b), for |D| in
   [2^-36, 2^-20] (Fast2Sum double word) and below 2^-36 (exact double word).
3. The real part beyond [2^-500, 2^500): log_b a + log_b(1 + (b/a)^2)/2 for
   |k| >= 500.
4. The imaginary part: the angle of `Bearing` (`arctangent.py`) times the
   double word of 1/ln b, rounded once.
5. ln(1 + z): the same sums with the bounds of its double words (the low word
   of 1 + D at most 4.1u N, N within 43u^2 N, D within a relative 2^-72 near
   1), and the angle of the double word 1 + x.

Every quantity is a ball of python-flint `arb`, which rounds outward; each
rounding adds u times the bound on its operand magnitude plus the propagated
error (`Dekker`: once more for each product).

Run: .venv/bin/python -I complex.py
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
SOURCE = (HERE.parent / "tables" / "constants.rs").read_text(encoding="utf-8")


def words(name: str) -> list[int]:
    body = re.search(rf"const {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def value(word: int) -> arb:
    field = (word >> 52) & 0x7FF
    return arb((1 << 52) | (word & ((1 << 52) - 1))) * arb(2) ** (field - 1075)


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
    """`log.py` with its tables, constants, and polynomial errors, and the
    deltas of `arctangent.py`."""
    log = load("logarithm/log.py")
    arctangent = load("circular/arctangent.py")
    with contextlib.redirect_stdout(io.StringIO()):
        log.reduction()
        log.TABLE_DATA = log.table()
        const = log.constants()
        log.POLY64 = [log.floats("LOG_POLYNOMIALS")[7 * j : 7 * j + 7] for j in range(3)]
        poly64, _ = log.polynomials(log.TABLE_DATA["rho"])
        angles = arctangent.main()
    return log, const, poly64, angles


Q = None


def tools(log):
    """The rounding model of `log.py`."""
    global Q
    Q = log.Q
    return log.mul, log.add, log.fma


def correction(log, t: arb, base: int, dekker: bool, ell_bound: arb):
    """l 2^-k v (1 - r + r^2) (times I_h for b != e): its computed value and
    the truncation of log_b(1 + l/(1 + r))."""
    mul, add, fma = tools(log)
    inverse = log.BASES[base][1]
    ell = Q(ell_bound, U * ell_bound)
    if base:
        ell = mul(ell, Q(inverse * (1 + U)))
    r = Q(t)
    value = fma(ell, fma(r, r, Q(t), dekker), ell, dekker)
    truncation = ell_bound * t ** 3 / (1 - t) + ell_bound ** 2 / (2 * (1 - t) ** 2 * (1 - ell_bound / (1 - t)))
    return value, truncation * inverse


def general(log, const, poly64, base: int, dekker: bool, low: arb, double_word: arb) -> arb:
    """The relative error of log_b(n + l) before the last rounding, n + l
    within double_word n of the exact value, |l| <= low n, |n - 1| > 2^-20."""
    rows = log.TABLE_DATA["rows"]
    rho = log.TABLE_DATA["rho"]
    inverse = log.BASES[base][1]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))
    worst = arb(0)

    def total(t: arb, k: int, row) -> arb:
        # |l 2^-k| <= low z, so |l 2^-k v| <= low (1 + t).
        value, truncation = correction(log, t, base, dekker, low * (1 + t))
        error, _ = log.binary64(t, k, row, base, const, poly64, dekker, value)
        return error + truncation + double_word * inverse

    for row in rows:
        if row["v"] == 1:
            # k = 0 and |r| = |n - 1| > 2^-20: cells of |r| up to rho_i.
            low_t = arb(2) ** -20
            cells = 64
            for j in range(cells):
                t0 = low_t * (row["rho"] / low_t) ** (arb(j) / cells)
                t1 = low_t * (row["rho"] / low_t) ** (arb(j + 1) / cells)
                least = inverse * (t0 * (1 - t0 / 2) - low * (1 + U))
                worst = max(worst, upper(total(t1, 0, row) / least))
        else:
            least = inverse * (row["mu"] - low * (1 + U))
            worst = max(worst, upper(total(row["rho"], 0, row) / least))
    for k in (1, 1074):
        worst = max(worst, upper(total(rho, k, None) / (inverse * (k * LN2 - lmax))))
    return worst


def near(log, base: int, dekker: bool, cases: list[tuple[arb, arb]], low_word: arb = U) -> arb:
    """The relative error of (D - D^2/2 + D^3/3)/ln b before the last rounding
    for each |D| <= 2^-20 (1 + 2^-30) with the error of its double word and a
    low word at most low_word |D|."""
    mul, add, fma = tools(log)
    inverse = log.BASES[base][1]
    third_error = upper(value(words("THIRD")[0]) - arb(1) / 3)
    worst = arb(0)
    for d, double_word in cases:
        h = Q(d)
        low = Q(low_word * d)
        square = mul(h, h)
        inner = fma(h, Q(arb(1) / 3, third_error), Q(arb(1) / 2), dekker)
        corrected = fma(square, inner, low, dekker)
        if base:
            # The exact product h I_h, then I_h times the correction plus h I_l.
            product = Q(d * inverse)
            rest = fma(Q(inverse), corrected, fma(h, Q(U * inverse), Q(U * d * inverse), dekker), dekker)
            error = rest.e + d * inverse * arb(2) ** -105
        else:
            error = corrected.e
        # The truncation D^4/4/(1 - D), the dropped D d_l terms, and the double word.
        error += inverse * (d ** 4 / 4 / (1 - d) + 2 * d * low_word * d + double_word)
        worst = max(worst, upper(error / (inverse * d * (1 - d / 2))))
    return worst


def cold(log, const, poly64, base: int) -> arb:
    """log_b a + log_b(1 + q^2)/2 for |k| >= 500 (Dekker): the correction is
    within 1.6u I of its value and below 0.35 I."""
    rho = log.TABLE_DATA["rho"]
    inverse = log.BASES[base][1]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))
    worst = arb(0)
    for k in (500, 1075):
        error, tail = log.binary64(rho, k, None, base, const, poly64, True)
        c = arb("0.35") * inverse
        total = error + arb("1.6") * U * inverse + U * (tail + c + error)
        worst = max(worst, upper(total / (inverse * (k * LN2 - lmax - LN2 / 2))))
    return worst


def main() -> None:
    log, const, poly64, angles = setup()
    claims64 = {"e": 7, "2": 6, "10": 6}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        for base, (name, _, _) in enumerate(log.BASES):
            angle = angles[("atan2", label)]
            # Times the double word of 1/ln b (within 2^-109.5 I): the
            # rounding of h I_l + l I_h + e, below 3u^2 of the angle.
            if base:
                angle = angle + 3 * U * U + arb(2) ** -109
            top = arb(2) ** -20 * (1 + arb(2) ** -30)
            cases = {
                # n + l within 4.1u^2, |l| <= 2.02u n.
                "re away": general(log, const, poly64, base, dekker, arb("2.02") * U, arb("4.1") * U * U),
                # D from Fast2Sum within 3.1u^2 (|D| >= 2^-36), or exact
                # within 2u^2 |D|.
                "re near": near(log, base, dekker, [
                    (arb(2) ** -36, arb("3.1") * U * U), (top, arb("3.1") * U * U),
                    (arb(2) ** -36, 2 * U * U * arb(2) ** -36), (arb(2) ** -969, 2 * U * U * arb(2) ** -969)]),
                "re cold": cold(log, const, poly64, base),
                "im": upper(angle),
            }
            if base == 0:
                # ln(1 + z): N = 1 + D within 43u^2 N with a low word at most
                # 4.1u N; D within a relative 2^-72 (or exact within 2u^2);
                # the angle of the double word 1 + x within 8.5u^2 (6.2u^2
                # in `arctangent.py`).
                cases["ln_1p re away"] = general(log, const, poly64, base, dekker,
                                                 arb("4.1") * U, 43 * U * U)
                cases["ln_1p re near"] = near(log, base, dekker, [
                    (d, arb(2) ** -72 * d) for d in (arb(2) ** -969, arb(2) ** -36, top)])
                cases["ln_1p im"] = upper(angle + arb("2.3") * U * U * 8)
            for case, delta in cases.items():
                excess = delta / U
                claim = 8 if "im" in case else claims64[name]
                assert excess < arb(2) ** -claim, (name, case, label, log2(excess))
                print(f"binary64 log_{name:>2} {case:>13} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                      f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")


if __name__ == "__main__":
    main()
