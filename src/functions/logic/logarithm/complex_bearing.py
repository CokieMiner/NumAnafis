"""Certify the error sums of the complex `atan2` in `complex_bearing.rs`
(`complex_bearing.md`).

The logarithm models `general` and `near` come from `complex.py` (with
`log.py`), the angle models from `arctangent.py`, all loaded by path.

1. The double words of the binary64 fast path, for both multipliers: I/2 and
   D within eta of themselves (a sum s of two exact products with
   |s| >= 2^-20 E), R and P from the sums of squares within multiples of
   u^2 P, D within 1.51u^2 P, W = P - 2|D| within eps_W W (W >= 2^-20 P), and
   R within eps_R |R + iI| (|R + iI| = |u||v| >= W).
2. A quotient of double words (n + n_l)/(d + d_l) with |n_l| <= u n and
   |d_l| <= u d, as `Multiplier::double_divide` and `Bearing::inside` with both low words
   form it: the low word at most lambda q and the double word within eps_q q.
3. The real part: `Slope::of` (`arctangent.py`) for every row with that
   quotient, the mirror pi - angle of `Bearing`, the movement eta + eps_R of
   the angle by the errors of I and R, and the odd sheet pi - |alpha|.
4. The imaginary part ln(1 + t)/4 with t = 4|D|/W: `general` for t > 2^-20
   and `near` for t in [2^-901, 2^-20].
5. The cold path: exact pairs within 2^-120, ln t for t > 2^900, and the
   quotients rounded once.
6. Binary32: the angle of `Slope::of32` with R within 5.02u |R + iI| and I
   within u, and the binary32 `ln_1p` of `log.py` with 0 <= k <= 558 at t
   within eps_t.

Every quantity is a ball of python-flint `arb`, which rounds outward; each
rounding adds u times the bound on its operand magnitude plus the propagated
error, as in `complex.py`.

Run: .venv/bin/python -I complex_bearing.py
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
GAP = arb(2) ** -20


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quotient(dekker: bool) -> tuple[arb, arb]:
    """(lambda, eps_q) of q + q_l for (n + n_l)/(d + d_l): q = RN(n RN(1/d)),
    rho = n - q d exact, w = RN(RN(rho + n_l) - q d_l) (`Dekker`: q d_l rounded
    first), q_l = RN(w RN(1/d)); relative to n/d."""
    first = (1 + U) ** 2 - 1
    # |rho| <= first n, the first sum and its rounding.
    a = (first + U) * (1 + U)
    product = U * (1 + first)
    # |w| <= b, and the roundings of the two sums (and of the product).
    b = (a + product) * (1 + U)
    roundings = U * (first + U) + U * (a + product) + (U * product if dekker else 0)
    lam = b * (1 + U) ** 2 / (1 - first)
    # q_l against the exact w/(d + d_l): the reciprocal and product roundings,
    # the dropped d_l/d, and the roundings inside w.
    exact_w = first + U + product
    eps = exact_w * ((1 + U) ** 2 - 1 + U / (1 - U)) + roundings * (1 + U) ** 2
    # Relative to the exact quotient (n + n_l)/(d + d_l) >= (n/d)(1 - u)/(1 + u).
    return upper(lam), upper(eps * (1 + U) / (1 - U))


def fast_words() -> dict:
    """The bounds of item 1 (both multipliers: every product is exact)."""
    # A sum s of two exact products with errors: rho = RN(t + RN(e1 + e2)).
    eta = arb("3.01") * U * U / (GAP * (1 - U) * (1 - arb(2) ** arb("-32.9")))
    # Sums of squares within 3.2u^2 with |low| <= 2.02u; TwoSum exact; the
    # rest RN(t + RN(A_l -+ C_l)).
    inner = arb("2.02") * U * U * (1 + U)
    rest = U * (U + arb("2.02") * U * (1 + U))
    r_error = arb("3.2") * U * U + inner + rest
    p_error = r_error
    # D absolute: 3.01u^2 E_D with E_D <= P/2.
    d_error = arb("3.01") * U * U / 2
    # W = s_w + RN(t_w + RN(P_l - 2|D|_l)), |P_l| <= u P, 2|D| <= P.
    w_error = p_error + 2 * d_error + U * (U + U) * (1 + U) + U * (U + 2 * U * (1 + U))
    least = GAP * (1 - 3 * U) - w_error
    return {"eta": upper(eta), "eps_W": upper(w_error / least),
            "eps_R": upper(r_error / least)}


def real_part(arctangent, rows: list[dict], dekker: bool, lam: arb, eps_q: arb,
              moved: arb) -> arb:
    """The relative error of the real part before the last rounding: `Slope::of`
    in every quadrant of `Bearing` with |t_l| <= lam t and the quotient within
    eps_q t, the movement `moved` of the angle, and the odd sheet."""
    worst = arctangent.angle64(rows, lam, eps_q, dekker)
    # The angle moves by at most `moved` of itself; pi - |alpha| keeps the
    # relative error (|alpha| <= pi/2 <= pi - |alpha|) and adds two roundings
    # of terms below 2u pi against pi/2.
    return upper((worst + moved) * (1 + moved) + 8 * U * U)


def main() -> None:
    complex_logarithm = load("logarithm/complex.py")
    arctangent = load("circular/arctangent.py")
    with contextlib.redirect_stdout(io.StringIO()):
        log, const, poly64, _ = complex_logarithm.setup()
        rows = arctangent.tables()
    claims = {"re": 8, "im": 7}
    words = fast_words()
    assert words["eta"] < arb(2) ** -84 and words["eps_W"] < arb(2) ** arb("-81.5")
    assert words["eps_R"] < arb(2) ** arb("-82.5")
    print(f"fast words: eta 2^{log2(words['eta'])}, eps_W 2^{log2(words['eps_W'])},"
          f" eps_R 2^{log2(words['eps_R'])}")
    top = GAP * (1 + arb(2) ** -30)
    # A subnormal RN(t^2) moves the series by 2^-1076 against t >= 2^-901.
    underflow = arb(2) ** -170
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        lam, eps_q = quotient(dekker)
        assert lam < arb("4.04") * U and eps_q < 24 * U * U, (log2(lam / U), log2(eps_q / U / U))
        cases = {}
        for path, inputs in (("fast", words["eta"] + words["eps_R"]), ("cold", arb(2) ** -119)):
            cases[f"re {path}"] = real_part(arctangent, rows, dekker, lam, eps_q, inputs)
        for path, eps_t in (
            ("fast", (1 + eps_q) * (1 + words["eta"]) / (1 - words["eps_W"]) - 1),
            ("cold", (1 + eps_q) * (1 + arb(2) ** -119) / (1 - arb(2) ** -119) - 1),
        ):
            low = (U + lam) * (1 + U)
            double_word = U * (U + lam) + upper(eps_t) * (1 + lam)
            cases[f"im {path}, 1 + t"] = complex_logarithm.general(
                log, const, poly64, 0, dekker, low, double_word)
            cases[f"im {path}, series"] = complex_logarithm.near(
                log, 0, dekker,
                [(d, upper(eps_t) * d) for d in (arb(2) ** -901, arb(2) ** -40, top)],
                low_word=lam) + underflow
        # ln t for t > 2^900: ln(q + q_l) within 0.007u |ln q| + eps_q
        # (|ln q| <= ln 2), |s| ln 2 from the double word (2^-107 |s|), three
        # roundings below 0.71u + 2^13 u^2, and ln(1 + 1/t) < 2^-899, against
        # ln t >= 900 ln 2 - ln 2.
        far = (arb("0.007") * U * LN2 + eps_q + 4300 * arb(2) ** -107
               + U * arb("0.71") + 2 ** 13 * U * U + arb(2) ** -899) / (899 * LN2)
        cases["im cold, far"] = far
        for case, delta in cases.items():
            excess = delta / U
            claim = claims[case[:2]]
            assert excess < arb(2) ** -claim, (case, label, log2(excess))
            print(f"binary64 {case:>18} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")
    # Quotients rounded once (tiny angles, |D|/W below 2^-900): the double
    # word within 24u^2 of pairs within 2^-120, and the dropped 2^-899.
    rounded = 24 * U * U + 2 * arb(2) ** -120 + arb(2) ** -899
    assert rounded < arb(2) ** -100
    print(f"quotients rounded once: relative 2^{log2(rounded)}, bound 0.5 + 2^{log2(rounded / U)}")
    # Binary32: the binary64 values of the binary32 kernels.
    with contextlib.redirect_stdout(io.StringIO()):
        log.POLY32 = [log.floats("LOG_POLYNOMIALS32")[4 * j : 4 * j + 4] for j in range(3)]
        _, poly32 = log.polynomials(log.TABLE_DATA["rho"])
        logarithm32 = log.binary32(const, poly32, 558)
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        # R within 5.02u |u||v| and I within u: the angle moves by at most
        # 6.1u of itself; the odd sheet rounds pi - |alpha| once more.
        moved = arb("6.1") * U
        real = (arctangent.angle32(rows, dekker) + moved) * (1 + moved) + U + 4 * U * U
        # W = min(U, V) within (1 + u)^4 - 1, D within u, t one more rounding.
        eps_w = (1 + U) ** 4 - 1
        eps_t = upper((1 + U) ** 2 / (1 - eps_w) - 1)
        moved_t = eps_t / (1 - eps_t)
        imaginary = logarithm32[("ln_1p", dekker)] * (1 + moved_t) + moved_t + arb(2) ** -500
        claims32 = {"re": 20, "im": 18}
        for case, delta in (("re", real), ("im", imaginary)):
            excess = delta * 2 ** 24
            claim = claims32[case]
            assert excess < arb(2) ** -claim, (case, label, log2(excess))
            print(f"binary32 {case:>3} {label:>6}: delta <= 2^{log2(delta)},"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")


if __name__ == "__main__":
    main()
