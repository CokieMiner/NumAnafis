"""Generate the polynomial of `Reduction::extended` (`log.rs`) and certify the
error sums of `pow.rs` (`pow.md`).

The words are read from `tables/log.rs`; the tables, the constants, and the rounding
model of the logarithm come from `log.py`, loaded by path.

1. LOG_EXTENDED equals the generated coefficients: the polynomial of degree 6
   that interpolates P(r) = (ln(1 + r) - r + r^2/2)/(r^3/2) at the seven
   Chebyshev points of [-R, R], R = 93/2^14, each coefficient rounded to the
   nearest binary64 value. Its error max |p(r) - P(r)| over |r| <= R is bounded
   with the series of P summed to 60 terms, the alternating tail bound, and
   512 subintervals; R exceeds every |zv - 1| of the logarithm table.
2. The extended logarithm: for every subinterval with k = 0, and for |k| = 1
   and the largest |k| (the error is affine in |k| and the logarithm grows
   linearly, so the ratio is monotone in |k|), the two Fast2Sum conditions
   and the error of H + T relative to ln x. Every rounded operation adds u
   times the bound on its operand magnitude plus the propagated error.
3. The power: the error of y ln x at the largest |y ln x| of a normal result,
   and the relative error of the result with the exponential of `exp.md`;
   the same at the largest |y ln x| of a nonzero result, with the second
   rounding of a subnormal result.
4. Binary32: the relative error of the binary64 value, from the binary32
   logarithm of `log.py`.

Every certified quantity is a ball of python-flint `arb`, which rounds
outward.

Run: .venv/bin/python -I pow.py            (certify)
     .venv/bin/python -I pow.py --write    (rewrite LOG_EXTENDED in `tables/log.rs`)
"""

import contextlib
import importlib.util
import io
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import arb, arb_mat, ctx, fmpq

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "logarithm" / "log.rs"
SOURCE = TABLES.read_text(encoding="utf-8")
# The polynomial domain |r| <= R.
RADIUS = Fraction(93, 2**14)
DEGREE = 6
TERMS = 60
# exp.md: the relative error of 2^m T (1 + t) before the last rounding, in u,
# with 2^-77.9 in place of 2^-78 for the reduction of the sum (pow.md).
EXPONENTIAL = {False: arb("0.005665"), True: arb("0.008403")}
# The largest |y ln x| of a normal result: ln of the overflow threshold.
LARGEST = ((2 - arb(2) ** -53) * arb(2) ** 1023).log()
# The largest |y ln x| of a nonzero result: ln of half the least subnormal.
SMALLEST = 1075 * LN2
# exp.md: the relative error of the binary64 value of the binary32 exponential.
NARROW_EXPONENTIAL = arb(2) ** arb("-42.1")


def words(name: str) -> list[int]:
    body = re.search(rf"const {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def generate() -> list[int]:
    """The words of the interpolating polynomial of P at the Chebyshev points
    of [-R, R]: the linear system is solved in ball arithmetic, and each
    coefficient ball lies inside the rounding interval of its word."""
    radius = arb(RADIUS.numerator) / RADIUS.denominator
    size = DEGREE + 1

    def exact(r: arb) -> arb:
        # P(r) = sum_{n >= 3} (-1)^(n+1) (2/n) r^(n-3), with its tail as a ball.
        total = arb(0)
        for n in reversed(range(3, 3 + TERMS)):
            total = total * r + arb((-1) ** (n + 1) * 2) / n
        return total + arb(0, 1) * upper(2 * radius**TERMS / (TERMS + 3) / (1 - radius))

    # The system is solved in the variable r/R, where its nodes are the
    # Chebyshev points of [-1, 1].
    nodes = [arb.cos_pi_fmpq(fmpq(2 * j + 1, 2 * size)) for j in range(size)]
    system = arb_mat(size, size, [node**power for node in nodes for power in range(size)])
    solution = system.solve(arb_mat(size, 1, [exact(radius * node) for node in nodes]))
    out = []
    for i in range(size):
        ball = solution[i, 0] / radius**i
        mantissa, exponent = ball.mid().man_exp()
        middle = Fraction(int(mantissa)) * Fraction(2) ** int(exponent)
        word = int.from_bytes(struct.pack(">d", middle.numerator / middle.denominator), "big")
        assert abs(value(word) - ball) < arb(2) ** (((word >> 52) & 0x7FF) - 1076), i
        out.append(word)
    return out


def write() -> None:
    """Replace the words of LOG_EXTENDED in `tables/log.rs` by the generated ones."""
    body = "".join(f"        f64::from_bits(0x{'_'.join(f'{word:016x}'[k : k + 4] for k in range(0, 16, 4))}),\n"
                   for word in generate())
    text, count = re.subn(r"(const LOG_EXTENDED\b[^=]*= \[\n).*?(    \];\n)", rf"\g<1>{body}\g<2>", SOURCE, flags=re.S)
    assert count == 1
    TABLES.write_text(text, encoding="utf-8")
    print(f"tables/log.rs: LOG_EXTENDED, {DEGREE + 1} words written")


def polynomial() -> arb:
    """max |p(r) - P(r)| over |r| <= R for the stored coefficients."""
    stored = words("LOG_EXTENDED")
    assert stored == generate(), "LOG_EXTENDED differs from the generated coefficients"
    radius = arb(RADIUS.numerator) / RADIUS.denominator
    coefficients = [value(word) for word in stored] + [arb(0)] * (TERMS - DEGREE - 1)
    difference = [coefficients[i] - arb((-1) ** i * 2) / (i + 3) for i in range(TERMS)]
    tail = 2 * radius**TERMS / (TERMS + 3) / (1 - radius)
    worst = arb(0)
    pieces = 512
    for piece in range(pieces):
        ball = (-radius + 2 * radius * piece / pieces).union(-radius + 2 * radius * (piece + 1) / pieces)
        total = arb(0)
        for coefficient in reversed(difference):
            total = total * ball + coefficient
        worst = max(worst, upper(total) + tail)
    print(f"LOG_EXTENDED: generated coefficients, |p - P| <= 2^{log2(worst)} on |r| <= {RADIUS}")
    return worst


def load_log():
    """`log.py` with its tables and constants set up, and the binary64 relative
    errors of `Reduction::evaluate`."""
    spec = importlib.util.spec_from_file_location("log", HERE.parent / "logarithm" / "log.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with contextlib.redirect_stdout(io.StringIO()):
        module.reduction()
        module.TABLE_DATA = module.table()
        const = module.constants()
        module.POLY64 = [module.floats("LOG_POLYNOMIALS")[7 * j : 7 * j + 7] for j in range(3)]
        poly64, _ = module.polynomials(module.TABLE_DATA["rho"])
        wide = module.errors64(const, poly64)
    return module, const, wide


def extended(log, const: list[dict], poly: arb, dekker: bool, addend=None, floor: arb | None = None,
             binade: int = 0) -> arb:
    """The relative error of H + T as ln x, over every case of `log.md`.

    With `addend`, a function of |r| <= t giving bounds on the magnitude of
    the addend and on its distance from the exact rest of the logarithm,
    the addend joins the constant word with one rounding; on the
    subinterval of 1 the error then has a constant term, so the ratio is
    also taken at |r| = `floor`. With `binade` k_0 >= 1, only the arguments
    of the reduction exponents k >= k_0 count (x >= 2^(k_0) times the least
    table edge), where the ratio is largest at k_0 or at the top."""
    Q, rounded, mul, add, fma = log.Q, log.rounded, log.mul, log.add, log.fma
    rows = log.TABLE_DATA["rows"]
    rho = log.TABLE_DATA["rho"]
    assert rho <= arb(RADIUS.numerator) / RADIUS.denominator
    c = const[0]
    coefficients = [Q(value(word)) for word in words("LOG_EXTENDED")]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))

    def total(t: arb, k: int, row, least: arb) -> arb:
        """|H + T - ln x| for |r| <= t, with the Fast2Sum conditions checked
        against the lower bound `least` of |ln x|."""
        if row is None:
            lh = max(r["bases"][0][0] for r in rows)
            ll = max(r["bases"][0][1] for r in rows)
            table_error = max(r["bases"][0][2] for r in rows)
        else:
            lh, ll, table_error = row["bases"][0]
        r = Q(t)
        word = abs(k) * c["high"] + lh
        # A + a = w + r and B + b = A - q exactly; q + q_e = r^2/2 exactly.
        a = Q(U * (word + t))
        q = t * t / 2
        b = Q(U * (word + t + q))
        q_error = Q(U * q)
        constant = fma(Q(abs(k)), Q(c["low"]), Q(ll), dekker)
        if addend is not None:
            constant = add(constant, Q(*addend(t)))
        # c = RN(r q) with q = RN(r^2/2): within 2u of r^3/2.
        cube = rounded(t * q, U * t * q)
        square = Q(t * t, 2 * U * q)
        rest = fma(
            square,
            fma(square, fma(r, coefficients[6], coefficients[5], dekker),
                fma(r, coefficients[4], coefficients[3], dekker), dekker),
            fma(r, coefficients[2], coefficients[1], dekker),
            dekker,
        )
        small = fma(cube, mul(r, rest), constant, dekker)
        errors = add(add(a, b), q_error)
        tail = fma(cube, coefficients[0], add(errors, small), dekker)
        error = tail.e + abs(k) * c["scale_error"] + table_error + t * q * poly
        # Fast2Sum: |A| >= |q|, and |B| >= |T| for the last sum.
        magnitude = least - 2 * t * q - 4 * U * (word + t)
        assert magnitude >= q, (k, t)
        assert magnitude - q >= tail.m + tail.e, (k, t)
        return upper(error)

    worst = arb(0)
    for row in rows if binade == 0 else []:
        t = row["rho"]
        if row["v"] == 1:
            # k = 0, v = 1: |ln(1 + r)| >= t(1 - t/2), and every term is a
            # polynomial in t, without constant term unless an addend joins;
            # the ratio is then largest at an end of [floor, t].
            for end in (t, floor) if addend is not None else (t,):
                least = end * (1 - end / 2)
                worst = max(worst, upper(total(end, 0, row, least) / least))
            continue
        least = row["mu"]
        worst = max(worst, upper(total(t, 0, row, least) / least))
    largest = max(r["bases"][0][0] for r in rows)
    for k in (max(binade, 1), 1074):
        assert k * c["high"] - largest >= rho * (1 + U)
        least = k * LN2 - lmax
        worst = max(worst, upper(total(rho, k, None, least) / least))
    return worst


def main() -> dict:
    """Certify everything and return the relative errors of the binary64
    power before the last rounding, per multiplier."""
    poly = polynomial()
    log, const, wide = load_log()
    out = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        logarithm = extended(log, const, poly, dekker)

        def power(largest: arb) -> arb:
            # E = y (H' + T') with the exact product y H' and the rounded low
            # word: within 4u^2 |E| of y (H + T).
            exponent = largest * (logarithm + 4 * U * U)
            return upper(((exponent.exp() - 1) * (1 + EXPONENTIAL[dekker] * U) + EXPONENTIAL[dekker] * U) / U)

        excess = power(LARGEST)
        assert excess < arb(2) ** -5, (label, excess)
        out[dekker] = excess * U
        print(f"binary64 {label:>6}: ln x within 2^{log2(logarithm)},"
              f" delta <= {excess.str(5, radius=False)}u, bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-5")
    # A subnormal result: the cold path (`Dekker`) rounds a normal value and
    # then scales it, so half of its bound plus half a subnormal ulp.
    subnormal = (arb("0.5") + power(SMALLEST)) / 2
    assert subnormal < arb("0.25") + arb(2) ** -6
    print(f"binary64 subnormal: 0.5 + {subnormal.str(5, radius=False)} < 0.75 + 2^-6")
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        # Binary64 natural logarithm (`Reduction::new32` is exact for binary32,
        # so `evaluate` + rounding has error <= (u + delta_e(1 + u))), one
        # product rounding, |y ln x| < 128, and `Power::exponential32`.
        log_err = upper(U + wide[("e", dekker)] * (1 + U))
        exponent = 128 * (log_err + U) * (1 + U)
        delta = upper((exponent.exp() - 1) * (1 + NARROW_EXPONENTIAL) + NARROW_EXPONENTIAL)
        assert delta * 2**24 < arb(2) ** -17
        print(f"binary32 {label:>6}: delta <= 2^{log2(delta)},"
              f" bound 0.5 + 2^{log2(delta * 2**24)} < 0.5 + 2^-17")
    return out


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write()
    else:
        main()
