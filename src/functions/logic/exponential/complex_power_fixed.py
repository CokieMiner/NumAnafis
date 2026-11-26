"""Generate and certify the tables of `complex_power_fixed.rs`, and certify the
error sums of `complex_power_fixed.md`.

1. The tables: COMPLEX_POWER_LOGARITHMS holds ln(1 + 2^-k)/pi and
   COMPLEX_POWER_ARCTANGENTS holds arctan(2^-k)/pi for k = 1, ..., 32, each
   the multiple of 2^-1216 nearest the value, in the words of
   REDUCTION_TURNS.
2. The reductions: the sums of the factors over k >= 1 exceed ln 2 and pi/4,
   and their tails beyond k = 32 stay below 2^-32 by more than the
   perturbations of the truncated steps.
3. The series: lcm(1, ..., 37) and lcm(1, 3, ..., 37) fit 64 bits, the scaled
   sums fit the integer word, and the remainders.
4. The error sums in units of 2^-1216: Lambda = ln|z|/pi and
   Theta = arg z/pi, the window of A/pi and B/pi on the grid 2^-4544, the
   double words of A and of the angle, and the evaluation of `complex.md`:
   0.5 ULP + 2^-4 ULP(S).

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I complex_power_fixed.py [--write]
"""

import contextlib
import importlib.util
import io
import math
import re
import sys
from pathlib import Path

from flint import arb, ctx

ctx.prec = 1600
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "exponential" / "complex_power.rs"
PI = arb.pi()
LN2 = arb(2).log()
U = arb(2) ** -53
NU = arb(2) ** -1216
COUNT = 32
WORDS = 20
MAX_FACTORS = 24
MAX_TERMS = 600


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def nearest(x: arb) -> int:
    """The integer nearest 2^1216 x, determined by the ball."""
    scaled = x * arb(2) ** 1216
    candidate = (scaled + arb(1) / 2).floor().unique_fmpz()
    assert candidate is not None and abs(scaled - int(candidate)) < arb(1) / 2
    return int(candidate)


def generate() -> dict[str, list[int]]:
    """The rows of both tables as integers (multiples of 2^-1216)."""
    return {
        "COMPLEX_POWER_LOGARITHMS": [nearest((1 + arb(2) ** -k).log() / PI) for k in range(1, COUNT + 1)],
        "COMPLEX_POWER_ARCTANGENTS": [nearest((arb(2) ** -k).atan() / PI) for k in range(1, COUNT + 1)],
    }


def split(value: int) -> list[int]:
    """The 20 words of a nonnegative multiple of 2^-1216 below 2^64, word 0
    the integer part."""
    assert 0 <= value < 1 << (64 * WORDS)
    return [(value >> (64 * (WORDS - 1 - w))) & ((1 << 64) - 1) for w in range(WORDS)]


def write() -> None:
    """Write `tables/complex_power.rs` from the generated rows."""
    rows = generate()
    docs = {
        "COMPLEX_POWER_LOGARITHMS": "$\\ln(1 + 2^{-k})/\\pi$",
        "COMPLEX_POWER_ARCTANGENTS": "$\\arctan(2^{-k})/\\pi$",
    }
    out = [
        "//! The tables of the fixed-point complex power",
        "//! (`exponential/complex_power_fixed.rs`), generated and certified by",
        "//! `exponential/complex_power_fixed.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
    ]
    for index, (name, values) in enumerate(rows.items()):
        if index:
            out.append("")
        out += [
            f"    /// {docs[name]} for $k = 1, \\dots, 32$, each the multiple of",
            "    /// $2^{-1216}$ nearest the value, in the words of `REDUCTION_TURNS`.",
            "    #[rustfmt::skip]",
            f"    pub const {name}: &[[u64; 20]; 32] = {{",
            "        static WORDS: [[u64; 20]; 32] = [",
        ]
        out += ["            [" + ", ".join(f"0x{'_'.join(f'{word:016x}'[k : k + 4] for k in range(0, 16, 4))}"
                                         for word in split(value)) + "],"
                for value in values]
        out += ["        ];", "        &WORDS", "    };"]
    out.append("}")
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"tables/complex_power.rs: {len(rows)} tables of {COUNT} rows written")


def read(name: str) -> list[int]:
    """The rows of the static `name` as integers."""
    source = TABLES.read_text(encoding="utf-8")
    body = re.search(rf"const {name}\b.*?static WORDS[^=]*=(.*?);\n", source, re.S)
    assert body is not None, name
    words = [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]
    assert len(words) == COUNT * WORDS, name
    return [sum(word << (64 * (WORDS - 1 - w)) for w, word in enumerate(words[r * WORDS : (r + 1) * WORDS]))
            for r in range(COUNT)]


def tables() -> None:
    """Every stored row is the generated one: the nearest multiple of 2^-1216."""
    for name, values in generate().items():
        assert read(name) == values, name
    print(f"tables: {2 * COUNT} rows, each within 2^-1217 of its value")


def reductions() -> None:
    """The greedy reductions: the sums of the factors cover the operands, and
    the tails after k = 32 stay below 2^-32 by more than the perturbations."""
    # sum_{k >= 1} ln(1 + 2^-k) and arctan(2^-k): 200 terms and a tail below
    # sum_{k > 200} 2^-k = 2^-200.
    logarithms = sum(((1 + arb(2) ** -k).log() for k in range(1, 201)), arb(0))
    arctangents = sum(((arb(2) ** -k).atan() for k in range(1, 201)), arb(0))
    assert logarithms > LN2 and arctangents > PI / 4
    log_tail = sum(((1 + arb(2) ** -k).log() for k in range(COUNT + 1, 400)), arb(0)) + arb(2) ** -399
    atan_tail = sum(((arb(2) ** -k).atan() for k in range(COUNT + 1, 400)), arb(0)) + arb(2) ** -399
    # Perturbations: 2 nu per step of the logarithm (x >= 1/2), sqrt 2 nu per
    # rotation (|v| >= 1) and nu from the truncated smaller component.
    assert log_tail + 64 * NU < arb(2) ** -COUNT
    assert atan_tail + (COUNT * arb(2).sqrt() * (1 + NU) + 1) * NU < arb(2) ** -COUNT
    print(f"reductions: sums {logarithms.str(5, radius=False)} > ln 2 and {arctangents.str(5, radius=False)} > pi/4;"
          f" tails 2^-32 - 2^{log2(arb(2) ** -COUNT - log_tail)} and 2^-32 - 2^{log2(arb(2) ** -COUNT - atan_tail)}")


def product_error() -> arb:
    """The truncation of `product` in units of nu: the partial products of
    words i + j >= 21 and the dropped word at 2^-1280."""
    dropped = sum((arb(39 - s) * arb(2) ** (128 - 64 * s) for s in range(21, 39)), arb(0))
    return upper(dropped / NU + 1)


def series_constants() -> None:
    """The multipliers fit 64 bits, and the scaled sums the integer word."""
    logarithm = math.lcm(*range(1, 38))
    arctangent = math.lcm(*range(1, 38, 2))
    assert logarithm == 5_342_931_457_063_200 and arctangent == 166_966_608_033_225
    assert logarithm < 2**64 and arctangent < 2**64
    t = arb(2) ** -COUNT
    # L sum_{n <= 37} t^n/n <= L (-ln(1 - t)) and L' arctan r <= L' r, below
    # the integer word with its sign.
    assert logarithm * -(1 - t).log() < 2**63 and arctangent * t * (1 + t) < 2**63
    print(f"series: lcm(1..37) = 2^{log2(arb(logarithm))}, lcm(1, 3..37) = 2^{log2(arb(arctangent))}")


def errors() -> tuple[arb, arb]:
    """The errors of Lambda and Theta in units of nu."""
    p = product_error()
    t = arb(2) ** -COUNT
    r = t * (1 + arb(2) ** -63)
    # ln m: m within 4 nu relatively (88 nu for double-word bases), 32 steps within 2 nu each.
    reduction = 88 + 2 * COUNT
    # -ln(1 - t): each power within p/(1 - t), the sum over n = 2..37 of
    # the powers over n, the quotient by L (1), the remainder of the series.
    harmonic = sum((arb(1) / n for n in range(2, 38)), arb(0))
    series = p / (1 - t) * harmonic + 1 + t**38 / (38 * (1 - t)) / NU
    # Times the row of 1/pi (truncated: nu), its product (p).
    turns = (reduction + series) / PI + t + p + COUNT * arb(1) / 2
    # Lambda = (N ln 2/pi - (-ln m)/pi)/2 with |N| = |2(e + s) + j| <= 4300 (the row of
    # ln 2/pi truncated: nu each), halved with one more truncation.
    lam = upper((4300 + turns) / 2 + 1)
    # Newton's reciprocal of A in [1, 3.3): 1 - A R_0 within 2^-51, each step
    # squares it and adds A (R p + p), R <= 1 + e.
    e = arb(2) ** -51
    for _ in range(5):
        e = e * e + arb("3.3") * ((1 + e) * p + p) * NU
    newton = upper(e / NU)
    assert newton < 300
    # For the separated logarithm tail both components are placed in [1, 2),
    # so their normalized ratio is below 2. Include the two input placements,
    # Newton's error and the first product, then the square and times 1/pi.
    separated_ratio = 2 * (newton + 1) + 2 + p
    separated_square = separated_ratio * (4 + separated_ratio * NU) + p
    separated_tail = separated_square / PI + (2 + separated_ratio * NU) ** 2 + p
    assert separated_tail < 3000
    assert 3000 * NU * arb(2) ** -1163 + arb(2) ** -2320 < NU
    # r = B R within (B/A) e + p; the square of r within p; the powers within
    # p (1 + r)/(1 - r^2); the sum over odd n = 3..37; the quotient by L'; the
    # remainder; the arguments: nu (smaller component), sqrt 2 nu per rotation.
    ratio = r * newton + p
    odd = sum((arb(1) / n for n in range(3, 38, 2)), arb(0))
    arctangent = p * (1 + r) / (1 - r * r) * odd + 1 + r**39 / (39 * (1 - r * r)) / NU
    angle = 1 + COUNT * arb(2).sqrt() * (1 + NU) + ratio + arctangent
    theta = upper(angle / PI + r + p + COUNT * arb(1) / 2)
    print(f"Lambda within {lam.str(6, radius=False)} nu = 2^{log2(lam * NU)},"
          f" Theta within {theta.str(6, radius=False)} nu = 2^{log2(theta * NU)}"
          f" (product {p.str(6, radius=False)} nu, Newton {newton.str(4, radius=False)} nu)")
    return lam, theta


def exponent(lam: arb, theta: arb, evaluation) -> None:
    """The window, the double words of A and of the angle, and the bound."""
    # A factor contributes Lambda (including its separated tail) and Theta,
    # with up to four shifts on the window grid. An additive term uses only 1/pi.
    unit = arb(2) ** -4544
    factor_error = arb(2) ** 1024 * (lam + 1 + theta) * NU + 4 * unit
    term_error = arb(2) ** 1024 * NU + unit
    window = upper(MAX_FACTORS * factor_error + MAX_TERMS * term_error)
    assert window < arb(2) ** arb("-173.9")
    # A/pi below 2^20: V = 2^64 A/pi below 2^84 and its rest below 2^30 in
    # units of 2^-64, the word at 2^-128 rounded (2^10 of its units), the sum
    # rounded (u (2^30 + 1) units of 2^-64), the word at 2^-192 dropped;
    # A = (A/pi) pi with pi within 2^-106 and the product within 3u^2
    # (`scaled.md`).
    converted = (arb(2) ** 10 + 1) * arb(2) ** -128 + U * (arb(2) ** 30 + 1) * arb(2) ** -64
    a = upper(PI * (window + converted) + PI * arb(2) ** 20 * (arb(2) ** -106 / PI + 3 * U * U))
    # 64 B/pi modulo 128: the window, the bits below 2^-134 of B/pi, the
    # halving at 2^-127 of a step, the low word (rest below 2^72 at 2^-127,
    # rounded); then y = rho pi/64 with the spacing within 2^-106 relatively
    # and the products of `Angle::large` (within 4u^2 of |y| <= pi/128).
    steps = 64 * (window + arb(2) ** -134) + arb(2) ** -127 + arb(2) ** (72 - 53 - 127)
    b = upper(PI / 64 * steps + PI / 128 * (arb(2) ** -106 + 4 * U * U))
    eta = a + b
    delta = evaluation.evaluation(evaluation.ROTATION[True], evaluation.COLD_TAIL, True) * U
    moved = eta * (1 + eta) * (1 + delta)
    excess = upper(arb("1.5") * (delta + moved) / U)
    assert excess < arb(2) ** -4, log2(excess)
    print(f"exponent: A/pi and B/pi within 2^{log2(window)}, A within 2^{log2(a)}, the angle within"
          f" 2^{log2(b)}; 0.5 ULP + 2^{log2(excess)} ULP(S) < 0.5 ULP + 2^-4 ULP(S)")


def main() -> None:
    if "--write" in sys.argv[1:]:
        write()
    with contextlib.redirect_stdout(io.StringIO()):
        power = load(HERE / "complex_power.py")
    # The loaded certificate sets its own precision.
    ctx.prec = 1600
    tables()
    reductions()
    series_constants()
    lam, theta = errors()
    exponent(lam, theta, power)


if __name__ == "__main__":
    main()
