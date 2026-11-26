"""Certify the tables and the error sums of `arctangent.rs` (`arctangent.md`).

The words are read from `tables/arctangent.rs` and `tables/constants.rs`.

1. ARCTANGENT_TABLE: for c = i/64, the double words of the bases of the
   four quadrants, arctan c, pi/2 - arctan c, pi - arctan c, and
   pi/2 + arctan c, and of the slope 1/(1 + c^2), each high word the nearest
   binary64 value and each low word the nearest binary64 value of the rest;
   ARCTANGENT_COEFFICIENTS: the binary64 values nearest the Taylor
   coefficients a_2, ..., a_9 of arctan at c; ARCTANGENT_QUADRATIC_LOW: the
   nearest binary64 values of a_2 minus its word. PI, HALF_PI, and
   THREE_QUARTERS_PI: double words.
2. The truncation of the Taylor series at degree 9 (binary64) and 6
   (binary32): with |a_k| <= (1 + c^2)^(-k/2)/k (a_k is the imaginary part
   of (c + i)^(-k) up to sign, over k), the tail beyond degree d is at most
   rho^(d+1)/((d + 1)(1 - rho)), rho = |h|/sqrt(1 + c^2).
3. The error sums of `arctangent.md` for both multipliers, for every row and
   quadrant (the mirrored angles pi - arctan t and pi/2 + arctan t evaluate
   as the others, from their own base): every rounded operation adds u times
   the bound on its operand magnitude plus the propagated error; for
   `Bearing::extended`, the absolute error.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I arctangent.py
"""

import re
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()
PI = arb.pi()
SOURCE = ((Path(__file__).parent.parent / "tables" / "circular" / "arctangent.rs").read_text(encoding="utf-8")
          + (Path(__file__).parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8"))
# |h| <= 1/128, with room for a ratio t that exceeds 1 by a few ulps.
ETA = arb(1) / 128 + arb(2) ** -50


def words(name: str) -> list[int]:
    body = re.search(rf"(?:const|static) {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def value(word: int) -> arb:
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def half_ulp(word: int) -> arb:
    return arb(2) ** (((word >> 52) & 0x7FF) - 1076)


def nearest(word: int, exact: arb) -> None:
    if word & 0x7FFF_FFFF_FFFF_FFFF == 0:
        assert abs(exact) < arb(2) ** -1074, hex(word)
        return
    assert abs(value(word) - exact) < half_ulp(word), hex(word)


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def taylor(c: arb, k: int) -> arb:
    """The k-th Taylor coefficient of arctan at c: (-1)^(k-1) Im((c + i)^-k)/k
    up to sign, computed as Im(-(i/2)(ln(1 + i x) - ln(1 - i x))) derivatives:
    arctan^(k)(c)/k! = ((-1)^(k-1)/k) Im((c - i)^(-k)) ... evaluated exactly
    through 1/(1 + x^2) = (1/(2i)) (1/(x - i) - 1/(x + i))."""
    if k == 0:
        return c.atan()
    z = acb(c, -1) ** (-k) - acb(c, 1) ** (-k)
    # d^(k-1)/dx^(k-1) of 1/(x - i) is (-1)^(k-1) (k-1)! (x - i)^(-k).
    return ((-1) ** (k - 1) * z / acb(0, 2)).real / k


class Q:
    """A computed quantity: bounds on the magnitude of its ideal value and on
    the distance of the computed value from it."""

    def __init__(self, magnitude, error=0) -> None:
        self.m = upper(magnitude)
        self.e = upper(error)


def rounded(magnitude: arb, error: arb) -> Q:
    return Q(magnitude, error + U * (magnitude + error))


def mul(a: Q, b: Q) -> Q:
    return rounded(a.m * b.m, a.e * b.m + a.m * b.e + a.e * b.e)


def add(a: Q, b: Q) -> Q:
    return rounded(a.m + b.m, a.e + b.e)


def fma(a: Q, b: Q, c: Q, dekker: bool) -> Q:
    error = a.e * b.m + a.m * b.e + a.e * b.e + c.e
    if dekker:
        error += U * (a.m + a.e) * (b.m + b.e)
    return rounded(a.m * b.m + c.m, error)


ANGLES = [words("ARCTANGENT_TABLE")[10 * i : 10 * i + 10] for i in range(65)]
COEFFICIENTS = [words("ARCTANGENT_COEFFICIENTS")[8 * i : 8 * i + 8] for i in range(65)]
QUADRATIC_LOW = words("ARCTANGENT_QUADRATIC_LOW")


def tables() -> list[dict]:
    assert len(words("ARCTANGENT_TABLE")) == 10 * 65 and len(words("ARCTANGENT_COEFFICIENTS")) == 8 * 65
    assert len(QUADRATIC_LOW) == 65
    pi_high, pi_low = words("PI")
    nearest(pi_high, PI)
    nearest(pi_low, PI - value(pi_high))
    half_high, half_low = words("HALF_PI")
    nearest(half_high, PI / 2)
    nearest(half_low, PI / 2 - value(half_high))
    three_high, three_low = words("THREE_QUARTERS_PI")
    nearest(three_high, 3 * PI / 4)
    nearest(three_low, 3 * PI / 4 - value(three_high))
    rows = []
    worst = arb(0)
    for i in range(65):
        c = arb(i) / 64
        exact = [c.atan(), PI / 2 - c.atan(), PI - c.atan(), PI / 2 + c.atan(), 1 / (1 + c * c)]
        errors = []
        for j, target in enumerate(exact):
            high, low = ANGLES[i][2 * j : 2 * j + 2]
            nearest(high, target)
            nearest(low, target - value(high))
            errors.append(upper(value(high) + value(low) - target))
        coefficients = []
        for k in range(2, 10):
            target = taylor(c, k)
            word = COEFFICIENTS[i][k - 2]
            nearest(word, target)
            coefficients.append((upper(target), upper(value(word) - target)))
        rest = taylor(c, 2) - value(COEFFICIENTS[i][0])
        nearest(QUADRATIC_LOW[i], rest)
        quadratic = upper(value(COEFFICIENTS[i][0]) + value(QUADRATIC_LOW[i]) - taylor(c, 2))
        assert abs(taylor(c, 1) - exact[4]) < arb(2) ** -200
        worst = max(worst, *errors)
        rows.append({"c": c, "errors": errors, "coefficients": coefficients,
                     "quadratic": quadratic, "slope": upper(exact[4]),
                     "bases": [upper(base) for base in exact[:4]]})
    print("ARCTANGENT_TABLE, ARCTANGENT_COEFFICIENTS, ARCTANGENT_QUADRATIC_LOW, PI, HALF_PI,"
          " THREE_QUARTERS_PI: nearest words;"
          f" double words within 2^{log2(worst)}")
    return rows


def truncation(c: arb, degree: int) -> arb:
    rho = ETA / (1 + c * c).sqrt()
    return upper(rho ** (degree + 1) / ((degree + 1) * (1 - rho)))


def tail_slope(c: arb) -> arb:
    """max |S'(h) - a_1 - 2 a_2 h| over |h| <= ETA."""
    rho = ETA / (1 + c * c).sqrt()
    return upper(3 * rho * rho / (1 - rho) ** 2 / (1 + c * c).sqrt())


def binary64(row: dict, relative: arb, quadrant: int, dekker: bool) -> tuple[arb, arb]:
    """Bounds on |V - Theta| and on |V| for `Slope::of` in a quadrant (the
    index of its base in the row) with |h| <= ETA and |t_l| <= relative t."""
    t_low = upper(relative * (row["c"] + ETA))
    h = Q(ETA)
    slope = Q(row["slope"])
    coefficient = [Q(m) for m, _ in row["coefficients"]]
    a2, a3, a4, a5, a6, a7, a8, a9 = coefficient
    product_error = Q(U * row["slope"] * ETA)
    square = mul(h, h)
    fourth = mul(square, square)
    inner = fma(fourth, a9, fma(square, fma(h, a8, a7, dekker), fma(h, a6, a5, dekker), dekker), dekker)
    series = fma(fourth, inner,
                 fma(square, fma(h, a4, a3, dekker), fma(h, a2, Q(U * row["slope"]), dekker), dekker), dekker)
    if t_low > 0:
        slope_t = fma(Q(2 * a2.m), h, slope, dekker)
        error = fma(slope_t, Q(t_low), product_error, dekker)
    else:
        error = product_error
    tail = fma(h, series, error, dekker)
    base = row["bases"][quadrant]
    high = Q(base + row["slope"] * ETA)
    sum_error = Q(U * high.m)
    low = add(Q(U * base), add(sum_error, tail))
    total = low.e
    # The table, the coefficient roundings, the truncation, and the slope at t.
    total += row["errors"][quadrant] + row["errors"][4] * ETA
    total += sum(e * ETA ** (k + 2) for k, (_, e) in enumerate(row["coefficients"]))
    total += truncation(row["c"], 9)
    total += t_low * tail_slope(row["c"]) + t_low * t_low
    return upper(total), upper(high.m + low.m + low.e)


def extended(row: dict, quadrant: int, dekker: bool) -> tuple[arb, arb]:
    """Bounds on |V - Theta| and on the low word for `Slope::extended` in a
    quadrant with |h| <= ETA and the quotient's |t_l| <= 2.02u t: a_1 h, h^2, and a_2 h^2
    exact, the series from a_3 rounded at h^3, and t_l through the slope to
    second order."""
    t_low = upper(arb("2.02") * U * (row["c"] + ETA))
    h = Q(ETA)
    # s = RN(h^2) with s + s_e = h^2 exactly.
    square = Q(ETA * ETA, U * ETA * ETA)
    coefficient = [Q(m) for m, _ in row["coefficients"]]
    a2, a3, a4, a5, a6, a7, a8, a9 = coefficient
    fourth = mul(square, square)
    series = fma(fourth, fma(square, a9, fma(h, a8, a7, dekker), dekker),
                 fma(square, fma(h, a6, a5, dekker), fma(h, a4, a3, dekker), dekker), dekker)
    # 3 a_3 rounded, 2 a_2 exact: the slope at t to second order.
    slope_t = fma(fma(Q(3 * a3.m, U * 3 * a3.m), h, Q(2 * a2.m), dekker), h, Q(row["slope"]), dekker)
    error = fma(slope_t, Q(t_low), Q(U * row["slope"] * ETA), dekker)
    quadratic_error = Q(U * a2.m * ETA * ETA)
    small = fma(Q(U * row["slope"]), h,
                fma(a2, Q(U * ETA * ETA), fma(Q(U * a2.m), square, quadratic_error, dekker), dekker), dekker)
    cube = mul(h, square)
    tail = fma(cube, series, add(small, error), dekker)
    base = row["bases"][quadrant]
    first = base + row["slope"] * ETA
    second = first + a2.m * ETA * ETA
    errors = add(Q(U * first), Q(U * second))
    low = add(Q(U * base), add(errors, tail))
    total = low.e
    # The table, a_2 as a double word, the coefficients from a_3, the
    # truncation, the slope of t_l beyond second order, and t_l^2.
    total += row["errors"][quadrant] + row["errors"][4] * ETA + row["quadratic"] * ETA**2
    total += sum(e * ETA ** (k + 2) for k, (_, e) in enumerate(row["coefficients"]) if k >= 1)
    total += truncation(row["c"], 9)
    rho = ETA / (1 + row["c"] ** 2).sqrt()
    total += t_low * upper(rho**3 / ((1 - rho) * (1 + row["c"] ** 2).sqrt())) + t_low * t_low
    # The quotient: |t + t_l - n/d| <= 6.2u^2 t through a slope <= 1.
    total += arb("6.2") * U * U * (row["c"] + ETA)
    return upper(total), upper(low.m + low.e)


def bearing_extended(rows: list[dict], dekker: bool) -> arb:
    """The absolute error of `Bearing::extended`: every row and quadrant, and
    the final Fast2Sum, exact."""
    worst = arb(0)
    for row in rows:
        for quadrant in range(4):
            error, _ = extended(row, quadrant, dekker)
            worst = max(worst, error)
    return worst


def binary32(row: dict, quadrant: int, dekker: bool) -> arb:
    """A bound on |V - Theta| for `Slope::of32` in a quadrant with |h| <= ETA,
    including the rounding of t (relative u) through the slope."""
    h = Q(ETA)
    slope = Q(row["slope"])
    a2, a3, a4, a5, a6 = [Q(m) for m, _ in row["coefficients"][:5]]
    square = mul(h, h)
    series = fma(square, fma(square, fma(h, a6, a5, dekker), fma(h, a4, a3, dekker), dekker),
                 fma(h, a2, slope, dekker), dekker)
    base = row["bases"][quadrant]
    result = fma(h, series, Q(base, U * base), dekker)
    total = result.e + row["errors"][4] * ETA
    total += sum(e * ETA ** (k + 2) for k, (_, e) in enumerate(row["coefficients"][:5]))
    total += truncation(row["c"], 6)
    # t carries a relative error u (a quotient), through a slope <= 1.
    total += U * (row["c"] + ETA)
    return upper(total)


def angle32(rows: list[dict], dekker: bool) -> arb:
    """The relative error of the binary64 value of every binary32 angle: the
    largest ratio of `binary32` to the angle over the rows and quadrants."""
    worst = arb(0)
    for i, row in enumerate(rows):
        for quadrant in range(4):
            error = binary32(row, quadrant, dekker)
            if i == 0 and quadrant == 0:
                ratio = error / (ETA * (1 - ETA * ETA / 3))
            else:
                ratio = error / least(row, quadrant)
            worst = max(worst, upper(ratio))
    return worst


def angle64(rows: list[dict], relative: arb, quotient: arb, dekker: bool,
            quadrants: int = 4) -> arb:
    """The relative error of `Slope::of` over every row and the first
    `quadrants` quadrants, with |t_l| <= relative t and t + t_l within
    quotient times t of the ratio, which moves the angle by at most that
    much of t (a slope <= 1)."""
    worst = arb(0)
    for i, row in enumerate(rows):
        for quadrant in range(quadrants):
            error, _ = binary64(row, relative, quadrant, dekker)
            if i == 0 and quadrant == 0:
                # Theta = arctan t >= t (1 - t^2/3); the sum has no constant
                # term (|t_l| is proportional to t), so its ratio to t
                # increases with t.
                ratio = (error / ETA + quotient) / (1 - ETA * ETA / 3)
            else:
                ratio = (error + quotient) / least(row, quadrant)
            worst = max(worst, upper(ratio))
    return worst


def least(row: dict, quadrant: int) -> arb:
    """A lower bound on the angle over the row in a quadrant: arctan t,
    pi/2 - arctan t, pi - arctan t, or pi/2 + arctan t for t within ETA of c
    (and t <= 1 + 2^-50)."""
    top = min(arb(1) + arb(2) ** -50, row["c"] + ETA).atan()
    bottom = (row["c"] - ETA).atan()
    return arb((bottom, PI / 2 - top, PI - top, PI / 2 + bottom)[quadrant].lower())


def main() -> dict:
    """Check every claim and return the binary64 deltas by (name, multiplier)."""
    rows = tables()
    claims64 = {"atan": 9, "atan 1/x": 9, "atan2": 8}
    claims32 = 20
    results = {}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        # |t_l| <= relative t, and t + t_l within quotient t of the ratio:
        # 1.01u^2 for 1/|x|, 6.2u^2 for n/d; atan2 takes all four quadrants.
        for name, relative, quotient, quadrants in (
                ("atan", arb(0), arb(0), 2), ("atan 1/x", U / 2, arb("1.01") * U * U, 2),
                ("atan2", arb("2.02") * U, arb("6.2") * U * U, 4)):
            worst = angle64(rows, relative, quotient, dekker, quadrants)
            results[(name, label)] = worst
            excess = worst / U
            claim = claims64[name]
            assert excess < arb(2) ** -claim, (name, label, log2(excess))
            print(f"binary64 {name:>8} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")
        absolute = bearing_extended(rows, dekker)
        assert absolute < arb(2) ** -71, (label, log2(absolute))
        results[("extended", label)] = absolute
        print(f"Bearing::extended {label:>6}: |V - angle| <= 2^{log2(absolute)} < 2^-71")
        worst = angle32(rows, dekker)
        excess = worst * 2**24
        assert excess < arb(2) ** -claims32, (label, log2(excess))
        print(f"binary32 all {label:>6}: delta <= 2^{log2(worst)}, bound 0.5 + 2^{log2(excess)}"
              f" < 0.5 + 2^-{claims32}")
    return results


if __name__ == "__main__":
    main()
