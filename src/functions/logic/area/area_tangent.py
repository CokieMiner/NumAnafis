"""Certify the tables, the polynomial, and the error sums of `area_tangent.rs`
(`area_tangent.md`).

The words are read from `tables/area_tangent.rs` and `area_tangent.rs`; the
error of the logarithm comes from `log.py`, loaded by path.

1. AREA_TANGENT_TABLE: for each row center c, the double words of atanh c and of
   b_1 = 1/(1 - c^2); AREA_TANGENT_COEFFICIENTS: the binary64 values nearest
   the Taylor coefficients b_k = ((1 - c)^-k + (-1)^(k+1) (1 + c)^-k)/(2k),
   k = 2, ..., 9.
2. The truncation at degree 9: b_10, ..., b_60 exactly, and beyond,
   |b_k| <= (1 - c)^-k/k.
3. AREA_TANGENT_SERIES: max |p(s) - Q(s)| over s in [0, 1/1024], Q(s) = (atanh(sqrt s) -
   sqrt s)/s^(3/2) = sum_j s^j/(2j + 3), summed to 60 terms with the geometric
   tail, on 256 subintervals.
4. The error sums of `area_tangent.md` for both multipliers: every rounded
   operation adds u times the bound on its operand magnitude plus the
   propagated error.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I area_tangent.py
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
SOURCE = "".join(path.read_text(encoding="utf-8") for path in (
    Path(__file__).parent.parent / "tables" / "area" / "area_tangent.rs", Path(__file__).with_suffix(".rs")))
DEGREE = 9
TERMS = 60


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
    assert abs(value(word) - exact) < half_ulp(word), hex(word)


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def taylor(c: arb, count: int) -> list[arb]:
    """b_1, ..., b_count of atanh at c."""
    return [((1 - c) ** -k + (-1) ** (k + 1) * (1 + c) ** -k) / (2 * k) for k in range(1, count + 1)]


class Q:
    """Bounds on the magnitude of an ideal value and on the distance of the
    computed value from it."""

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


def load_log():
    """`log.py` with its tables, constants, and polynomial errors set up."""
    spec = importlib.util.spec_from_file_location("log", Path(__file__).parent.parent / "logarithm" / "log.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with contextlib.redirect_stdout(io.StringIO()):
        module.reduction()
        module.TABLE_DATA = module.table()
        const = module.constants()
        module.POLY64 = [module.floats("LOG_POLYNOMIALS")[7 * j : 7 * j + 7] for j in range(3)]
        poly64, _ = module.polynomials(module.TABLE_DATA["rho"])
    return module, const, poly64


def centers() -> list[tuple[arb, arb]]:
    """(c, eta) per row, |h| <= eta: below 1/2, 16 rows per binade of z;
    above, 32 per binade of 1 - z."""
    rows = []
    for k in range(4):
        base = arb(2) ** (k - 5)
        rows += [(base * (1 + arb(2 * j + 1) / 32), base / 32) for j in range(16)]
    for k in range(4):
        base = arb(2) ** (k - 5)
        rows += [(1 - base * (1 + arb(2 * j + 1) / 64), base / 64) for j in range(32)]
    return rows


ROWS = centers()
TANGENTS = words("AREA_TANGENT_TABLE")
COEFFICIENTS = words("AREA_TANGENT_COEFFICIENTS")
SERIES = [value(w) for w in words("AREA_TANGENT_SERIES")]


def tables() -> list[dict]:
    assert len(TANGENTS) == 4 * len(ROWS) and len(COEFFICIENTS) == 8 * len(ROWS)
    # The row selection of `arcsine.rs`.
    assert words("LOWER_BASE") == [0x3FA0] and value(0x3FA0 << 48) == arb(1) / 32
    assert words("UPPER_BASE") == [0x7F40] and "0x7f40 - 64;" in SOURCE and value(0x7F40 << 47) == arb(1) / 32
    assert "const LAST: usize = 191;" in SOURCE
    rows = []
    worst, worst_truncation = arb(0), arb(0)
    for i, (c, eta) in enumerate(ROWS):
        b = taylor(c, TERMS)
        area = TANGENTS[4 * i : 4 * i + 4]
        errors = []
        for j, target in enumerate((c.atanh(), b[0])):
            high, low = area[2 * j : 2 * j + 2]
            nearest(high, target)
            nearest(low, target - value(high))
            errors.append(upper(value(high) + value(low) - target))
        coefficients = []
        for k in range(2, DEGREE + 1):
            word = COEFFICIENTS[8 * i + k - 2]
            nearest(word, b[k - 1])
            coefficients.append((upper(value(word)), upper(value(word) - b[k - 1])))
        ratio = eta / (1 - c)
        truncation = sum(abs(b[k - 1]) * eta ** k for k in range(DEGREE + 1, TERMS + 1))
        truncation = upper(truncation + ratio ** (TERMS + 1) / (TERMS + 1) / (1 - ratio))
        # The slope beyond first order, sum_k k |b_k| eta^(k-1) for k >= 3.
        slope_rest = sum(k * abs(b[k - 1]) * eta ** (k - 1) for k in range(3, TERMS + 1))
        slope_rest = upper(slope_rest + ratio ** TERMS / (1 - c) / (1 - ratio))
        bottom, top = c - eta, c + eta
        anchor = upper(value(area[0]))
        slope = upper(value(area[2]))
        # Fast2Sum: atanh c > b_1 |h|.
        assert anchor > slope * eta * (1 + U), i
        worst = max(worst, *errors)
        worst_truncation = max(worst_truncation, truncation / bottom.atanh())
        rows.append({
            "c": c, "eta": eta, "errors": errors, "coefficients": coefficients,
            "anchor": [anchor, upper(value(area[1]))],
            "slope": [slope, upper(value(area[3]))], "truncation": truncation,
            "slope_rest": slope_rest,
            # The largest slope and second derivative of atanh on the row.
            "steepest": upper(1 / (1 - top * top)),
            "curvature": upper(2 * top / (1 - top * top) ** 2),
        })
    print(f"AREA_TANGENT_TABLE, AREA_TANGENT_COEFFICIENTS: nearest words; double words within"
          f" 2^{log2(worst)}; truncation <= 2^{log2(worst_truncation)} of atanh")
    return rows


def series_error() -> arb:
    """max |p(s) - Q(s)| over s in [0, 1/1024]."""
    exact = [1 / arb(2 * j + 3) for j in range(TERMS)]
    coefficients = SERIES + [arb(0)] * (TERMS - len(SERIES))
    difference = [coefficients[j] - exact[j] for j in range(TERMS)]
    radius = arb(1) / 1024
    tail = upper(radius ** TERMS / (1 - radius))
    worst = arb(0)
    for piece in range(256):
        ball = (radius * piece / 256).union(radius * (piece + 1) / 256)
        total = arb(0)
        for coefficient in reversed(difference):
            total = total * ball + coefficient
        worst = max(worst, upper(total) + tail)
    print(f"AREA_TANGENT_SERIES: |p - Q| <= 2^{log2(worst)} on [0, 1/1024]")
    return worst


def small(z: arb, low: arb, dekker: bool, polynomial: arb) -> arb:
    """The z < 1/32 path at |z| <= z, |z_l| <= low: the error of atanh z."""
    r = Q(z)
    square = mul(r, r)
    fourth = mul(square, square)
    c = [Q(x) for x in SERIES]
    series = fma(mul(fourth, fourth), c[4],
                 fma(fourth, fma(square, c[3], c[2], dekker), fma(square, c[1], c[0], dekker), dekker), dekker)
    product = mul(r, square)
    if low > 0:
        slope = fma(square, Q(low), Q(low), dekker)
        tail = fma(product, series, slope, dekker)
        # The slope beyond first order, z^4/(1 - z^2), and l^2 |atanh''|/2
        # with |atanh''| <= 2z/(1 - z^2)^2.
        extra = low * z ** 4 / (1 - z * z) + low * low * z / (1 - z * z) ** 2
    else:
        tail = mul(product, series)
        extra = arb(0)
    return upper(tail.e + z ** 3 * polynomial + extra)


def table_path(row: dict, low: arb, dekker: bool) -> arb:
    """The table path with |h| <= eta and |z_l| <= low: the error of atanh z."""
    eta = row["eta"]
    h = Q(eta)
    slope = Q(row["slope"][0])
    b2, b3, b4, b5, b6, b7, b8, b9 = [Q(m) for m, _ in row["coefficients"]]
    square = mul(h, h)
    fourth = mul(square, square)
    series = fma(fourth,
                 fma(fourth, b9, fma(square, fma(h, b8, b7, dekker), fma(h, b6, b5, dekker), dekker), dekker),
                 fma(square, fma(h, b4, b3, dekker), fma(h, b2, Q(row["slope"][1]), dekker), dekker), dekker)
    product = row["slope"][0] * eta
    product_error = Q(U * product)
    if low > 0:
        error = fma(fma(Q(2 * b2.m), h, slope, dekker), Q(low), product_error, dekker)
    else:
        error = product_error
    high = row["anchor"][0] + product
    # The Fast2Sum error of the anchor plus b_1 h is at most u times the sum.
    inner = add(Q(row["anchor"][1]), Q(U * high))
    tail = fma(h, series, add(error, inner), dekker)
    total = tail.e + row["errors"][0] + row["errors"][1] * eta + row["truncation"]
    total += sum(e * eta ** (k + 2) for k, (_, e) in enumerate(row["coefficients"]))
    if low > 0:
        # The slope beyond first order, the low word of b_1, the rounding of
        # b_2, and l^2.
        total += low * (row["slope_rest"] + row["slope"][1] + 2 * row["coefficients"][0][1] * eta)
        total += low * low * row["curvature"] / 2
    return upper(total)


def table_path32(row: dict, low: arb, dekker: bool) -> arb:
    """Single-word binary64 path (`Tangent::of` with `NARROW = true`), |h| <= eta, |z_l| <= low:
    pre-final-add error of atanh z (degree 8, no two_product/Fast2Sum/slope_low)."""
    eta = row["eta"]
    h = Q(eta)
    slope = Q(row["slope"][0])
    b2, b3, b4, b5, b6, b7, b8, b9 = [Q(m) for m, _ in row["coefficients"]]
    square = mul(h, h)
    fourth = mul(square, square)
    series = fma(fourth,
                 fma(square, fma(h, b8, b7, dekker), fma(h, b6, b5, dekker), dekker),
                 fma(square, fma(h, b4, b3, dekker), fma(h, b2, slope, dekker), dekker), dekker)
    base_err = fma(slope, Q(low), Q(row["anchor"][1]), dekker) if low > 0 else Q(row["anchor"][1])
    tail = fma(h, series, base_err, dekker)
    trunc8 = row["truncation"] + b9.m * eta ** 9
    coeff_err = row["slope"][1] * eta + row["errors"][1] * eta + sum(
        e * eta ** (k + 2) for k, (_, e) in enumerate(row["coefficients"][:7])
    )
    total = tail.e + row["errors"][0] + trunc8 + coeff_err
    if low > 0:
        total += low * (row["slope"][1] + 2 * b2.m * eta + row["slope_rest"])
        total += low * low * row["curvature"] / 2
    return upper(total)


def arcs32(rows: list[dict], polynomial: arb, dekker: bool, relative: arb, offset: arb) -> arb:
    """Pre-final-add relative error of `Tangent::of` (`NARROW = true`) over z < 31/32."""
    z = arb(1) / 32
    delta = upper((small(z, relative * z, dekker, polynomial) + offset * z * 1.004) / z)
    for row in rows:
        c, eta = row["c"], row["eta"]
        top = c + eta
        error = table_path32(row, relative * top, dekker)
        delta = max(delta, upper((error + offset * top * row["steepest"]) / (c - eta).atanh()))
    return delta


def arcs(rows: list[dict], polynomial: arb, dekker: bool, relative: arb, offset: arb) -> arb:
    """The relative error of atanh(z + z_l) for |z_l| <= relative z and
    z + z_l within offset z of the argument, over z < 31/32."""
    z = arb(1) / 32
    # The error over z increases with z (no constant term); atanh z >= z.
    delta = upper((small(z, relative * z, dekker, polynomial) + offset * z * 1.004) / z)
    for row in rows:
        c, eta = row["c"], row["eta"]
        top = c + eta
        error = table_path(row, relative * top, dekker)
        delta = max(delta, upper((error + offset * top * row["steepest"]) / (c - eta).atanh()))
    return delta


def logarithm(log, const: list[dict], poly64: list[arb], dekker: bool) -> arb:
    """The relative error of ln(2/d +- 1) before the last rounding, for
    6 <= k <= 54 (affine in k against a result growing linearly, so k = 6 and
    k = 54 bound the ratio). The double word Y = s + l is within 4.1u^2 Y, and
    |l 2^-k v| <= 2.07u."""
    rho = log.TABLE_DATA["rho"]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))
    largest = max(r["bases"][0][0] for r in log.TABLE_DATA["rows"])
    t = rho
    ell = Q(arb("2.07") * U, U * arb("2.07") * U)
    r = Q(t)
    correction = fma(ell, fma(r, r, Q(t), dekker), ell, dekker)
    truncation = ell.m * t ** 3 / (1 - t) + ell.m ** 2 / (2 * (1 - t) ** 2 * (1 - ell.m / (1 - t)))
    worst = arb(0)
    for k in (6, 54):
        assert k * const[0]["high"] - largest >= rho * (1 + U)
        # The addend l(1 - r + r^2) joins the low word of `evaluate`.
        error, _ = log.binary64(rho, k, None, 0, const, poly64, dekker, correction)
        total = error + truncation + arb("4.1") * U * U
        worst = max(worst, upper(total / (k * LN2 - lmax)))
    return worst


def main() -> None:
    rows = tables()
    polynomial = series_error()
    log, const, poly64 = load_log()
    claims64, claims32 = 8, 29
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        cases = {
            # atanh of the operand.
            "atanh z < 31/32": arcs(rows, polynomial, dekker, arb(0), arb(0)),
            # acoth: z = 1/|x| (|z_l| <= 0.51u z, within 1.01u^2 z).
            "acoth z < 31/32": arcs(rows, polynomial, dekker, 0.51 * U, 1.01 * U * U),
            "logarithm": logarithm(log, const, poly64, dekker),
        }
        for name, delta in cases.items():
            excess = delta / U
            assert excess < arb(2) ** -claims64, (name, label, log2(excess))
            print(f"binary64 {name:>15} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claims64}")
        worst32 = max(
            arcs32(rows, polynomial, dekker, arb(0), arb(0)),
            arcs32(rows, polynomial, dekker, 0.51 * U, 1.01 * U * U),
            cases["logarithm"],
        )
        narrow = (arb(1) / 2 + worst32 / U) * arb(2) ** -29
        assert narrow < arb(2) ** -claims32, (label, log2(narrow))
        print(f"binary32 {'all':>15} {label:>6}: pre-add <= {(worst32 / U).str(5, radius=False)}u,"
              f" bound 0.5 + 2^{log2(narrow)} < 0.5 + 2^-{claims32}")


if __name__ == "__main__":
    main()
