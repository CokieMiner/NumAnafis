"""Certify the tables, the polynomials, and the error sums of `area_sine.rs`
(`area_sine.md`).

The words are read from `tables/area_sine.rs` and `area_sine.rs`; the error of
the logarithm comes from `log.py`, loaded by path.

1. AREA_SINE_TABLE: for each row center c, the double words of asinh c and of
   b_1 = 1/sqrt(1 + c^2); AREA_SINE_COEFFICIENTS: the binary64 values nearest
   the Taylor coefficients b_2, ..., b_11 of asinh at c, computed exactly from
   the recurrence of the series of (1 + (c + h)^2)^(-1/2), whose coefficients
   are b_(k+1)(k + 1).
2. The truncation at degree 11: b_12, ..., b_60 from the same recurrence, and
   beyond, |b_k| <= 1.7c/(0.7c)^k (Cauchy: the disk |w - c| <= 0.7c lies in
   the sector |arg w| <= pi/4, where |1 + w^2| >= 1, so |asinh w| <= |w|).
3. AREA_SINE_SERIES: max |p(s) - Q(s)| over s in [0, 1/1024], Q(s) = (asinh(sqrt s) -
   sqrt s)/s^(3/2) = sum_j (-1)^(j+1) binom(2j + 2, j + 1) s^j/(4^(j+1)(2j + 3)),
   summed to 60 terms with the geometric tail, on 256 subintervals.
4. AREA_SINE_CORRECTIONS: max |t q(t) - g(+-t)| over t in [0, 2^-8], with
   g(t) = ln((1 + sqrt(1 + t))/2) = sum_n (-1)^(n+1) binom(2n, n) t^n/(4^n 2n),
   likewise.
5. The error sums of `area_sine.md` for both multipliers: every rounded
   operation adds u times the bound on its operand magnitude plus the
   propagated error.
6. Binary32: the logarithm form ln v (the roundings of v against the least
   value of each function, and the relative error of the binary32 logarithm
   from `log.py`) and the odd series below 1/32.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I area_sine.py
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
    Path(__file__).parent.parent / "tables" / "area" / "area_sine.rs", Path(__file__).with_suffix(".rs")))
DEGREE = 11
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
    """b_1, ..., b_count of asinh at c."""
    a, b, cc = 1 + c * c, 2 * c, arb(1)
    d = [a.rsqrt()]
    previous = arb(0)
    for n in range(count):
        following = -((2 * n + 1) * b * d[n] + 2 * n * cc * previous) / (2 * a * (n + 1))
        previous = d[n]
        d.append(following)
    return [d[k - 1] / k for k in range(1, count + 1)]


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
        module.POLY32 = [module.floats("LOG_POLYNOMIALS32")[4 * j : 4 * j + 4] for j in range(3)]
        poly64, poly32 = module.polynomials(module.TABLE_DATA["rho"])
        narrow = module.binary32(const, poly32)
    return module, const, poly64, narrow


ROWS = [(arb(2) ** (k - 5) * (1 + arb(2 * j + 1) / 32), arb(2) ** (k - 5) / 32)
        for k in range(9) for j in range(16)]
AREA_SINES = words("AREA_SINE_TABLE")
COEFFICIENTS = words("AREA_SINE_COEFFICIENTS")
SERIES = [value(w) for w in words("AREA_SINE_SERIES")]
CORRECTIONS = [value(w) for w in words("AREA_SINE_CORRECTIONS")]


def tables() -> list[dict]:
    assert len(AREA_SINES) == 4 * len(ROWS) and len(COEFFICIENTS) == 10 * len(ROWS)
    # The row of y is the word of y shifted by 48 less BASE; its center sets
    # bit 47.
    assert words("BASE") == [0x3FA0] and value(0x3FA0 << 48) == arb(1) / 32
    assert "const LAST: usize = 143;" in SOURCE
    rows = []
    worst, worst_truncation = arb(0), arb(0)
    for i, (c, eta) in enumerate(ROWS):
        b = taylor(c, TERMS)
        area = AREA_SINES[4 * i : 4 * i + 4]
        errors = []
        for j, target in enumerate((c.asinh(), b[0])):
            high, low = area[2 * j : 2 * j + 2]
            nearest(high, target)
            nearest(low, target - value(high))
            errors.append(upper(value(high) + value(low) - target))
        coefficients = []
        for k in range(2, DEGREE + 1):
            word = COEFFICIENTS[10 * i + k - 2]
            nearest(word, b[k - 1])
            coefficients.append((upper(value(word)), upper(value(word) - b[k - 1])))
        radius = c * arb(7) / 10
        ratio = eta / radius
        bound = c * arb(17) / 10
        truncation = sum(abs(b[k - 1]) * eta ** k for k in range(DEGREE + 1, TERMS + 1))
        truncation = upper(truncation + bound * ratio ** (TERMS + 1) / (1 - ratio))
        # The slope beyond first order, sum_k k |b_k| eta^(k-1) for k >= 3,
        # with the Cauchy tail.
        slope_rest = sum(k * abs(b[k - 1]) * eta ** (k - 1) for k in range(3, TERMS + 1))
        slope_rest = upper(slope_rest + bound * (TERMS + 1) * ratio ** TERMS / radius / (1 - ratio) ** 2)
        bottom, top = c - eta, c + eta
        worst = max(worst, *errors)
        worst_truncation = max(worst_truncation, truncation / bottom.asinh())
        rows.append({
            "c": c, "eta": eta, "errors": errors, "coefficients": coefficients,
            "anchor": [upper(value(w)) for w in area[0:2]],
            "slope": [upper(value(w)) for w in area[2:4]], "truncation": truncation,
            "slope_rest": slope_rest,
            # The largest slope and second derivative of asinh on the row.
            "steepest": upper((1 + bottom * bottom).rsqrt()),
            "curvature": upper(top * (1 + bottom * bottom).rsqrt() ** 3),
        })
    print(f"AREA_SINE_TABLE, AREA_SINE_COEFFICIENTS: nearest words; double words within 2^{log2(worst)};"
          f" truncation <= 2^{log2(worst_truncation)} of asinh")
    return rows


def polynomial_error(coefficients: list[arb], exact: list[arb], radius: arb, label: str) -> arb:
    """max |p - f| over [0, radius] for the series `exact` of f, whose
    coefficients are at most 1 in magnitude."""
    padded = coefficients + [arb(0)] * (TERMS - len(coefficients))
    difference = [padded[j] - exact[j] for j in range(TERMS)]
    tail = upper(radius ** TERMS / (1 - radius))
    worst = arb(0)
    for piece in range(256):
        ball = (radius * piece / 256).union(radius * (piece + 1) / 256)
        total = arb(0)
        for coefficient in reversed(difference):
            total = total * ball + coefficient
        worst = max(worst, upper(total) + tail)
    print(f"{label}: error <= 2^{log2(worst)}")
    return worst


def polynomials() -> tuple[arb, list[arb]]:
    exact = [(-1) ** (j + 1) * arb(2 * j + 2).fac() / (arb(j + 1).fac() ** 2 * arb(4) ** (j + 1) * (2 * j + 3))
             for j in range(TERMS)]
    series = polynomial_error(SERIES, exact, arb(1) / 1024, "AREA_SINE_SERIES |p - Q| on [0, 1/1024]")
    # g(t)/t and g(-t)/t: the coefficient of t^(n-1) is (-1)^(n+1) binom(2n, n)/(4^n 2n),
    # times (-1)^n for g(-t).
    central = [arb(2 * n).fac() / (arb(n).fac() ** 2 * arb(4) ** n * 2 * n) for n in range(1, TERMS + 1)]
    corrections = []
    for sign, label in ((1, "q+ |q - g(t)/t|"), (-1, "q- |q - g(-t)/t|")):
        exact = [(-1) ** (n + 1) * sign ** n * central[n - 1] for n in range(1, TERMS + 1)]
        part = CORRECTIONS[0:5] if sign == 1 else CORRECTIONS[5:10]
        corrections.append(polynomial_error(part, exact, arb(2) ** -8, label + " on [0, 2^-8]"))
    return series, corrections


def small(z: arb, low: arb, dekker: bool, polynomial: arb) -> tuple[arb, arb]:
    """The y < 1/32 path at |y| <= z, |y_l| <= low: the error of asinh y and
    the bound on the low word."""
    r = Q(z)
    square = mul(r, r)
    fourth = mul(square, square)
    c = [Q(x) for x in SERIES]
    series = fma(mul(fourth, fourth), fma(square, c[5], c[4], dekker),
                 fma(fourth, fma(square, c[3], c[2], dekker), fma(square, c[1], c[0], dekker), dekker), dekker)
    product = mul(r, square)
    if low > 0:
        slope = fma(Q(square.m / 2), Q(low), Q(low), dekker)
        tail = fma(product, series, slope, dekker)
        # The slope beyond first order, 3 y^4/8, and l^2 |asinh''|/2 <= l^2 y/2.
        extra = low * 3 * z ** 4 / 8 + low * low * z / 2
    else:
        tail = mul(product, series)
        extra = arb(0)
    return upper(tail.e + z ** 3 * polynomial + extra), upper(tail.m + tail.e)


def table_path(row: dict, low: arb, dekker: bool) -> arb:
    """The table path with |h| <= eta and |y_l| <= low: the error of asinh y."""
    eta = row["eta"]
    h = Q(eta)
    slope = Q(row["slope"][0])
    b2, b3, b4, b5, b6, b7, b8, b9, b10, b11 = [Q(m) for m, _ in row["coefficients"]]
    square = mul(h, h)
    fourth = mul(square, square)
    series = fma(fourth,
                 fma(fourth, fma(square, b11, fma(h, b10, b9, dekker), dekker),
                     fma(square, fma(h, b8, b7, dekker), fma(h, b6, b5, dekker), dekker), dekker),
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


def arcs(rows: list[dict], polynomial: arb, dekker: bool, relative: arb, offset: arb) -> arb:
    """The relative error of asinh(y + y_l) for |y_l| <= relative y and
    y + y_l within offset y of the argument, over y < 16."""
    z = arb(1) / 32
    # The error over y increases with y (no constant term), and so does
    # y/asinh y.
    error, _ = small(z, relative * z, dekker, polynomial)
    delta = upper((error + offset * z) / z.asinh())
    for row in rows:
        c, eta = row["c"], row["eta"]
        top = c + eta
        error = table_path(row, relative * top, dekker)
        delta = max(delta, upper((error + offset * top * row["steepest"]) / (c - eta).asinh()))
    return delta


def logarithms(log, const: list[dict], poly64: list[arb], corrections: list[arb], dekker: bool) -> dict:
    """The relative error of ln w + g(+-t) or -ln w + g(+-t) before the last
    rounding, for 5 <= |k| <= 1075 (the error is affine in |k| and the result
    grows linearly, so |k| = 5 and |k| = 1075 bound the ratio)."""
    rho = log.TABLE_DATA["rho"]
    rows = log.TABLE_DATA["rows"]
    lmax = max(upper(log.EDGES[0].log()), upper(log.EDGES[128].log()))
    largest = max(r["bases"][0][0] for r in rows)
    t = arb(2) ** -8
    out = {}
    for name, sign, inexact in (("asinh", 0, True), ("acosh", 1, True), ("acsch", 0, False), ("asech", 1, False)):
        # t = RN(y^2), y = RN(1/x) (or y = |x|): within 3.01u t (u t) of 1/x^2
        # (x^2); the clamp at 2^32 moves g by at most 2^-66.
        spread = (arb("3.01") if inexact else arb(1)) * U * t
        c = [Q(x) for x in CORRECTIONS[5 * sign : 5 * sign + 5]]
        r = Q(t)
        square = mul(r, r)
        polynomial = fma(square, fma(square, c[4], fma(r, c[3], c[2], dekker), dekker), fma(r, c[1], c[0], dekker), dekker)
        correction = mul(r, polynomial)
        g_error = correction.e + t * corrections[sign] + arb("0.2508") * spread + arb(2) ** -66
        worst = arb(0)
        for k in (5, 1075):
            assert k * const[0]["high"] - largest >= rho * (1 + U)
            assert k * const[0]["high"] + largest < 2 ** 10
            error, tail = log.binary64(rho, k, None, 0, const, poly64, dekker)
            # T' = RN(T +- g).
            total = error + g_error + U * (tail + correction.m + g_error)
            least = k * LN2 - lmax - (arb("0.001") if sign else 0)
            worst = max(worst, upper(total / least))
        out[name] = worst
    return out


def binary32(rows: list[dict], series_err: arb, corr_err: arb, natural_exact: arb, natural_general: arb, dekker: bool) -> dict:
    """The relative errors of the binary64 values of the binary32 kernels.

    - `asinh`, `acsch`: degree-3 odd series below 1/16, degree-7 single-word
      `AREA_SINE_TABLE` on [1/16, 16), and `Reduction::new32` + degree-4
      correction `g(t)` on [16, inf) / (0, 1/16] (exact widened `f32` argument).
    - `acosh`, `asech`: `ln v` via `Reduction::new32` (general binary64 `v`,
      using `natural_general`)."""
    eps = U / (1 - U)
    out = {}
    # 1. Degree-3 odd series on [0, 1/32).
    z = arb(1) / 32
    r = Q(z)
    sq = mul(r, r)
    fr = mul(sq, sq)
    cc = [Q(x) for x in SERIES[:4]]
    p = fma(fr, fma(sq, cc[3], cc[2], dekker), fma(sq, cc[1], cc[0], dekker), dekker)
    res_o = fma(mul(r, sq), p, r, dekker)
    trunc_o = abs(SERIES[4]) * (z ** 2) ** 4 + abs(SERIES[5]) * (z ** 2) ** 5 + series_err
    odd = upper((res_o.e + z ** 3 * trunc_o) / z.asinh())
    out["asinh odd"] = odd
    out["acsch odd"] = upper((1 + odd) * (1 + eps) - 1)
    # 2. Degree-7 single-word table on [1/32, 16).
    worst_tbl = arb(0)
    for row in rows:
        c, eta = row["c"], row["eta"]
        h = Q(eta)
        b = [Q(m) for m, _ in row["coefficients"]]
        sq_h = mul(h, h)
        fr_h = mul(sq_h, sq_h)
        s = fma(fr_h,
                fma(sq_h, b[5], fma(h, b[4], b[3], dekker), dekker),
                fma(sq_h, fma(h, b[2], b[1], dekker), fma(h, b[0], Q(row["slope"][0]), dekker), dekker), dekker)
        trunc7 = row["truncation"] + sum(row["coefficients"][k][0] * eta ** (k + 2) for k in range(6, 10))
        coeff_err = row["slope"][1] * eta + row["errors"][1] * eta + sum(
            e * eta ** (k + 2) for k, (_, e) in enumerate(row["coefficients"][:6])
        )
        res = fma(h, s, Q(row["anchor"][0]), dekker)
        err = res.e + row["anchor"][1] + row["errors"][0] + trunc7 + coeff_err
        worst_tbl = max(worst_tbl, upper(err / (c - eta).asinh()))
    out["asinh table"] = worst_tbl
    out["acsch table"] = upper((1 + worst_tbl) * (1 + eps) - 1)
    # 3. Logarithm + degree-4 correction for asinh (x >= 16) and acsch (0 < x <= 1/16).
    t = arb(2) ** -8
    c_corr = [Q(x) for x in CORRECTIONS[:5]]
    rt = Q(t)
    sq_t = mul(rt, rt)
    poly_g = fma(sq_t, fma(sq_t, c_corr[4], fma(rt, c_corr[3], c_corr[2], dekker), dekker),
                 fma(rt, c_corr[1], c_corr[0], dekker), dekker)
    corr = mul(rt, poly_g)
    least_ln = 5 * LN2
    for name, inexact in (("asinh", True), ("acsch", False)):
        spread = (arb("3.01") if inexact else arb(1)) * U * t
        g_err = corr.e + t * corr_err + arb("0.2508") * spread + arb(2) ** -66
        tot = natural_exact + g_err / least_ln + U * (1 + natural_exact + (corr.m + g_err) / least_ln)
        out[name + " log"] = upper(tot)
    # 4. acosh and asech: ln(v) via Reduction::new32 (general binary64 v).
    sigma = upper((1 + U).sqrt() * (1 + U) - 1)
    root = sigma / (1 - sigma)
    product = eps * (1 + sigma) if dekker else arb(0)
    t_acosh = (1 + arb(2) ** -23).acosh()
    t_asech = (1 / (1 - arb(2) ** -24)).acosh()
    for name, distance in (
        ("acosh", (root * (1 - (-2 * t_acosh).exp()) / 2 + eps) / t_acosh),
        ("asech", 2 * eps / t_asech + root + product),
    ):
        out[name + " log"] = upper(distance + natural_general * (1 + distance))
    return out


def main() -> None:
    rows = tables()
    series, corrections = polynomials()
    log, const, poly64, narrow = load_log()
    claims64 = 8
    claims32 = {"asinh": 19, "acsch": 19, "acosh": 17, "asech": 16}
    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"
        cases = {
            # asinh of the operand.
            "asinh y < 16": arcs(rows, series, dekker, arb(0), arb(0)),
            # acsch: y = 1/|x| (|y_l| <= 0.51u y, within 1.01u^2 y).
            "acsch y < 16": arcs(rows, series, dekker, 0.51 * U, 1.01 * U * U),
            # acosh: the half argument of (x - 1)/2 (|y_l| <= u y, within 2u^2 y).
            "acosh half": arcs(rows, series, dekker, U, 2 * U * U),
            # asech: the half argument (1 - x)/sqrt(2x(1 - x)) (|y_l| <= 5.1u y, within 40u^2 y).
            "asech half": arcs(rows, series, dekker, arb("5.1") * U, 40 * U * U),
        }
        for name, delta in logarithms(log, const, poly64, corrections, dekker).items():
            cases[name + " log"] = delta
        for name, delta in cases.items():
            excess = delta / U
            assert excess < arb(2) ** -claims64, (name, label, log2(excess))
            print(f"binary64 {name:>12} {label:>6}: delta <= {excess.str(5, radius=False)}u,"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claims64}")
        for name, delta in binary32(
            rows, series, corrections[0], narrow[("e", dekker)], narrow[("e_general", dekker)], dekker
        ).items():
            claim = claims32[name.split()[0]]
            excess = delta * 2**24
            assert excess < arb(2) ** -claim, (name, label, log2(excess))
            print(f"binary32 {name:>12} {label:>6}: delta <= 2^{log2(delta)},"
                  f" bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claim}")


if __name__ == "__main__":
    main()
