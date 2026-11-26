"""Certify the table, the polynomials, and the weights of `sine.rs` (`sine.md`).

The words are read from `tables/sine.rs`.

1. SINE_TABLE: entry j holds the binary64 value nearest sin(j pi/64) and the value
   nearest the remainder; the double word has relative error eta_T.
2. The polynomials: with g_o(t) = (sin y - y)/y^3 and g_e(t) = (cos y - 1)/y^2
   for t = y^2, the weighted errors max t |P(t) - g_o(t)| and
   max t |Q(t) - g_e(t)| over 0 <= t <= rho^2, rho = (1 + 2^-27) pi/128. Both
   g are alternating series with decreasing terms, summed to twelve terms with
   the first omitted term as the tail. The difference of the coefficients is
   evaluated on 512 subintervals.
3. The weights of the reconstruction, for j = 1, ..., 127 except 64 and
   |y| <= rho, with S = sin(j pi/64), C = cos(j pi/64), f = sin(j pi/64 + y):
   A = max |S| y^2/|f|, B = max |C| |y|^3/|f|, D = max |C| |y|/|f|,
   W = max |S|/|f|, and V = max (|S| + |C| |y|)/|f|, on 256 subintervals of y
   per j.

The polynomial errors use the centered form on each subinterval: the error at
its midpoint plus the bound of the derivative over it times the radius.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: python3 sine.py
"""

import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 256
PI = arb.pi()
RHO = (1 + arb(2) ** -27) * PI / 128
LIMIT = RHO * RHO

SOURCE = (Path(__file__).parent.parent / "tables" / "circular" / "sine.rs").read_text(encoding="utf-8")


def words(name: str) -> list[int]:
    """The 64-bit words of the constant `name`, in order."""
    body = re.search(rf"(?:const|static) {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


# Coefficients of t^0, t^1, ...
ODD = words("SINE_ODD")
EVEN = words("SINE_EVEN")
ODD32 = words("SINE_ODD32")
EVEN32 = words("SINE_EVEN32")


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def half_ulp(word: int) -> arb:
    return arb(2) ** (((word >> 52) & 0x7FF) - 1076)


def log2(x: arb) -> str:
    return (x.log() / arb(2).log()).str(6, radius=False)


def table() -> arb:
    """Check every entry of SINE_TABLE and return the relative error of the double words."""
    stored = words("SINE_TABLE")
    entries = list(zip(stored[0::2], stored[1::2]))
    assert len(entries) == 128
    worst = arb(0)
    for index, (high, low) in enumerate(entries):
        exact = (PI * index / 64).sin()
        if index % 32 == 0:
            # 0, 1, 0, -1: exact single words.
            assert value(high) == arb([0, 1, 0, -1][index // 32]) and low == 0
            continue
        assert abs(value(high) - exact) < half_ulp(high)
        assert abs(value(low) - (exact - value(high))) < half_ulp(low)
        worst = max(worst, (abs(value(high) + value(low) - exact) / abs(exact)).upper())
    return arb(worst)


def approximation(stored: list[int], start: int, ball: arb) -> arb:
    """|p(t) - g(t)| over the ball of t in [0, LIMIT], g(t) = sum (-1)^(n+1) t^n/(2n + start)!."""
    terms = 16
    coefficients = [value(word) for word in stored] + [arb(0)] * (terms - len(stored))
    difference = [coefficients[n] - (-1) ** (n + 1) / arb(2 * n + start).fac() for n in range(terms)]
    # Centered form: the value at the midpoint plus the slope over the ball
    # times the radius.
    middle = arb(ball.mid())
    total = slope = arb(0)
    for n in reversed(range(terms)):
        total = total * middle + difference[n]
        if n:
            slope = slope * ball + n * difference[n]
    total = abs(total) + abs(slope) * arb(ball.rad())
    return arb((total + LIMIT**terms / arb(2 * terms + start).fac()).upper())


def weighted_error(stored: list[int], start: int) -> arb:
    """max t |p(t) - g(t)| on [0, LIMIT]."""
    worst = arb(0)
    pieces = 512
    for piece in range(pieces):
        ball = (LIMIT * piece / pieces).union(LIMIT * (piece + 1) / pieces)
        worst = max(worst, (ball.abs_upper() * approximation(stored, start, ball)).upper())
    return arb(worst)


def weights() -> dict[str, arb]:
    names = ("A", "B", "D", "W", "V")
    found = {name: arb(0) for name in names}
    pieces = 256
    for index in range(1, 128):
        if index == 64:
            continue
        sine = abs((PI * index / 64).sin())
        cosine = abs((PI * index / 64).cos())
        for piece in range(pieces):
            low = -RHO + 2 * RHO * piece / pieces
            high = -RHO + 2 * RHO * (piece + 1) / pieces
            reach = max(abs(low), abs(high))
            least = abs((PI * index / 64 + low.union(high)).sin()).lower()
            assert least > 0
            for name, numerator in zip(names, (sine * reach**2, cosine * reach**3, cosine * reach,
                                               sine, sine + cosine * reach)):
                found[name] = max(found[name], arb((numerator / least).upper()))
    return found


def certify_tan_table() -> arb:
    """Certify TAN_TABLE (17 rows, degree 10 in y for tan(m pi/64 + y)) and the
    binary64 tan/cot error bound (both direct and reciprocal halves, both
    multipliers). Returns the worst pre-rounding relative error in ulps."""
    u = arb(2) ** -53
    stored = words("TAN_TABLE")
    assert len(stored) == 17 * 13
    rows = [[value(stored[13 * m + j]) for j in range(13)] for m in range(17)]

    deg_t = 18
    pieces = 256
    worst_rel = arb(0)
    for m, row in enumerate(rows):
        t0h, t0l, t1h, t1l = row[0], row[1], row[2], row[3]
        cs = row[4:]  # c2 .. c10
        theta = PI * m / 64
        # Exact non-negative Taylor coefficients of tan(theta + y) via f' = 1 + f^2:
        a = [theta.tan()]
        a.append(1 + a[0] * a[0])
        for n in range(1, deg_t):
            a.append(sum(a[j] * a[n - j] for j in range(n + 1)) / (n + 1))
        # Exact positive tail bound at +RHO (all a_n >= 0 for theta in [0, pi/4]):
        tail = (theta + RHO).tan() - sum(a[n] * RHO**n for n in range(deg_t + 1))
        assert tail > 0

        if m == 0:
            assert t0h == 0 and t0l == 0 and t1h == 1 and t1l == 0
            assert all(cs[j] == 0 for j in (0, 2, 4, 6, 8))
            # Odd tail g(t) = (tan(y) - y) / y^3 = sum_{k>=0} a_{2k+3} t^k on t in [0, RHO^2]:
            k_terms = (deg_t - 3) // 2 + 1
            c_odd = [cs[1], cs[3], cs[5], cs[7]] + [arb(0)] * (k_terms - 4)
            diff = [c_odd[k] - a[2 * k + 3] for k in range(k_terms)]
            tail_odd = ((RHO.tan() - RHO) / RHO**3
                        - sum(a[2 * k + 3] * RHO ** (2 * k) for k in range(k_terms)))
            assert tail_odd > 0
            poly_odd = arb(0)
            for piece in range(pieces):
                lo = LIMIT * piece / pieces
                hi = LIMIT * (piece + 1) / pieces
                mid, rad, box = (lo + hi) / 2, (hi - lo) / 2, lo.union(hi)
                val = slope = arb(0)
                for k in reversed(range(k_terms)):
                    val = val * mid + diff[k]
                    if k:
                        slope = slope * box + k * diff[k]
                err = (abs(val) + abs(slope) * rad + tail_odd) * hi
                poly_odd = max(poly_odd, arb(err.upper()))
            # Reduction ratio at k = 0 mod 32 (<= 2^-64.78) + poly + Dekker rounding + y_l in nonlinear part:
            rnd = u * (arb("6.02") * abs(cs[1]) + arb("10.02") * sum(abs(cs[2 * k + 1]) * LIMIT**k for k in range(1, 4))) * LIMIT
            yl_nl = (arb("1.02") * u * RHO + arb(2) ** -65) * RHO
            rel_m = arb((poly_odd + rnd + yl_nl + arb(2) ** -64.78 + u * arb(2) ** -12.77).upper())
        else:
            # Verify Fast2Sum precondition |t0h| > |t1h| * RHO:
            assert abs(t0h) > abs(t1h) * RHO * (1 + 4 * u)
            # Difference polynomial (t0h + t0l) + (t1h + t1l) y + sum c_j y^j - tan(theta + y):
            p_full = [t0h + t0l, t1h + t1l] + cs + [arb(0)] * (deg_t - 10)
            diff = [p_full[n] - a[n] for n in range(deg_t + 1)]
            f_min = abs((theta - RHO).tan()).lower()
            poly_abs = arb(0)
            for piece in range(pieces):
                lo = -RHO + 2 * RHO * piece / pieces
                hi = -RHO + 2 * RHO * (piece + 1) / pieces
                mid, rad, box = (lo + hi) / 2, (hi - lo) / 2, lo.union(hi)
                val = slope = arb(0)
                for n in reversed(range(deg_t + 1)):
                    val = val * mid + diff[n]
                    if n:
                        slope = slope * box + n * diff[n]
                poly_abs = max(poly_abs, arb((abs(val) + abs(slope) * rad + tail).upper()))
            poly_rel = arb((poly_abs / f_min).upper())
            # Dekker Estrin rounding on c2..c10, y2 = RN(yh^2), y2 * poly, low_lin + y2*poly:
            poly_rnd = u * (
                arb("4.02") * abs(cs[0])
                + arb("5.02") * abs(cs[1]) * RHO
                + arb("5.02") * abs(cs[2]) * RHO**2
                + arb("6.02") * abs(cs[3]) * RHO**3
                + arb("10.02") * sum(abs(cs[j]) * RHO**j for j in range(4, 9))
            ) * LIMIT / f_min
            # Omitted y_l in nonlinear terms + low_lin roundings + reduction error:
            sec2_max = 1 / ((theta + RHO).cos()) ** 2
            d2_max = 2 * (theta + RHO).tan() * sec2_max
            yl_max = arb("1.02") * u * RHO + arb(2) ** -65
            yl_nl = yl_max * d2_max * RHO / f_min
            # low_lin = (sum_err + prod_err) + (t0l + mul_add(t1h, yl, t1l * yh)):
            lin_mag = abs(t0h) + abs(t1h) * RHO
            low_lin_rnd = (14 * u * u * lin_mag + 6 * u * abs(t1h) * yl_max) / f_min
            red_err = (arb("2.04") * u * u * RHO + arb(2) ** -116.8) * sec2_max / f_min
            rel_m = arb((poly_rel + poly_rnd + yl_nl + low_lin_rnd + red_err).upper())

        worst_rel = max(worst_rel, rel_m)

    # Reciprocal half adds at most 50 u^2 before final rounding (quotient.md):
    total_ulps = arb(((worst_rel + 50 * u * u) / u).upper())
    assert total_ulps < arb(2) ** -6, log2(total_ulps)
    print(f"TAN_TABLE (17 rows, deg 10): worst error <= 0.5 + 2^{log2(total_ulps)} < 0.5 + 2^-6 ULP")
    return total_ulps


def main() -> None:
    eta = table()
    assert eta < arb(2) ** -107.6
    print(f"SINE_TABLE: nearest words, relative error <= 2^{log2(eta)}")
    for name, stored, start, bound in (("P", ODD, 3, -66.6), ("Q", EVEN, 2, -78.3),
                                       ("P32", ODD32, 3, -49.0), ("Q32", EVEN32, 2, -46.2)):
        error = weighted_error(stored, start)
        assert error < arb(2) ** bound
        print(f"max t |{name}(t) - g(t)| <= 2^{log2(error)}")
    found = weights()
    for name, bound in (("A", "0.0012045"), ("B", "0.00060175"), ("D", "0.99890"),
                        ("W", "1.99940"), ("V", "2.99830")):
        assert found[name] < arb(bound)
        print(f"{name} <= {bound}")
    # Double-word reconstruction `Angle::sine_cosine_double` on Angle::half_turns
    # (|y*| <= pi/128, |y_h + y_l - y*| <= 2^-104.8 |y*|, |y_l| <= 1.54 u |y*|).
    u = arb(2) ** -53
    r_max = PI / 128
    half_turns_src = (Path(__file__).resolve().parent / "half_turns.rs").read_text(encoding="utf-8")
    assert "0xbfc5_5555_5555_5555" in half_turns_src and "0xbc65_5555_5555_5555" in half_turns_src
    m6_err = abs(value(0xBFC5_5555_5555_5555) + value(0xBC65_5555_5555_5555) + arb(1) / 6)
    assert m6_err < arb(2) ** -107
    red_err = arb(2) ** -104.8
    r2_rel = 2 * red_err + 6 * u * u
    c_tail_err = r_max**10 / arb(10).fac() + 16 * u * (r_max**4 / 24)
    s_tail_err = r_max**10 / arb(11).fac() + 16 * u * (r_max**4 / 120)
    cos_m1_err = (arb("0.5") * r2_rel * r_max**2 + c_tail_err
                  + u * (arb("0.5") * u * r_max**2 + r_max**4 / 24))
    sin_fac_err = ((r2_rel + 6 * u * u + 6 * m6_err) * (r_max**2 / 6)
                   + s_tail_err + 3 * u * (u + r_max**4 / 120))
    sin_r_rel = red_err + 6 * u * u + sin_fac_err / (1 - r_max**2 / 6)
    # Using W <= 1.99940, D <= 0.99890, V <= 2.99830 from `weights()` above:
    dw_rel = arb((found["W"] * (cos_m1_err + (eta + 6 * u * u) * r_max**2 / 2)
                  + found["D"] * (sin_r_rel + eta + 6 * u * u)
                  + found["V"] * (eta + 10 * u * u)).upper())
    dw_rel = max(
        dw_rel,
        arb(sin_r_rel.upper()),
        arb(((cos_m1_err + 2 * u * u) / (1 - r_max**2 / 2)).upper()),
    )
    assert dw_rel < arb(2) ** -72, log2(dw_rel)
    print(f"sine_cosine_double: relative error <= 2^{log2(dw_rel)} < 2^-72")
    certify_tan_table()


if __name__ == "__main__":
    main()
