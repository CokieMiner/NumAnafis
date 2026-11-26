"""Certify the weights, the error sums, and the overflow margins of `sinh.rs` (`sinh.md`).

The table words are read from `tables/exp.rs`; the polynomial bounds 2^-68.02 |r|
(binary64) and 2^-46.05 |r| (binary32) are those certified by `exp.py`.

1. Binary64 weights for k >= 1, at x = k ln 2/128: W_S = (1 + 2u) cosh x/sinh(x - rho)
   and W_D = (sinh x + 2u cosh x)/sinh(x - rho) decrease with x, so their maxima are
   at k = 1, and kappa = max k W(k) over k < 2^18 for the reduction terms, which grow
   with k; the cosine weight Y = (1 + 2u) e^rho holds for every k. The reduction
   constants lambda and zeta come from the parts of ln 2/128.
   `two_mul_add` for the sine needs (A + B)|h| <= A - B, checked with the table words
   for k < 128, and D - H exact, from the significand of D at k = 1.
2. The binary64 error sums of `sinh.md` for the sine (k = 0 and k >= 1) and
   the cosine, for both multipliers and for `LOW = false` and `LOW = true`; the low
   words relative to the high words, and the quotients of tanh, coth, sech, and csch
   through the division by the high word with the corrected inverse.
3. Binary32: for every cell k = 0, ..., 5909 of the grid ln 2/32, the error sums
   of `sinh.md` for the sine and the cosine with the weights of that cell,
   for both multipliers; their maxima, and those of the quotients.
4. Overflow: the binary64 and binary32 operands nearest the points where sinh and
   cosh reach the overflow threshold keep both values away from it by more than
   2^-60 (binary64) or 2^-40 (binary32) in relative terms; both functions
   increase for x > 0, so every other operand is farther.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: python3 sinh.py
"""

import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 320
LN2 = arb(2).log()
U = arb(2) ** -53
SOURCE = (Path(__file__).parent.parent / "tables" / "exponential" / "exp.rs").read_text(encoding="utf-8")


def words(name: str) -> list[int]:
    """The 64-bit words of the constant or static `name`, in order."""
    body = re.search(rf"(?:const|static) {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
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


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def upper(x: arb) -> arb:
    return arb(x.upper())


def reduction64() -> dict[str, arb]:
    """The reduction constants: |l'| <= k lambda, the split remainder zeta = |ln 2/128 - L1 - L2 - L3|."""
    _, first, second, third = (value(word) for word in words("EXP_NATURAL"))
    return {
        "lambda": upper((abs(second) + abs(third)) * (1 + U) ** 2),
        "third": upper(abs(third)),
        "zeta": upper(abs(LN2 / 128 - (first + second + third))),
    }


def weights64() -> dict[str, arb]:
    rho = (1 + arb(2) ** -30) * LN2 / 256
    step = LN2 / 128

    def sine_weight(k: int) -> arb:
        x = k * step
        return (1 + 2 * U) * x.cosh() / (x - rho).sinh()

    def difference_weight(k: int) -> arb:
        x = k * step
        return (x.sinh() + 2 * U * x.cosh()) / (x - rho).sinh()

    # k W(k) over 1 <= k < 2^18: W decreases, so k W(k) <= 2^18 W(64) from k = 64 on.
    kappa_s = upper(max(max(k * sine_weight(k) for k in range(1, 65)), 2**18 * sine_weight(64)))
    kappa_d = upper(max(max(k * difference_weight(k) for k in range(1, 65)), 2**18 * difference_weight(64)))
    weights = {
        "rho": rho,
        "W_S": upper(sine_weight(1)),
        "W_D": upper(difference_weight(1)),
        "Y": upper((1 + 2 * U) * rho.exp()),
        "kappa_S": kappa_s,
        "kappa_D": kappa_d,
    }
    weights["kappa_Y"] = upper(2**18 * weights["Y"])
    for name in ("W_S", "W_D", "Y", "kappa_S", "kappa_D", "kappa_Y"):
        print(f"binary64: {name} <= {weights[name].str(8, radius=False)}")
    return weights


def fused_sums64(weights: dict[str, arb], reduction: dict[str, arb]) -> None:
    """The hypotheses of `two_mul_add` for the sine, (D, S, h') with |S h'| <= D, and D - H exact.

    For k >= 128, B <= A/4 and (A - B)/(A + B) >= 3/5. For k < 128 the ratio is formed
    from the table words; at k = 1 it is below 1/2 of |h'| only by a margin, and the
    significand of D lies in [1.001, 1.999], which keeps D - H exact.
    """
    rho = weights["rho"]
    reach = rho + 2**18 * reduction["lambda"] * (1 + 3 * U) + 2**18 * reduction["zeta"]
    table = words("EXP_TABLE")
    ratios = []
    for k in range(1, 128):
        up, down = value(table[2 * k]) / 2, value(table[2 * (128 - k)]) / 4
        ratios.append((up - down) / (up + down))
    first = reach / ratios[0]
    second = reach / min(ratios[1:])
    up, down = value(table[2]) / 2, value(table[2 * 127]) / 4
    difference = up - down
    exponent = int((difference.log() / LN2).floor().unique_fmpz())
    significand = difference / arb(2) ** exponent
    assert first < 1 and first * (1 + 2 * U) < arb("0.5001") and second < 0.5
    assert 1.001 < significand < 1.999
    print(f"binary64: |h'| <= {reach.str(8, radius=False)}; (A + B)|h'|/(A - B) <= "
          f"{upper(first).str(6, radius=False)} at k = 1, {upper(second).str(6, radius=False)} for k >= 2; "
          f"significand of D at k = 1 {significand.str(6, radius=False)}")


def errors64(weights: dict[str, arb], reduction: dict[str, arb], summed: bool) -> dict[str, dict[str, arb]]:
    """The rows of the binary64 tables of `sinh.md`, relative to the result, for `LOW = false`
    or, with `summed`, for `LOW = true` (the low word |a_l| <= 2^-52 a joins l' and the
    argument of the series, one rounding each)."""
    rho, w_s, w_d, y = (weights[name] for name in ("rho", "W_S", "W_D", "Y"))
    kappa_s, kappa_d, kappa_y = (weights[name] for name in ("kappa_S", "kappa_D", "kappa_Y"))
    lam, third, zeta = (reduction[name] for name in ("lambda", "third", "zeta"))
    polynomial = arb(2) ** -68.02
    square = rho * rho
    odd_bound, even_bound = arb("0.1666668"), arb("0.50001")
    step = LN2 / 128
    # The argument of the series: |h^ - r*| <= u|h^| + k(|L3| + zeta), 2.01u|h^| with the low word.
    argument, shift = (2.01 if summed else 1.0001) * U * rho, third + zeta
    joined = 1 if summed else 0
    result = {}
    for dekker in (False, True):
        odd_count = 6 if dekker else 4
        even_count = 6 if dekker else 5
        products = 1 if dekker else 0
        # The sine for k >= 1: S|l''|, S|r* - h' - l''|, and S|h'| relative to f_s.
        l_s = kappa_s * lam + joined * 2**-52 * (kappa_s * step + w_s * rho) * (1 + U)
        r_s = kappa_s * (2.01 * U * lam + zeta) + joined * U * l_s * (1 + U)
        w_sh = w_s * rho + l_s + r_s
        odd_s, even_s = w_s * rho * square * odd_bound, (w_d + 1.01 * U * w_s) * square * even_bound
        series_s = (odd_s + even_s) * (1 + 7 * U)
        middle_s = U * w_d + 1.01 * U * w_s + 2.01 * U * w_sh
        last_s = l_s * (1 + U) + U * (1 + U) * (arb("1.001") + w_sh)
        even_error = 1.0001 * rho * argument + polynomial * rho
        odd_error = 1.0001 * square / 2 * argument + polynomial * rho
        sine = upper(sum([
            U * U * (arb("1.001") + w_sh),
            r_s,
            U * (l_s + r_s),
            w_d * even_error + kappa_d * 1.0001 * rho * shift,
            U * w_d * 1.0001 * square / 2,
            w_s * odd_error + kappa_s * 1.0001 * square / 2 * shift,
            U * w_s * 1.0001 * rho * square / 6,
            3.03 * U * U * w_s,
            3.03 * U * U * w_s * 1.0001 * square / 2 + 1.01 * U * (w_s * even_error + kappa_s * 1.0001 * rho * shift),
            3.03 * U * U * w_s * 1.0001 * rho + 1.01 * U * (w_s * 1.0001 * rho * square / 6 + l_s + r_s),
            odd_count * 1.0001 * U * odd_s + even_count * 1.0001 * U * even_s,
            U * (2.01 * U * w_sh + U * w_d + 1.01 * U * w_s) * (1 + products),
            U * (middle_s + (series_s + middle_s) + last_s + (series_s + middle_s + last_s)),
            products * U * l_s,
        ]))
        # The sine at k = 0: H = a, the odd series alone, relative to sinh a >= a.
        origin = upper((odd_count + 1) * 1.0001 * U * square * odd_bound + polynomial
                       + 1.0001 * square / 2 * U + 3 * U * arb(2) ** -52)
        sine = max(sine, origin)
        low_s = upper((series_s + middle_s + last_s) * (1 + U) ** 3)
        # The cosine for every k, with S/f, D/f <= Y.
        l_y = kappa_y * lam + joined * 2**-52 * (kappa_y * step + y * rho) * (1 + U)
        r_y = kappa_y * (2.01 * U * lam + zeta) + joined * U * l_y * (1 + U)
        y_h = y * rho + l_y + r_y
        odd_c, even_c = y * rho * square * odd_bound, y * (1 + 1.01 * U) * square * even_bound
        series_c = (odd_c + even_c) * (1 + 7 * U)
        middle_c = 2.01 * U * y + 2.01 * U * y_h
        last_c = l_y * (1 + U) + U * (1 + U) * (arb("1.001") + y_h)
        cosine = upper(sum([
            U * U * (arb("1.001") + y_h),
            r_y,
            y * odd_error + kappa_y * 1.0001 * square / 2 * shift,
            y * even_error + kappa_y * 1.0001 * rho * shift,
            U * y * 1.0001 * square / 2,
            U * (y * 1.0001 * rho * square / 6 + l_y + r_y),
            3.03 * U * U * y,
            3.03 * U * U * y * 1.0001 * square / 2 + 1.01 * U * (y * even_error + kappa_y * 1.0001 * rho * shift),
            3.03 * U * U * y * 1.0001 * rho + 1.01 * U * (y * 1.0001 * rho * square / 6 + l_y + r_y),
            odd_count * 1.0001 * U * odd_c + even_count * 1.0001 * U * even_c,
            U * (2.01 * U * y + 2.01 * U * y_h) * (1 + products),
            U * (middle_c + (series_c + middle_c) + last_c + (series_c + middle_c + last_c)),
            products * U * l_y,
        ]))
        low_c = upper((series_c + middle_c + last_c) * (1 + U) ** 3)
        name = ("binary64(LOW=true) " if summed else "binary64 ") + ("Dekker" if dekker else "Fma")
        ratio_s = upper(low_s / (1 - sine - low_s))
        ratio_c = upper(low_c / (1 - cosine - low_c))
        assert 1 + sine + low_s < arb("1.00002") and 1 + cosine + low_c < arb("1.00002")
        assert low_s < arb("1.1e-5") and low_c < arb("1.1e-5")
        print(f"{name}: sine delta <= {(sine / U).str(6, radius=False)} u, "
              f"cosine delta <= {(cosine / U).str(6, radius=False)} u; low words <= "
              f"{low_s.str(4, radius=False)}, {low_c.str(4, radius=False)} of the value, "
              f"{ratio_s.str(4, radius=False)}, {ratio_c.str(4, radius=False)} of the high word")
        result["Dekker" if dekker else "Fma"] = {"sine": sine, "cosine": cosine, "gamma_s": ratio_s, "gamma_c": ratio_c}
    return result


def division64(gamma: arb, dekker: bool) -> arb:
    """The relative error of z = q0 + R i1 against N/D for N = N_h + N_l (|N_l| <= u|N_h|) and
    D = H + c (|c| <= gamma|H|), with i1 = RN(i0 RN(1 - c i0)) and i0 = RN(1/H)."""
    inverse = (1 + U) ** 3 * (1 + gamma**2 + gamma * (1 + gamma) * (2 * U + U * U)) - 1
    high = (1 + inverse) * (1 + U) / (1 - gamma) - 1
    cross = (1 + inverse) * (1 + U) * gamma / (1 - gamma)
    remainder = inverse + 2 * U + U * inverse
    rounded = (U * high + U * cross + U * (U + cross * (1 + U))) * (1 + U)
    rounded = (rounded + U * (remainder + rounded)) * (1 + U)
    error = remainder * inverse + rounded * (1 + inverse)
    if dekker:
        error += U * (remainder + rounded) * (1 + inverse)
    return upper(error * (1 + U))


def quotients64(errors: dict[str, dict[str, arb]]) -> None:
    """tanh, coth, sech, csch: z within (1 + delta_N)(1 + delta_div)/(1 - delta_D) - 1 of f_N/f_D."""
    for name, bounds in errors.items():
        dekker = name == "Dekker"
        sine, cosine = bounds["sine"], bounds["cosine"]
        by_cosine = division64(bounds["gamma_c"], dekker)
        by_sine = division64(bounds["gamma_s"], dekker)
        rows = {
            "tanh": (1 + sine) * (1 + by_cosine) / (1 - cosine) - 1,
            "coth": (1 + cosine) * (1 + by_sine) / (1 - sine) - 1,
            "sech": (1 + by_cosine) / (1 - cosine) - 1,
            "csch": (1 + by_sine) / (1 - sine) - 1,
        }
        print(f"binary64 {name}: division by the cosine <= {(by_cosine / U).str(4, radius=False)} u, "
              f"by the sine <= {(by_sine / U).str(4, radius=False)} u; "
              + ", ".join(f"{key} <= 0.5 + 2^{log2(2**53 * upper(row))}" for key, row in rows.items()))
        assert upper(rows["tanh"]) < arb(2) ** -65 and upper(rows["coth"]) < arb(2) ** -64
        assert upper(rows["csch"]) < arb(2) ** -65 and upper(rows["sech"]) < arb(2) ** -67
    for name, bounds in errors.items():
        print(f"binary64 {name}: sinh <= 0.5 + 2^{log2(2**53 * bounds['sine'])}, "
              f"cosh <= 0.5 + 2^{log2(2**53 * bounds['cosine'])}")
        assert bounds["sine"] < arb(2) ** -65 and bounds["cosine"] < arb(2) ** -67


def errors32() -> None:
    rho = (1 + arb(2) ** -30) * LN2 / 64
    step = LN2 / 32
    (natural, step_word, _, _) = words("EXP_NARROW")
    gap = abs(value(step_word) - step)
    polynomial = arb(2) ** -46.05
    square = rho * rho
    worst = {}
    for dekker in (False, True):
        extra = 1 if dekker else 0
        # k = 0: S = 1, D = 0, r = a exactly.
        sine0 = polynomial + 0.6667 * U * square + 1.0001 * U * (1 + square / 6) * (1 + extra) + 1.0001 * U
        cosine0 = U * (1 + U) + polynomial * rho + 1.50006 * U * square + U * (1 + square / 2) * (1 + extra) + 1.0001 * U
        sine_max, cosine_max, tangent_max = upper(sine0), upper(cosine0), upper(sine0 + cosine0 + U)
        for k in range(1, 5910):
            x = k * step
            reduction = U * rho + 1.0001 * k * gap + extra * U * x * (1 + arb(2) ** -50)
            low = (x - rho).sinh()
            x_s = (1 + 2 * U) * x.cosh() / low
            x_d = (x.sinh() + 2 * U * x.cosh()) / low
            sine = (
                x_s * U * (1 + U) * rho.exp()
                + x_d * U * (1 + U) * rho.cosh()
                + x_s * U * rho * (1 + square / 6)
                + reduction * (x_s * rho.cosh() + x_d * rho.sinh())
                + polynomial * rho * (x_s + x_d)
                + x_s * (0.6667 * U * rho * square + 1.0001 * U * rho * (1 + square / 6) * (1 + extra))
                + x_d * 1.50006 * U * square
                + U * x_d * (1 + square / 2 + extra * square / 2)
                + 1.0001 * U
            )
            middle = (x - rho).cosh()
            y_s = (1 + 2 * U) * x.cosh() / middle
            y_d = (x.sinh() + 2 * U * x.cosh()) / middle
            cosine = (
                y_s * U * (1 + U) * rho.exp()
                + y_s * U * (1 + U) * rho.cosh()
                + y_d * U * rho * (1 + square / 6)
                + reduction * (y_d * rho.cosh() + y_s * rho.sinh())
                + polynomial * rho * (y_s + y_d)
                + y_d * (0.6667 * U * rho * square + 1.0001 * U * rho * (1 + square / 6) * (1 + extra))
                + y_s * 1.50006 * U * square
                + U * y_s * (1 + square / 2 + extra * square / 2)
                + 1.0001 * U
            )
            sine_max = max(sine_max, upper(sine))
            cosine_max = max(cosine_max, upper(cosine))
            tangent_max = max(tangent_max, upper(sine + cosine + 1.0001 * U))
        name = "Dekker" if dekker else "Fma"
        worst[name] = (sine_max, cosine_max, tangent_max)
        print(f"binary32 {name}: sine delta <= 2^{log2(sine_max)}, cosine delta <= 2^{log2(cosine_max)}, "
              f"tanh, coth delta <= 2^{log2(tangent_max)}, sech delta <= 2^{log2(cosine_max + 1.0001 * U)}, "
              f"csch delta <= 2^{log2(sine_max + 1.0001 * U)}")
    sine, cosine, tangent = worst["Dekker"]
    assert sine < arb(2) ** -45 and cosine < arb(2) ** -45 and tangent < arb(2) ** -44
    assert sine + 1.0001 * U < arb(2) ** -45 and cosine + 1.0001 * U < arb(2) ** -45


def overflow() -> None:
    for precision, largest_exponent, margin_bound in ((53, 1023, -60), (24, 127, -40)):
        threshold = (2 - arb(2) ** -precision) * arb(2) ** largest_exponent
        margin = arb(1)
        for point in (threshold.asinh(), threshold.acosh()):
            exponent = int((point.log() / LN2).floor().unique_fmpz())
            spacing = arb(2) ** (exponent - precision + 1)
            below = (point / spacing).floor().unique_fmpz()
            assert below is not None
            for multiple in (below, below + 1):
                operand = arb(multiple) * spacing
                for function in (operand.sinh(), operand.cosh()):
                    margin = min(margin, arb(abs(function / threshold - 1).lower()))
        assert margin > arb(2) ** margin_bound, precision
        print(f"{precision}-bit operands: |sinh x/threshold - 1|, |cosh x/threshold - 1| >= 2^{log2(margin)}")


def main() -> None:
    weights, reduction = weights64(), reduction64()
    fused_sums64(weights, reduction)
    errors64(weights, reduction, True)
    quotients64(errors64(weights, reduction, False))
    errors32()
    overflow()


if __name__ == "__main__":
    main()
