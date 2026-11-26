"""Certify the constants and the error ratios of `reduction.rs` (`reduction.md`).

The words are read from `tables/reduction.rs`.

1. The constants: REDUCTION_GRID is the binary64 value nearest 64/pi;
   REDUCTION_STEP splits pi/64 into parts of 30, 53, and 53 bits and
   REDUCTION_STEP32 into 30, 30, and 53 bits, with the tails printed;
   REDUCTION_SPACING is the double word nearest pi/64; the rows of
   REDUCTION_TURNS hold the first 1216 bits of 1/pi, ln 2/pi, and ln 10/pi;
   REDUCTION_GRIDS splits 64 ln 2/pi and 64 ln 10/pi into three nearest parts.
2. For each binade [2^E, 2^(E+1)) of binary64 (binary32) values, a lower bound
   d_E of the distance from x c to the nonzero multiples of pi/2, for
   c = 1, ln 2, ln 10. With x = m 2^(E-52) and a = frac(2^(E-52) 2c/pi), the
   distance is (pi/2) ||m a||; for 0 < m < 2^53 it is at least
   (pi/2) |q a - p| for the last convergent p/q of a with q < 2^53 (best
   approximation of the second kind: Khinchin, Continued Fractions, Theorem
   16), and every m of the binade is below 2^53. The same bound with 64/pi in
   place of 2/pi gives the distance to the nonzero multiples of pi/64.
3. The ratios of `reduction.md`: the Cody-Waite errors over d_E for E < 18,
   the Payne-Hanek window error over d_E for E >= 18, and the errors of the
   scaled reduction of x ln 2 and x ln 10 for |x| < 2^18.

Every quantity is a ball of python-flint `arb`, which rounds outward; partial
quotients are taken only when their ball determines them.

Run: python3 reduction.py
"""

import re
from pathlib import Path

from flint import arb, fmpz, ctx

ctx.prec = 3000
PI = arb.pi()
U = arb(2) ** -53
SOURCE = (Path(__file__).parent.parent / "tables" / "circular" / "reduction.rs").read_text(encoding="utf-8")


def words(name: str) -> list[int]:
    """The 64-bit words of the constant or static `name`, in order."""
    body = re.search(rf"(?:const|static) {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


(GRID,) = words("REDUCTION_GRID")
STEP = words("REDUCTION_STEP")
STEP_PORTABLE = words("REDUCTION_STEP_PORTABLE")
STEP32 = words("REDUCTION_STEP32")
SPACING = words("REDUCTION_SPACING")
TURNS = words("REDUCTION_TURNS")
GRIDS = words("REDUCTION_GRIDS")
LOGARITHMS = [arb(1), arb(2).log(), arb(10).log()]


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def significant_bits(word: int) -> int:
    """The number of bits from the leading one to the last one of a normal value."""
    significand = (word & ((1 << 52) - 1)) | (1 << 52)
    return significand.bit_length() - (significand & -significand).bit_length() + 1


def log2(x: arb) -> str:
    return (x.log() / arb(2).log()).str(6, radius=False)


def ulp(word: int) -> arb:
    return arb(2) ** (((word >> 52) & 0x7FF) - 1075)


def distance(exponent: int, digits: int, scale: arb, factor: arb = arb(1)) -> arb:
    """Lower bound of |x f - j c| over j != 0 and x = m 2^(exponent - digits + 1),
    0 < m < 2^digits, for c = pi/scale (scale 2: pi/2; scale 64: pi/64) and
    the factor f = 1, ln 2, or ln 10."""
    beta = arb(2) ** (exponent - digits + 1) * scale * factor / PI
    whole = beta.floor().unique_fmpz()
    assert whole is not None
    fraction = beta - whole
    # Convergents p/q of the fraction, from the partial quotients a_0 = 0, a_1, ...
    previous_p, previous_q, p, q = fmpz(0), fmpz(1), fmpz(1), fmpz(0)
    rest = fraction
    best = None
    while True:
        term = rest.floor().unique_fmpz()
        assert term is not None
        previous_p, p = p, term * p + previous_p
        previous_q, q = q, term * q + previous_q
        if q >= 2**digits:
            break
        best = (p, q)
        rest = 1 / (rest - term)
    # 1 <= q < 2^digits <= the next denominator, and every m is below it.
    assert best is not None and best[1] >= 1
    bound = (PI / scale) * abs(arb(best[1]) * fraction - arb(best[0]))
    assert bound > 0
    return bound


def constants() -> dict[str, arb]:
    grid = value(GRID)
    assert abs(grid - 64 / PI) < ulp(GRID) / 2
    first, second, third = (value(word) for word in STEP)
    assert significant_bits(STEP[0]) <= 30
    tail = PI / 64 - first - second - third
    p1_p, q2_p, q3_p, q4_p = (value(word) for word in STEP_PORTABLE)
    assert all(significant_bits(w) <= 30 for w in STEP_PORTABLE[:3])
    assert abs(q2_p) > 2 * abs(q3_p)
    tail_p = PI / 64 - p1_p - q2_p - q3_p - q4_p
    first32, second32, third32 = (value(word) for word in STEP32)
    assert significant_bits(STEP32[0]) <= 30 and significant_bits(STEP32[1]) <= 30
    tail32 = PI / 64 - first32 - second32 - third32
    high, low = (value(word) for word in SPACING)
    assert abs(high - PI / 64) < ulp(SPACING[0]) / 2
    assert abs(low - (PI / 64 - high)) < ulp(SPACING[1]) / 2
    spacing = abs(PI / 64 - high - low) / (PI / 64)
    assert len(TURNS) == 60
    for row, factor in enumerate(LOGARITHMS):
        digits = (arb(2) ** (64 * 19) * factor / PI).floor().unique_fmpz()
        assert digits is not None
        table = TURNS[20 * row : 20 * row + 20]
        assert int(digits) == sum(word << (64 * (19 - index)) for index, word in enumerate(table))
    grids = []
    for row, factor in enumerate(LOGARITHMS[1:]):
        parts = GRIDS[3 * row : 3 * row + 3]
        target = 64 * factor / PI
        for word in parts:
            assert abs(value(word) - target) < ulp(word) / 2
            target -= value(word)
        grids.append({"G": 64 * factor / PI, "G2": abs(value(parts[1])), "G3": abs(value(parts[2])),
                      "tau": abs(target)})
    print(f"|64/pi - REDUCTION_GRID| < ulp/2; |tail| = 2^{log2(abs(tail))}, |tail_p| = 2^{log2(abs(tail_p))}, |tail32| = 2^{log2(abs(tail32))}")
    print(f"|P2| = 2^{log2(abs(second))}, |P3| = 2^{log2(abs(third))}, |Q2p| = 2^{log2(abs(q2_p))}, |Q3p| = 2^{log2(abs(q3_p))}, |Q4p| = 2^{log2(abs(q4_p))}, |Q3| = 2^{log2(abs(third32))}")
    print(f"|pi/64 - H - L| = 2^{log2(spacing)} pi/64; REDUCTION_TURNS = floor(2^1216 c/pi), c = 1, ln 2, ln 10")
    for name, grid in zip(("ln 2", "ln 10"), grids):
        print(f"REDUCTION_GRIDS {name}: nearest parts, |G2| = 2^{log2(grid['G2'])}, |G3| = 2^{log2(grid['G3'])},"
              f" tail 2^{log2(grid['tau'])}")
    return {"P2": abs(second), "P3": abs(third), "tail": abs(tail),
            "Q2p": abs(q2_p), "Q3p": abs(q3_p), "Q4p": abs(q4_p), "tail_p": abs(tail_p),
            "Q3": abs(third32), "tail32": abs(tail32), "spacing": spacing, "grids": grids,
            "H": value(SPACING[0]), "L": abs(value(SPACING[1]))}


def scaled(c: dict, grid: dict, exponent: int, dekker: bool) -> tuple[arb, arb, arb]:
    """`Angle::scaled` on the binade [2^E, 2^(E+1)) with E < 18: bounds A, R with
    |y_h + y_l - y*| <= A + R |y*|, and a bound on |f* - (p - k)|."""
    x = arb(2) ** (exponent + 1)
    G, G2, G3, tau = grid["G"], grid["G2"], grid["G3"], grid["tau"]
    e = U * x * G * (1 + U)
    q = x * G2 * (1 + U)
    m = (e + q) * (1 + U)
    m_e = U * m
    e2 = U * q
    # c0 = RN(x G3 + e2) (Dekker rounds x G3 first), c1 = RN(m_e + c0),
    # l = RN(h_e + c1) with |h_e| <= u|h|.
    c0_error = U * (x * G3 + e2) * (1 + U) + (U * x * G3 if dekker else 0)
    c0 = x * G3 + e2 + c0_error
    c1_error = U * (m_e + c0)
    c1 = m_e + c0 + c1_error
    absolute_f = c0_error + c1_error + U * c1 + x * tau
    # |f - f*| <= absolute_f + u^2 |h| (1 + u), |h| <= 1.001 |f*| + absolute_f.
    H, L = c["H"], c["L"]
    ratio = L / H
    # (Y, eps) = h H exactly; i1 = RN(h L + eps); rest = RN(l H + i1); against
    # (h + l)(H + L): l L and the two roundings (Dekker: two more).
    rounding = U * (ratio + U) + U * (2 * U + ratio + U * ratio) + (U * (ratio + U) if dekker else 0)
    relative = (U * U * (1 + U) * arb("1.001") + rounding * arb("1.001") + U * ratio) * (1 + c["spacing"])
    relative += c["spacing"]
    absolute = (PI / 64) * (1 + c["spacing"]) * absolute_f * arb("1.01")
    absolute += c1 * (U * H * (2 if dekker else 1) + L) * arb("1.01")
    return absolute, relative, e + q + m_e + e2 + c0 + x * tau


def main() -> None:
    c = constants()
    cody = 2.03 * U * U * c["P2"] + 2.03 * U * c["P3"] + 1.001 * c["tail"]
    cody_low = 1.03 * U * c["P2"] + 1.03 * c["P3"]
    # Portable 30-30-30-53 split: Fast2Sum(k Q2p, k Q3p) = (p, e_p) is exact with |p| <= (1+u)|k|(|Q2p|+|Q3p|).
    p2_port = c["Q2p"] + c["Q3p"]
    cody_port = 2.03 * U * U * p2_port + 2.03 * U * c["Q4p"] + 1.001 * c["tail_p"]
    cody_low_port = 1.03 * U * p2_port + 1.03 * c["Q4p"]
    assert cody_port < cody and cody_low_port < cody_low
    cody32 = 4.06 * U * c["Q3"] + c["tail32"]
    window = (arb(2) ** -128 + arb(2) ** -132) * PI / 64
    reduction = low = reduction32 = window64 = window32 = arb(0)
    least64 = least32 = step64 = step32 = arb(1)
    for exponent in range(-6, 1024):
        # Values below 2^-6 have k = 0.
        step64 = min(step64, arb((distance(exponent + 5, 53, arb(2)) / 32).lower()))
        if exponent < 0:
            continue
        gap = distance(exponent, 53, arb(2))
        least64 = min(least64, arb(gap.lower()))
        if exponent < 18:
            count = arb(2) ** (exponent + 1) * 64 / PI + 1
            reduction = max(reduction, (2.04 * U * U + count * cody / gap).upper())
            low = max(low, (1.02 * U + count * cody_low / gap).upper())
        else:
            window64 = max(window64, (window / gap).upper())
    for exponent in range(-6, 128):
        step32 = min(step32, arb((distance(exponent + 5, 24, arb(2)) / 32).lower()))
        if exponent < 0:
            continue
        gap = distance(exponent, 24, arb(2))
        least32 = min(least32, arb(gap.lower()))
        if exponent < 18:
            count = arb(2) ** (exponent + 1) * 64 / PI + 1
            reduction32 = max(reduction32, (2.03 * U + count * cody32 / gap).upper())
        else:
            window32 = max(window32, (window / gap).upper())
    assert reduction < arb(2) ** -64.7 and low < arb(2) ** -12.7
    assert reduction32 < arb(2) ** -51.9
    assert window64 < arb(2) ** -71.3 and window32 < arb(2) ** -102
    assert step64 > arb(2) ** -66 and step32 > arb(2) ** -35
    print(f"min distance to (pi/2)Z: binary64 2^{log2(least64)}, binary32 2^{log2(least32)}")
    print(f"min distance to (pi/64)Z: binary64 2^{log2(step64)}, binary32 2^{log2(step32)}")
    print(f"binary64 E < 18: reduction error <= 2^{log2(reduction)} |y|, |y_l| <= 2^{log2(low)} |y|")
    print(f"binary32 E < 18: reduction error <= 2^{log2(reduction32)} |y|")
    print(f"E >= 18: window error <= 2^{log2(window64)} |y| (binary64), 2^{log2(window32)} |y| (binary32)")
    for name, factor, grid in zip(("ln 2", "ln 10"), LOGARITHMS[1:], c["grids"]):
        logarithmic(name, factor, grid, c, window)


def logarithmic(name: str, factor: arb, grid: dict, c: dict, window: arb) -> None:
    """The angle x ln b: distances, the scaled path for |x| < 2^18 (both
    multipliers), and the Payne-Hanek window for |x| >= 2^18."""
    least = step = arb(1)
    absolute = relative = zero = quadrant = window64 = deviation = arb(0)
    for exponent in range(-8, 1024):
        step = min(step, arb((distance(exponent + 5, 53, arb(2), factor) / 32).lower()))
        gap = distance(exponent, 53, arb(2), factor)
        least = min(least, arb(gap.lower()))
        if exponent >= 18:
            window64 = max(window64, (window / gap).upper())
    for exponent in range(-500, 18):
        for dekker in (False, True):
            a, r, d = scaled(c, grid, exponent, dekker)
            absolute, relative = max(absolute, a.upper()), max(relative, r.upper())
            deviation = max(deviation, d.upper())
            # k = 0: |y*| >= 2^E (64 c/pi)(pi/64)(1 - 2^-50); otherwise k = 0
            # mod 32 with |y*| >= d_E.
            zero = max(zero, (r + a / (arb(2) ** exponent * factor * (1 - arb(2) ** -50))).upper())
            if exponent >= -8:
                gap = distance(exponent, 53, arb(2), factor)
                quadrant = max(quadrant, (r + a / gap).upper())
    # |x G| < 2^18 G < 2^24: k from SHIFT, |y*| <= (pi/64)(1/2 + deviation).
    assert arb(2) ** 18 * grid["G"] < arb(2) ** 24
    assert deviation < arb(2) ** -29
    assert absolute < arb(2) ** -132.2 and relative < arb(2) ** -102.5
    assert zero < arb(2) ** -102.5 and quadrant < arb(2) ** -71.37
    assert window64 < arb(2) ** -70 and step > arb(2) ** -67
    # Binary32 scaled reduction (|x| < 2^18, 24-bit significand):
    # (p, e) = two_product(x, G1), d = p - k (exact), f = RN(d + RN(x G2 + e)), y = RN(f H).
    step32_ratio = quad32_ratio = arb(0)
    for exponent in range(-8, 18):
        x = arb(2) ** (exponent + 1)
        e_b = U * x * grid["G"] * (1 + U)
        xg2 = x * grid["G2"]
        err_rest = U * xg2 + U * (e_b + xg2 * (1 + U)) + x * (grid["G3"] + grid["tau"])
        abs_y = (PI / 64) * err_rest * (1 + U)
        gap_q = distance(exponent, 24, arb(2), factor)
        gap_s = distance(exponent + 5, 24, arb(2), factor) / 32
        quad32_ratio = max(quad32_ratio, (abs_y / gap_q).upper())
        step32_ratio = max(step32_ratio, (abs_y / gap_s).upper())
    assert quad32_ratio < arb(2) ** -60.5 and step32_ratio < arb(2) ** -55.2
    print(f"x {name}: min distance to (pi/2)Z 2^{log2(least)}, to (pi/64)Z 2^{log2(step)}")
    print(f"x {name}, E < 18: error <= 2^{log2(relative)} |y| + 2^{log2(absolute)};"
          f" k = 0: 2^{log2(zero)} |y|; k = 0 mod 32: 2^{log2(quadrant)} |y|;"
          f" |f* - (p - k)| <= 2^{log2(deviation)}")
    print(f"x {name}, binary32 E < 18: abs/gap_step <= 2^{log2(step32_ratio)},"
          f" abs/gap_quad <= 2^{log2(quad32_ratio)}")
    print(f"x {name}, E >= 18: window error <= 2^{log2(window64)} |y|")


if __name__ == "__main__":
    main()
