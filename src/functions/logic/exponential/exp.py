"""Certify the table, the constants, and the polynomials of `exp.rs` (`exp.md`).

The words are read from `tables/exp.rs` and `exp.rs`.

1. EXP_TABLE: entry j holds the binary64 value T nearest 2^(j/128) and the
   binary64 value nearest tau = (2^(j/128) - T)/T.
2. The reduction constants: the nearest binary64 values of 128/ln 2,
   128 ln 10/ln 2, ln 2, ln 10 and their remainders, the binary32 constants,
   and the splits of ln 2/128 and ln 2/(128 ln 10) with their bit counts and
   remainders.
3. The polynomials: with c = ln b, the error
   E(r) = b^r - 1 - c r - r^2 q(r) of the binary64 coefficients, as
   max |E(r)| (bases e, 2, 10) or max |E(r)/r| (e^x - 1) over |r| <= rho with
   rho = (1 + 2^-30) ln 2/(256 c), or ln 2/(64 c) for binary32. The series
   sum_{n >= 2} (c r)^n/n! is summed to 16 terms with the tail bound
   2 (c rho)^16/16!, and the difference of the coefficients is evaluated on
   512 subintervals.
4. Overflow: for every base and format, the operands nearest the point where
   b^x reaches the overflow threshold of the format (the largest finite value
   plus half its ulp) keep b^x away from it by more than 2^-56 (binary64) or
   2^-40 (binary32) in relative terms; b^x is increasing, so every other
   operand is farther.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: python3 exp.py
"""

import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 320
LN2 = arb(2).log()
LN10 = arb(10).log()
SOURCE = "".join(path.read_text(encoding="utf-8") for path in (
    Path(__file__).parent.parent / "tables" / "constants.rs",
    Path(__file__).parent.parent / "tables" / "exponential" / "exp.rs",
    Path(__file__).with_suffix(".rs"),
))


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


def half_ulp(word: int) -> arb:
    return arb(2) ** (((word >> 52) & 0x7FF) - 1076)


def bits(word: int) -> int:
    significand = (word & ((1 << 52) - 1)) | (1 << 52)
    return significand.bit_length() - (significand & -significand).bit_length() + 1


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def nearest(word: int, exact: arb) -> None:
    assert abs(value(word) - exact) < half_ulp(word), hex(word)


def table() -> None:
    entries = words("EXP_TABLE")
    assert len(entries) == 256
    for index in range(128):
        high, tail = entries[2 * index], entries[2 * index + 1]
        exact = arb(2) ** (arb(index) / 128)
        nearest(high, exact)
        remainder = (exact - value(high)) / value(high)
        if index == 0:
            assert tail == 0
            continue
        nearest(tail, remainder)
    print("EXP_TABLE: nearest words; |tau| <= u and |tail - tau| <= u^2")


def splits() -> None:
    grid, first, second, third = words("EXP_NATURAL")
    nearest(grid, 128 / LN2)
    assert bits(first) <= 35 and bits(second) <= 35
    natural = LN2 / 128
    nearest(third, natural - value(first) - value(second))
    tail3 = natural - value(first) - value(second) - value(third)
    (second_word,) = words("EXP_NATURAL_SECOND")
    nearest(second_word, natural - value(first))
    tail2 = natural - value(first) - value(second_word)
    grid10, first10, second10 = words("EXP_DECIMAL")
    nearest(grid10, 128 * LN10 / LN2)
    assert bits(first10) <= 35
    decimal = LN2 / (128 * LN10)
    nearest(second10, decimal - value(first10))
    tail10 = decimal - value(first10) - value(second10)
    (ln2, ln2_low), (ln10, ln10_low) = words("EXP_LOGARITHMS")[0:2], words("EXP_LOGARITHMS")[2:4]
    nearest(ln2, LN2)
    nearest(ln2_low, LN2 - value(ln2))
    nearest(ln10, LN10)
    nearest(ln10_low, LN10 - value(ln10))
    log2_tail = LN2 - value(ln2) - value(ln2_low)
    log10_tail = LN10 - value(ln10) - value(ln10_low)
    grid32, step32, grid32_10, step32_10 = words("EXP_NARROW")
    nearest(grid32, 32 / LN2)
    nearest(step32, LN2 / 32)
    nearest(grid32_10, 32 * LN10 / LN2)
    nearest(step32_10, LN2 / (32 * LN10))
    print(f"ln 2/128 - (35 + 35 + 53 bits) = 2^{log2(tail3)}; - (35 + 53) = 2^{log2(tail2)}")
    print(f"ln 2/(128 ln 10) - (35 + 53) = 2^{log2(tail10)}")
    print(f"ln 2 - double word = 2^{log2(log2_tail)}; ln 10 - double word = 2^{log2(log10_tail)}")
    for name, word, exact in (("ln 2/32", step32, LN2 / 32), ("ln 2/(32 ln 10)", step32_10, LN2 / (32 * LN10)),
                              ("128/ln 2", grid, 128 / LN2), ("128 ln 10/ln 2", grid10, 128 * LN10 / LN2),
                              ("32/ln 2", grid32, 32 / LN2), ("32 ln 10/ln 2", grid32_10, 32 * LN10 / LN2)):
        print(f"|RN({name}) - {name}| = 2^{log2(value(word) - exact)}")


def polynomial_error(coefficients: list[int], logarithm: arb, radius: arb, relative: bool) -> arb:
    """max |E(r)| or max |E(r)/r| over |r| <= radius."""
    terms = 16
    q = [value(word) for word in coefficients] + [arb(0)] * (terms - len(coefficients))
    # E(r)/r^2 = sum_i (q_i - c^(i+2)/(i+2)!) r^i minus the series tail.
    difference = [q[i] - logarithm ** (i + 2) / arb(i + 2).fac() for i in range(terms)]
    tail = 2 * (logarithm * radius) ** (terms + 2) / arb(terms + 2).fac()
    worst = arb(0)
    pieces = 512
    for piece in range(pieces):
        ball = (-radius + 2 * radius * piece / pieces).union(-radius + 2 * radius * (piece + 1) / pieces)
        total = arb(0)
        for coefficient in reversed(difference):
            total = total * ball + coefficient
        power = 1 if relative else 2
        bound = abs(total) * ball.abs_upper() ** power + tail / (ball.abs_lower() ** (2 - power) if relative else 1)
        worst = max(worst, arb(bound.upper()))
    return worst


def polynomials() -> None:
    slack = 1 + arb(2) ** -30
    cases = [
        ("e, binary64", words("EXP_POLYNOMIALS")[0:4], arb(1), 256, False, -65.2),
        ("2, binary64", words("EXP_POLYNOMIALS")[4:8], LN2, 256, False, -65.2),
        ("10, binary64", words("EXP_POLYNOMIALS")[8:12], LN10, 256, False, -65.2),
        ("e - 1, binary64", words("EXP_MINUS_ONE"), arb(1), 256, True, -68.0),
        ("e, binary32", words("EXP_POLYNOMIALS32")[0:3], arb(1), 64, False, -42.4),
        ("2, binary32", words("EXP_POLYNOMIALS32")[3:6], LN2, 64, False, -42.4),
        ("10, binary32", words("EXP_POLYNOMIALS32")[6:9], LN10, 64, False, -42.4),
        ("e - 1, binary32", words("EXP_POLYNOMIALS32")[9:13], arb(1), 64, True, -46.0),
    ]
    for name, coefficients, logarithm, steps, relative, bound in cases:
        radius = slack * LN2 / (steps * logarithm)
        error = polynomial_error(coefficients, logarithm, radius, relative)
        assert error < arb(2) ** bound, (name, log2(error))
        kind = "|E(r)/r|" if relative else "|E(r)|"
        print(f"base {name}: max {kind} <= 2^{log2(error)}")


def overflow() -> None:
    for name, logarithm in (("e", arb(1)), ("2", LN2), ("10", LN10)):
        for precision, largest_exponent in ((53, 1023), (24, 127)):
            threshold = (2 - arb(2) ** -precision) * arb(2) ** largest_exponent
            point = threshold.log() / logarithm
            # Operands of this format around the point: multiples of the spacing.
            exponent = int((point.log() / LN2).floor().unique_fmpz())
            spacing = arb(2) ** (exponent - precision + 1)
            below = (point / spacing).floor().unique_fmpz()
            assert below is not None
            margin = arb(1)
            for multiple in (below, below + 1):
                operand = arb(multiple) * spacing
                ratio = (operand * logarithm).exp() / threshold
                margin = min(margin, arb(abs(ratio - 1).lower()))
            assert margin > arb(2) ** (-56 if precision == 53 else -40), (name, precision)
            print(f"base {name}, {precision}-bit operands: |b^x/threshold - 1| >= 2^{log2(margin)}")
    # The binary64 cut-offs 710, 1024, 308.5: b^x overflows from there, and
    # every smaller operand has k <= 1025 * 128 - 1, so m <= 1024.
    threshold = (2 - arb(2) ** -53) * arb(2) ** 1023
    for name, logarithm, cut in (("e", arb(1), arb(710)), ("2", LN2, arb(1024)), ("10", LN10, arb("308.5"))):
        assert (cut * logarithm).exp() >= threshold, name
        assert cut * logarithm / LN2 * 128 * (1 + arb(2) ** -45) + arb(1) / 2 < 1025 * 128, name
    print("cut-offs 710, 1024, 308.5: overflow from there, m <= 1024 below")


    # wide_exp truncation: |w| <= ln(2) / 32 * (1 + 2^-30), degree 14.
    w_max = LN2 / 32 * (1 + arb(2) ** -30)
    wide_trunc = arb(abs(w_max ** 15 / arb.fac_ui(15) / (1 - w_max / 16)).upper())
    assert wide_trunc < arb(2) ** -120, log2(wide_trunc)
    print(f"wide_exp degree 14: truncation <= 2^{log2(wide_trunc)}")


def main() -> None:
    assert words("LN_2") == words("EXP_LOGARITHMS")[:2]
    table()
    splits()
    polynomials()
    overflow()


if __name__ == "__main__":
    main()
