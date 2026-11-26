"""Certify the constants and the error budget of `complex.rs` (`complex.md`).

The words are read from `tables/exp.rs`.

1. EXP_OVERFLOW: its first row is C = 2^17 L exactly, for the 35-bit first
   part L of ln 2/128 in EXP_NATURAL, and the nearest binary64 value of
   D = e^(C - 1024 ln 2) - 1; its second row is the same for
   ln 2/(128 ln 10) in EXP_DECIMAL and 10^(C - 1024 log10 2) - 1.
2. The ranges of the cold path for the bases e, 2, 10: beta^least times the
   largest scaled value rounds to zero, beta^most times the least nonzero
   component overflows, the reduced operands keep |k| < 2^18, the shifted
   differences are exact, and the scale factors of the fast path stay normal.
3. The error budget of each component, as multiples of u = 2^-53, from the
   bounds of `exp.md` and `sine.md`, for the three bases: below 2^-5 u for e
   and 2, below 2^-4 u for 10.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: python3 complex.py
"""

import re
from pathlib import Path

from flint import arb, ctx

ctx.prec = 320
LN2 = arb(2).log()
LN10 = arb(10).log()
SOURCE = (Path(__file__).parent.parent / "tables" / "exponential" / "exp.rs").read_text(encoding="utf-8")


def words(name: str) -> list[int]:
    """The 64-bit words of the constant `name`, in order."""
    body = re.search(rf"const {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def value(word: int) -> arb:
    """The binary64 value of a normal word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    return arb(sign * ((1 << 52) | (word & ((1 << 52) - 1)))) * arb(2) ** (field - 1075)


def bits(word: int) -> int:
    significand = (word & ((1 << 52) - 1)) | (1 << 52)
    return significand.bit_length() - (significand & -significand).bit_length() + 1


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def constants() -> None:
    overflow = words("EXP_OVERFLOW")
    assert len(overflow) == 4
    for row, (parts, logarithm, bound) in enumerate((
        ("EXP_NATURAL", arb(1), arb(2) ** -26.17),
        ("EXP_DECIMAL", LN10, arb(2) ** -28.9),
    )):
        first = words(parts)[1]
        shift, tail = overflow[2 * row : 2 * row + 2]
        assert bits(first) <= 35
        assert value(shift) == value(first) * 2**17
        gap = value(shift) - 1024 * LN2 / logarithm
        exact = (gap * logarithm).exp() - 1
        half_ulp = arb(2) ** (((tail >> 52) & 0x7FF) - 1076)
        assert abs(value(tail) - exact) < half_ulp
        assert abs(gap) < bound
        print(f"EXP_OVERFLOW, {parts}: C - 1024 log 2 = 2^{log2(gap)}; D = 2^{log2(exact)}, rounded to nearest")


def ranges() -> None:
    threshold = (2 - arb(2) ** -53) * arb(2) ** 1023
    natural_shift, _, decimal_shift, _ = words("EXP_OVERFLOW")
    for name, logarithm, least, most, cut, shift, limit in (
        ("e", arb(1), -760, 1460, 1024, value(natural_shift), 708),
        ("2", LN2, -1100, 2100, 1024, arb(1024), 1022),
        ("10", LN10, -330, 632, 512, value(decimal_shift), 307),
    ):
        power = lambda x: (arb(x) * logarithm).exp()
        # Below `least`, every component and its computed value, within a
        # relative 1% of it, round to zero.
        assert power(least) * arb("1.01") < arb(2) ** -1075, name
        # Above `most`, beta^a times the least nonzero sine or cosine (sin of
        # the least subnormal times ln beta), less 1%, overflows.
        smallest = arb(2) ** -1074 * min(logarithm, arb(1)) * arb("0.99")
        assert power(most) * smallest > threshold, name
        # Reduced operands: |x| ln beta 128/ln 2 + 1/2 < 2^18, for x in
        # [least, cut] and the shifted (cut, most] - shift.
        reduced = max(arb(-least), arb(cut), arb(most) - shift)
        assert reduced * logarithm * 128 / LN2 + 1 < arb(2) ** 18, name
        # a - C is exact: a > cut and C are multiples of ulp(cut), and
        # 0 < a - C < 2^53 ulp(cut) = 2^(floor(log2 cut) + 1).
        span = arb(most) - shift
        assert shift <= cut and span < 2 * arb(2) ** (cut.bit_length() - 1), name
        # Fast path: |a| < limit gives -1022 <= m <= 1022.
        assert arb(limit) * logarithm * 128 / LN2 + 1 < 128 * 1023, name
    print("ranges: zero below -760, -1100, -330; overflow above 1460, 2100, 632; |k| < 2^18;"
          " -1022 <= m <= 1022 on the fast paths")


def budget() -> None:
    """Multiples of u: the bounds of `complex.md`, checked to stay below 2^-5."""
    lower = arb("0.99728")
    t_max = arb("0.0027114")
    low = arb("0.000703")
    sigma = t_max * (1 + arb("0.00665") * arb(2) ** -53)
    inner = t_max * (1 + arb(2) ** -52) + low
    outer = inner * (1 + arb(2) ** -51) + arb("1.0008") * arb(2) ** -53
    # The tail errors theta of `exp.md`: Fma, and Dekker with its extra
    # roundings (3e-5 for 1.5e-5, and r l_h for bases 2 and 10).
    dekker_rounding = arb("0.000015")
    product = arb("0.0027150")
    natural = arb("0.0056478")
    binary = arb("0.0056484")
    decimal = arb("0.0083561")
    shifted = t_max + arb("0.0000001")
    cases = (
        ("e, Fma", arb("0.00535"), natural, False),
        ("e, Dekker", arb("0.00665"), natural + dekker_rounding, True),
        ("e, Dekker, shifted", arb("0.00665"), natural + dekker_rounding + shifted, True),
        ("2, Fma", arb("0.00535"), binary, False),
        ("2, Dekker", arb("0.00665"), binary + dekker_rounding + product, True),
        ("10, Fma", arb("0.00535"), decimal, False),
        ("10, Dekker", arb("0.00665"), decimal + dekker_rounding + product, True),
        ("10, Dekker, shifted", arb("0.00665"), decimal + dekker_rounding + product + shifted, True),
    )
    for name, rotation, tail, dekker in cases:
        factors = rotation * (1 + t_max) + tail * (1 + rotation * arb(2) ** -53)
        roundings = sigma + inner + outer + ((t_max * (1 + arb(2) ** -52) + outer) if dekker else 0)
        delta = (factors + roundings) / lower
        # 0.5 + 2^-5 ULP for e and 2, 0.5 + 2^-4 for 10.
        claim = 4 if name.startswith("10") else 5
        assert delta < arb(2) ** -claim, name
        print(f"{name}: delta <= {delta.upper().str(6, radius=False)} u < 2^-{claim} u")
    # Binary32: e^a within 2^-42.1, sine and cosine within 2^-45.06, one product.
    relative = (1 + arb(2) ** arb("-42.1")) * (1 + arb(2) ** arb("-45.06")) * (1 + arb(2) ** -53) - 1
    assert relative < arb(2) ** arb("-41.9")
    print(f"binary32: relative error <= 2^{log2(relative)}")


def main() -> None:
    constants()
    ranges()
    budget()


if __name__ == "__main__":
    main()
