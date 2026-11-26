"""Certify the error budget of `complex_hyperbolic.rs` (`complex_hyperbolic.md`).

1. The error budget of the complex hyperbolic sine and cosine, as multiples
   of u = 2^-53, from the bounds of `sinh.md` and `sine.md`.
2. The same budgets for sinh(pi z) and cosh(pi z) (complex sin_pi and
   cos_pi): the half-turn rotation, the double word of pi|a|, the cold path
   of `complex.md` with one rounding of the tail, and binary32 with pi|a|
   rounded once.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: python3 complex_hyperbolic.py
"""

from flint import arb, ctx

ctx.prec = 320
LN2 = arb(2).log()


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def hyperbolic_budget() -> None:
    """Multiples of u: the products of `complex_hyperbolic.md`."""
    u = arb(2) ** -53
    low = arb("0.000703")  # trigonometric low word, relative
    lam = arb("0.000011")  # hyperbolic low word, relative
    high = arb("1.0008")  # trigonometric high word, relative
    # `HyperbolicPair::binary64` (`sinh.md`): sinh a and cosh a per multiplier.
    pairs = {"Fma": (arb("0.000118700"), arb("0.0000382927")), "Dekker": (arb("0.000128556"), arb("0.0000420018"))}
    for name, trig, dekker in (("Fma", arb("0.00535"), False), ("Dekker", arb("0.00665"), True)):
        for function, factor in zip(("sinh a", "cosh a"), pairs[name]):
            sum_word = lam * (1 + trig * u)  # x' (RN(y + y') - (y + y'))
            inner = lam * (1 + trig * u) * (1 + u) + arb("1.0011") * u  # RN(x' sigma + e)
            outer = arb("1.0011") * low + inner * (1 + u)  # RN(x y' + iota)
            roundings = sum_word + inner + outer
            if dekker:
                roundings += lam * (1 + trig * u) + arb("1.0011") * low
            delta = factor + trig + factor * trig * u + roundings
            assert delta < arb("0.01"), (name, function)
            print(f"{name}, {function} times sine or cosine: delta <= {delta.upper().str(6, radius=False)} u")
    # Binary32: sinh a and cosh a within 2^-45.14, sine and cosine within 2^-45.06, one product.
    relative = (1 + arb(2) ** arb("-45.14")) * (1 + arb(2) ** arb("-45.06")) * (1 + u) - 1
    assert relative < arb(2) ** arb("-44.09")
    print(f"binary32 hyperbolic: relative error <= 2^{log2(relative)}")


def half_turn_budget() -> None:
    """Multiples of u: sinh(pi z) and cosh(pi z) (`complex_hyperbolic.md`, Half turns)."""
    u = arb(2) ** -53
    low = arb("0.000703")
    lam = arb("0.000022")  # hyperbolic low word with the folded pi|a| word
    # pi|a| within 2^-105.4 pi|a|; sinh and cosh move by (1 + x) times that, x < 709.
    argument = 710 * arb(2) ** arb("-105.4") / u
    worst = arb(0)
    # `HyperbolicPair::binary64` (`LOW = true`) (`sinh.md`).
    pairs = {"Fma": (arb("0.000137291"), arb("0.0000457538")), "Dekker": (arb("0.000147147"), arb("0.0000494629"))}
    for name, trig, dekker in (("Fma", arb("0.00613"), False), ("Dekker", arb("0.00743"), True)):
        for function, factor in zip(("sinh", "cosh"), pairs[name]):
            sum_word = lam * (1 + trig * u)
            inner = lam * (1 + trig * u) * (1 + u) + arb("1.0011") * u
            outer = arb("1.0011") * low + inner * (1 + u)
            roundings = sum_word + inner + outer
            if dekker:
                roundings += lam * (1 + trig * u) + arb("1.0011") * low
            delta = upper(factor + argument + trig + factor * trig * u + roundings)
            worst = max(worst.upper(), delta.upper())
            print(f"half turns, {name}, {function}: delta <= {delta.str(6, radius=False)} u")
    assert worst < arb(2) ** -6
    # Cold path from pi|a| >= 706.8: e^(pi|a|)/2 through `cold_product`, whose
    # tail takes the shift and the low word of pi|a| in one rounding.
    lower = arb("0.99728")
    t_max = arb("0.0027114")
    sigma = t_max * (1 + arb("0.00743") * u)
    inner = t_max * (1 + arb(2) ** -52) + low
    outer = inner * (1 + arb(2) ** -51) + arb("1.0008") * u
    tail = arb("0.0056478") + arb("0.000015") + t_max + arb("0.0000001")
    factors = arb("0.00743") * (1 + t_max) + tail * (1 + arb("0.00743") * u)
    roundings = sigma + inner + outer + t_max * (1 + arb(2) ** -52) + outer
    cold = upper((factors + roundings) / lower)
    assert cold < arb(2) ** -4
    print(f"half turns, cold: delta <= {cold.str(6, radius=False)} u < 2^-4 u; "
          f"subnormal fast and middle results 0.75 + {(worst / 2).str(6, radius=False)}")
    # Binary32: pi|a| = RN(|a| pi_h) within 2^-52.6, so sinh and cosh move by
    # at most 129 x 2^-52.6 for pi|a| < 128.
    relative = upper((1 + arb(2) ** arb("-45.14")) * (1 + 129 * arb(2) ** arb("-52.6"))
                     * (1 + arb(2) ** arb("-45.06")) * (1 + u) - 1)
    claim = upper(arb(2) ** 24 * relative)
    assert claim < arb(2) ** -19
    print(f"half turns, binary32: relative error <= 2^{log2(relative)}, 0.5 + 2^{log2(claim)} ULP")


def upper(x) -> arb:
    return arb(arb(x).upper())


def main() -> None:
    hyperbolic_budget()
    half_turn_budget()


if __name__ == "__main__":
    main()
