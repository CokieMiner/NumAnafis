"""Certify the ranges and the error budget of `tangent.rs` (`tangent.md`).

1. Ranges: |a| < 32 gives m <= 46; the least |sin b| and |cos b| of the fast
   path; the least component; for |a| >= 32 the omitted squares are below
   2^-88 of the denominator, and above 750 every component other than +-1
   rounds to zero.
2. The binary64 fast path: for each function, component, and multiplier, the
   factor errors through the quotient (the endpoints w = 0 and w = 1 of the
   weight w = S^2/(S^2 + T^2)), the roundings of the numerator product and of
   the denominator, the division step, and underflow.
3. The cold paths: |a| >= 32 is the `Dekker` fast path at w = 1 with the
   circular square omitted; tiny factors omit a square below 2^-597 of the
   denominator.
4. Binary32: the factors within 2^-45.14 and 2^-45.06, four roundings, and the
   narrowing.

Every quantity is a ball of python-flint `arb`, which rounds outward. Error
bounds of the factors are those of `complex.md` and `complex_hyperbolic.md`, in
multiples of u = 2^-53.

Run: python3 tangent.py
"""

from flint import arb, ctx

ctx.prec = 320
LN2 = arb(2).log()
PI = arb.pi()
U = arb(2) ** -53

# (relative error in u, low word / |f|, high word / |f|) per multiplier.
TRIG = {"Fma": (arb("0.00535"), arb("0.000703"), arb("1.0008")),
        "Dekker": (arb("0.00665"), arb("0.000703"), arb("1.0008"))}
SINH = {"Fma": (arb("0.000118700"), arb("0.000011"), arb("1.00002")),
        "Dekker": (arb("0.000128556"), arb("0.000011"), arb("1.00002"))}
COSH = {"Fma": (arb("0.0000382927"), arb("0.000011"), arb("1.00002")),
        "Dekker": (arb("0.0000420018"), arb("0.000011"), arb("1.00002"))}
# Underflow: 24 roundings, each within 2^-1075, times an inverse below 4/3,
# against a component of at least 2^-1002 (`tangent.md`), plus 2^-500.
UNDERFLOW = (24 * arb(4) / 3 * arb(2) ** -1075 / arb(2) ** -1002 + arb(2) ** -500) / U


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def upper(x: arb) -> str:
    return x.upper().str(6, radius=False)


def ranges() -> None:
    # k = round(128 a/ln 2) <= 5909 for a < 32, so m = k >> 7 <= 46.
    assert 32 * 128 / LN2 + arb(1) / 2 < 5910 and 5909 >> 7 == 46
    # Least |cos b| and |sin b| away from their zeros: 2/pi times the distance
    # 2^-60.89 of `reduction.md`; near zero, |sin b| >= 2|b|/pi.
    assert 2 / PI * arb(2) ** arb("-60.89") > arb(2) ** arb("-61.55")
    small = 2 / PI * arb(2) ** -200
    assert small > arb(2) ** arb("-200.66") and small**2 > arb(2) ** arb("-401.32")
    # The least component, sinh a sin b/(sinh^2 a + cos^2 b) with
    # sinh a/(sinh^2 a + 1) >= min(sinh a, 1/sinh a)/2 >= 2^-501 on [2^-500, 32].
    assert 1 / (2 * arb(32).sinh()) > arb(2) ** -501
    assert arb(2) ** -501 * 2 / PI * arb(2) ** -500 > arb(2) ** -1002
    # The other components: |sin b cos b|/(sinh^2 32 + 1) (tanh, coth),
    # sinh a |cos b|/(sinh^2 a + 1) (csch), and |cos b|, |sin b| over cosh 32.
    trig_low = 2 / PI * arb(2) ** -500
    assert trig_low / arb(2).sqrt() / (arb(32).sinh() ** 2 + 1) > arb(2) ** -592
    assert arb(2) ** -501 * arb(2) ** arb("-61.55") > arb(2) ** -592
    assert trig_low / arb(32).cosh() > arb(2) ** -592
    # Scaled numerators: s c >= 2^-500.66 2^-0.5 2^-92, S C >= 2^-501.
    assert trig_low / arb(2).sqrt() * arb(2) ** -92 > arb(2) ** -594
    # m >= 1 means k >= 128, a >= 127.5 ln 2/128, and 2^m <= e^a 2^(1/256), so
    # S >= (1 - e^-2a)/2 2^(-1/256) >= 0.37 and S^2 >= 2^-3.
    least = arb("127.5") * LN2 / 128
    scaled = (1 - (-2 * least).exp()) / 2 * arb(2) ** (arb(-1) / 256)
    assert scaled > arb("0.37") and scaled**2 > arb(2) ** -3
    # |a| >= 32: the omitted cos^2 b or sin^2 b is below 2^-88 of sinh^2 a.
    omitted = 1 / arb(32).sinh() ** 2
    assert omitted < arb(2) ** -88
    # Above 750: |sin b cos b|/sinh^2 a <= 1/2 sinh^-2 750 and
    # cosh a/sinh^2 a <= 2.0001 e^-750, both below a quarter of the least
    # subnormal, so the exact and the computed values (within 1%) round to zero.
    quarter = arb(2) ** -1076
    assert arb("0.5") / arb(750).sinh() ** 2 * arb("1.01") < quarter
    assert arb(750).cosh() / arb(750).sinh() ** 2 * arb("1.01") < quarter
    # m <= 1082 at 750: the scale exponents stay in the range of `Binary::scale`.
    assert 750 * 128 / LN2 + arb(1) / 2 < 1083 * 128
    print(f"ranges: m <= 46 (fast), omitted square <= 2^{log2(omitted)}, "
          f"underflow <= {upper(UNDERFLOW)} u")


def product(x, y, dekker: bool) -> arb:
    """(x + x')(y + y') as p + RN(x y' + RN(x' RN(y + y') + e)), p + e = xy
    exactly (`Dekker` rounds x' sigma and x y' first): the rounding error
    relative to |(x + x')(y + y')|."""
    (dx, lx, hx), (dy, ly, hy) = x, y
    total = 1 + dy * U  # |y + y'| / |fy|
    cross = lx * total * (1 + U)  # |x' sigma|
    e = U * hx * hy
    error = lx * U * total  # x'(sigma - (y + y'))
    if dekker:
        error += U * cross
        cross *= 1 + U
    error += U * (cross + e)
    inner = (cross + e) * (1 + U)
    outer = hx * ly
    if dekker:
        error += U * outer
        outer *= 1 + U
    error += U * (outer + inner)
    return error / ((1 - dx * U) * (1 - dy * U))


def denominator(s, t, dekker: bool) -> arb:
    """S^2 + T^2 as Sigma + RN((2S + S')S' + RN((2T + T')T' + RN(sigma + RN(f + g)))):
    the rounding error relative to (S + S')^2 + (T + T')^2. Each term is
    c_S fS^2 + c_T fT^2, at most max(c_S, c_T)(fS^2 + fT^2)."""
    (ds, ls, hs), (dt, lt, ht) = s, t
    squares = [hs**2 * (1 + U), ht**2 * (1 + U)]  # F and G
    errors = [U * q for q in squares]  # |f| and |g|
    r1 = [x * (1 + U) for x in errors]
    error = [U * x for x in errors]
    sigma = [U * q * (1 + U) for q in squares]  # Sigma <= (1 + u)(F + G)
    r2 = [(a + b) * (1 + U) for a, b in zip(sigma, r1)]
    error = [e + U * (a + b) for e, a, b in zip(error, sigma, r1)]
    # RN(2T + T') errs by u|2T + T'|, which multiplies |T'|.
    term_t = (2 * ht + lt) * (1 + U) * lt
    error[1] += U * (2 * ht + lt) * lt
    if dekker:
        error[1] += U * term_t
        term_t *= 1 + U
    beta = [r2[0], term_t + r2[1]]
    error = [e + U * b for e, b in zip(error, beta)]
    beta = [b * (1 + U) for b in beta]
    term_s = (2 * hs + ls) * (1 + U) * ls
    error[0] += U * (2 * hs + ls) * ls
    if dekker:
        error[0] += U * term_s
        term_s *= 1 + U
    error = [error[0] + U * (term_s + beta[0]), error[1] + U * beta[1]]
    return max(error) / (1 - max(ds, dt) * U) ** 2


def sensitivity(shared, other, opposite) -> arb:
    """|F'/F - 1| for F' = (1 + e_shared)(1 + e_other)/rho, where the shared
    factor's square and the opposite square make up the denominator with
    weights w and 1 - w: F'/F is monotone in w, so it lies between
    (1 + e_other)/(1 + e_shared) and (1 + e_shared)(1 + e_other)/(1 + e_opposite)^2."""
    a, b, c = shared * U, other * U, opposite * U
    ends = [(1 + a) * (1 + b) / (1 - c) ** 2 - 1, 1 - (1 - a) * (1 - b) / (1 + c) ** 2,
            (1 + b) / (1 - a) - 1, 1 - (1 - b) / (1 + a)]
    return max(ends)


def budget() -> None:
    """Multiples of u: the binary64 paths of `tangent.md`."""
    worst = {"Fma": arb(0), "Dekker": arb(0)}
    for name in ("Fma", "Dekker"):
        dekker = name == "Dekker"
        trig, sinh, cosh = TRIG[name], SINH[name], COSH[name]
        # (components, numerator factors x and y, shared, other, opposite).
        cases = (
            ("tanh, coth re", sinh, cosh, sinh, cosh, trig),
            ("tanh, coth im", trig, trig, trig, trig, sinh),
            ("sech re, csch im", cosh, trig, trig, cosh, sinh),
            ("sech im, csch re", sinh, trig, sinh, trig, trig),
        )
        for component, x, y, shared, other, opposite in cases:
            numerator = product(x, y, dekker)
            squares = denominator(sinh, trig, dekker)
            factors = sensitivity(shared[0], other[0], opposite[0])
            quotient = 49 * U**2
            high = (1 + factors) * (1 + numerator) * (1 + quotient) / (1 - squares) - 1
            low = 1 - (1 - factors) * (1 - numerator) * (1 - quotient) / (1 + squares)
            delta = max(high, low) / U + UNDERFLOW
            worst[name] = max(worst[name], delta)
            print(f"{name}, {component}: factors {upper(factors / U)} u, product "
                  f"{upper(numerator / U)} u, denominator {upper(squares / U)} u, "
                  f"delta <= {upper(delta)} u")
    fast = max(worst.values())
    assert fast < arb(2) ** -5
    print(f"fast path: delta <= {upper(fast)} u = 2^{log2(fast)} u")
    # |a| >= 32: the Dekker case at w = 1 with T^2 omitted (below 2^-88 of it);
    # tiny factors: an omitted square below 2^-597 of the denominator.
    cold = worst["Dekker"] + arb(2) ** -88 / U
    assert cold < arb(2) ** -5
    # Subnormal results: half the normal excess on top of 0.75 subnormal ulps.
    assert cold / 2 < arb(2) ** -6
    print(f"cold paths: delta <= {upper(cold)} u; subnormal <= 0.75 + {upper(cold / 2)}")


def binary32() -> None:
    hyperbolic = arb(2) ** arb("-45.14") / U
    trig = arb(2) ** arb("-45.06") / U
    worst = arb(0)
    for shared, other, opposite in ((hyperbolic, hyperbolic, trig), (trig, trig, hyperbolic),
                                    (trig, hyperbolic, hyperbolic), (hyperbolic, trig, trig)):
        factors = sensitivity(shared, other, opposite)
        # The product, the denominator (two roundings), and the division.
        relative = (1 + factors) * (1 + U) ** 2 / (1 - 2 * U - U**2) - 1
        worst = max(worst, relative)
    assert worst * 2**24 < arb(2) ** -19
    print(f"binary32: relative error <= 2^{log2(worst)}, narrowed within "
          f"0.5 + 2^{log2(worst * 2**24)}")


def main() -> None:
    ranges()
    budget()
    binary32()


if __name__ == "__main__":
    main()
