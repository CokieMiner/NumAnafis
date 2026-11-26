"""Certify the error sums of `minus_one.rs` (`minus_one.md`).

1. The tail t of the shared reduction (`Power::minus_one`), against the T* of
   `exp.md`, from the bounds of `exp.md`.
2. The imaginary part: the evaluation of `complex.md` with that tail.
3. The real part: the low-part ratio of e^a - 1, then every rounding of the
   evaluation as a multiple of u = 2^-53 times |(e^a - 1) cos b| (eta_1) or
   2 sin^2(b/2) (eta_2), for both multipliers, and the final claim
   1.5 max(eta) < 2^-4 u.
4. Binary32: the relative errors of the binary64 values and the claims after
   narrowing.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I minus_one.py
"""

from flint import arb, ctx

ctx.prec = 300
U = arb(2) ** -53
LN2 = arb(2).log()

# `exp.md`: the reduced operand of the binary64 reduction and the error of
# e^a - 1 before its last rounding.
RHO = arb("0.0027077")
MINUS_ONE = {"Fma": arb("0.00822") * U, "Dekker": arb("0.01096") * U}
# `sine.md` through `complex.md`: the unevaluated sums h + l of sin b and cos b.
ROTATION = {"Fma": arb("0.00535") * U, "Dekker": arb("0.00665") * U}
LOW = arb("0.000703")
# `complex.md`: |t| and the lower bound of 1 + T*.
T_MAX = arb("0.0027114")
LOWER = arb("0.99728")
# Absolute underflow errors of the fast path: at most ten operations below
# 2^-969 err by 2^-1075 each, against S >= 2^-1002.3.
UNDERFLOW = 10 * arb(2) ** (-1075 + arb("1002.3"))


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def upper(x) -> arb:
    return arb(arb(x).upper())


def tail() -> dict:
    """|t - T*| for t = h + RN(h^2 g + v(1 + h)) of the shared reduction."""
    square = RHO * RHO * (1 + U)
    terms = {
        "rounding of t": T_MAX * U,
        "h^2, q and the product h^2 q": 2 * arb("1.001") * U * square,
        "rounding of the inner sum": U * (square * arb("0.5004") + arb("2.01") * U),
        "tau E* - tau' h": U * U + U * square / 2,
        "polynomial, 2^-68.02 |h|": arb(2) ** arb("-68.02") * RHO,
        "reduction and v": U * U * RHO + arb(2) ** -118 + 4 * U * U,
    }
    theta = {"Fma": sum(terms.values())}
    # Dekker rounds the product h^2 q first.
    theta["Dekker"] = theta["Fma"] + U * square * arb("0.5004")
    for name, value in theta.items():
        print(f"tail, {name}: theta <= {(value / U).upper().str(6, radius=False)} u")
    return theta


def imaginary(theta: dict) -> dict:
    """The budget of `complex.md` with the tail of the shared reduction."""
    sigma = T_MAX * (1 + arb("0.00665") * U)
    inner = T_MAX * (1 + 2 * U) + LOW
    outer = inner * (1 + 4 * U) + arb("1.0008") * U
    delta = {}
    for name in ("Fma", "Dekker"):
        rotation = ROTATION[name] / U
        factors = rotation * (1 + T_MAX) + theta[name] / U * (1 + rotation * U)
        roundings = sigma + inner + outer
        if name == "Dekker":
            roundings += T_MAX * (1 + 2 * U) + outer
        delta[name] = upper((factors + roundings) / LOWER)
        assert delta[name] < arb(2) ** -5, name
        print(f"imaginary, {name}: delta <= {delta[name].str(6, radius=False)} u < 2^-5 u")
    return delta


def minus_one_low() -> arb:
    """|E_l|/|E| for the unevaluated sum (E_h, E_l) of e^a - 1."""
    # k = 0: E_l = RN(h^2 q), |q| <= 0.5004, |E| >= |h|(1 - rho/2).
    central = RHO * arb("0.5004") * (1 + 3 * U) / (1 - RHO / 2)
    # k != 0: s |inner| + three error words, s/|E| <= 371.
    inner = RHO * RHO * arb("0.5004") * (1 + 3 * U) + arb("2.01") * U
    shifted = 371 * inner * (1 + U) + 4 * U * 372
    ratio = upper(max(central.upper(), shifted.upper()))
    assert ratio < arb("0.0014")
    print(f"e^a - 1: |E_l| <= {ratio.str(6, radius=False)} |E|")
    return arb("0.0014")


def real(dekker: bool, lam: arb) -> tuple:
    """eta_1 and eta_2 of `minus_one.md` for one multiplier, in multiples of u,
    with |E_l| <= lam |E|."""
    name = "Dekker" if dekker else "Fma"
    delta_e, delta_s = MINUS_ONE[name], ROTATION[name]
    # Units of |E cos b|: the words of e^a - 1 and of the cosine.
    e_high = 1 + delta_e + lam
    c_high = 1 + delta_s + LOW
    product = e_high * c_high
    sigma_c = 1 + delta_s
    inner = lam * sigma_c * (1 + U) + U * product
    inner_error = lam * U * sigma_c + U * inner + (U * lam * sigma_c * (1 + U) if dekker else 0)
    low = e_high * LOW + inner
    low_error = inner_error + U * low + (U * e_high * LOW if dekker else 0)
    factors = delta_e + delta_s + delta_e * delta_s
    # Units of V: division-free versine from `Angle::sine_cosine_versine`:
    # (1 - C) + S sin y + C (1 - cos y).
    # For k = 0 mod 128 (C = 1, S = 0): V = y^2/2 + y y_l - y^4 even_tail,
    # |v_lo| <= (rho_s^2 / 12 + u) V, error <= 0.001 u V.
    # For k != 0 mod 128: V >= 1 - cos(pi/128) > 3.0118e-4; the worst ratio
    # (|1 - ch| + |sh y| + |ch y^2/2|) / V <= 9.01 occurs at k = 1, 127;
    # every term >= 1e-6 is exact (two_product / TwoSum), so v_lin roundings
    # are O(u^2) V; the cubic/quartic terms have |v_lo| <= 0.0010 V and
    # rounding + polynomial error <= 0.005 u V (plus 2^-106 table / reduction).
    rho_s = (1 + arb(2) ** -27) * arb.pi() / 128
    v_min = 1 - (arb.pi() / 128).cos()
    # Polynomial error of SINE_ODD (<= 2^-65.8 |y|^3) and SINE_EVEN (<= 2^-68.7 y^4):
    poly_v = (rho_s**3 * arb(2) ** arb("-65.8") + rho_s**4 * arb(2) ** arb("-68.7")) / v_min
    # Rounding of v_lo = sq * (sy * odd - ch * sq * even_tail) + v_lin:
    v_low = upper(max((rho_s**2 / 12 + U).upper(),
                      ((rho_s**3 / 6) / (1 - (3 * arb.pi() / 128).cos())
                       + (rho_s**4 / 24) / v_min + 20 * U).upper()))
    # Table (<= 2^-106) and reduction (<= 2^-92 on radians, <= 2^-122 on large):
    red_v = (arb(2) ** -106 + arb(2) ** -92 * ((arb.pi() / 64).sin() + rho_s)) / v_min
    # Rounding errors in v_lo (at most 5 ops on |v_lo|, plus Dekker mul roundings):
    v_round = (6 + (3 if dekker else 0)) * U * v_low + 40 * U * U
    eta_2 = upper(poly_v + red_v + v_round)
    # The last sum: TwoSum of the high words, then RN(RN(sigma_e + low) - V_l).
    top = max(product.upper(), (1 + eta_2 + v_low).upper()) * (1 + U)
    final_1 = U * (2 * U * top + 2 * low)
    final_2 = U * (2 * U * top + v_low)
    eta_1 = factors + low_error + final_1 + UNDERFLOW
    eta_2 = eta_2 + final_2 + UNDERFLOW
    return upper(eta_1), upper(eta_2)


def binary64() -> None:
    lam = minus_one_low()
    for dekker in (False, True):
        name = "Dekker" if dekker else "Fma"
        eta_1, eta_2 = real(dekker, lam)
        kappa = upper(arb("1.5") * max(eta_1.upper(), eta_2.upper()) / U)
        assert kappa < arb(2) ** -4, name
        print(f"real, {name}: eta_1 <= {(eta_1 / U).str(6, radius=False)} u, "
              f"eta_2 <= {(eta_2 / U).str(6, radius=False)} u; "
              f"1.5 eta <= {kappa.str(6, radius=False)} u < 2^-4 u")


def binary32() -> None:
    """Relative errors of the binary64 values, then narrowing to binary32."""
    rho = (1 + arb(2) ** -30) * LN2 / 64
    rotation = arb(2) ** arb("-45.06")
    minus_one = arb(2) ** arb("-44.3")
    # e^a = RN(s + s t) with the degree-3 polynomial of `exp.md`:
    # T_h, the polynomial, the reduction, t, and the last rounding; Dekker
    # rounds k L (u |x| <= 2^-46) and s t.
    power = {
        "Fma": U + arb(2) ** arb("-46.05") * rho + U * rho + arb(2) ** arb("-47.7")
        + U * rho * 2 + U,
    }
    power["Dekker"] = power["Fma"] + arb(2) ** -46 + U * (1 + rho)
    for name, exponential in power.items():
        exponential = upper(exponential * (1 + rho) * (1 + arb("0.01")))
        imaginary = upper((1 + exponential) * (1 + rotation) * (1 + U) - 1)
        claim_im = upper(arb(2) ** 24 * imaginary)
        assert claim_im < arb(2) ** -20, name
        # V = (1 - C) + S sin y + C (1 - cos y) via `sine_cosine_versine_binary32`:
        # `Angle::reduce_binary32` gives |y - y*| <= 2^-51.97 |y*| (`reduction.md`),
        # (1 - C) is exact by Sterbenz for C >= 0.5 and uses cosine_low (error <= 4u V),
        # SINE_EVEN[1..3] gives 1 - cos y within 2^-51, and S sin y cancels at most 4x.
        versine = upper(4 * arb(2) ** arb("-51.97") + arb(2) ** -50 + 24 * U)
        eta_1 = minus_one + rotation + minus_one * rotation + (U if name == "Dekker" else 0)
        eta = max(upper(eta_1).upper(), versine.upper())
        # |x - Re| <= eta S + u |x| <= (eta + u)(1 + u) S; narrowing adds 1.5 times it.
        kappa = upper(arb("1.5") * (arb(eta) + U) * (1 + U) * arb(2) ** 24)
        assert kappa < arb(2) ** -19, name
        print(f"binary32, {name}: e^a within 2^{log2(exponential)}, imaginary "
              f"0.5 + 2^{log2(claim_im)} ULP, real 0.5 ULP + 2^{log2(kappa)} ULP(S)")


def cold() -> None:
    """The cold path for 0 < |b| < 2^-500."""
    # |a| >= 2^-450: (1 + |E|) V/|E| <= 2^-1001 (1 + 1/|E|), |E| >= 2^-450 (1 - 2^-451).
    relative = arb(2) ** -1001 * (1 + 1 / (arb(2) ** -450 * (1 - arb(2) ** -451)))
    assert relative < arb(2) ** -549
    # |a| < 2^-450: Re - (a - b^2/2) is at most a^2/2 + |E| V + b^4/24 + |a|^3/6,
    # below 2^-449.9 S with S >= 0.99 (|a| + b^2/2).
    gap = (arb(2) ** -451 + arb(2) ** -1000 + arb(2) ** -1002 + arb(2) ** -900) / arb("0.99")
    assert gap < arb(2) ** arb("-449.9")
    print(f"cold: |a| >= 2^-450 relative 2^{log2(relative)}, below it 2^{log2(gap)} S")


def main() -> None:
    theta = tail()
    imaginary(theta)
    binary64()
    binary32()
    cold()


if __name__ == "__main__":
    main()
