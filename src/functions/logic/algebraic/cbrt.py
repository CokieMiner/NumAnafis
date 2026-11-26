"""Certify the scales, 64-bin table, polynomial, octant tables, and error bounds
of `cbrt.rs` (`cbrt.md`).

The words are read from `tables/algebraic/cbrt.rs`.

1. CBRT_SCALES: the binary64 values nearest 2^(j/3), j = 0, 1, 2; CBRT_TABLE:
   64 pairs [RN(1/c_k), RN(c_k^(1/3))] at c_k = 1 + (2k + 1)/128;
   CBRT_ROTATIONS: exact 0, 1/2, 1 and nearest binary64 word to sqrt(3)/2.
2. CBRT_POLYNOMIAL: degree-4 polynomial Q(r) approximating ((1 + r)^(1/3) - 1)/r
   on |r| <= (1/129)(1 + 3u), together with Dekker evaluation rounding, gives
   the direct estimate y = t^(1/3)(1 + d) with |d| < 2^-50.1.
3. Real binary32 narrows y once (<= 0.5 + 2^-26 ULP); real binary64 refines y
   with one Newton step on the exact cubic residual y^3 - t and slope
   1/(3 RN(y^2)) (<= 0.5 + 2^-46 ULP).
4. CBRT_OCTANT (17 rows, degree 7 in h = t - k/16): outward-rounded ball
   certification via degree-14 Taylor differences certifies the relative error
   of the Estrin evaluation (Dekker, which upper-bounds Fma) and rounded
   t = RN(m/M) for Re((1 + it)^(1/3)) and Im((1 + it)^(1/3)) across [0, 1],
   including exact relative accuracy as t -> 0 on row 0.
5. Complex binary32: initial octant root W0 is within 2^-46.8 relative per
   component, so single narrowing gives <= 0.5 + 2^-22 binary32 ULP (subnormal
   components included).
6. Complex binary64: one complex Newton step on the exact cubic residual
   W0^3 - (a' + i B') with S0 = conj(W0^2) / (3 |W0|^4) gives relative error
   below 2^-91.5 (<= 0.5 + 2^-38 ULP) for both multipliers across all octants;
   the direct quotient for a > 0, |b| < 2^-450 a gives <= 0.5 + 2^-45 ULP
   (<= 0.75 + 2^-46 subnormal ULP).

Every quantity is a ball of python-flint `arb` / `acb`, which rounds outward.

Run: .venv/bin/python -I cbrt.py
"""

import re
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 160
HERE = Path(__file__).parent
SOURCE = (HERE.parent / "tables" / "algebraic" / "cbrt.rs").read_text(encoding="utf-8")
U = arb(2) ** -53
OCTANT_N = 16
OCTANT_SUBS = 256
TAYLOR_DEG = 14


def words(name: str) -> list[int]:
    """The 64-bit words of the constant `name`, in order."""
    body = re.search(rf"(?:const|static) {name}\b[^=]*=(.*?);\n", SOURCE, re.S)
    assert body is not None, name
    return [int(word.replace("_", ""), 16) for word in re.findall(r"0x([0-9a-f_]+)", body.group(1))]


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    if (word & 0x7FFF_FFFF_FFFF_FFFF) == 0:
        return arb(0)
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / arb(2).log()).str(6, radius=False)


def binom_third(n: int) -> arb:
    result = arb(1)
    for j in range(n):
        result *= (arb(1) / 3 - j) / (j + 1)
    return result


def eval_poly(coeffs: list[arb], x: arb) -> arb:
    total = arb(0)
    for coefficient in reversed(coeffs):
        total = total * x + coefficient
    return total


def eval_dpoly(coeffs: list[arb], x: arb) -> arb:
    total = arb(0)
    for degree in range(len(coeffs) - 1, 0, -1):
        total = total * x + coeffs[degree] * degree
    return total


def certify_octant_table() -> tuple[arb, arb, arb]:
    """Certify CBRT_ROTATIONS and CBRT_OCTANT across all 17 intervals.
    Returns (rel_u, rel_v, norm_uv) including Dekker Estrin rounding and
    t = RN(m/M) error."""
    rotations = words("CBRT_ROTATIONS")
    assert len(rotations) == 8
    half_root_three = arb(3).sqrt() / 2
    expected = [
        arb(1), arb(0),
        half_root_three, arb("0.5"),
        arb("0.5"), half_root_three,
        half_root_three, arb("0.5"),
    ]
    for word, exact in zip(rotations, expected):
        if exact == 0:
            assert word == 0
        else:
            assert abs(value(word) - exact) <= arb(2) ** (((word >> 52) & 0x7FF) - 1076)
    print("CBRT_ROTATIONS: nearest words")

    oct_words = words("CBRT_OCTANT")
    assert len(oct_words) == (OCTANT_N + 1) * 16
    rows = [
        ([value(oct_words[16 * k + 2 * j]) for j in range(8)],
         [value(oct_words[16 * k + 2 * j + 1]) for j in range(8)])
        for k in range(OCTANT_N + 1)
    ]

    h = arb(1) / (2 * OCTANT_N)
    worst_u_rel = arb(0)
    worst_v_rel = arb(0)
    worst_norm = arb(0)

    for k in range(OCTANT_N + 1):
        tk = arb(k) / OCTANT_N
        uc, vc = rows[k]
        z0 = acb(1, tk) ** (arb(1) / 3)
        inv_z = acb(0, 1) / acb(1, tk)
        ex_u: list[arb] = []
        ex_v: list[arb] = []
        power_inv = acb(1)
        for n in range(TAYLOR_DEG + 1):
            term = z0 * binom_third(n) * power_inv
            ex_u.append(term.real)
            ex_v.append(term.imag)
            power_inv *= inv_z
        du = [uc[n] - ex_u[n] for n in range(8)] + [-ex_u[n] for n in range(8, TAYLOR_DEG + 1)]
        dv = [vc[n] - ex_v[n] for n in range(8)] + [-ex_v[n] for n in range(8, TAYLOR_DEG + 1)]
        w_mag = h / (1 + tk * tk).sqrt()
        tail = abs(z0) * abs(binom_third(TAYLOR_DEG + 1)) * w_mag ** (TAYLOR_DEG + 1) / (1 - w_mag)

        if k == 0:
            assert uc[0] == 1 and all(uc[j] == 0 for j in (1, 3, 5, 7))
            assert all(vc[j] == 0 for j in (0, 2, 4, 6))
            eu_max = arb(0)
            for i in range(OCTANT_SUBS):
                a, b = h * i / OCTANT_SUBS, h * (i + 1) / OCTANT_SUBS
                mid, rad, box = (a + b) / 2, (b - a) / 2, a.union(b)
                eu_max = max(eu_max, upper(abs(eval_poly(du, mid)) + abs(eval_dpoly(du, box)) * rad + tail))
            # Odd series for v(t)/t on [0, h]: factor out t so relative bound holds as t -> 0.
            dv_odd = [dv[2 * m + 1] for m in range((TAYLOR_DEG + 1) // 2)]
            tail_v = abs(binom_third(TAYLOR_DEG + 1)) * h**TAYLOR_DEG / (1 - h * h)
            vmin = arb(1) / 3 - abs(binom_third(3)) * h * h
            ev_rel_max = arb(0)
            for i in range(OCTANT_SUBS):
                a, b = h * h * i / OCTANT_SUBS, h * h * (i + 1) / OCTANT_SUBS
                mid, rad, box = (a + b) / 2, (b - a) / 2, a.union(b)
                ev_rel_max = max(
                    ev_rel_max,
                    upper((abs(eval_poly(dv_odd, mid)) + abs(eval_dpoly(dv_odd, box)) * rad + tail_v) / vmin),
                )
            sum_u0 = sum(abs(uc[j]) * h**j for j in range(2, 8))
            rnd_u0 = upper(U * (1 + 2 * sum_u0) + arb("8.01") * U * sum_u0)
            sum_v0 = sum(abs(vc[2 * m + 1]) * h ** (2 * m) for m in range(4))
            rnd_v0 = upper(arb("9.01") * U * sum_v0 / vmin)
            rel_u = upper(eu_max + rnd_u0 + arb("0.16") * h * U)
            rel_v = upper(ev_rel_max + rnd_v0 + arb("1.01") * U)
            norm_k = upper((rel_u**2 + (rel_v * h / 3) ** 2).sqrt())
        else:
            t_start, t_end = tk - h, min(arb(1), tk + h)
            z_start = acb(1, t_start) ** (arb(1) / 3)
            u_min, v_min, z_min = z_start.real, z_start.imag, abs(z_start)
            eu_max = arb(0)
            ev_max = arb(0)
            for i in range(OCTANT_SUBS):
                a = (t_start - tk) + (t_end - t_start) * i / OCTANT_SUBS
                b = (t_start - tk) + (t_end - t_start) * (i + 1) / OCTANT_SUBS
                mid, rad, box = (a + b) / 2, (b - a) / 2, a.union(b)
                eu_max = max(eu_max, upper(abs(eval_poly(du, mid)) + abs(eval_dpoly(du, box)) * rad + tail))
                ev_max = max(ev_max, upper(abs(eval_poly(dv, mid)) + abs(eval_dpoly(dv, box)) * rad + tail))
            # Estrin Dekker rounding counts per monomial (c0: 3, c1: 4, c2: 4, c3: 5, c4..c7: <= 8).
            rnd_u = upper(U * (
                arb("3.01") * abs(uc[0]) + arb("4.01") * abs(uc[1]) * h
                + arb("4.01") * abs(uc[2]) * h**2 + arb("5.01") * abs(uc[3]) * h**3
                + arb("8.02") * sum(abs(uc[j]) * h**j for j in range(4, 8))
            ))
            rnd_v = upper(U * (
                arb("3.01") * abs(vc[0]) + arb("4.01") * abs(vc[1]) * h
                + arb("4.01") * abs(vc[2]) * h**2 + arb("5.01") * abs(vc[3]) * h**3
                + arb("8.02") * sum(abs(vc[j]) * h**j for j in range(4, 8))
            ))
            abs_u = upper(eu_max + rnd_u + arb("0.16") * t_end * U)
            abs_v = upper(ev_max + rnd_v + (arb(1) / 3) * t_end * U)
            rel_u = upper(abs_u / u_min)
            rel_v = upper(abs_v / v_min)
            norm_k = upper((abs_u**2 + abs_v**2).sqrt() / z_min)

        worst_u_rel = max(worst_u_rel, rel_u)
        worst_v_rel = max(worst_v_rel, rel_v)
        worst_norm = max(worst_norm, norm_k)

    assert worst_u_rel < arb(2) ** arb("-50.6")
    assert worst_v_rel < arb(2) ** arb("-47.0")
    assert worst_norm < arb(2) ** arb("-50.6")
    print(f"CBRT_OCTANT: rel_u <= 2^{log2(worst_u_rel)}, rel_v <= 2^{log2(worst_v_rel)}, "
          f"norm <= 2^{log2(worst_norm)}")
    return worst_u_rel, worst_v_rel, worst_norm


def complex_roots(rel_u: arb, rel_v: arb, norm_uv: arb, d_cbrt: arb, real_root_err: arb) -> None:
    """Certify binary32 and binary64 complex cube root bounds across all octants."""
    sin_pi_12 = (arb.pi() / 12).sin()

    # Initial octant root W0 = [c * big_cbrt, s * big_cbrt] * [u, +/-v]:
    # Octant 0 (c = 1, s = 0 exact, no cancellation):
    e_u0_oct0 = upper((1 + d_cbrt) * (1 + rel_u) * (1 + U) - 1)
    e_v0_oct0 = upper((1 + d_cbrt) * (1 + rel_v) * (1 + U) - 1)
    # Octants 1..3 componentwise (max cancellation (1/2)u - (sqrt(3)/2)v at t = 1: weights 1.867, 0.867):
    e_oct123_core = upper(arb("1.867") * rel_u + arb("0.867") * rel_v + arb("9.25") * U)
    e_oct123_comp = upper((1 + d_cbrt) * (1 + e_oct123_core) - 1)
    # Binary32 complex root narrows W0 once:
    f32_worst = max(e_u0_oct0, e_v0_oct0, e_oct123_comp)
    f32_excess = upper(f32_worst * 2**24)
    assert f32_excess < arb(2) ** -22, log2(f32_excess)
    print(f"binary32 complex: delta <= 2^{log2(f32_worst)}, "
          f"bound 0.5 + 2^{log2(f32_excess)} < 0.5 + 2^-22")

    # Binary64 complex root: exact cubic residual R = W0^3 - (a' + i B') and
    # slope S0 = ((u0^2 - v0^2) - 2i u0 v0) / (3 (u0^2 + v0^2)^2).
    e_inv_slope = arb("7.04") * U
    e_slope_norm = upper((1 + e_inv_slope) * (1 + arb("3.5") * U) - 1)
    e_sr3_oct0 = upper((1 + e_inv_slope) * (1 + arb("3.2") * U) - 1)
    e_si3_oct0 = upper((1 + e_inv_slope) * (1 + arb("2.01") * U) - 1)

    # Octants 1..3 (normwise; cos(phi) >= 1/2, sin(phi) >= sin(pi/12)):
    e_cs_cbrt = upper((1 + d_cbrt) * (1 + U) ** 2 - 1)
    d_w = upper((1 + e_cs_cbrt) * (1 + norm_uv) * (1 + arb("2.85") * U) - 1)
    r_bound = upper((3 + 3 * d_w + d_w * d_w) * d_w)
    err_res_comp = upper(76 * U * U + arb("7.1") * U * r_bound + arb(2) ** -1014)
    err_res_norm = upper(arb(2).sqrt() * err_res_comp)
    e_newton = upper(d_w**2 * (3 + d_w) / (3 * (1 - d_w) ** 2))
    e_slope_term = upper(r_bound * e_slope_norm / (3 * (1 - d_w) ** 2))
    e_res_term = upper(err_res_norm * (1 + e_slope_norm) / 3)
    e_mul_delta = upper(arb("2.85") * U * (r_bound + err_res_norm) * (1 + e_slope_norm) / 3)
    e_w1_oct123 = upper(e_newton + e_slope_term + e_res_term + e_mul_delta)
    e_u1_oct123 = upper(e_w1_oct123 / arb("0.5"))
    e_v1_oct123 = upper(e_w1_oct123 / sin_pi_12)

    # Octant 0 (componentwise, preserving relative error as b/a -> 0):
    dm = max(e_u0_oct0, e_v0_oct0)
    e_newt_u0 = upper(arb("1.3") * dm**2)
    e_newt_v0 = upper(arb("3.2") * dm**2)
    rr_rel = upper(arb("4.5") * dm)
    ri_rel = upper(arb("3.2") * dm)
    err_rr_rel = upper(arb("2.1") * rr_rel * U + 50 * U * U)
    err_ri_rel = upper(arb("2.1") * ri_rel * U + 20 * U * U)
    e_slope_u0 = upper(rr_rel / 3 * e_sr3_oct0 + ri_rel * arb("0.15") * e_si3_oct0)
    e_slope_v0 = upper(rr_rel * (arb(2) / 3) * e_si3_oct0 + ri_rel * e_sr3_oct0)
    e_res_u0 = upper(err_rr_rel / 3 + err_ri_rel * arb("0.15"))
    e_res_v0 = upper(err_rr_rel * (arb(2) / 3) + err_ri_rel)
    e_mul_u0 = upper(arb("2.02") * U * (rr_rel / 3 + ri_rel * arb("0.15")))
    e_mul_v0 = upper(arb("2.02") * U * (rr_rel * (arb(2) / 3) + ri_rel))
    e_u1_oct0 = upper(e_newt_u0 + e_slope_u0 + e_res_u0 + e_mul_u0)
    e_v1_oct0 = upper(e_newt_v0 + e_slope_v0 + e_res_v0 + e_mul_v0)

    # Add 2^-450 truncation for extreme_complex when |real| < 2^-450 or (re < 0, |imag| < 2^-450).
    f64_worst = max(e_u1_oct123, e_v1_oct123, e_u1_oct0, e_v1_oct0) + arb(2) ** -448
    f64_excess = upper(f64_worst / U)
    assert f64_excess < arb(2) ** -38, log2(f64_excess)
    print(f"binary64 complex: delta <= 2^{log2(f64_worst)}, "
          f"bound 0.5 + 2^{log2(f64_excess)} < 0.5 + 2^-38 "
          f"(oct123: u<=2^{log2(e_u1_oct123)}, v<=2^{log2(e_v1_oct123)}; "
          f"oct0: u<=2^{log2(e_u1_oct0)}, v<=2^{log2(e_v1_oct0)})")

    # Direct quotient y*rho/(3*a) for a > 0, |b| < 2^-450 a (and subnormal rounding):
    quotient = upper(56 * U * U + real_root_err + arb(2) ** -900) / U
    assert quotient < arb(2) ** -45
    assert quotient / 2 < arb(2) ** -46
    print(f"quotient: bound 0.5 + 2^{log2(quotient)} < 0.5 + 2^-45, "
          f"subnormal 0.75 + 2^{log2(quotient / 2)} < 0.75 + 2^-46")


def certify_real_table() -> tuple[arb, arb]:
    """Certify CBRT_SCALES, CBRT_TABLE, CBRT_POLYNOMIAL, and the real f32/f64
    cube root error bounds. Returns (d_cbrt, real_f64_pre_round_err)."""
    third = arb(1) / 3
    scales = words("CBRT_SCALES")
    assert len(scales) == 3
    for word, exact in zip(scales, [arb(2) ** (residue * third) for residue in range(3)]):
        assert abs(value(word) - exact) <= arb(2) ** (((word >> 52) & 0x7FF) - 1076)
    print("CBRT_SCALES: nearest words")

    table_words = words("CBRT_TABLE")
    assert len(table_words) == 128
    for k in range(64):
        ck = 1 + arb(2 * k + 1) / 128
        w_inv, w_cbrt = table_words[2 * k], table_words[2 * k + 1]
        assert abs(value(w_inv) - 1 / ck) <= arb(2) ** (((w_inv >> 52) & 0x7FF) - 1076)
        assert abs(value(w_cbrt) - ck**third) <= arb(2) ** (((w_cbrt >> 52) & 0x7FF) - 1076)
    print("CBRT_TABLE: 64 nearest [c_k^-1, c_k^(1/3)] pairs")

    q = [value(word) for word in words("CBRT_POLYNOMIAL")]
    assert len(q) == 5
    h = arb(1) / 129
    h_box = upper(h * (1 + 3 * U))

    # Exact Taylor difference (1 + r Q(r)) - (1 + r)^(1/3) = sum_{n=1}^{12} delta_n r^n - tail:
    deg_t = 12
    delta = [arb(0)] + [
        (q[n - 1] if n <= 5 else arb(0)) - binom_third(n)
        for n in range(1, deg_t + 1)
    ]
    tail = abs(binom_third(deg_t + 1)) * h_box ** (deg_t + 1) / (1 - h_box)
    min_val = (1 - h_box) ** third

    poly_worst = arb(0)
    for piece in range(256):
        low = -h_box + 2 * h_box * piece / 256
        high = -h_box + 2 * h_box * (piece + 1) / 256
        mid, rad, box = (low + high) / 2, (high - low) / 2, low.union(high)
        enclosure = abs(eval_poly(delta, mid)) + abs(eval_dpoly(delta, box)) * rad + tail
        poly_worst = max(poly_worst, upper(enclosure / min_val))
    assert poly_worst < arb(2) ** arb("-51.4"), log2(poly_worst)
    print(f"CBRT_POLYNOMIAL: |(1 + r Q(r))/(1 + r)^(1/3) - 1| <= 2^{log2(poly_worst)}")

    # Direct estimate y = mul_add(base * r_hat, q_hat, base) under Dekker:
    # base = RN(c_cbrt * residue_scale): relative error <= (1 + u)^3 - 1
    e_base = upper((1 + U) ** 3 - 1)
    # r_hat = RN((M - c_k) * c_inv): |r_hat - r*| <= (2u + u^2) |r*|,
    # propagating through (1 + r)^(1/3) with relative sensitivity <= h / (3 (1 - h)).
    e_r_prop = upper(((1 + U) ** 2 - 1) * h / (3 * (1 - h)))
    # Dekker evaluation of Q(r_hat) = ((q4*s + (q3*r + q2))*s + (q1*r + q0)), s = RN(r^2):
    # Each term's worst rounding multiplicity in Dekker:
    # q0: 2, q1: 3, q2: 4, q3: 5, q4: 6 (including s = r^2(1 + e_s)).
    q_rnd = upper(U * (
        arb("2.01") * abs(q[0])
        + arb("3.01") * abs(q[1]) * h_box
        + arb("4.02") * abs(q[2]) * h_box**2
        + arb("5.02") * abs(q[3]) * h_box**3
        + arb("6.02") * abs(q[4]) * h_box**4
    ))
    q_max = upper(sum(abs(q[j]) * h_box**j for j in range(5)))
    # sr = RN(base * r_hat), prod = RN(sr * q_hat), y = RN(base + prod):
    e_prod = upper((q_rnd + arb("2.01") * U * q_max) * h_box / (1 - h_box) ** third)
    d_cbrt = upper((1 + e_base) * (1 + e_r_prop) * (1 + poly_worst + e_prod) * (1 + U) - 1)
    assert d_cbrt < arb(2) ** arb("-50.15"), log2(d_cbrt)
    f32_excess = upper(d_cbrt * 2**24)
    assert f32_excess < arb(2) ** -26, log2(f32_excess)
    print(f"real estimate y: |d| <= 2^{log2(d_cbrt)}; "
          f"binary32 bound 0.5 + 2^{log2(f32_excess)} < 0.5 + 2^-26")

    # Binary64 Newton step: exact cubic residual R = y^3 - t, slope g = RN(1 / RN(3 * RN(y^2))).
    r_rel = upper((1 + d_cbrt) ** 3 - 1)
    err_r = upper(2 * U * r_rel + arb("2.03") * U * U)
    eta = upper(1 / (1 - U) ** 3 - 1)
    d_newton = upper((d_cbrt**2 + (arb(2) / 3) * d_cbrt**3) / (1 - d_cbrt) ** 2)
    step_mag = upper(r_rel / (3 * (1 - d_cbrt) ** 2))
    err_slope = upper(eta * step_mag)
    err_res = upper(err_r * (1 + eta) / (3 * (1 - d_cbrt) ** 2))
    err_dekker_mul = upper(U * (1 + eta) * (step_mag + err_r / (3 * (1 - d_cbrt) ** 2)))
    real_f64_err = upper(d_newton + err_slope + err_res + err_dekker_mul)
    f64_excess = upper(real_f64_err / U)
    assert f64_excess < arb(2) ** -46, log2(f64_excess)
    print(f"binary64 real: pre-round <= 2^{log2(real_f64_err)}, "
          f"bound 0.5 + 2^{log2(f64_excess)} < 0.5 + 2^-46")
    return d_cbrt, real_f64_err


def main() -> None:
    d_cbrt, real_root_err = certify_real_table()
    rel_u, rel_v, norm_uv = certify_octant_table()
    complex_roots(rel_u, rel_v, norm_uv, d_cbrt, real_root_err)


if __name__ == "__main__":
    main()
