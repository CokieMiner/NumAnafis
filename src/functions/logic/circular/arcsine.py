"""Certify the split-regime Chebyshev tables and error sums of `arcsine.rs`
(`arcsine.md`).

The words are read from `tables/circular/arcsine.rs` and `tables/constants.rs`.

1. PI, HALF_PI: nearest double words of pi and pi/2.
2. ARCSINE_LOW (65 uniform degree-7 Chebyshev rows on [0, 1/2], c_k = k/128,
   |h| <= 1/256) and ARCSINE_HIGH (128 degree-8 Chebyshev rows on [1/2, 31/32),
   32 per binade of 1 - z): outward-rounded ball certification via `arb_poly`
   Taylor shift against exact Taylor coefficients of arcsin(c + h), for both
   double-word (`binary64`) and single-word (`binary32`) evaluation.
3. Half-angle double words: bounds on y_l and |y + y_l - y*| for
   sqrt((1 - |x|)/2) (`asin`, `acos`, |x| >= 31/32) and sqrt((|x| - 1)/(2|x|))
   (`acsc`, `asec`, 1 < |x| < 529/512).
4. Q-model error propagation for both multipliers (`Fma` and `Dekker`) certifies:
   - binary64: <= 0.5 + 2^-10 ULP for asin, acos, acsc, asec;
   - binary32: <= 0.5 + 2^-29 ULP for asin, acos, acsc, asec.

Every quantity is a ball of python-flint `arb`, which rounds outward.

Run: .venv/bin/python -I arcsine.py
"""

import re
from pathlib import Path

from flint import arb, arb_poly, ctx

ctx.prec = 250
U = arb(2) ** -53
LN2 = arb(2).log()
PI = arb.pi()
SOURCE = (
    (Path(__file__).parent.parent / "tables" / "circular" / "arcsine.rs").read_text(encoding="utf-8")
    + (Path(__file__).parent.parent / "tables" / "constants.rs").read_text(encoding="utf-8")
)
EXACT_TERMS = 45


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
    if (a.m == 0 and a.e == 0) or (b.m == 0 and b.e == 0):
        return c
    if c.m == 0 and c.e == 0:
        return mul(a, b)
    error = a.e * b.m + a.m * b.e + a.e * b.e + c.e
    if dekker:
        error += U * (a.m + a.e) * (b.m + b.e)
    return rounded(a.m * b.m + c.m, error)


def constants() -> tuple[arb, arb, arb, arb]:
    """(pi_err, half_pi_err, pi_low_mag, half_pi_low_mag)."""
    pi_w = words("PI")
    hp_w = words("HALF_PI")
    out = []
    for pair, exact in ((pi_w, PI), (hp_w, PI / 2)):
        nearest(pair[0], exact)
        nearest(pair[1], exact - value(pair[0]))
        out.append((upper(value(pair[0]) + value(pair[1]) - exact), upper(value(pair[1]))))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def taylor_asin(c: arb, count: int) -> list[arb]:
    """Taylor coefficients of arcsin(c + h) around c."""
    a, b, cc = 1 - c * c, -2 * c, arb(-1)
    d = [a.rsqrt()]
    previous = arb(0)
    for n in range(count):
        following = -((2 * n + 1) * b * d[n] + 2 * n * cc * previous) / (2 * a * (n + 1))
        previous = d[n]
        d.append(following)
    return [c.asin()] + [d[k - 1] / k for k in range(1, count + 1)]


def certify_table(name: str, deg: int, specs: list[tuple[bool, arb, arb, arb, arb]]) -> list[dict]:
    """Certify a Chebyshev table (ARCSINE_LOW or ARCSINE_HIGH)."""
    stride = deg + 3
    raw = words(name)
    assert len(raw) == stride * len(specs)
    rows = []
    worst_dw = arb(0)
    worst_sw = arb(0)
    for idx, (is_zero, c, lo, hi, eta) in enumerate(specs):
        w = raw[stride * idx : stride * (idx + 1)]
        a0 = (value(w[0]), value(w[1]))
        b1 = (value(w[2]), value(w[3]))
        rest = [value(x) for x in w[4:stride]]
        t_ex = taylor_asin(c, EXACT_TERMS)
        ratio = eta / (1 - c)
        tail = PI / 2 * ratio ** (EXACT_TERMS + 1) / (1 - ratio)
        least_sin = eta if is_zero else (c + lo).asin()
        if is_zero:
            assert w[0] == 0 and w[1] == 0 and w[2] == 0x3FF0_0000_0000_0000 and w[3] == 0
            assert w[4] == 0 and w[6] == 0 and w[8] == 0
            u_max = eta * eta
            udiff = arb_poly(
                [arb(0)]
                + [rest[2 * m + 1] - t_ex[2 * m + 3] for m in range(3)]
                + [-t_ex[2 * m + 3] for m in range(3, 18)]
            )
            sh = udiff(arb_poly([u_max / 2, arb(1)]))
            tr_dw = upper((sum(abs(sh[j]) * (u_max / 2) ** j for j in range(len(sh))) + tail / eta) * eta)
            tr_sw = tr_dw
        else:
            q_dw = [a0[0] + a0[1], b1[0] + b1[1]] + rest
            q_sw = [a0[0] + a0[1], b1[0]] + rest
            diff_dw = arb_poly([q_dw[j] - t_ex[j] for j in range(deg + 1)] + [-t_ex[j] for j in range(deg + 1, EXACT_TERMS + 1)])
            diff_sw = arb_poly([q_sw[j] - t_ex[j] for j in range(deg + 1)] + [-t_ex[j] for j in range(deg + 1, EXACT_TERMS + 1)])
            tr_dw, tr_sw = arb(0), arb(0)
            for s in range(4):
                aa = lo + (hi - lo) * s / 4
                bb = lo + (hi - lo) * (s + 1) / 4
                mid, rad = (aa + bb) / 2, (bb - aa) / 2
                sh_dw = diff_dw(arb_poly([mid, arb(1)]))
                sh_sw = diff_sw(arb_poly([mid, arb(1)]))
                tr_dw = max(tr_dw, upper(sum(abs(sh_dw[j]) * rad**j for j in range(len(sh_dw))) + tail))
                tr_sw = max(tr_sw, upper(sum(abs(sh_sw[j]) * rad**j for j in range(len(sh_sw))) + tail))
        top = c + hi
        least_cos = top.acos()
        worst_dw = max(worst_dw, upper(tr_dw / least_sin), upper(tr_dw / least_cos))
        worst_sw = max(worst_sw, upper(tr_sw / least_sin), upper(tr_sw / least_cos))
        slope_rest_dw = (
            sum(m * abs(t_ex[m]) * eta ** (m - 1) for m in range(4, EXACT_TERMS + 1))
            + PI / 2 * (EXACT_TERMS + 1) * ratio**EXACT_TERMS / (1 - c) / (1 - ratio) ** 2
            + abs(b1[0] - t_ex[1])
            + 2 * abs(rest[0] - t_ex[2]) * eta
            + 3 * abs(rest[1] - t_ex[3]) * eta**2
        )
        slope_rest_sw = (
            sum(m * abs(t_ex[m]) * eta ** (m - 1) for m in range(2, EXACT_TERMS + 1))
            + PI / 2 * (EXACT_TERMS + 1) * ratio**EXACT_TERMS / (1 - c) / (1 - ratio) ** 2
            + abs(b1[0] - t_ex[1])
        )
        rows.append({
            "idx": idx, "is_zero": is_zero, "c": c, "lo": lo, "hi": hi, "eta": eta,
            "a0": a0, "b1": b1, "rest": rest, "tr_dw": tr_dw, "tr_sw": tr_sw, "deg": deg,
            "least_sin": least_sin, "least_cos": least_cos,
            "steepest": upper((1 - top * top).rsqrt()),
            "curvature": upper(top * (1 - top * top).rsqrt() ** 3),
            "slope_rest_dw": upper(slope_rest_dw),
            "slope_rest_sw": upper(slope_rest_sw),
        })
    print(f"{name:>12}: {len(specs):3d} rows (deg {deg}); dw trunc <= 2^{log2(worst_dw)}, sw trunc <= 2^{log2(worst_sw)}")
    return rows


def words_of_half_angle() -> tuple[tuple[arb, arb], tuple[arb, arb]]:
    """(relative, offset) with |y_l| <= relative * y and |y + y_l - y*| <= offset * y,
    for sqrt((1 - |x|)/2) (`asin`, `acos`, exact u) and sqrt((|x| - 1)/(2|x|))
    (`acsc`, `asec`, double-word u + u_l)."""
    u = U
    a = (2 * u + u * u) / (1 - u) ** 2
    second = a * a / 8 / (1 - a) ** (arb(3) / 2)
    simple = (upper(a / 2 * (1 + u)), upper(a / 2 * u + second))

    b = (arb("2.51") * u + u * u) / (1 - u) ** 2
    second_b = b * b / 8 / (1 - b) ** (arb(3) / 2)
    rel_b = b / 2 * (1 + arb("3.02") * u)
    off_b = (arb("1.01") * u * u / (1 - u) ** 2 + u * b) / 2 + b / 2 * (arb("2.02") * u) + second_b
    return simple, (upper(rel_b), upper(off_b))


def eval_row64(
    r: dict,
    zl_m: arb,
    zl_e: arb,
    hp_lo_m: arb,
    hp_err: arb,
    dekker: bool,
) -> tuple[arb, arb, arb]:
    """(sin_err, sin_low_m, cos_err) for eval_low_direct / eval_high_direct (binary64)."""
    eta = r["eta"]
    h = Q(eta)
    a0h, a0l = r["a0"]
    b1h, b1l = r["b1"]
    rest = [Q(v) for v in r["rest"]]
    h2 = mul(h, h)
    h4 = mul(h2, h2)
    if r["deg"] == 7:
        b2, b3, b4, b5, b6, b7 = rest
        series = fma(
            h4,
            fma(h2, b7, fma(h, b6, b5, dekker), dekker),
            fma(h2, fma(h, b4, b3, dekker), fma(h, b2, Q(b1l), dekker), dekker),
            dekker,
        )
    else:
        b2, b3, b4, b5, b6, b7, b8 = rest
        lo4 = fma(h2, fma(h, b4, b3, dekker), fma(h, b2, Q(b1l), dekker), dekker)
        hi4 = fma(h2, fma(h, b8, b7, dekker), fma(h, b6, b5, dekker), dekker)
        series = fma(h4, hi4, lo4, dekker)

    zl_model = (
        zl_m * r["slope_rest_dw"] + zl_m**2 * r["curvature"] / 2 + zl_e * r["steepest"]
        if zl_m > 0
        else arb(0)
    )

    if r["is_zero"]:
        # a0_h = 0, a0_l = 0, b1_h = 1, b1_l = 0 -> prod = h exact, prod_err = 0.
        extra = Q(zl_m, zl_e) if zl_m > 0 else Q(0)
        sin_tail = fma(h, series, extra, dekker) if zl_m > 0 else mul(h, series)
        sin_err = upper(sin_tail.e + r["tr_dw"] + zl_model)
        # Cosine on row 0: anchor = half_pi, anchor_low = half_pi_low, Fast2Sum(half_pi, -s_prod) exact.
        cos_res = add(Q(U * (PI / 2 + eta)), Q(hp_lo_m))
        cos_tail = add(cos_res, sin_tail)
        cos_err = upper(cos_tail.e + hp_err + r["tr_dw"] + zl_model)
        return sin_err, upper(sin_tail.m + sin_tail.e), cos_err

    prod = upper(abs(b1h) * eta)
    if zl_m > 0:
        sl = fma(h, fma(Q(3 * abs(r["rest"][1])), h, Q(2 * abs(r["rest"][0])), dekker), Q(b1h), dekker)
        extra = fma(sl, Q(zl_m, zl_e), Q(U * prod), dekker)
    else:
        extra = Q(U * prod)

    # Sine: high = a0_h + prod (Fast2Sum exact), err = extra + (a0_l + g), low = h * series + err.
    high_sin = upper(abs(a0h) + prod)
    sin_err_q = add(extra, add(Q(a0l), Q(U * high_sin)))
    sin_tail = fma(h, series, sin_err_q, dekker)
    sin_err = upper(sin_tail.e + r["tr_dw"] + zl_model)

    # Cosine: anchor = half_pi - s_a0 (Fast2Sum exact), anchor_low = hp_lo + (g_a - s_a0l),
    # high = anchor - s_prod (Fast2Sum exact), tail = h * series + extra,
    # total low = (g_p + anchor_low) - tail * sign.
    anchor_max = upper(PI / 2 + abs(a0h))
    anchor_low = add(Q(hp_lo_m), add(Q(U * anchor_max), Q(a0l)))
    high_cos = upper(anchor_max + prod)
    tail_cos = fma(h, series, extra, dekker)
    cos_low = add(add(Q(U * high_cos), anchor_low), tail_cos)
    cos_err = upper(cos_low.e + hp_err + r["tr_dw"] + zl_model)
    return sin_err, upper(sin_tail.m + sin_tail.e), cos_err


def eval_row32(
    r: dict,
    zl_m: arb,
    zl_e: arb,
    hp_lo_m: arb,
    hp_err: arb,
    dekker: bool,
) -> tuple[arb, arb, arb]:
    """(sin_err, sin_low_m, cos_err) for eval_low_direct / eval_high_direct (NARROW=true, binary32)."""
    eta = r["eta"]
    h = Q(eta)
    a0h, a0l = r["a0"]
    b1h, _ = r["b1"]
    rest = [Q(v) for v in r["rest"]]
    h2 = mul(h, h)
    h4 = mul(h2, h2)
    if r["deg"] == 7:
        b2, b3, b4, b5, b6, b7 = rest
        rest_q = fma(
            h4,
            fma(h, b7, b6, dekker),
            fma(h2, fma(h, b5, b4, dekker), fma(h, b3, b2, dekker), dekker),
            dekker,
        )
    else:
        b2, b3, b4, b5, b6, b7, b8 = rest
        rest_q = fma(
            h4,
            fma(h2, b8, fma(h, b7, b6, dekker), dekker),
            fma(h2, fma(h, b5, b4, dekker), fma(h, b3, b2, dekker), dekker),
            dekker,
        )

    zl_model = (
        zl_m * r["slope_rest_sw"] + zl_m**2 * r["curvature"] / 2 + zl_e * r["steepest"]
        if zl_m > 0
        else arb(0)
    )

    if r["is_zero"]:
        # a0_h = 0, a0_l = 0, b1_h = 1 -> sin returns h + (h^2 * rest + z_low)
        base_s = Q(zl_m, zl_e) if zl_m > 0 else Q(0)
        # Note: h * 1 + (h^2 * rest + base) has 1 extra rounding of h when added to h^2*rest!
        # Wait: on row 0, a0_h = 0 so a0_h + tail = tail with 0 rounding of a0_h + tail!
        # Therefore sin's pre-final-add error is h^2 * rest + base error (h is exact in fma(h, 1, ...))!
        tail_s = fma(h2, rest_q, base_s, dekker)
        sin_err = upper(tail_s.e + r["tr_sw"] + zl_model)
        # Cosine on row 0: anchor = half_pi, anchor_low = hp_lo, tail = h + (h^2*rest + base_s),
        # returns half_pi + (hp_lo - tail).
        tail_c = fma(h, Q(1), tail_s, dekker)
        cos_low = add(Q(hp_lo_m), tail_c)
        cos_err = upper(cos_low.e + hp_err + r["tr_sw"] + zl_model)
        return sin_err, upper(tail_c.m + tail_c.e), cos_err

    # Non-zero row:
    base_s = fma(Q(b1h), Q(zl_m, zl_e), Q(a0l), dekker) if zl_m > 0 else Q(a0l)
    tail_s = fma(h, Q(b1h), fma(h2, rest_q, base_s, dekker), dekker)
    sin_err = upper(tail_s.e + r["tr_sw"] + zl_model)

    # Cosine: anchor = half_pi - s_a0 (Fast2Sum exact), anchor_low = hp_lo + (g_a - s_a0l),
    # base_c = b1_h * z_low (or 0), tail_c = h * b1_h + (h^2 * rest + base_c),
    # returns anchor + (anchor_low - tail_c * sign).
    anchor_max = upper(PI / 2 + abs(a0h))
    anchor_low = add(Q(hp_lo_m), add(Q(U * anchor_max), Q(a0l)))
    base_c = mul(Q(b1h), Q(zl_m, zl_e)) if zl_m > 0 else Q(0)
    tail_c = fma(h, Q(b1h), fma(h2, rest_q, base_c, dekker), dekker)
    cos_low = add(anchor_low, tail_c)
    cos_err = upper(cos_low.e + hp_err + r["tr_sw"] + zl_model)
    return sin_err, upper(tail_s.m + tail_s.e), cos_err


def main() -> None:
    pi_err, hp_err, pi_lo_m, hp_lo_m = constants()

    eta0 = arb(1) / 256
    low_specs = [
        (k == 0, arb(k) / 128, arb(0) if k == 0 else -eta0, arb(0) if k == 64 else eta0, eta0)
        for k in range(65)
    ]
    high_specs = [
        (
            False,
            1 - (arb(2) ** (b - 5)) * (1 + arb(2 * j + 1) / 64),
            -(arb(2) ** (b - 5)) / 64,
            (arb(2) ** (b - 5)) / 64,
            (arb(2) ** (b - 5)) / 64,
        )
        for b in range(4)
        for j in range(32)
    ]
    rows_low = certify_table("ARCSINE_LOW", 7, low_specs)
    rows_high = certify_table("ARCSINE_HIGH", 8, high_specs)
    all_rows = rows_low + rows_high

    half_angles = words_of_half_angle()
    for name, (relative, offset) in zip(("half angle", "arc"), half_angles):
        print(
            f"{name:>10}: |y_l| <= {(relative / U).str(8, radius=False)}u y, "
            f"|y + y_l - y*| <= {(offset / U / U).str(8, radius=False)}u^2 y"
        )

    claims64, claims32 = 10, 29
    half_limit = arb("0.13")

    for dekker in (False, True):
        label = "Dekker" if dekker else "Fma"

        # Binary64 direct + recip across all 193 rows:
        for name, rel_l, off_l in (
            ("asin, acos", arb(0), arb(0)),
            ("acsc, asec", arb("0.51") * U, arb("1.01") * U * U),
        ):
            delta = arb(0)
            for r in all_rows:
                top_z = r["c"] + r["hi"]
                sin_err, _, cos_err = eval_row64(r, rel_l * top_z, off_l * top_z, hp_lo_m, hp_err, dekker)
                delta = max(delta, upper(sin_err / r["least_sin"]), upper(cos_err / r["least_cos"]))
            excess = upper(delta / U)
            assert excess < arb(2) ** -claims64, (name, label, log2(excess))
            print(
                f"binary64 {name:>12} {label:>6}: delta <= {excess.str(5, radius=False)}u, "
                f"bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claims64}"
            )

        # Binary64 half-angle + arc (rows_low with c + lo <= 0.13):
        for name, (rel_l, off_l) in zip(("half angle", "arc"), half_angles):
            delta = arb(0)
            for r in rows_low:
                if r["c"] + r["lo"] > half_limit:
                    continue
                top_z = r["c"] + r["hi"]
                sin_err, low_m, _ = eval_row64(r, rel_l * top_z, off_l * top_z, hp_lo_m, hp_err, dekker)
                delta = max(delta, upper(sin_err / r["least_sin"]))
                min_asin = PI / 2 - 2 * top_z.asin()
                min_acos_neg = PI - 2 * top_z.asin()
                asin_e = add(Q(hp_lo_m), add(Q(U * PI / 2), Q(2 * low_m, 2 * sin_err))).e + hp_err
                acos_neg_e = add(Q(pi_lo_m), add(Q(U * PI), Q(2 * low_m, 2 * sin_err))).e + pi_err
                delta = max(delta, upper(asin_e / min_asin), upper(acos_neg_e / min_acos_neg))
            excess = upper(delta / U)
            assert excess < arb(2) ** -claims64, (name, label, log2(excess))
            print(
                f"binary64 {name:>12} {label:>6}: delta <= {excess.str(5, radius=False)}u, "
                f"bound 0.5 + 2^{log2(excess)} < 0.5 + 2^-{claims64}"
            )

        # Binary32 all paths:
        # On z < 1/32 (0.03125), binary32 uses the 5-term odd Taylor polynomial z + z^3*(1/6 + ... + 63/2816*z^8).
        # Truncation: (231/13312) * (1/32)^12 / (1 - 1/1024) <= 2^-65.8 relative to z.
        w32 = arb(0)
        z_small = arb(1) / 32
        u_small = z_small * z_small
        t_small_tr = upper(arb(231) / 13312 * u_small**6 / (1 - u_small))
        p_sm = fma(
            Q(u_small),
            fma(
                Q(u_small),
                fma(
                    Q(u_small),
                    fma(Q(u_small), Q(arb(63) / 2816), Q(arb(35) / 1152), dekker),
                    Q(arb(5) / 112),
                    dekker,
                ),
                Q(arb(3) / 40),
                dekker,
            ),
            Q(arb(1) / 6),
            dekker,
        )
        poly_sm = mul(mul(Q(z_small), Q(u_small)), p_sm)
        for rel_l, off_l in ((arb(0), arb(0)), (arb("0.51") * U, arb("1.01") * U * U)) + half_angles:
            if rel_l > 0:
                sl_sm = fma(Q("0.5"), Q(u_small), Q(1), dekker)
                sl_sm = Q(sl_sm.m, sl_sm.e + arb("0.5") * u_small**2)
                tail_sm = fma(sl_sm, Q(rel_l * z_small, off_l * z_small), poly_sm, dekker)
            else:
                tail_sm = poly_sm
            err_sm = upper(tail_sm.e + z_small * t_small_tr)
            w32 = max(w32, upper(err_sm / z_small))
            acos_sm = add(Q(hp_lo_m), add(Q(U * PI / 2), Q(tail_sm.m + tail_sm.e, err_sm))).e + hp_err
            w32 = max(w32, upper(acos_sm / z_small.acos()))
            asin_ha_sm = add(Q(hp_lo_m), add(Q(U * PI / 2), Q(2 * (tail_sm.m + tail_sm.e), 2 * err_sm))).e + hp_err
            w32 = max(w32, upper(asin_ha_sm / (PI / 2 - 2 * z_small.asin())))

        for rel_l, off_l in ((arb(0), arb(0)), (arb("0.51") * U, arb("1.01") * U * U)):
            for r in all_rows:
                if r["deg"] == 7 and r["idx"] < 4:
                    continue
                top_z = r["c"] + r["hi"]
                min_s = max(r["least_sin"], z_small.asin()) if (r["deg"] == 7 and r["idx"] == 4) else r["least_sin"]
                sin_err, _, cos_err = eval_row32(r, rel_l * top_z, off_l * top_z, hp_lo_m, hp_err, dekker)
                w32 = max(w32, upper(sin_err / min_s), upper(cos_err / r["least_cos"]))
        for rel_l, off_l in half_angles:
            for r in rows_low:
                if r["idx"] < 4 or r["c"] + r["lo"] > half_limit:
                    continue
                top_z = r["c"] + r["hi"]
                min_s = max(r["least_sin"], z_small.asin()) if r["idx"] == 4 else r["least_sin"]
                sin_err, low_m, _ = eval_row32(r, rel_l * top_z, off_l * top_z, hp_lo_m, hp_err, dekker)
                w32 = max(w32, upper(sin_err / min_s))
                min_asin = PI / 2 - 2 * top_z.asin()
                min_acos_neg = PI - 2 * top_z.asin()
                asin_e = add(Q(hp_lo_m), add(Q(U * PI / 2), Q(2 * low_m, 2 * sin_err))).e + hp_err
                acos_neg_e = add(Q(pi_lo_m), add(Q(U * PI), Q(2 * low_m, 2 * sin_err))).e + pi_err
                w32 = max(w32, upper(asin_e / min_asin), upper(acos_neg_e / min_acos_neg))

        narrow_ulp = upper((arb("0.5") + w32 / U) * arb(2) ** -29)
        assert narrow_ulp < arb(2) ** -claims32, (label, log2(narrow_ulp))
        print(
            f"binary32 {'all':>12} {label:>6}: pre-add <= {(w32 / U).str(5, radius=False)}u, "
            f"bound 0.5 + 2^{log2(narrow_ulp)} < 0.5 + 2^-{claims32}"
        )


if __name__ == "__main__":
    main()
