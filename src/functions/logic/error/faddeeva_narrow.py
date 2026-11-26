"""Certify the single-word series of `faddeeva_narrow.rs` and the bounds of
the binary32 complex error functions (`faddeeva_narrow.md`,
`complex_error.md`).

The tables are those of `faddeeva.py`, read through their high words. This
certificate reuses its ball model (`Val`, `Box`), the exact ranges and the
deviations of the rows and cells, the error of e^(-z^2), the P2 band and the
rows of D with another row evaluator, and the far remainder.

1. The rows of F and D to degree 21 (`row_single`), on the boxes of
   `faddeeva.py`: four-term real blocks in t, t^2, t^3, joined by t^4, t^8,
   and t^16.
2. The cells to degree 20 (`cell_single`) by Estrin's scheme.
3. The far series (`far_single`): N = 16 below |z| = 16 and N = 10 from it,
   over boxes of (p, q) with the computed p and q within 4.01u of x/|z|^2 and
   y/|z|^2, and the remainder of `faddeeva.md` for those N.
4. The P2 band, the rows of D, and the compositions of `complex_error.md`
   with these errors.

Every certified quantity is a ball of python-flint `arb` or `acb`, which
rounds outward.

Run: .venv/bin/python -I faddeeva_narrow.py [--fast]   (--fast: Fma only)
"""

import importlib.util
import sys
from pathlib import Path

from flint import acb, arb

HERE = Path(__file__).parent
_SPEC = importlib.util.spec_from_file_location("faddeeva", HERE / "faddeeva.py")
F = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(F)
E, U, PI = F.E, F.U, F.PI
Val, Box, ZERO, constant = F.Val, F.Box, F.ZERO, F.constant
upper, lower, log2 = F.upper, F.lower, F.log2
ROW_DEGREE = 21
CELL_DEGREE = 20
FAR_RANGES = ((8, 16), (16, 10))
# The computed p = RN(x RN(1/RN(x^2 + RN(y^2)))) is within
# (1 + u)^2/(1 - 2u - u^2) - 1 < 4.01u of x/|z|^2, and likewise q.
QUOTIENT = arb("4.01") * U


def row_single_error(box: Box, t, a: list) -> tuple[Val, Val]:
    """`row_single` over the box for the real coefficients a_0 .. a_21."""
    second = F.square(box, t)
    third = F.cmul_val(box, t, second)
    fourth = F.square(box, second)
    eighth = F.square(box, fourth)
    sixteenth = F.square(box, eighth)
    blocks = [F.real_block4_val(box, a[k:k + 4], t, second, third) for k in (0, 4, 8, 12, 16)]
    last = (box.fma(a[21], t[0], a[20]), box.rnd(box.mul(a[21], t[1])))
    first = F.cmul_add_val(box, fourth, blocks[1], blocks[0])
    middle = F.cmul_add_val(box, fourth, blocks[3], blocks[2])
    high = F.cmul_add_val(box, fourth, last, blocks[4])
    return F.cmul_add_val(box, sixteenth, high, F.cmul_add_val(box, eighth, middle, first))


def narrow_row_boxes(kind: str, j: int, dekker: bool, u_range, v_range, count: int, sign: int):
    """`row_boxes` of `faddeeva.py` for `row_single`: yields (u, v, re,
    re_error, im, im_error) in the units of the result (the real part divided
    by u for the odd row of D at 0, the imaginary part divided by v)."""
    name = "ROWS" if kind == "F" else "DAWSON"
    heads, tails = F.TABLE[f"FADDEEVA_{name}_HEAD"][j], F.TABLE[f"FADDEEVA_{name}_TAIL"][j]
    series = F.series_of(kind, j)
    c = arb(j) / 2
    bound = F.bound_f(c) if kind == "F" else F.bound_d(c)
    value = E.value
    words = [value(high) for high, _ in heads] + [value(word) for word in tails[:ROW_DEGREE + 1 - F.HEAD]]
    words += [arb(0)] * (F.DEGREE + 1 - len(words))
    coefficients = [constant(word) for word in words[:ROW_DEGREE + 1]]
    odd = kind == "D" and j == 0
    for u in F.pieces(*u_range, count):
        for v in F.pieces(*v_range, count):
            box = Box(u, v, dekker)
            t = (Val((1, 0), 1) if odd else Val((0, 0), u), Val((0, 1), sign))
            exact_re, exact_im = F.centered(series, bound, u, v, sign, (odd, True))
            re, im = row_single_error(box, t, coefficients)
            assert re.f == ((1, 0) if odd else (0, 0)) and im.f == (0, 1), (kind, j, re.f, im.f)
            e_re, e_im = F.deviations(box, t, series, words, bound)
            yield u, v, exact_re, upper(re.e + e_re), exact_im, upper(im.e + e_im)


def cell_single_error(box: Box, t, a: list) -> tuple[Val, Val]:
    """`cell_single` over the box for the complex coefficients a_0 .. a_20."""
    second = F.square(box, t)
    fourth = F.square(box, second)
    eighth = F.square(box, fourth)
    sixteenth = F.square(box, eighth)

    def block(k: int):
        return F.cmul_add_val(box, second, F.cmul_add_val(box, t, a[k + 3], a[k + 2]),
                              F.cmul_add_val(box, t, a[k + 1], a[k]))

    first = F.cmul_add_val(box, fourth, block(4), block(0))
    middle = F.cmul_add_val(box, fourth, block(12), block(8))
    high = F.cmul_add_val(box, fourth, a[20], block(16))
    return F.cmul_add_val(box, sixteenth, high, F.cmul_add_val(box, eighth, middle, first))


def cells_narrow(dekker: bool) -> list[tuple[arb, arb]]:
    """The relative errors of both components of `cell_single` on each cell."""
    value = E.value
    out = []
    for (n, m), heads, tails in zip(F.cells(), F.TABLE["FADDEEVA_CELLS_HEAD"], F.TABLE["FADDEEVA_CELLS_TAIL"]):
        series = F.series_of("C", (n, m))
        pairs = [(value(high), value(imaginary)) for high, _, imaginary, _ in heads] + \
            [(value(re), value(im)) for re, im in tails[:CELL_DEGREE + 1 - F.HEAD]]
        coefficients = [(constant(re), constant(im)) for re, im in pairs]
        words = [acb(re, im) for re, im in pairs] + [acb(0)] * (F.DEGREE + 1 - len(pairs))
        worst_re, worst_im = arb(0), arb(0)
        for u in F.pieces(arb(-1) / 2, arb(1) / 2, 16):
            for v in F.pieces(arb(-1) / 2, arb(1) / 2, 16):
                box = Box(u, v, dekker)
                t = (Val((0, 0), u), Val((0, 0), v))
                re, im = cell_single_error(box, t, coefficients)
                e_re, e_im = F.deviations(box, t, series, words, F.bound_w(m))
                least_re, least_im = lower(abs(re.x)) - e_re, lower(abs(im.x)) - e_im
                assert least_re > 0 and least_im > 0, ((n, m), u, v)
                worst_re = max(worst_re, upper((re.e + e_re) / least_re))
                worst_im = max(worst_im, upper((im.e + e_im) / least_im))
        out.append((worst_re, worst_im))
    return out


def far_narrow(dekker: bool) -> tuple[arb, arb]:
    """`far_single` over boxes of (p, q), |p + iq| <= 1/R for each range:
    the relative errors of R/q and J/p, with the double_product by the
    double word of 1/sqrt(pi) (2u + 3u^2)."""
    words = [constant(E.value(word)) for word in F.TABLE["FADDEEVA_ASYMPTOTIC"]]
    worst_re, worst_im = arb(0), arb(0)
    for radius, n_terms in FAR_RANGES:
        limit = arb(1) / radius
        for p_piece in F.pieces(0, limit, 8):
            for q_piece in F.pieces(0, limit, 8):
                if lower(p_piece * p_piece + q_piece * q_piece) > limit * limit:
                    continue
                box = Box(p_piece, q_piece, dekker)
                p, q = Val((1, 0), 1, QUOTIENT), Val((0, 1), 1, QUOTIENT)
                first, second = box.rnd(box.mul(p, p)), box.rnd(box.mul(q, q))
                cross = box.rnd(box.mul(p, q))
                v = (box.rnd(box.add(first, second, -1)), Val(cross.f, -2 * cross.x, 2 * cross.e))
                square = F.square(box, v)
                cube = F.cmul_val(box, v, square)
                fourth = F.square(box, square)
                low = F.cmul_add_val(box, fourth, F.real_block4_val(box, words[4:8], v, square, cube),
                                     F.real_block4_val(box, words[0:4], v, square, cube))
                if n_terms == 10:
                    series = low
                else:
                    assert n_terms == 16
                    pair = (box.fma(words[13], v[0], words[12]), box.rnd(box.mul(words[13], v[1])))
                    high = F.cmul_add_val(box, fourth, pair, F.real_block4_val(box, words[8:12], v, square, cube))
                    series = F.cmul_add_val(box, F.square(box, fourth), high, low)
                extra, extra_imag = F.cmul_val(box, square, series)
                inner = box.fma(constant(arb("1.5")), first, box.fma(constant(arb("-0.5")), second, extra))
                real = box.fma(q, inner, box.fma(p, extra_imag, q, -1))
                inner = box.fma(constant(arb("0.5")), first, box.fma(constant(arb("-1.5")), second, extra))
                imaginary = box.fma(p, inner, box.fma(q, extra_imag, p))
                assert real.f == (0, 1) and imaginary.f == (1, 0), (real.f, imaginary.f)
                worst_re = max(worst_re, upper(real.e / lower(real.x)))
                worst_im = max(worst_im, upper(imaginary.e / lower(imaginary.x)))
    scale = 2 * U + 3 * U * U
    return upper(worst_re + scale), upper(worst_im + scale)


def summary(results: dict) -> None:
    """The relative errors of each path, the mixed coefficients of the
    compositions of `complex_error.md`, and the bounds in binary32 ULP."""
    worst = {}
    for label, r in results.items():
        w = max(r["P1"] + r["P3"] + [r["P2re"], r["P2im"], r["far"]])
        d_rel = max(r["Drows"] + [r["far"], r["Dfar"]])
        e_rel, e_abs = r["E"]
        allowance = e_abs * arb(2) ** 25 * 128 / PI
        # erf z = i kappa E conj(D(b + ia)) for b in [1/4, 5/4], a < 1/2: the
        # error of beta is at most N a, against S_re >= 0.34 kappa a |E_r|.
        error_strip = r["N"] / arb("0.34") + d_rel + e_rel + allowance
        mixed = max(r["N"], r["strip"], error_strip, w + e_rel + allowance, d_rel + e_rel + allowance) + 4 * U * U
        worst[label] = (w, d_rel, mixed)
        print(f"{label}: w 2^{log2(w)}, D relative 2^{log2(d_rel)}, mixed 2^{log2(mixed)}"
              f" (strip 2^{log2(r['strip'])}, erf on [1/4, 5/4] 2^{log2(error_strip)})")
    w = max(v[0] for v in worst.values())
    d_rel = max(v[1] for v in worst.values())
    mixed = max(v[2] for v in worst.values())
    narrow = lambda x: log2(2**24 * (x + U))
    print(f"binary32: w and erfcx <= 0.5 + 2^{narrow(w)} ULP; D relative parts <= 0.5 + 2^{narrow(d_rel)} ULP;"
          f" mixed <= 0.5 + 2^{narrow(mixed)} ULP(S)")


def main() -> None:
    F.TABLE.update(F.generate())
    remainder_re, remainder_im = F.far_remainder(FAR_RANGES, arb(2) ** -42)
    print(f"far remainder (N = 16, 10): Re 2^{log2(remainder_re)}, Im 2^{log2(remainder_im)}")
    results = {}
    for dekker in (False,) if "--fast" in sys.argv[1:] else (False, True):
        label = "Dekker" if dekker else "Fma"
        rows = F.f_rows(dekker, narrow_row_boxes)
        cell = cells_narrow(dekker)
        e_rel, e_abs, turned = F.exponential_error(dekker)
        band_re, band_im, strip = F.band(dekker, narrow_row_boxes)
        far_re, far_im = far_narrow(dekker)
        far = max(far_re, far_im) + max(remainder_re, remainder_im)
        d = F.d_rows(dekker, narrow_row_boxes)
        relative = [max(r, i) for r, i, _ in d[:1] + d[3:]] + [d[1][0], d[2][0]]
        absolute = max(d[1][2], d[2][2])
        print(f"{label} P1 F rows: Re 2^{log2(max(r for r, _ in rows))}, Im 2^{log2(max(i for _, i in rows))}")
        print(f"{label} P3 cells: Re 2^{log2(max(r for r, _ in cell))}, Im 2^{log2(max(i for _, i in cell))}")
        print(f"{label} P2 band: Re 2^{log2(band_re)}, Im 2^{log2(band_im)}, erfc strip 2^{log2(strip)}")
        print(f"{label} P4 far: Re 2^{log2(far_re)}, Im 2^{log2(far_im)} (with the remainder 2^{log2(far)})")
        print(f"{label} D rows: relative 2^{log2(max(relative))}; |x| in [1/4, 5/4] per unit |y| 2^{log2(absolute)}")
        results[label] = {"P1": [max(r, i) for r, i in rows], "P3": [max(r, i) for r, i in cell],
                          "P2re": band_re, "P2im": band_im, "strip": strip, "far": far,
                          "Dfar": arb(2) ** -42, "E": (e_rel, max(e_abs, turned)), "Drows": relative,
                          "N": absolute}
    summary(results)


if __name__ == "__main__":
    main()
