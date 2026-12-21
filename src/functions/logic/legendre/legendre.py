r"""Generate `tables/legendre/legendre.rs` and certify the constants, thresholds,
and analytic error bounds of `legendre.md`, `legendre_continuous.md`, and
`legendre_cold.md`.

The words are read from `tables/legendre/legendre.rs` and `tables/constants.rs`.

1. Certified constants:
   - `EULER_GAMMA`, `PI_QUAD`, and `LN_2_QUAD` (in `tables/constants.rs`):
     Euler-Mascheroni $\gamma$ as a double word ($< 2^{-105}$), and top 256 bits
     of $\pi$ (`exp = 1`) and $\ln 2$ (`exp = -1`) ($< 2^{-255}$).
   - `LEGENDRE_EULER_GAMMA_QUAD`: top 256 bits of $\gamma$ (`exp = -1`), error $< 2^{-255}$.
   - `LEGENDRE_LOG_ROOT_TWO_PI_QUAD`: top 256 bits of $\ln\sqrt{2\pi}$ (`exp = -1`),
     error $< 2^{-255}$.
2. Certified domain bounds:
   - Integral upper bound $P_{-1/2}^{-180}(0) < 2^{-1090} < 2^{-1076}$: strict
     underflow for all $x \in [0, 1)$, all finite $\nu$, and all $\mu \le -180$.
   - Stirling 256-bit `Quad` asymptotic remainder for $\ln\Gamma(z)$ and
     $\psi(z)$ at $z \ge 128$ with $25$ tangent-Bernoulli terms ($< 2^{-265}$).
   - 256-bit `Quad` $\exp$, $\ln$, and $\sin/\cos(\pi f)$ truncation bounds
     ($< 2^{-265}$).

Run: .venv/bin/python -I legendre.py            (certify)
     .venv/bin/python -I legendre.py --write    (rewrite `tables/legendre/legendre.rs`)
"""

from __future__ import annotations

import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

from flint import arb, ctx

ctx.prec = 384
HERE = Path(__file__).parent
TABLES = HERE.parent / "tables" / "legendre" / "legendre.rs"
CONSTANTS = HERE.parent / "tables" / "constants.rs"

PI = arb.pi()
LN2 = arb(2).log()
EULER = arb.const_euler()
LOG_ROOT_TWO_PI = (2 * PI).sqrt().log()


def upper(x) -> arb:
    return arb(abs(arb(x)).upper())


def log2(x: arb) -> str:
    return (abs(x).log() / LN2).str(6, radius=False)


def value(word: int) -> arb:
    """The binary64 value of a word, exactly."""
    sign = -1 if word >> 63 else 1
    field = (word >> 52) & 0x7FF
    fraction = word & ((1 << 52) - 1)
    if field == 0 and fraction == 0:
        return arb(0)
    if field == 0:
        return arb(sign * fraction) * arb(2) ** -1074
    return arb(sign * ((1 << 52) | fraction)) * arb(2) ** (field - 1075)


def nearest(x: arb) -> int:
    """The binary64 word nearest the midpoint of x."""
    assert x.is_finite(), f"non-finite ball {x}"
    mid = x.mid()
    if mid == 0:
        return 0
    man, exp = mid.man_exp()
    exact = Fraction(int(man)) * Fraction(2) ** int(exp)
    return int.from_bytes(struct.pack(">d", exact.numerator / exact.denominator), "big")


def double_word(x: arb) -> tuple[int, int]:
    h = nearest(x)
    l = nearest(x - value(h))
    return h, l


def quad_words(x: arb, exp: int) -> list[int]:
    """Top 256 significand bits of positive x with 2^exp <= x < 2^(exp+1)."""
    scaled = x * (arb(2) ** (255 - exp))
    lo = int(scaled.lower().floor().unique_fmpz())
    hi = int(scaled.upper().floor().unique_fmpz())
    assert lo == hi, f"ambiguous 256-bit rounding: {lo} != {hi}"
    assert (lo >> 255) == 1, f"unnormalized quad significand for exp={exp}"
    return [(lo >> (64 * (3 - i))) & ((1 << 64) - 1) for i in range(4)]


def fmt_hex(w: int) -> str:
    s = f"{w:016x}"
    return f"0x{s[:4]}_{s[4:8]}_{s[8:12]}_{s[12:]}"


def build_constants() -> dict[str, list[int]]:
    return {
        "LEGENDRE_EULER_GAMMA_QUAD": quad_words(EULER, -1),
        "LEGENDRE_LOG_ROOT_TWO_PI_QUAD": quad_words(LOG_ROOT_TWO_PI, -1),
    }


def write_tables(data: dict[str, list[int]]) -> None:
    entries = [
        ("LEGENDRE_EULER_GAMMA_QUAD", r"Normalized 256-bit significand words of $\gamma$ (`exp = -1`)."),
        (
            "LEGENDRE_LOG_ROOT_TWO_PI_QUAD",
            r"Normalized 256-bit significand words of $\ln\sqrt{2\pi}$ (`exp = -1`).",
        ),
    ]
    lines = [
        "//! Certified 256-bit constants of the real associated Legendre kernel",
        "//! (`legendre.md`, `legendre_cold.md`), generated and certified by",
        "//! `legendre/legendre.py`.",
        "",
        "use super::Tables;",
        "",
        "impl Tables {",
    ]
    for idx, (name, doc) in enumerate(entries):
        if idx > 0:
            lines.append("")
        lines.append(f"    /// {doc}")
        lines.append(f"    pub const {name}: [u64; 4] = [")
        for w in data[name]:
            lines.append(f"        {fmt_hex(w)},")
        lines.append("    ];")
    lines.extend(["}", ""])
    TABLES.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {TABLES}")


def read_const_words(path: Path, name: str) -> list[int]:
    text = path.read_text(encoding="utf-8")
    hex_re = re.compile(r"0x[0-9a-fA-F_]+")
    m = re.search(rf"pub const {name}\b[^=]*=.*?;", text, re.DOTALL)
    assert m, f"missing constant {name} in {path}"
    return [int(tok.replace("_", ""), 16) for tok in hex_re.findall(m.group(0))]


def quad_value(words: list[int], exp: int) -> arb:
    mant = sum(w << (64 * (3 - i)) for i, w in enumerate(words))
    return arb(mant) * (arb(2) ** (exp - 255))


def certify() -> None:
    expected = build_constants()
    for name, exp_words in expected.items():
        actual = read_const_words(TABLES, name)
        assert actual == exp_words, f"{name} mismatch: run with --write"

    # 1. Shared double-word EULER_GAMMA in tables/constants.rs
    eg_words = read_const_words(CONSTANTS, "EULER_GAMMA")
    assert eg_words == list(double_word(EULER)), "EULER_GAMMA mismatch in constants.rs"
    eg = value(eg_words[0]) + value(eg_words[1])
    err_eg = upper((eg - EULER) / EULER)
    assert err_eg < arb(2) ** -105

    # 2. 256-bit Quad constants (shared PI_QUAD, LN_2_QUAD in constants.rs)
    pi_words = read_const_words(CONSTANTS, "PI_QUAD")
    ln2_words = read_const_words(CONSTANTS, "LN_2_QUAD")
    assert pi_words == quad_words(PI, 1), "PI_QUAD mismatch in constants.rs"
    assert ln2_words == quad_words(LN2, -1), "LN_2_QUAD mismatch in constants.rs"
    err_pi = upper((PI - quad_value(pi_words, 1)) / PI)
    err_ln2 = upper((LN2 - quad_value(ln2_words, -1)) / LN2)
    err_egq = upper((EULER - quad_value(expected["LEGENDRE_EULER_GAMMA_QUAD"], -1)) / EULER)
    err_lr = upper(
        (LOG_ROOT_TWO_PI - quad_value(expected["LEGENDRE_LOG_ROOT_TWO_PI_QUAD"], -1))
        / LOG_ROOT_TWO_PI
    )
    assert err_pi < arb(2) ** -255
    assert err_ln2 < arb(2) ** -255
    assert err_egq < arb(2) ** -255
    assert err_lr < arb(2) ** -255

    # 3. Strict underflow bound on x in [0, 1), all real nu, mu <= -180:
    # By DLMF 14.12.1 (Mehler-Dirichlet) and monotonicity on [0, 1),
    # |P_nu^{-p}(cos theta)| <= P_{-1/2}^{-p}(cos theta) <= P_{-1/2}^{-p}(0)
    # for all p >= 1/2 and theta in [0, pi/2].
    under_bound = upper(arb(0).legendre_p(arb(-0.5), arb(-180), 2))
    assert under_bound < arb(2) ** -1090

    # 4. 256-bit Stirling remainder for lgamma and digamma at z >= 128, 25 terms (k = 26 omitted):
    # |R_25(digamma)| <= |B_52| / (52 * 128^52), |R_25(lgamma)| <= |B_52| / (52 * 51 * 128^51).
    b52 = abs(arb.bernoulli(52))
    rem_digamma = upper(b52 / (52 * (arb(128) ** 52)))
    rem_lgamma = upper(b52 / (52 * 51 * (arb(128) ** 51)))
    assert rem_digamma < arb(2) ** -265
    assert rem_lgamma < arb(2) ** -265

    # 5. 256-bit Quad exp (K = 30 on |r| <= ln2/32), ln (86 atanh terms on v <= 1/3),
    # and sin/cos(pi*f) (28 terms on |u| <= pi/4).
    w_max = LN2 / 32
    err_qexp = upper((w_max ** 31) / arb.fac_ui(31) / (1 - w_max / 32))
    err_qln = upper(2 * (arb(1) / 3) ** 173 / 173 / (1 - arb(1) / 9))
    u_max = PI / 4
    err_qtrig = upper((u_max ** 58) / arb.fac_ui(58))
    assert err_qexp < arb(2) ** -265
    assert err_qln < arb(2) ** -265
    assert err_qtrig < arb(2) ** -265

    print(
        f"legendre certified: euler_gamma=2^{log2(err_eg)}, under180=2^{log2(under_bound)}, "
        f"stirling_lg=2^{log2(rem_lgamma)}, stirling_psi=2^{log2(rem_digamma)}, "
        f"qexp=2^{log2(err_qexp)}, qln=2^{log2(err_qln)}, qtrig=2^{log2(err_qtrig)}"
    )


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write_tables(build_constants())
    certify()
