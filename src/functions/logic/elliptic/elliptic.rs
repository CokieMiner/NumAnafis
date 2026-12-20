//! Complete elliptic integrals $K(m)$ and $E(m)$ with parameter $m = k^2$.
//!
//! Binary64 splits the finite domain $m < 1$ into six regions:
//! - $[-1/2, 1/2]$: 33 uniform degree-9 Chebyshev rows (`ELLIPTIC_{K,E}_MID`,
//!   step $1/32$, $c_{16} = 0$ exact) with double-word $c_{0}, c_{1}$.
//! - $(1/2, 15/16)$: 48 binade rows in exact $t = 1 - m \in (1/16, 1/2)$
//!   (3 binades, 16 rows/binade, degree 9, `ELLIPTIC_{K,E}_NEAR`).
//! - $[15/16, 1)$: logarithmic decomposition
//!   $K(1 - t) = P_{K}(t) + Q_{K}(t)(-\ln t)$ and
//!   $E(1 - t) = P_{E}(t) + t\tilde{Q_{E}}(t)(-\ln t)$ with degree-10
//!   double-word-head polynomials (`ELLIPTIC_{K,E}_LOG_{P,Q}`) and
//!   `Reduction::extended` for $-\ln t$.
//! - $(-16, -1/2)$: 80 binade rows in $u = -m \in (1/2, 16)$ (5 binades,
//!   16 rows/binade, degree 9, `ELLIPTIC_{K,E}_NEG`).
//! - $(-2^{70}, -16]$: reciprocal-modulus transformation
//!   $K(m) = K(1 - t)/\sqrt{s}$ and $E(m) = \sqrt{s}\thinspace E(1 - t)$ with
//!   $s = 1 - m$ exact (`Fast2Sum`), $t = 1/s \in (0, 1/17]$
//!   (`Multiplier::double_reciprocal`), $\sqrt{s}$ (`Multiplier::double_sqrt`),
//!   $\ln s$ (`Reduction::extended_sum`), and the same degree-10 polynomials.
//! - $(-\infty, -2^{70}]$: $E(m) = \sqrt{-m}$ and
//!   $K(m) = (\ln 4 + \tfrac{1}{2}\ln(-m))/\sqrt{-m}$ in double words.
//!
//! Binary32 widens the operand to binary64, evaluates single-word degree-7
//! row tables (17 uniform, 24 near, 40 negative) and degree-6 logarithmic
//! polynomials (`Reduction::evaluate32`), and narrows once. The proofs are in
//! `elliptic.md`, and `elliptic.py` generates the tables and certifies all
//! approximation and rounding bounds.

use super::{Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Root, SHIFT, Tables};

/// The function an elliptic kernel evaluates.
const FIRST_KIND: u8 = 0;
const SECOND_KIND: u8 = 1;

/// Low-bit offset of $c_{0} = -1/2$ in `ELLIPTIC_*_MID` ($2^{51} - 16$).
const MID_BASE: u64 = 0x0007_ffff_ffff_fff0;

/// Low-bit offset of $c_{0} = -1/2$ in `ELLIPTIC_*_MID32` ($2^{51} - 8$).
const MID_BASE32: u64 = 0x0007_ffff_ffff_fff8;

/// Row offset of $t = 1/16$ (`>> 48` / `>> 49`) in `ELLIPTIC_*_NEAR{,32}`.
const NEAR_BASE: usize = 0x3fb0;
const NEAR_BASE32: usize = 0x1fd8;

/// Row offset of $u = 1/2$ (`>> 48` / `>> 49`) in `ELLIPTIC_*_NEG{,32}`.
const NEG_BASE: usize = 0x3fe0;
const NEG_BASE32: usize = 0x1ff0;

/// $-2^{70}$: below it $1/(-m) \le 2^{-70}$ and the asymptotic formulas
/// replace the reciprocal-modulus polynomials.
const NEG_HUGE: f64 = f64::from_bits(0xc450_0000_0000_0000);

/// The complete elliptic integrals of one native format.
pub trait EllipticIntegral: Sized {
    /// $K(m)$, the complete elliptic integral of the first kind with
    /// parameter $m =$ `self` $= k^2$.
    fn elliptic_k(self) -> Self;

    /// $E(m)$, the complete elliptic integral of the second kind with
    /// parameter $m =$ `self` $= k^2$.
    fn elliptic_e(self) -> Self;
}

impl EllipticIntegral for f32 {
    #[inline]
    fn elliptic_k(self) -> Self {
        Binary32Elliptic::<FIRST_KIND>::evaluate(self, (), ())
    }

    #[inline]
    fn elliptic_e(self) -> Self {
        Binary32Elliptic::<SECOND_KIND>::evaluate(self, (), ())
    }
}

impl EllipticIntegral for f64 {
    #[inline]
    fn elliptic_k(self) -> Self {
        Binary64Elliptic::<FIRST_KIND>::evaluate(self, (), ())
    }

    #[inline]
    fn elliptic_e(self) -> Self {
        Binary64Elliptic::<SECOND_KIND>::evaluate(self, (), ())
    }
}

/// Binary64 $K$ or $E$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Elliptic<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Elliptic<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(m: f64, (): (), (): ()) -> f64 {
        if (-0.5..=0.5).contains(&m) {
            mid::<M, FUNCTION>(m)
        } else if m > 0.5 {
            if m < 0.9375 {
                near::<M, FUNCTION>(1.0 - m)
            } else if m < 1.0 {
                log_near::<M, FUNCTION>(1.0 - m)
            } else {
                extreme::<FUNCTION>(m)
            }
        } else if m > -16.0 {
            neg::<M, FUNCTION>(-m)
        } else if m > NEG_HUGE {
            neg_far::<M, FUNCTION>(m)
        } else if m.is_finite() {
            neg_huge::<M, FUNCTION>(m)
        } else {
            extreme::<FUNCTION>(m)
        }
    }
}

/// Binary32 $K$ or $E$, evaluated in single-word binary64 and narrowed once.
#[derive(Clone, Copy, Debug)]
struct Binary32Elliptic<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Elliptic<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(m: f32, (): (), (): ()) -> f32 {
        let wide = f64::from(m);
        let value = if (-0.5..=0.5).contains(&wide) {
            mid32::<M, FUNCTION>(wide)
        } else if wide > 0.5 {
            if wide < 0.9375 {
                near32::<M, FUNCTION>(1.0 - wide)
            } else if wide < 1.0 {
                log_near32::<M, FUNCTION>(1.0 - wide)
            } else {
                extreme::<FUNCTION>(wide)
            }
        } else if wide > -16.0 {
            neg32::<M, FUNCTION>(-wide)
        } else if wide.is_finite() {
            neg_far32::<M, FUNCTION>(wide)
        } else {
            extreme::<FUNCTION>(wide)
        };
        value as f32
    }
}

/// Operands outside the finite $m < 1$: NaN (propagated), $m > 1$ and
/// $+\infty$ (NaN), $m = 1$ ($K = +\infty$, $E = 1$), and $m = -\infty$
/// ($K = +0$, $E = +\infty$).
#[cold]
#[inline(never)]
fn extreme<const FUNCTION: u8>(m: f64) -> f64 {
    if m.is_nan() {
        m
    } else if m > 1.0 {
        f64::NAN
    } else if m >= 1.0 {
        if FUNCTION == FIRST_KIND {
            f64::INFINITY
        } else {
            1.0
        }
    } else if FUNCTION == FIRST_KIND {
        0.0
    } else {
        f64::INFINITY
    }
}

/// Uniform degree-9 lookup on $m \in [-1/2, 1/2]$, step $1/32$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn mid<M: Multiplier, const FUNCTION: u8>(m: f64) -> f64 {
    let shifted = M::mul_add(32.0, m, SHIFT);
    let t = M::mul_add(-0.03125, shifted - SHIFT, m);
    let index = usize::try_from((shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(MID_BASE))
        .unwrap_or(0);
    let table = if FUNCTION == FIRST_KIND {
        Tables::ELLIPTIC_K_MID
    } else {
        Tables::ELLIPTIC_E_MID
    };
    row9::<M>(t, table.get(index).copied().unwrap_or_default())
}

/// Binade degree-9 lookup on $t = 1 - m \in (1/16, 1/2)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn near<M: Multiplier, const FUNCTION: u8>(t: f64) -> f64 {
    let bits = t.to_bits();
    let index = usize::try_from(bits >> 48)
        .unwrap_or(NEAR_BASE)
        .wrapping_sub(NEAR_BASE);
    let center = f64::from_bits(((bits >> 47) | 1) << 47);
    let table = if FUNCTION == FIRST_KIND {
        Tables::ELLIPTIC_K_NEAR
    } else {
        Tables::ELLIPTIC_E_NEAR
    };
    row9::<M>(t - center, table.get(index).copied().unwrap_or_default())
}

/// Binade degree-9 lookup on $u = -m \in (1/2, 16)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg<M: Multiplier, const FUNCTION: u8>(u: f64) -> f64 {
    let bits = u.to_bits();
    let index = usize::try_from(bits >> 48)
        .unwrap_or(NEG_BASE)
        .wrapping_sub(NEG_BASE);
    let center = f64::from_bits(((bits >> 47) | 1) << 47);
    let table = if FUNCTION == FIRST_KIND {
        Tables::ELLIPTIC_K_NEG
    } else {
        Tables::ELLIPTIC_E_NEG
    };
    row9::<M>(u - center, table.get(index).copied().unwrap_or_default())
}

/// Logarithmic decomposition on $m \in [15/16, 1)$ ($t = 1 - m \in (0, 1/16]$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn log_near<M: Multiplier, const FUNCTION: u8>(t: f64) -> f64 {
    let (log_h, log_l) = Reduction::new::<M, NATURAL_LOGARITHM>(t.to_bits()).extended::<M>(-0.0);
    let (sum_h, sum_l) = log_eval::<M, FUNCTION, false>(t, 0.0, (-log_h, -log_l));
    sum_h + sum_l
}

/// Reciprocal-modulus transformation on $m \in (-2^{70}, -16]$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg_far<M: Multiplier, const FUNCTION: u8>(m: f64) -> f64 {
    let (s_h, s_l) = (-m).fast_two_sum(1.0);
    let ln_s = Reduction::new::<M, NATURAL_LOGARITHM>(s_h.to_bits()).extended_sum::<M>(s_l);
    let root_raw = M::double_sqrt((s_h, s_l));
    let root = root_raw.0.fast_two_sum(root_raw.1);
    let (t_h, t_l) = M::double_reciprocal((s_h, s_l));
    let (v_h, v_l) = log_eval::<M, FUNCTION, true>(t_h, t_l, ln_s);
    let value = v_h.fast_two_sum(v_l);
    if FUNCTION == FIRST_KIND {
        M::divide(value, root, 1.0 / root.0)
    } else {
        let (out_h, out_l) = M::double_product(root, value);
        out_h + out_l
    }
}

/// Asymptotic evaluation for finite $m \le -2^{70}$: $E(m) = \sqrt{-m}$ and
/// $K(m) = (\ln 4 + \tfrac{1}{2}\ln(-m))/\sqrt{-m}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg_huge<M: Multiplier, const FUNCTION: u8>(m: f64) -> f64 {
    let u = -m;
    if FUNCTION == SECOND_KIND {
        return Root::sqrt(u);
    }
    let (ln_h, ln_l) = Reduction::new::<M, NATURAL_LOGARITHM>(u.to_bits()).extended::<M>(-0.0);
    let root_raw = M::double_sqrt((u, 0.0));
    let root = root_raw.0.fast_two_sum(root_raw.1);
    let [log2_h, log2_l] = Tables::LN_2;
    let half_h = 0.5 * ln_h;
    let (num_h, num_e) = half_h.fast_two_sum(2.0 * log2_h);
    let num = num_h.fast_two_sum(num_e + M::mul_add(0.5, ln_l, 2.0 * log2_l));
    M::divide(num, root, 1.0 / root.0)
}

/// Degree-9 Estrin row with double-word $c_{0}, c_{1}$ and `Fast2Sum` head.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn row9<M: Multiplier>(
    t: f64,
    [c0, c0_low, c1, c1_low, c2, c3, c4, c5, c6, c7, c8, c9]: [f64; 12],
) -> f64 {
    let square = t * t;
    let fourth = square * square;
    let series = M::mul_add(
        fourth,
        M::mul_add(square, M::mul_add(t, c9, c8), M::mul_add(t, c7, c6)),
        M::mul_add(square, M::mul_add(t, c5, c4), M::mul_add(t, c3, c2)),
    );
    let (product, product_error) = M::two_product(c1, t);
    let (head, head_error) = c0.fast_two_sum(product);
    let low = M::mul_add(
        square,
        series,
        M::mul_add(c1_low, t, head_error + (product_error + c0_low)),
    );
    head + low
}

/// $P(t + t_{l}) + Q(t + t_{l})\cdot L$ as an unevaluated sum $(h, l)$ on
/// $t \in (0, 1/16]$ with normalized $L > 0$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn log_eval<M: Multiplier, const FUNCTION: u8, const HAS_LOW: bool>(
    t: f64,
    t_low: f64,
    ell: (f64, f64),
) -> (f64, f64) {
    if FUNCTION == FIRST_KIND {
        let p = poly10::<M, HAS_LOW>(t, t_low, Tables::ELLIPTIC_K_LOG_P);
        let q = poly10::<M, HAS_LOW>(t, t_low, Tables::ELLIPTIC_K_LOG_Q);
        let ql = M::double_product(q, ell);
        let (sum_h, sum_e) = p.0.two_sum(ql.0);
        (sum_h, sum_e + (p.1 + ql.1))
    } else {
        let p = poly10::<M, HAS_LOW>(t, t_low, Tables::ELLIPTIC_E_LOG_P);
        let q_tilde = poly10::<M, HAS_LOW>(t, t_low, Tables::ELLIPTIC_E_LOG_Q);
        let q = if HAS_LOW {
            M::double_product_norm((t, t_low), q_tilde)
        } else {
            let (qh, ql) = M::scale_double(t, q_tilde);
            qh.fast_two_sum(ql)
        };
        let ql = M::double_product(q, ell);
        let (sum_h, sum_e) = p.0.fast_two_sum(ql.0);
        (sum_h, sum_e + (p.1 + ql.1))
    }
}

/// Degree-10 Estrin polynomial $p(t + t_{l})$ on $[0, 1/16]$ as a normalized
/// double word, with $c_{0}, c_{1}$ as double words.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn poly10<M: Multiplier, const HAS_LOW: bool>(
    t: f64,
    t_low: f64,
    [c0, c0_low, c1, c1_low, c2, c3, c4, c5, c6, c7, c8, c9, c10]: [f64; 13],
) -> (f64, f64) {
    let square = t * t;
    let fourth = square * square;
    let hi = M::mul_add(
        square,
        M::mul_add(t, c9, M::mul_add(square, c10, c8)),
        M::mul_add(t, c7, c6),
    );
    let lo = M::mul_add(square, M::mul_add(t, c5, c4), M::mul_add(t, c3, c2));
    let series = M::mul_add(fourth, hi, lo);
    let (product, product_error) = M::two_product(c1, t);
    let (head, head_error) = c0.fast_two_sum(product);
    let mut low = M::mul_add(
        square,
        series,
        M::mul_add(c1_low, t, head_error + (product_error + c0_low)),
    );
    if HAS_LOW {
        let deriv = M::mul_add(t, M::mul_add(t, 3.0 * c3, 2.0 * c2), c1);
        low = M::mul_add(t_low, deriv, low);
    }
    head.fast_two_sum(low)
}

/// Binary32 uniform degree-7 lookup on $m \in [-1/2, 1/2]$, step $1/16$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn mid32<M: Multiplier, const FUNCTION: u8>(m: f64) -> f64 {
    let shifted = M::mul_add(16.0, m, SHIFT);
    let t = M::mul_add(-0.0625, shifted - SHIFT, m);
    let index =
        usize::try_from((shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(MID_BASE32))
            .unwrap_or(0);
    let table = if FUNCTION == FIRST_KIND {
        Tables::ELLIPTIC_K_MID32
    } else {
        Tables::ELLIPTIC_E_MID32
    };
    sw_row7::<M>(t, table.get(index).copied().unwrap_or_default())
}

/// Binary32 binade degree-7 lookup on $t = 1 - m \in (1/16, 1/2)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn near32<M: Multiplier, const FUNCTION: u8>(t: f64) -> f64 {
    let bits = t.to_bits();
    let index = usize::try_from(bits >> 49)
        .unwrap_or(NEAR_BASE32)
        .wrapping_sub(NEAR_BASE32);
    let center = f64::from_bits(((bits >> 48) | 1) << 48);
    let table = if FUNCTION == FIRST_KIND {
        Tables::ELLIPTIC_K_NEAR32
    } else {
        Tables::ELLIPTIC_E_NEAR32
    };
    sw_row7::<M>(t - center, table.get(index).copied().unwrap_or_default())
}

/// Binary32 binade degree-7 lookup on $u = -m \in (1/2, 16)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg32<M: Multiplier, const FUNCTION: u8>(u: f64) -> f64 {
    let bits = u.to_bits();
    let index = usize::try_from(bits >> 49)
        .unwrap_or(NEG_BASE32)
        .wrapping_sub(NEG_BASE32);
    let center = f64::from_bits(((bits >> 48) | 1) << 48);
    let table = if FUNCTION == FIRST_KIND {
        Tables::ELLIPTIC_K_NEG32
    } else {
        Tables::ELLIPTIC_E_NEG32
    };
    sw_row7::<M>(u - center, table.get(index).copied().unwrap_or_default())
}

/// Binary32 logarithmic decomposition on $m \in [15/16, 1)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn log_near32<M: Multiplier, const FUNCTION: u8>(t: f64) -> f64 {
    let ell = -Reduction::new32::<M, NATURAL_LOGARITHM>(t.to_bits())
        .evaluate32::<M, NATURAL_LOGARITHM>();
    log_eval32::<M, FUNCTION>(t, ell)
}

/// Binary32 reciprocal-modulus transformation on finite $m \le -16$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg_far32<M: Multiplier, const FUNCTION: u8>(m: f64) -> f64 {
    let s = 1.0 - m;
    let ell = Reduction::new32::<M, NATURAL_LOGARITHM>(s.to_bits())
        .evaluate32::<M, NATURAL_LOGARITHM>();
    let root = Root::sqrt(s);
    let value = log_eval32::<M, FUNCTION>(1.0 / s, ell);
    if FUNCTION == FIRST_KIND {
        value / root
    } else {
        value * root
    }
}

/// Binary32 $P(t) + Q(t)\cdot L$ in single-word binary64.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn log_eval32<M: Multiplier, const FUNCTION: u8>(t: f64, ell: f64) -> f64 {
    if FUNCTION == FIRST_KIND {
        let p = sw_poly6::<M>(t, Tables::ELLIPTIC_K_LOG_P32);
        let q = sw_poly6::<M>(t, Tables::ELLIPTIC_K_LOG_Q32);
        M::mul_add(q, ell, p)
    } else {
        let p = sw_poly6::<M>(t, Tables::ELLIPTIC_E_LOG_P32);
        let q = t * sw_poly6::<M>(t, Tables::ELLIPTIC_E_LOG_Q32);
        M::mul_add(q, ell, p)
    }
}

/// Single-word binary64 degree-7 Estrin row.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn sw_row7<M: Multiplier>(t: f64, [c0, c1, c2, c3, c4, c5, c6, c7]: [f64; 8]) -> f64 {
    let square = t * t;
    let fourth = square * square;
    M::mul_add(
        fourth,
        M::mul_add(square, M::mul_add(t, c7, c6), M::mul_add(t, c5, c4)),
        M::mul_add(square, M::mul_add(t, c3, c2), M::mul_add(t, c1, c0)),
    )
}

/// Single-word binary64 degree-6 Estrin polynomial.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn sw_poly6<M: Multiplier>(t: f64, [c0, c1, c2, c3, c4, c5, c6]: [f64; 7]) -> f64 {
    let square = t * t;
    let fourth = square * square;
    M::mul_add(
        fourth,
        M::mul_add(t, c5, M::mul_add(square, c6, c4)),
        M::mul_add(square, M::mul_add(t, c3, c2), M::mul_add(t, c1, c0)),
    )
}
