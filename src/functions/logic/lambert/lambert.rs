//! The real Lambert $W$ function on its real branches $W_{0}$ and $W_{-1}$.
//!
//! $W_{k}(x)$ solves $we^{w} = x$. Both branches run straight-line,
//! loop-free polynomial evaluations over certified Chebyshev tables:
//!
//! - Near zero ($|x| \le 2^{-9}$ in binary64, $|x| \le 2^{-7}$ in binary32),
//!   $W_{0}(x) = x - x^{2} + x^{3}r(x)$ (binary64, with exact `two_product`
//!   and `fast_two_sum`) and $x + x^{2}q(x)$ (binary32), preserving $\pm 0$
//!   and subnormals without branches.
//! - Near the branch point ($-1/e < x \le -1/4$), a three-word expansion of
//!   $e$ forms $q = ex + 1$ without catastrophic cancellation,
//!   $p = \pm\sqrt{2q}$ maps both branches onto a single analytic function
//!   $S(p) = W((p^{2}/2 - 1)/e)$, and a uniform table on $[-13/16, 13/16]$
//!   evaluates $S(p)$ directly.
//! - On moderate intervals, binade-indexed Chebyshev tables evaluate
//!   $W_{0}(-u)$ on $u \in (2^{-9}, 1/4)$ and $W_{0}(x)$ on
//!   $x \in (2^{-9}, 4)$.
//! - For $W_{0}$ on $x \ge 4$ and $W_{-1}$ on $-1/4 < x < 0$,
//!   `Reduction::extended` (binary64) or `Reduction::evaluate32` (binary32)
//!   forms $\ell = \pm\ln|x|$, and binade-indexed Chebyshev tables evaluate
//!   $W_{0}(e^{\ell})$ and $W_{-1}(-e^{-\ell})$ directly without iteration or
//!   exponential calls.
//!
//! The proofs are in `lambert.md`, and `lambert.py` generates and certifies
//! all 15 tables in `tables/lambert/lambert.rs`.

use super::{Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Root, Tables};

/// $-\operatorname{RN_{64}}(1/e)$: strictly below $-1/e$ by $1.24 \cdot 10^{-17}$,
/// so every binary64 (and widened binary32) value $x \le x_{\text{below}}$
/// lies strictly outside the real domain $[-1/e, \infty)$, and every
/// $x > x_{\text{below}}$ lies strictly inside $(-1/e, \infty)$.
const MIN_BELOW: f64 = f64::from_bits(0xbfd7_8b56_362c_ef38);

/// Near-zero cutoffs: $2^{-9}$ (binary64) and $2^{-7}$ (binary32).
const ZERO_EDGE64: f64 = 1.0 / 512.0;
const ZERO_EDGE32: f64 = 1.0 / 128.0;

/// Magic rounding constants $1.5 \cdot 2^{52} + 26$ and $1.5 \cdot 2^{52} + 13$
/// for exact round-to-nearest row selection in `LAMBERT_BRANCH` and
/// `LAMBERT_BRANCH32`.
const MAGIC_26: f64 = f64::from_bits(0x4338_0000_0000_001a);
const MAGIC_13: f64 = f64::from_bits(0x4338_0000_0000_000d);

/// Binade-index bit masks and midpoint bits for 8 and 16 rows per binade.
const MASK_8: u64 = !((1_u64 << 49) - 1);
const HALF_8: u64 = 1_u64 << 48;
const MASK_16: u64 = !((1_u64 << 48) - 1);
const HALF_16: u64 = 1_u64 << 47;

/// Base shifted-exponent offsets for binade tables (`bits >> 49` for 8/binade,
/// `bits >> 48` for 16/binade).
const BASE_NEG64: u64 = 0x3f60; // 1/512, 16/binade
const BASE_POS64: u64 = 0x1fb0; // 1/512, 8/binade
const BASE_LOG: u64 = 0x1ff8; // 1.0, 8/binade
const BASE_WM1_LOW: u64 = 0x3ff6; // 1.375, 16/binade
const BASE_WM1_HIGH: u64 = 0x2010; // 8.0, 8/binade
const BASE_NEG32: u64 = 0x1fc0; // 1/128, 8/binade
const BASE_POS32: u64 = 0x1fc0; // 1/128, 8/binade

/// The real Lambert $W$ function on its real branches $W_{0}$ and $W_{-1}$.
pub trait LambertFunction: Sized {
    /// $W_{k}(x)$ with $k = \operatorname{round}(\text{branch})$, ties away
    /// from zero.
    fn lambert_w(self, branch: Self) -> Self;

    /// $W_{k}(x)$ for an exact integer branch $k \in \lbrace -1, 0\rbrace$;
    /// any other branch returns NaN.
    fn lambert_w_branch(self, branch: i64) -> Self;
}

impl LambertFunction for f64 {
    #[inline]
    fn lambert_w(self, branch: Self) -> Self {
        if branch > -0.5 && branch < 0.5 {
            Self::lambert_w_branch(self, 0)
        } else if branch > -1.5 && branch <= -0.5 {
            Self::lambert_w_branch(self, -1)
        } else {
            Self::NAN
        }
    }

    #[inline]
    fn lambert_w_branch(self, branch: i64) -> Self {
        if branch == 0 {
            if self <= MIN_BELOW || self.is_nan() {
                return Self::NAN;
            }
            if self.is_infinite() {
                return Self::INFINITY;
            }
            return W0Kernel64::evaluate(self, (), ());
        }
        if branch == -1 {
            if self <= MIN_BELOW || self > 0.0 || self.is_nan() {
                return Self::NAN;
            }
            if self == 0.0 {
                return Self::NEG_INFINITY;
            }
            return Wm1Kernel64::evaluate(self, (), ());
        }
        Self::NAN
    }
}

impl LambertFunction for f32 {
    #[inline]
    fn lambert_w(self, branch: Self) -> Self {
        if branch > -0.5 && branch < 0.5 {
            Self::lambert_w_branch(self, 0)
        } else if branch > -1.5 && branch <= -0.5 {
            Self::lambert_w_branch(self, -1)
        } else {
            Self::NAN
        }
    }

    #[inline]
    fn lambert_w_branch(self, branch: i64) -> Self {
        let x = f64::from(self);
        if branch == 0 {
            if x <= MIN_BELOW || x.is_nan() {
                return Self::NAN;
            }
            if self.is_infinite() {
                return Self::INFINITY;
            }
            return narrow(W0Kernel32::evaluate(x, (), ()));
        }
        if branch == -1 {
            if x <= MIN_BELOW || self > 0.0 || x.is_nan() {
                return Self::NAN;
            }
            if self == 0.0 {
                return Self::NEG_INFINITY;
            }
            return narrow(Wm1Kernel32::evaluate(x, (), ()));
        }
        Self::NAN
    }
}

/// Narrowing cast for binary32 results computed in binary64.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Single IEEE-754 rounding of the binary64 approximation to binary32"
)]
#[inline]
const fn narrow(value: f64) -> f32 {
    value as f32
}

/// Finite in-domain binary64 kernel for $W_{0}(x)$, $x \in (-1/e, \infty)$.
struct W0Kernel64;

impl Kernel for W0Kernel64 {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Kernel runs inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        if x > ZERO_EDGE64 {
            if x < 4.0 {
                return eval_w0_pos64::<M>(x);
            }
            return eval_w0_log64::<M>(x);
        }
        if x >= -ZERO_EDGE64 {
            return eval_w0_zero64::<M>(x);
        }
        if x > -0.25 {
            return eval_w0_neg64::<M>(-x);
        }
        eval_branch64::<M>(x, false)
    }
}

/// Finite in-domain binary64 kernel for $W_{-1}(x)$, $x \in (-1/e, 0)$.
struct Wm1Kernel64;

impl Kernel for Wm1Kernel64 {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Kernel runs inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        if x <= -0.25 {
            return eval_branch64::<M>(x, true);
        }
        eval_wm1_log64::<M>(-x)
    }
}

/// Finite in-domain binary32 kernel for $W_{0}(x)$, $x \in (-1/e, \infty)$
/// widened to binary64.
struct W0Kernel32;

impl Kernel for W0Kernel32 {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Kernel runs inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        if x > ZERO_EDGE32 {
            if x < 4.0 {
                return eval_w0_pos32::<M>(x);
            }
            return eval_w0_log32::<M>(x);
        }
        if x >= -ZERO_EDGE32 {
            return eval_w0_zero32::<M>(x);
        }
        if x > -0.25 {
            return eval_w0_neg32::<M>(-x);
        }
        eval_branch32::<M>(x, false)
    }
}

/// Finite in-domain binary32 kernel for $W_{-1}(x)$, $x \in (-1/e, 0)$
/// widened to binary64.
struct Wm1Kernel32;

impl Kernel for Wm1Kernel32 {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Kernel runs inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        if x <= -0.25 {
            return eval_branch32::<M>(x, true);
        }
        eval_wm1_log32::<M>(-x)
    }
}

/// Near-zero $W_{0}(x) = x - x^{2} + x^{3}r(x)$ on $|x| \le 2^{-9}$,
/// preserving $\pm 0$ and subnormals without branches.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_zero64<M: Multiplier>(x: f64) -> f64 {
    if x == 0.0 {
        return x;
    }
    let (sq_h, sq_l) = M::two_product(x, x);
    let r = eval_sw_deg5::<M>(x, &Tables::LAMBERT_W0_ZERO);
    let cube = sq_h * x;
    let low_term = M::mul_add(cube, r, -sq_l);
    let (head, tail) = x.fast_two_sum(-sq_h);
    head + (tail + low_term)
}

/// Near-zero binary32 $W_{0}(x) = x + x^{2}q(x)$ on $|x| \le 2^{-7}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_zero32<M: Multiplier>(x: f64) -> f64 {
    let q = eval_sw_deg5::<M>(x, &Tables::LAMBERT_W0_ZERO32);
    M::mul_add(x * x, q, x)
}

/// Branch-point evaluation on $-1/e < x \le -1/4$ for $W_{0}$ (`neg_p = false`)
/// and $W_{-1}$ (`neg_p = true`) in binary64.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_branch64<M: Multiplier>(x: f64, neg_p: bool) -> f64 {
    let [e0, e1, e2] = Tables::LAMBERT_E_TRIPLE;
    let (p0, r0) = M::two_product(e0, x);
    let d0 = 1.0 + p0;
    let (p1, r1) = M::two_product(e1, x);
    let (s1, t1) = d0.two_sum(r0);
    let (s2, t2) = s1.two_sum(p1);
    let rest = (t1 + t2) + M::mul_add(e2, x, r1);
    let (q_h, q_l) = s2.two_sum(rest);
    let (root_h, root_l) = M::double_sqrt((2.0 * q_h, 2.0 * q_l));
    let (p_h, p_l) = if neg_p {
        (-root_h, -root_l)
    } else {
        (root_h, root_l)
    };
    let shifted = M::mul_add(p_h, 32.0, MAGIC_26);
    let index = usize::try_from(shifted.to_bits() & 0x3f).unwrap_or(0);
    let center = (shifted - MAGIC_26) * (1.0 / 32.0);
    let row = Tables::LAMBERT_BRANCH.get(index).copied().unwrap_or([0.0; 12]);
    eval_dw_row9::<M>(&row, p_h - center, p_l)
}

/// Branch-point evaluation on $-1/e < x \le -1/4$ in binary32 (computed in
/// binary64).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_branch32<M: Multiplier>(x: f64, neg_p: bool) -> f64 {
    let [e0, e1, _] = Tables::LAMBERT_E_TRIPLE;
    let q = M::mul_add(e1, x, M::exact_mul_add(e0, x, 1.0));
    let root = Root::sqrt(2.0 * q);
    let p = if neg_p { -root } else { root };
    let shifted = M::mul_add(p, 16.0, MAGIC_13);
    let index = usize::try_from(shifted.to_bits() & 0x1f).unwrap_or(0);
    let center = (shifted - MAGIC_13) * (1.0 / 16.0);
    let row = Tables::LAMBERT_BRANCH32.get(index).copied().unwrap_or([0.0; 9]);
    eval_sw_deg8::<M>(p - center, &row)
}

/// Binade row index and exact subinterval midpoint for 8 rows per binade.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn binade8(t: f64, base: u64) -> (usize, f64) {
    let bits = t.to_bits();
    let index = usize::try_from((bits >> 49).wrapping_sub(base)).unwrap_or(0);
    (index, f64::from_bits((bits & MASK_8) | HALF_8))
}

/// Binade row index and exact subinterval midpoint for 16 rows per binade.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn binade16(t: f64, base: u64) -> (usize, f64) {
    let bits = t.to_bits();
    let index = usize::try_from((bits >> 48).wrapping_sub(base)).unwrap_or(0);
    (index, f64::from_bits((bits & MASK_16) | HALF_16))
}

/// Binary64 $W_{0}(-u)$ on $u \in (2^{-9}, 1/4)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_neg64<M: Multiplier>(u: f64) -> f64 {
    let (index, center) = binade16(u, BASE_NEG64);
    let row = Tables::LAMBERT_W0_NEG.get(index).copied().unwrap_or([0.0; 14]);
    eval_dw_row11::<M, false>(&row, u - center, 0.0)
}

/// Binary32 $W_{0}(-u)$ on $u \in (2^{-7}, 1/4)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_neg32<M: Multiplier>(u: f64) -> f64 {
    let (index, center) = binade8(u, BASE_NEG32);
    let row = Tables::LAMBERT_W0_NEG32.get(index).copied().unwrap_or([0.0; 9]);
    eval_sw_deg8::<M>(u - center, &row)
}

/// Binary64 $W_{0}(x)$ on $x \in (2^{-9}, 4)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_pos64<M: Multiplier>(x: f64) -> f64 {
    let (index, center) = binade8(x, BASE_POS64);
    let row = Tables::LAMBERT_W0_POS.get(index).copied().unwrap_or([0.0; 14]);
    eval_dw_row11::<M, false>(&row, x - center, 0.0)
}

/// Binary32 $W_{0}(x)$ on $x \in (2^{-7}, 4)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_pos32<M: Multiplier>(x: f64) -> f64 {
    let (index, center) = binade8(x, BASE_POS32);
    let row = Tables::LAMBERT_W0_POS32.get(index).copied().unwrap_or([0.0; 8]);
    eval_sw_deg7::<M>(x - center, &row)
}

/// Binary64 $W_{0}(x)$ on $x \ge 4$ via $\ell = \ln x \in [1, 768)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_log64<M: Multiplier>(x: f64) -> f64 {
    let (ell_h, ell_l) = Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits()).extended::<M>(-0.0);
    let (index, center) = binade8(ell_h, BASE_LOG);
    let row = Tables::LAMBERT_W0_LOG.get(index).copied().unwrap_or([0.0; 14]);
    eval_dw_row11::<M, true>(&row, ell_h - center, ell_l)
}

/// Binary32 $W_{0}(x)$ on $x \ge 4$ via $\ell = \ln x \in [1, 128)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_w0_log32<M: Multiplier>(x: f64) -> f64 {
    let ell = Reduction::new32::<M, NATURAL_LOGARITHM>(x.to_bits())
        .evaluate32::<M, NATURAL_LOGARITHM>();
    let (index, center) = binade8(ell, BASE_LOG);
    let row = Tables::LAMBERT_W0_LOG32.get(index).copied().unwrap_or([0.0; 8]);
    eval_sw_deg7::<M>(ell - center, &row)
}

/// Binary64 $W_{-1}(-u)$ on $u \in (0, 1/4)$ via $\ell = -\ln u \in [1.375, 768)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_wm1_log64<M: Multiplier>(u: f64) -> f64 {
    let (ln_h, ln_l) =
        Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(u)).extended::<M>(-0.0);
    let (ell_h, ell_l) = (-ln_h, -ln_l);
    if ell_h < 8.0 {
        let (index, center) = binade16(ell_h, BASE_WM1_LOW);
        let row = Tables::LAMBERT_WM1_LOW.get(index).copied().unwrap_or([0.0; 14]);
        eval_dw_row11::<M, true>(&row, ell_h - center, ell_l)
    } else {
        let (index, center) = binade8(ell_h, BASE_WM1_HIGH);
        let row = Tables::LAMBERT_WM1_HIGH.get(index).copied().unwrap_or([0.0; 14]);
        eval_dw_row11::<M, true>(&row, ell_h - center, ell_l)
    }
}

/// Binary32 $W_{-1}(-u)$ on $u \in (0, 1/4)$ via $\ell = -\ln u \in [1.375, 128)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_wm1_log32<M: Multiplier>(u: f64) -> f64 {
    let ell = -Reduction::new32::<M, NATURAL_LOGARITHM>(u.to_bits())
        .evaluate32::<M, NATURAL_LOGARITHM>();
    if ell < 8.0 {
        let (index, center) = binade16(ell, BASE_WM1_LOW);
        let row = Tables::LAMBERT_WM1_LOW32.get(index).copied().unwrap_or([0.0; 8]);
        eval_sw_deg7::<M>(ell - center, &row)
    } else {
        let (index, center) = binade8(ell, BASE_WM1_HIGH);
        let row = Tables::LAMBERT_WM1_HIGH32.get(index).copied().unwrap_or([0.0; 8]);
        eval_sw_deg7::<M>(ell - center, &row)
    }
}

/// Degree-9 double-word row evaluation with linear low-word propagation.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_dw_row9<M: Multiplier>(row: &[f64; 12], v_h: f64, v_l: f64) -> f64 {
    let [c0, c0_l, c1, c1_l, c2, c3, c4, c5, c6, c7, c8, c9] = *row;
    let sq = v_h * v_h;
    let fourth = sq * sq;
    let p98 = M::mul_add(v_h, c9, c8);
    let p76 = M::mul_add(v_h, c7, c6);
    let p54 = M::mul_add(v_h, c5, c4);
    let p32 = M::mul_add(v_h, c3, c2);
    let hi_q = M::mul_add(sq, p98, p76);
    let lo_q = M::mul_add(sq, p54, p32);
    let series = M::mul_add(fourth, hi_q, lo_q);

    let (prod_h, prod_l) = M::two_product(c1, v_h);
    let (head, head_err) = c0.fast_two_sum(prod_h);
    let s1 = prod_l + c0_l;
    let s2 = head_err + s1;
    let s3 = M::mul_add(c1_l, v_h, s2);
    let low = M::mul_add(sq, series, s3);
    let deriv = M::mul_add(v_h, M::mul_add(v_h, 3.0 * c3, 2.0 * c2), c1);
    head + M::mul_add(v_l, deriv, low)
}

/// Degree-11 double-word row evaluation with optional linear low-word
/// propagation selected at compile time by `HAS_LOW`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_dw_row11<M: Multiplier, const HAS_LOW: bool>(row: &[f64; 14], v_h: f64, v_l: f64) -> f64 {
    let [c0, c0_l, c1, c1_l, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11] = *row;
    let sq = v_h * v_h;
    let fourth = sq * sq;
    let p11_10 = M::mul_add(v_h, c11, c10);
    let p98 = M::mul_add(v_h, c9, c8);
    let p76 = M::mul_add(v_h, c7, c6);
    let p54 = M::mul_add(v_h, c5, c4);
    let p32 = M::mul_add(v_h, c3, c2);
    let hi_q = M::mul_add(sq, p98, p76);
    let hi_all = M::mul_add(fourth, p11_10, hi_q);
    let lo_q = M::mul_add(sq, p54, p32);
    let series = M::mul_add(fourth, hi_all, lo_q);

    let (prod_h, prod_l) = M::two_product(c1, v_h);
    let (head, head_err) = c0.fast_two_sum(prod_h);
    let s1 = prod_l + c0_l;
    let s2 = head_err + s1;
    let s3 = M::mul_add(c1_l, v_h, s2);
    let mut low = M::mul_add(sq, series, s3);
    if HAS_LOW {
        let deriv = M::mul_add(v_h, M::mul_add(v_h, 3.0 * c3, 2.0 * c2), c1);
        low = M::mul_add(v_l, deriv, low);
    }
    head + low
}

/// Single-word degree-5 Estrin polynomial evaluation.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_sw_deg5<M: Multiplier>(t: f64, c: &[f64; 6]) -> f64 {
    let [c0, c1, c2, c3, c4, c5] = *c;
    let sq = t * t;
    let fourth = sq * sq;
    let p54 = M::mul_add(t, c5, c4);
    let p32 = M::mul_add(t, c3, c2);
    let p10 = M::mul_add(t, c1, c0);
    M::mul_add(fourth, p54, M::mul_add(sq, p32, p10))
}

/// Single-word degree-7 Estrin polynomial evaluation.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_sw_deg7<M: Multiplier>(t: f64, c: &[f64; 8]) -> f64 {
    let [c0, c1, c2, c3, c4, c5, c6, c7] = *c;
    let sq = t * t;
    let fourth = sq * sq;
    let p76 = M::mul_add(t, c7, c6);
    let p54 = M::mul_add(t, c5, c4);
    let p32 = M::mul_add(t, c3, c2);
    let p10 = M::mul_add(t, c1, c0);
    let hi = M::mul_add(sq, p76, p54);
    let lo = M::mul_add(sq, p32, p10);
    M::mul_add(fourth, hi, lo)
}

/// Single-word degree-8 Estrin polynomial evaluation.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_sw_deg8<M: Multiplier>(t: f64, c: &[f64; 9]) -> f64 {
    let [c0, c1, c2, c3, c4, c5, c6, c7, c8] = *c;
    let sq = t * t;
    let fourth = sq * sq;
    let even_hi = M::mul_add(sq, c8, c6);
    let top_three = M::mul_add(t, c7, even_hi);
    let p54 = M::mul_add(t, c5, c4);
    let p32 = M::mul_add(t, c3, c2);
    let p10 = M::mul_add(t, c1, c0);
    let hi = M::mul_add(sq, top_three, p54);
    let lo = M::mul_add(sq, p32, p10);
    M::mul_add(fourth, hi, lo)
}
