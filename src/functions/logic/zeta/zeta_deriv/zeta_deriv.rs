//! Real Riemann zeta derivatives $\zeta^{(n)}(x)$ for integer orders
//! $1 \le n \le 2^{63} - 1$.
//!
//! Fast paths cover $1 \le n \le 35$ and $x \in (-64, 64)$:
//! - $[-1, 3] \setminus \lbrace 1 \rbrace$ ($|x - 1| \le 2$): pole term
//!   $(-1)^{n}n!/(x - 1)^{n + 1}$ plus double-word Stieltjes expansion
//!   (`ZETA_DERIV_STIELTJES`, zero cancellation) for $1 \le n \le 26$ and
//!   pole-only evaluation for $27 \le n \le 35$.
//! - $(3, 64)$: direct Dirichlet sum ($K \in \lbrace 4, 8, 16 \rbrace$) when
//!   $x \ge 23.5 + 0.7n$, and differentiated Euler–Maclaurin ($N = 20, M = 14$)
//!   otherwise; all Dirichlet terms share sign $(-1)^{n}$.
//! - $(-64, -1)$: merged complex-exponential double-word functional-equation
//!   jet (`ZetaDeriv::neg_fast`), falling back to `ZetaDeriv::complete`
//!   (256-bit `ZetaDeriv::quad_riemann` near zeros).
//!
//! All other inputs delegate to `ZetaDeriv::complete`. Binary32 uses
//! single-word binary64 fast paths on $[-1, 64)$ ($1 \le n \le 35$) and narrows
//! binary64 elsewhere. The proof is in `zeta_deriv.md`, certified by
//! `zeta_deriv.py`.

use super::{
    Binary, Binary32ZetaDeriv, Kernel, Multiplier, Power, Root, Rounding, Tables, ZetaFunction,
};

/// Sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Maximum order handled on the hot double-word fast path.
const FAST_ORDER: u64 = 35;

/// The real Riemann zeta derivatives of one native format.
pub trait ZetaDerivFunction: Sized {
    /// $\zeta^{(n)}(x)$ for the integer $n$ nearest `order`, halfway cases away
    /// from zero: NaN for a negative, nonfinite, or out-of-`i64` order.
    fn zeta_deriv(self, order: Self) -> Self;

    /// $\zeta^{(n)}(x)$ for an exact signed integer `order` ($n < 0$ returns NaN).
    fn zeta_deriv_order(self, order: i64) -> Self;
}

impl ZetaDerivFunction for f32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded binary32 value in [0, 2^63) is an exact nonnegative i64"
    )]
    fn zeta_deriv(self, order: Self) -> Self {
        let rounded = Rounding::round(order);
        if !(0.0..Self::from_bits(0x5f00_0000)).contains(&rounded) {
            return Self::NAN;
        }
        self.zeta_deriv_order(rounded as i64)
    }

    fn zeta_deriv_order(self, order: i64) -> Self {
        match order {
            0 => ZetaFunction::zeta(self),
            1.. => Binary32ZetaDeriv::evaluate(self, order.cast_unsigned(), ()),
            _ => Self::NAN,
        }
    }
}

impl ZetaDerivFunction for f64 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded binary64 value in [0, 2^63) is an exact nonnegative i64"
    )]
    fn zeta_deriv(self, order: Self) -> Self {
        let rounded = Rounding::round(order);
        if !(0.0..Self::from_bits(0x43e0_0000_0000_0000)).contains(&rounded) {
            return Self::NAN;
        }
        self.zeta_deriv_order(rounded as i64)
    }

    fn zeta_deriv_order(self, order: i64) -> Self {
        match order {
            0 => ZetaFunction::zeta(self),
            1.. => Binary64ZetaDeriv::evaluate(self, order.cast_unsigned(), ()),
            _ => Self::NAN,
        }
    }
}

/// Shared real zeta-derivative fast, cold, negative, and `Quad` building blocks.
#[derive(Clone, Copy, Debug)]
pub struct ZetaDeriv;

/// Binary64 $\zeta^{(n)}(x)$ for $n \ge 1$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary64ZetaDeriv;

impl Kernel for Binary64ZetaDeriv {
    type First = f64;
    type Second = u64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, order: u64, (): ()) -> f64 {
        if x.is_nan() || x == f64::NEG_INFINITY {
            return f64::NAN;
        }
        let odd = order & 1 != 0;
        if x == f64::INFINITY {
            return f64::from_bits(if odd { SIGN } else { 0 });
        }
        if x.to_bits() == 1.0_f64.to_bits() {
            return if odd { f64::NEG_INFINITY } else { f64::NAN };
        }
        if order <= FAST_ORDER && x > -64.0 && x < 64.0 {
            if (-1.0..=3.0).contains(&x)
                && let Some(val) = stieltjes_fast::<M>(x, order)
            {
                return val;
            }
            if x > 3.0 {
                return positive_fast::<M>(x, order);
            }
            if x < -1.0
                && let Some(val) = ZetaDeriv::neg_fast::<M>(x, order)
            {
                return val;
            }
        }
        ZetaDeriv::complete(x, order)
    }
}

/// Double-word Pole + Stieltjes evaluation on $x \in [-1, 3] \setminus \lbrace 1 \rbrace$
/// for $1 \le n \le 35$; returns `None` if $|x - 1|^{n + 1}$ approaches underflow/overflow.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn stieltjes_fast<M: Multiplier>(x: f64, order: u64) -> Option<f64> {
    let delta = x.two_sum(-1.0);
    if delta.0.abs() < f64::from_bits(0x3ec0_0000_0000_0000) {
        return None;
    }
    let n_ord = usize::try_from(order).unwrap_or(0);
    let inv_delta = M::double_reciprocal(delta);
    let pole_base = ZetaDeriv::dw_pow::<M>(inv_delta, order + 1);
    if !pole_base.0.is_finite() || pole_base.0.abs() > f64::from_bits(0x7000_0000_0000_0000) {
        return None;
    }
    let pole_signed = if order & 1 != 0 {
        (-pole_base.0, -pole_base.1)
    } else {
        pole_base
    };
    let fac: (f64, f64) = Tables::ZETA_DERIV_FACTORIALS
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])
        .into();
    if order >= 27 {
        let prod = M::double_product_norm(fac, pole_signed);
        return Some(prod.0 + prod.1);
    }
    let mut sum: (f64, f64) = Tables::ZETA_DERIV_STIELTJES
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])
        .into();
    let mut delta_pow = (1.0_f64, 0.0_f64);
    let mut binom = 1.0_f64;
    let thresh = pole_base.0.abs() * f64::from_bits(0x3b80_0000_0000_0000);
    let limit = 52_usize.saturating_sub(n_ord);
    for j_idx in 1..limit {
        delta_pow = M::double_product_norm(delta_pow, delta);
        binom = (binom * f64::from(u32::try_from(n_ord + j_idx).unwrap_or(0)))
            / f64::from(u32::try_from(j_idx).unwrap_or(1));
        let coeff: (f64, f64) = Tables::ZETA_DERIV_STIELTJES
            .get(n_ord + j_idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let term = M::double_product_norm(M::scale_double(binom, coeff), delta_pow);
        sum = f64::double_sum(sum, term);
        if j_idx >= 6 && term.0.abs() < thresh {
            break;
        }
    }
    let total = f64::double_sum(pole_signed, sum);
    let prod = M::double_product_norm(fac, total.0.two_sum(total.1));
    Some(prod.0 + prod.1)
}

/// Fast positive-tail binary64 evaluator on $x \in (3, 64)$, $1 \le n \le 35$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn positive_fast<M: Multiplier>(x: f64, order: u64) -> f64 {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let mag = if x >= M::mul_add(0.7, nf, 23.5) {
        let limit: usize = if x >= 52.0 + nf {
            4
        } else if x >= M::mul_add(0.7, nf, 34.0) {
            8
        } else {
            16
        };
        dirichlet_fast::<M>(x, order, limit)
    } else {
        em_fast::<M>(x, order)
    };
    if order & 1 != 0 { -mag } else { mag }
}

/// Fast direct Dirichlet sum $\sum_{k = 2}^{K}(\ln k)^{n}k^{-x}$ in double words.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dirichlet_fast<M: Multiplier>(x: f64, order: u64, limit: usize) -> f64 {
    let mut sum = (0.0_f64, 0.0_f64);
    for idx in 2..=limit {
        let log_k: (f64, f64) = Tables::ZETA_DERIV_LOGS
            .get(idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let (eh, el) = M::scale_double(-x, log_k);
        let k_pow = Power::reduce_sum::<M>(eh, el).pair();
        let ln_pow = ZetaDeriv::dw_pow::<M>(log_k, order);
        sum = f64::double_sum(sum, M::double_product_norm(ln_pow, k_pow));
    }
    sum.0 + sum.1
}

/// Fast differentiated Euler–Maclaurin ($N = 20, M = 14$) on $x \in (3, 49)$, $1 \le n \le 35$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn em_fast<M: Multiplier>(x: f64, order: u64) -> f64 {
    let n_ord = usize::try_from(order).unwrap_or(0);
    let mut sum = (0.0_f64, 0.0_f64);
    for idx in 2..20 {
        let log_k: (f64, f64) = Tables::ZETA_DERIV_LOGS
            .get(idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let (eh, el) = M::scale_double(-x, log_k);
        let k_pow = Power::reduce_sum::<M>(eh, el).pair();
        let ln_pow = ZetaDeriv::dw_pow::<M>(log_k, order);
        sum = f64::double_sum(sum, M::double_product_norm(ln_pow, k_pow));
    }

    let log_cut: (f64, f64) = Tables::ZETA_DERIV_LOGS[20].into();
    let delta = x.two_sum(-1.0);
    let width = M::double_product_norm(delta, log_cut);
    let mut term = (1.0_f64, 0.0_f64);
    let mut isum = term;
    for step in 1..=n_ord {
        let inv_step = M::double_reciprocal((f64::from(u32::try_from(step).unwrap_or(1)), 0.0));
        term = M::double_product_norm(M::double_product_norm(term, width), inv_step);
        isum = f64::double_sum(isum, term);
    }
    let n_1mx = Power::reduce_sum::<M>(-width.0, -width.1).pair();
    let inv_delta_pow = ZetaDeriv::dw_pow::<M>(M::double_reciprocal(delta), order + 1);
    let fac: (f64, f64) = Tables::ZETA_DERIV_FACTORIALS
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])
        .into();
    let integral = M::double_product_norm(
        M::double_product_norm(fac, inv_delta_pow),
        M::double_product_norm(n_1mx, isum.0.two_sum(isum.1)),
    );
    sum = f64::double_sum(sum, integral);

    let base_n = M::double_product_norm(ZetaDeriv::dw_pow::<M>(log_cut, order), n_1mx);
    sum = f64::double_sum(sum, M::scale_double(0.025, base_n));
    let b_acc =
        ZetaDeriv::em_bernoulli_f64::<M>(x, n_ord, base_n.0 + base_n.1, 1.0 / 400.0, log_cut.0, 14);
    let final_sum = f64::double_sum(sum, (b_acc, 0.0));
    final_sum.0 + final_sum.1
}

impl ZetaDeriv {
    /// Single-word binary64 Euler–Maclaurin Bernoulli correction sum ($m = 1, \dots, M \le 14$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn em_bernoulli_f64<M: Multiplier>(
        x: f64,
        n_ord: usize,
        base_n: f64,
        inv_n2: f64,
        ln_n: f64,
        m_terms: usize,
    ) -> f64 {
        let inv_neg_ln = -1.0 / ln_n;
        let mut poly = [0.0_f64; 29];
        poly[0] = x;
        poly[1] = 1.0;
        let mut deg: usize = 1;
        let mut n_fac = base_n * inv_n2;
        let mut acc = 0.0_f64;
        for (m_idx, &[b_hi, _]) in Tables::ZETA_DERIV_BERNOULLI
            .iter()
            .take(m_terms)
            .enumerate()
        {
            if m_idx > 0 {
                for add in [2 * m_idx - 1, 2 * m_idx] {
                    let shift = x + f64::from(u32::try_from(add).unwrap_or(0));
                    for idx in (1..=(deg + 1)).rev() {
                        let prev = poly.get(idx - 1).copied().unwrap_or(0.0);
                        let cur = poly.get(idx).copied().unwrap_or(0.0);
                        if let Some(slot) = poly.get_mut(idx) {
                            *slot = M::mul_add(cur, shift, prev);
                        }
                    }
                    poly[0] *= shift;
                    deg += 1;
                }
                n_fac *= inv_n2;
            }
            let max_r = deg.min(n_ord);
            let mut bsum = 0.0_f64;
            let mut fall = 1.0_f64;
            let mut pw = 1.0_f64;
            for idx in 0..=max_r {
                let pr = poly.get(idx).copied().unwrap_or(0.0);
                bsum = M::mul_add(fall * pw, pr, bsum);
                fall *= f64::from(u32::try_from(n_ord - idx).unwrap_or(0));
                pw *= inv_neg_ln;
            }
            acc = M::mul_add(b_hi * n_fac, bsum, acc);
        }
        acc
    }

    /// Double-word integer power $(a_{h} + a_{l})^{p}$ by binary exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn dw_pow<M: Multiplier>(mut base: (f64, f64), mut power: u64) -> (f64, f64) {
        let mut acc = (1.0_f64, 0.0_f64);
        while power != 0 {
            if power & 1 != 0 {
                acc = M::double_product_norm(acc, base);
            }
            power >>= 1;
            if power != 0 {
                base = M::double_product_norm(base, base);
            }
        }
        acc
    }

    /// Single-word integer power $a^{p}$ by binary exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sw_pow(mut base: f64, mut power: u64) -> f64 {
        let mut acc = 1.0_f64;
        while power != 0 {
            if power & 1 != 0 {
                acc *= base;
            }
            power >>= 1;
            if power != 0 {
                base *= base;
            }
        }
        acc
    }

    /// Overflow-free Euclidean norm $\sqrt{a^{2} + b^{2}}$ in binary64.
    #[expect(
        clippy::inline_always,
        reason = "Leaf Euclidean norm stays inside the FMA dispatcher"
    )]
    #[inline(always)]
    pub fn hypot_f64<M: Multiplier>(a: f64, b: f64) -> f64 {
        let hi = a.abs().max(b.abs());
        if hi == 0.0 {
            return 0.0;
        }
        let ratio = a.abs().min(b.abs()) / hi;
        hi * Root::sqrt(M::mul_add(ratio, ratio, 1.0))
    }

    /// Whether an exact integer `val` stored in `f64` is odd.
    #[inline]
    pub fn is_odd_int(val: f64) -> bool {
        let half = 0.5 * val;
        (half - Rounding::trunc(half)).abs() > 0.25
    }
}
