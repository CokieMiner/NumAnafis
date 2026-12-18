//! Complex Riemann zeta derivatives $\zeta^{(n)}(z)$ for integer orders
//! $1 \le n \le 2^{63} - 1$.
//!
//! Evaluates in the upper half plane ($y \ge +0$) and conjugates
//! ($\zeta^{(n)}(\bar z) = \overline{\zeta^{(n)}(z)}$). Real-axis operands
//! delegate directly to `ZetaDerivFunction::zeta_deriv_order`.
//!
//! Hot fast paths cover $1 \le n \le 35$ and $|x| < 64, 0 < y < 64$:
//! - Pole + Stieltjes disk $|z - 1| \le 2$: double-word pole term
//!   $(-1)^{n}n!/(z - 1)^{n + 1}$ plus real-coefficient Stieltjes power sum
//!   (DLMF 25.2.4, zero cancellation) for $1 \le n \le 26$ and pole-only
//!   evaluation for $27 \le n \le 35$.
//! - Direct right half-plane Dirichlet sum ($x \ge 23.5 + 0.7n$,
//!   $K \in \lbrace 4, 8, 16 \rbrace$) in double words with 91-bit phase
//!   reduction.
//!
//! All other inputs delegate to `ComplexZetaDeriv::complete`. Binary32 uses
//! single-word binary64 fast paths on $|z - 1| \le 2$ and $x \ge 16 + 0.7n$
//! ($1 \le n \le 35$) and narrows binary64 elsewhere. The proof is in
//! `complex_zeta_deriv.md`, certified by `complex_zeta_deriv.py` and
//! `zeta_deriv.py`.

use crate::types::Complex;

use super::{
    Angle, Binary, Binary32ComplexZetaDeriv, ComplexZetaFunction, DwComplex, Kernel, Multiplier,
    Power, Rounding, Tables, ZetaDeriv, ZetaDerivFunction,
};

/// Sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Complex `(NaN, NaN)` sentinel.
const NAN_COMPLEX: Complex<f64> = Complex {
    re: f64::NAN,
    im: f64::NAN,
};

/// Maximum order handled on the hot double-word fast path.
const FAST_ORDER: u64 = 35;

/// The complex Riemann zeta derivatives of one native format.
pub trait ComplexZetaDerivFunction: Sized {
    /// $\zeta^{(n)}(z)$ for the integer $n$ nearest the real part of `order`,
    /// halfway cases away from zero: NaN for a negative, nonfinite, or
    /// out-of-`i64` order.
    fn zeta_deriv(self, order: Self) -> Self;

    /// $\zeta^{(n)}(z)$ for an exact signed integer `order` ($n < 0$ returns NaN).
    fn zeta_deriv_order(self, order: i64) -> Self;
}

impl ComplexZetaDerivFunction for Complex<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded binary32 value in [0, 2^63) is an exact nonnegative i64"
    )]
    fn zeta_deriv(self, order: Self) -> Self {
        let rounded = Rounding::round(order.re);
        if !(0.0..f32::from_bits(0x5f00_0000)).contains(&rounded) {
            return Self {
                re: f32::NAN,
                im: f32::NAN,
            };
        }
        self.zeta_deriv_order(rounded as i64)
    }

    fn zeta_deriv_order(self, order: i64) -> Self {
        match order {
            0 => ComplexZetaFunction::zeta(self),
            1.. => Binary32ComplexZetaDeriv::evaluate(self, order.cast_unsigned(), ()),
            _ => Self {
                re: f32::NAN,
                im: f32::NAN,
            },
        }
    }
}

impl ComplexZetaDerivFunction for Complex<f64> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded binary64 value in [0, 2^63) is an exact nonnegative i64"
    )]
    fn zeta_deriv(self, order: Self) -> Self {
        let rounded = Rounding::round(order.re);
        if !(0.0..f64::from_bits(0x43e0_0000_0000_0000)).contains(&rounded) {
            return NAN_COMPLEX;
        }
        self.zeta_deriv_order(rounded as i64)
    }

    fn zeta_deriv_order(self, order: i64) -> Self {
        match order {
            0 => ComplexZetaFunction::zeta(self),
            1.. => Binary64ComplexZetaDeriv::evaluate(self, order.cast_unsigned(), ()),
            _ => NAN_COMPLEX,
        }
    }
}

/// Shared complex zeta-derivative fast, cold, jet, Cauchy, and RS building blocks.
#[derive(Clone, Copy, Debug)]
pub struct ComplexZetaDeriv;

/// Binary64 complex $\zeta^{(n)}(z)$ for $n \ge 1$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary64ComplexZetaDeriv;

impl Kernel for Binary64ComplexZetaDeriv {
    type First = Complex<f64>;
    type Second = u64;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, order: u64, (): ()) -> Complex<f64> {
        let sign = z.im.to_bits() & SIGN;
        let (x, y) = (z.re, z.im.abs());
        if x.is_nan() || y.is_nan() {
            return NAN_COMPLEX;
        }
        let odd = order & 1 != 0;
        if y == 0.0 {
            let re = x.zeta_deriv_order(order.cast_signed());
            return if re.is_nan() {
                NAN_COMPLEX
            } else {
                Complex { re, im: z.im }
            };
        }
        if x == f64::INFINITY && y.is_finite() {
            return Complex {
                re: f64::from_bits(if odd { SIGN } else { 0 }),
                im: 0.0_f64.copysign(z.im),
            };
        }
        if !x.is_finite() || !y.is_finite() {
            return NAN_COMPLEX;
        }
        let Complex { re, im } = eval_upper::<M>(x, y, order);
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    }
}

/// Upper half-plane ($y > 0$) binary64 complex $\zeta^{(n)}(x + iy)$ dispatcher.
#[expect(
    clippy::inline_always,
    reason = "Fast path stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_upper<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
    if order <= FAST_ORDER && y < 64.0 && x > -64.0 && x < 64.0 {
        let dx = x.two_sum(-1.0);
        let r2 = M::mul_add(dx.0, dx.0, y * y);
        if r2 <= 4.0
            && let Some(val) = stieltjes_fast::<M>(dx, y, r2, order)
        {
            return val;
        }
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        if x >= M::mul_add(0.7, nf, 23.5) {
            let limit: usize = if x >= 52.0 + nf {
                4
            } else if x >= M::mul_add(0.7, nf, 34.0) {
                8
            } else {
                16
            };
            return dirichlet_fast::<M>(x, y, order, limit);
        }
        if r2 > 4.0 && !(x < -1.0 && y <= f64::from_bits(0x3d20_0000_0000_0000)) {
            let fast = if x >= -0.5 {
                ComplexZetaDeriv::rhp_fast::<M>(x, y, order)
            } else {
                ComplexZetaDeriv::lhp_fast::<M>(x, y, order)
            };
            if let Some(val) = fast {
                return val;
            }
            if let Some(val) = ComplexZetaDeriv::cauchy_fast::<M>(x, y, order) {
                return val;
            }
        }
    }
    ComplexZetaDeriv::complete(x, y, order)
}

/// Double-word complex Pole + Stieltjes on $|z - 1| \le 2$ ($1 \le n \le 35$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn stieltjes_fast<M: Multiplier>(
    dx: (f64, f64),
    y: f64,
    r2: f64,
    order: u64,
) -> Option<Complex<f64>> {
    // Require |z - 1| >= 2^-19 so |z - 1|^{-(n+1)} stays comfortably normal in double words.
    if r2 < f64::from_bits(0x3d90_0000_0000_0000) {
        return None;
    }
    let n_ord = usize::try_from(order).unwrap_or(0);
    let inv_w = ComplexZetaDeriv::dw_crecip::<M>(dx, (y, 0.0));
    let pole_base = dw_cpow::<M>(inv_w, order + 1);
    let pole_mag = pole_base.0.0.abs().max(pole_base.1.0.abs());
    if !pole_mag.is_finite() || pole_mag > f64::from_bits(0x7000_0000_0000_0000) {
        return None;
    }
    let pole_signed = if order & 1 != 0 {
        (
            (-pole_base.0.0, -pole_base.0.1),
            (-pole_base.1.0, -pole_base.1.1),
        )
    } else {
        pole_base
    };
    let fac: (f64, f64) = Tables::ZETA_DERIV_FACTORIALS
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])
        .into();
    if order >= 27 {
        let re = M::double_product_norm(fac, pole_signed.0);
        let im = M::double_product_norm(fac, pole_signed.1);
        // Mirror the cold pole-only classification: a component more than
        // `pole_gap(order)` bits below the dominant norm is uncertified by
        // the pole term alone (its true value comes from $h^{(n)}$), so it
        // is NaN rather than the pole's exact $\pm 0$.
        let norm_exp = re.0.exponent().max(im.0.exponent());
        let gap = ComplexZetaDeriv::pole_gap(order);
        let round_component = |comp: (f64, f64)| -> f64 {
            if comp.0 == 0.0 || comp.0.exponent() < norm_exp - gap {
                f64::NAN
            } else {
                comp.0 + comp.1
            }
        };
        return Some(Complex {
            re: round_component(re),
            im: round_component(im),
        });
    }
    let lead: (f64, f64) = Tables::ZETA_DERIV_STIELTJES
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])
        .into();
    let mut sum_re = lead;
    let mut sum_im = (0.0_f64, 0.0_f64);
    let mut w_pow = ((1.0_f64, 0.0_f64), (0.0_f64, 0.0_f64));
    let mut binom = 1.0_f64;
    let eps = f64::from_bits(0x3b80_0000_0000_0000);
    let limit = 52_usize.saturating_sub(n_ord);
    for j_idx in 1..limit {
        w_pow = ComplexZetaDeriv::dw_cmul::<M>(w_pow, (dx, (y, 0.0)));
        binom = (binom * f64::from(u32::try_from(n_ord + j_idx).unwrap_or(0)))
            / f64::from(u32::try_from(j_idx).unwrap_or(1));
        let coeff: (f64, f64) = Tables::ZETA_DERIV_STIELTJES
            .get(n_ord + j_idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let scaled = M::scale_double(binom, coeff);
        let term_re = M::double_product_norm(scaled, w_pow.0);
        let term_im = M::double_product_norm(scaled, w_pow.1);
        sum_re = f64::double_sum(sum_re, term_re);
        sum_im = f64::double_sum(sum_im, term_im);
        let re_scale = pole_signed.0.0.abs().max(sum_re.0.abs());
        let im_scale = pole_signed.1.0.abs().max(sum_im.0.abs());
        if j_idx >= 6 && term_re.0.abs() < re_scale * eps && term_im.0.abs() < im_scale * eps {
            break;
        }
    }
    let tot_re = f64::double_sum(pole_signed.0, sum_re);
    let tot_im = f64::double_sum(pole_signed.1, sum_im);
    let res_re = M::double_product_norm(fac, tot_re.0.two_sum(tot_re.1));
    let res_im = M::double_product_norm(fac, tot_im.0.two_sum(tot_im.1));
    Some(Complex {
        re: res_re.0 + res_re.1,
        im: res_im.0 + res_im.1,
    })
}

/// Fast double-word complex Dirichlet sum on $x \ge 23.5 + 0.7n$, $0 < y < 64$, $1 \le n \le 35$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dirichlet_fast<M: Multiplier>(x: f64, y: f64, order: u64, limit: usize) -> Complex<f64> {
    let mut sum_re = (0.0_f64, 0.0_f64);
    let mut sum_im = (0.0_f64, 0.0_f64);
    for idx in 2..=limit {
        let log_k: (f64, f64) = Tables::ZETA_DERIV_LOGS
            .get(idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let (eh, el) = M::scale_double(-x, log_k);
        let mag = M::double_product_norm(
            ZetaDeriv::dw_pow::<M>(log_k, order),
            Power::reduce_sum::<M>(eh, el).pair(),
        );
        // e^{-i y ln k} = cos(y ln k) - i sin(y ln k) with 91-bit linear low-word shift.
        let (ph_hi, ph_lo) = M::scale_double(y, log_k);
        let [(sh, sl), (ch, cl)] = Angle::radians::<M>(ph_hi).sine_cosine::<M>();
        let cos_dw = ch.two_sum(M::mul_add(-ph_lo, sh, cl));
        let sin_dw = sh.two_sum(M::mul_add(ph_lo, ch, sl));
        sum_re = f64::double_sum(sum_re, M::double_product_norm(mag, cos_dw));
        sum_im = f64::double_sum(sum_im, M::double_product_norm(mag, (-sin_dw.0, -sin_dw.1)));
    }
    let (re, im) = (sum_re.0 + sum_re.1, sum_im.0 + sum_im.1);
    if order & 1 != 0 {
        Complex { re: -re, im: -im }
    } else {
        Complex { re, im }
    }
}

/// Double-word complex integer power $(a + ib)^{p}$ by binary exponentiation.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dw_cpow<M: Multiplier>(mut base: DwComplex, mut power: u64) -> DwComplex {
    let mut acc: DwComplex = ((1.0, 0.0), (0.0, 0.0));
    while power != 0 {
        if power & 1 != 0 {
            acc = ComplexZetaDeriv::dw_cmul::<M>(acc, base);
        }
        power >>= 1;
        if power != 0 {
            base = ComplexZetaDeriv::dw_cmul::<M>(base, base);
        }
    }
    acc
}
