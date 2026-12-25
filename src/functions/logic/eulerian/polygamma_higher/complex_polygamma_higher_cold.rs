//! Cold high-order evaluation of complex polygamma $\psi^{(n)}(x + iy)$ for
//! $y \ge +0$ and all integer orders $3 \le n \le 2^{63} - 1$.
//!
//! Handles NaNs, the real axis, and infinities in
//! `CompleteComplexHigherPolygamma`, dispatches orders $3 \le n \le 320$ to
//! `ComplexWideComplete` (`complex_polygamma_higher_wide.rs`), and evaluates
//! orders $n \ge 321$ via unit-scaled 32-term Euler–Maclaurin ($|z| \ge R_{n}$),
//! bridged `[Wide; 2]` sums ($321 \le n < 16384$, $|z| < R_{n}$), or 5-term
//! `FixedPower` Hurwitz sums ($n \ge 16384$, $|z| \le \frac{1}{2}\sqrt{s}$)
//! coupled to `FixedPower::exponential_wide` (`FixedComplexScale`) so all
//! multi-term sums stay in `[Wide; 2]` and round once. The proof is in
//! `complex_polygamma_higher_cold.md`.

use crate::types::Complex;

use super::{
    Binary, Binary64HigherPolygamma, BridgedComplexUnit, BridgedFourierLhp, ComplexEm,
    ComplexHigherPolygamma, ComplexWedgeOverflow, ComplexWideComplete, FixedPower, FourierLhpHigh,
    Gamma, HalfLineFourier, HigherPolygamma, HurwitzTerm, HurwitzTerms, Kernel, LowerFourierLhp,
    Multiplier, NATURAL_LOGARITHM, PoleWindowOverflow, Reduction, Rounding, Tables, Wide,
};

/// Order and integer-spacing thresholds (`complex_polygamma_higher_cold.md`).
const WIDE_ORDER: u64 = 320;
const BRIDGED_ORDER: u64 = 16_384;
const INTEGERS: f64 = f64::from_bits(0xc330_0000_0000_0000);
const NAN_COMPLEX: Complex<f64> = Complex {
    re: f64::NAN,
    im: f64::NAN,
};

/// Cold boundary, axis, infinity, and high-order dispatch ($y \ge +0$),
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct CompleteComplexHigherPolygamma;

impl Kernel for CompleteComplexHigherPolygamma {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
        if x.is_nan() || y.is_nan() {
            return NAN_COMPLEX;
        }
        if y == 0.0 {
            let re = Binary64HigherPolygamma::evaluate(x, order, ());
            return Complex {
                re,
                im: if re.is_nan() { re } else { 0.0 },
            };
        }
        if x == f64::NEG_INFINITY {
            return NAN_COMPLEX;
        }
        if x == f64::INFINITY {
            let odd = order & 1 != 0;
            return Complex {
                re: if odd { 0.0 } else { -0.0 },
                im: if odd { -0.0 } else { 0.0 },
            };
        }
        if y == f64::INFINITY {
            let side = x - 0.5;
            let (re, im) = match order & 3 {
                0 => (-0.0, -0.0_f64.copysign(side)),
                1 => (0.0_f64.copysign(side), -0.0),
                2 => (0.0, 0.0_f64.copysign(side)),
                _ => (-0.0_f64.copysign(side), 0.0),
            };
            return Complex { re, im };
        }
        let g = if x >= 0.5 || x <= INTEGERS {
            0.0
        } else {
            x - Rounding::round(x)
        };
        let half_line = x.to_bits() == 0.5_f64.to_bits();
        let upper_fourier = (half_line || (x < 0.5 && order > WIDE_ORDER)) && {
            let (n_high, n_low) = Wide::split_u64(order);
            y >= M::mul_add(0.125, n_high + n_low, 9.0)
        };
        let mut value = if order <= WIDE_ORDER {
            ComplexWideComplete::evaluate_cold((x, g), y, order)
        } else if x < 0.5 {
            return LhpHighComplete::evaluate_cold((x, g), (y, upper_fourier), order);
        } else {
            let (s_high, s_low) = Wide::split_u64(order + 1);
            if y <= (x / (s_high + s_low)).scale(-59) {
                let re = HigherPolygamma::positive_complete::<M>(x, 0.0, order);
                let im = HigherPolygamma::scaled_positive_complete::<M>(x, 0.0, order + 1, y)
                    .copysign(-re);
                return Complex { re, im };
            }
            match RhpHigh::evaluate_cold((x, 0.0), y, (order, 0)) {
                Some([re, im]) => Complex {
                    re: re.round(),
                    im: im.round(),
                },
                None => {
                    ComplexWedgeOverflow::evaluate_cold(x, y, (order, half_line && upper_fourier))
                }
            }
        };
        if half_line && upper_fourier {
            let component = HalfLineFourier::evaluate_cold(y, order, ());
            if order & 1 != 0 {
                value.re = component;
            } else {
                value.im = component;
            }
        }
        value
    }
}

/// Out-of-line cold dispatcher for right-half-plane
/// $\psi^{(n)}(x + x_{l} + iy)\cdot 2^{\sigma}$ in `[Wide; 2]` for $n \ge 321$
/// and $x \ge 1/2$; returns `None` in the $n \ge 16384$ super-overflow wedge.
#[derive(Clone, Copy, Debug)]
pub struct RhpHigh;

impl Kernel for RhpHigh {
    type First = (f64, f64);
    type Second = f64;
    type Third = (u64, i128);
    type Output = Option<[Wide; 2]>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, x_low): (f64, f64),
        y: f64,
        (order, shift): (u64, i128),
    ) -> Option<[Wide; 2]> {
        let odd = order & 1 != 0;
        let s = order + 1;
        let s_pair = Wide::split_u64(s);
        let s_approx = s_pair.0 + s_pair.1;
        let rad = M::mul_add(11.0 / 32.0, s_approx, 9.0);
        let direct = order >= BRIDGED_ORDER;
        if ComplexHigherPolygamma::hypot_ge::<M>(x, y, rad) {
            return Some(eval_rhp_high::<M>(
                (x, x_low),
                y,
                order,
                shift,
                true,
                direct,
                0.0,
                rad,
            ));
        }
        let mod_sq = if direct { M::mul_add(x, x, y * y) } else { 0.0 };
        if direct && mod_sq > 0.25 * s_approx {
            return None;
        }
        if !odd || x_low != 0.0 || x.to_bits() != y.to_bits() {
            return Some(eval_rhp_high::<M>(
                (x, x_low),
                y,
                order,
                shift,
                false,
                direct,
                mod_sq,
                rad,
            ));
        }

        // On the diagonal z^-s lies on an axis. Evaluate the other component
        // at z + 1 so it cannot be lost relative to that first term.
        let quarter = (s >> 1) & 3;
        let leading = if direct && shift == 0 {
            let sign = if matches!(quarter, 1 | 2) { -1.0 } else { 1.0 };
            Wide::new((sign, 0.0), 2048)
        } else {
            let full = eval_rhp_high::<M>((x, x_low), y, order, shift, false, direct, mod_sq, rad);
            if quarter & 1 == 0 { full[0] } else { full[1] }
        };
        let w = x.two_sum(1.0);
        let tail_asymptotic = !direct && ComplexHigherPolygamma::hypot_ge::<M>(w.0, y, rad);
        let tail_mod_sq = if direct {
            M::mul_add(w.0, w.0, y * y)
        } else {
            0.0
        };
        let mut result = eval_rhp_high::<M>(
            w,
            y,
            order,
            shift,
            tail_asymptotic,
            direct,
            tail_mod_sq,
            rad,
        );
        if quarter & 1 == 0 {
            result[0] = leading;
        } else {
            result[1] = leading;
        }
        Some(result)
    }
}

/// Out-of-line cold dispatcher for high-order LHP ($x < 1/2$, $n > 320$),
/// keeping LHP reflection logic out of `CompleteComplexHigherPolygamma`.
#[derive(Clone, Copy, Debug)]
struct LhpHighComplete;

impl Kernel for LhpHighComplete {
    type First = (f64, f64);
    type Second = (f64, bool);
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, g): (f64, f64),
        (y, upper_fourier): (f64, bool),
        order: u64,
    ) -> Complex<f64> {
        if upper_fourier {
            return FourierLhpHigh::evaluate_cold((x, g), y, order).unwrap_or(NAN_COMPLEX);
        }
        if let Some(val) = lhp_high::<M>(x, g, y, order) {
            return val;
        }
        if order >= BRIDGED_ORDER
            && let Some(signs) = PoleWindowOverflow::evaluate_cold((x, g), y, order)
        {
            return ComplexHigherPolygamma::dominant_reflection(x, y, order, signs);
        }
        NAN_COMPLEX
    }
}

/// Outlined 5-term `HurwitzTerms` unit sum for $n \ge 16384$, keeping
/// `FixedPower` buffers off `RhpHigh`'s stack frame.
#[derive(Clone, Copy, Debug)]
struct DirectHurwitzUnit;

impl Kernel for DirectHurwitzUnit {
    type First = (f64, f64);
    type Second = f64;
    type Third = (f64, f64);
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: (f64, f64), y: f64, s_pair: (f64, f64)) -> [Wide; 2] {
        let mut sum = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let terms = HurwitzTerms::new(a, y, s_pair, false);
        for k in 1..=5 {
            let [re, im] = HurwitzTerm::evaluate_cold(&terms, k, ());
            sum = [sum[0].plus(re), sum[1].plus(im)];
        }
        sum
    }
}

/// Outlined $(-1)^{n + 1}\Gamma(m)z^{-m}U\cdot 2^{\sigma}$ in `[Wide; 2]`
/// via `FixedPower::exponential_wide`, keeping `FixedPower` off `RhpHigh` and
/// `LhpHighComplete`.
#[derive(Clone, Copy, Debug)]
struct FixedComplexScale;

impl Kernel for FixedComplexScale {
    type First = ((f64, f64), f64);
    type Second = (u64, [Wide; 2]);
    type Third = (i128, bool);
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, y): ((f64, f64), f64),
        (power, unit): (u64, [Wide; 2]),
        (shift, order_odd): (i128, bool),
    ) -> [Wide; 2] {
        let (m_hi, m_lo) = Wide::split_u64(power);
        let (m_sum, m_err) = m_hi.two_sum(m_lo);
        let (mu, mu_low) = Gamma::correction::<M>(m_sum, m_err);
        let [c0, c1] = Tables::LOG_ROOT_TWO_PI;
        let u_shift = if unit[0].high() == 0.0 {
            unit[1].exponent()
        } else if unit[1].high() == 0.0 {
            unit[0].exponent()
        } else {
            unit[0].exponent().max(unit[1].exponent())
        };
        let u_re = unit[0].pair(-u_shift);
        let u_im = unit[1].pair(-u_shift);
        let raw = FixedPower::exponential_wide::<M>(
            &[
                (
                    (m_sum, m_err),
                    (0.0, 0.0),
                    0,
                    &[(m_hi, 0.0), (m_lo - 0.5, 0.0)],
                ),
                (x, (y, 0.0), 0, &[(-m_hi, 0.0), (-m_lo, 0.0)]),
                (u_re, u_im, u_shift, &[(1.0, 0.0)]),
                (
                    (1.0, 0.0),
                    (0.0, 0.0),
                    1,
                    &ComplexHigherPolygamma::shift_factors(shift),
                ),
            ],
            &[
                (-m_hi, 0.0, 0),
                (-m_lo, 0.0, 0),
                (c0, 0.0, 0),
                (c1, 0.0, 0),
                (mu, 0.0, 0),
                (mu_low, 0.0, 0),
            ],
        );
        if order_odd {
            raw
        } else {
            [raw[0].negated(), raw[1].negated()]
        }
    }
}

impl ComplexHigherPolygamma {
    /// Exact integer shift $\sigma$ placing $n!|a + iy|^{-(n + 1)}\cdot 2^{\sigma}$
    /// near $2^{500}$ when its binary exponent leaves $[-900, 900]$, paired with its
    /// opposite `i64` exponent offset (capped to $\sigma \le 1600$ and
    /// $-\sigma \le 4000$ when `CAP` is `true`).
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sum_shift<M: Multiplier, const CAP: bool>(order: u64, a: f64, y: f64) -> (i128, i64) {
        let s = order + 1;
        let (s_hi, s_lo) = Wide::split_u64(s);
        let (s_sum, s_err) = s_hi.two_sum(s_lo);
        let (gamma_hi, gamma_lo) = Gamma::lgamma::<M, true>(s_sum, s_err);
        let bin_m = a.abs().max(y).exponent();
        let (au, yu) = (a.scale(-bin_m), y.scale(-bin_m));
        let (mh, ml) = M::sum_of_squares(au, yu);
        let (mod_hi, mod_lo) =
            Reduction::new::<M, NATURAL_LOGARITHM>(mh.to_bits()).extended_sum::<M>(ml);
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "Binary64 exponent in [-1074, 1023] converts without rounding"
        )]
        let bin_f = bin_m as f64;
        let base_ln = M::double_product_norm((bin_f, 0.0), Tables::LN_2.into());
        let half_lm = (0.5 * mod_hi, 0.5 * mod_lo);
        let (ln_z_h, ln_z_e) = base_ln.0.two_sum(half_lm.0);
        let ln_z = ln_z_h.fast_two_sum(ln_z_e + (base_ln.1 + half_lm.1));
        let s_ln_z = M::double_product_norm((s_sum, s_err), ln_z);
        let total_ln = Wide::new((gamma_hi, gamma_lo), 0).plus(Wide::new(s_ln_z, 0).negated());
        let raw = Self::log_shift::<M>(total_ln);
        if CAP {
            let shift = raw.min(1600);
            (shift, i64::try_from((-shift).min(4000)).unwrap_or(4000))
        } else {
            let fallback = if raw < 0 { i64::MAX } else { i64::MIN };
            (raw, i64::try_from(-raw).unwrap_or(fallback))
        }
    }

    /// Uncapped integer shift placing a natural-log magnitude `Wide` near $500\ln 2$
    /// outside $[-900, 900]$ binades, using both words of $\log_{2}$ so high-order
    /// exponents never round coarsely.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Each log2 word lies in (-2^75, 2^75); integer truncation suffices for scaling"
    )]
    #[inline(always)]
    pub fn log_shift<M: Multiplier>(log_magnitude: Wide) -> i128 {
        let (hi, lo) = log_magnitude
            .over::<M>(Wide::new(Tables::LN_2.into(), 0))
            .pair(0);
        let estimate = hi as i128 + lo as i128;
        if (-900..=900).contains(&estimate) {
            0
        } else {
            500 - estimate
        }
    }

    /// Two exact `FixedPower` factors summing to the integer shift $|\sigma| < 2^{75}$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        clippy::inline_always,
        reason = "The signed high and nonnegative low limbs have at most 43 and 32 significant bits"
    )]
    #[inline(always)]
    pub fn shift_factors(shift: i128) -> [(f64, f64); 2] {
        let hi = (shift >> 32) as f64 * 4_294_967_296.0;
        let lo = (shift & 0xffff_ffff) as f64;
        [(hi, 0.0), (lo, 0.0)]
    }
}

/// Evaluate one right-half-plane high-order term via asymptotic EM, direct Hurwitz, or bridged sum.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "Internal helper factoring the three rhp_high evaluation sites"
)]
#[inline(always)]
fn eval_rhp_high<M: Multiplier>(
    a: (f64, f64),
    y: f64,
    order: u64,
    shift: i128,
    asymptotic: bool,
    direct: bool,
    mod_sq: f64,
    rad: f64,
) -> [Wide; 2] {
    let s = order + 1;
    let (power, unit) = if asymptotic {
        let [er, ei] = ComplexEm::<32>::evaluate_cold(a, y, order);
        (order, [Wide::new(er, 0), Wide::new(ei, 0)])
    } else if direct {
        let s_pair = Wide::split_u64(s);
        let sum = if 64.0 * mod_sq >= s_pair.0 + s_pair.1 {
            DirectHurwitzUnit::evaluate_cold(a, y, s_pair)
        } else {
            [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)]
        };
        (s, sum)
    } else {
        (s, BridgedComplexUnit::evaluate_cold(a, (y, rad), order))
    };
    FixedComplexScale::evaluate_cold((a, y), (power, unit), (shift, order & 1 != 0))
}

/// Left half-plane ($x < 1/2$) for $n \ge 321$ below the upper Fourier region.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn lhp_high<M: Multiplier>(x: f64, g: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    let odd = order & 1 != 0;
    let s_pair = Wide::split_u64(order + 1);
    let integer = g == 0.0;
    let half = g.abs().to_bits() == 0.5_f64.to_bits();
    let s_approx = s_pair.0 + s_pair.1;
    if (integer || half) && y <= (0.5 / s_approx).scale(-59) {
        return Some(near_real_pole_line::<M>(x, y, order, integer));
    }
    if !integer && !half && y < 1.0 && s_approx * y.scale(24) <= g.abs() {
        let sign_neg_g = f64::INFINITY.copysign(-g);
        return Some(if odd {
            Complex {
                re: f64::INFINITY,
                im: sign_neg_g,
            }
        } else {
            Complex {
                re: sign_neg_g,
                im: f64::INFINITY,
            }
        });
    }
    if y * y > 0.25 * s_approx {
        if order < BRIDGED_ORDER {
            return BridgedFourierLhp::evaluate_cold((x, g), y, order);
        }
        return Some(LowerFourierLhp::evaluate_cold((x, g), y, order));
    }
    if integer {
        return pole_line_high::<M>(x, y, order);
    }
    if half {
        return half_line_high::<M>(x, y, order);
    }
    if x > -0.5 {
        return shifted_lhp_high::<M>(x, y, order);
    }
    let unit_one = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
    let (shift, unshift) = ComplexHigherPolygamma::sum_shift::<M, true>(order, g, y);
    let u = 1.0_f64.two_sum(-x);
    let plus_g = 1.0_f64.two_sum(g);
    let minus_g = 1.0_f64.two_sum(-g);
    let mut pole =
        FixedComplexScale::evaluate_cold(((g, 0.0), y), (order + 1, unit_one), (shift, odd));
    let zero = unit_one[1];
    let diagonal = odd && g.abs().to_bits() == y.to_bits();
    let regular_scale = if diagonal {
        // The closest pole has one exactly zero component. Anchor the regular sum
        // for that component at the nearest remaining pole.
        let (reg_shift, reg_unshift) =
            ComplexHigherPolygamma::sum_shift::<M, true>(order, plus_g.0.min(minus_g.0), y);
        if order & 3 == 1 {
            pole[0] = zero;
        } else {
            pole[1] = zero;
        }
        (reg_shift != shift).then_some((reg_shift, reg_unshift))
    } else {
        None
    };
    let [sum_re, sum_im] = add_lhp_regular_terms(u, plus_g, minus_g, y, order, shift, pole)?;
    let [re, im] = [sum_re.scale(unshift), sum_im.scale(unshift)];
    let [out_re, out_im] = if let Some((reg_shift, reg_unshift)) = regular_scale {
        let [reg_re, reg_im] =
            add_lhp_regular_terms(u, plus_g, minus_g, y, order, reg_shift, [zero; 2])?;
        if order & 3 == 1 {
            [reg_re.scale(reg_unshift), im]
        } else {
            [re, reg_im.scale(reg_unshift)]
        }
    } else {
        [re, im]
    };
    Some(Complex {
        re: out_re.round(),
        im: out_im.round(),
    })
}

/// Add the three regular RHP reflection terms at `common_shift` to `base`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher without outlining a closure"
)]
#[inline(always)]
fn add_lhp_regular_terms(
    u: (f64, f64),
    plus_g: (f64, f64),
    minus_g: (f64, f64),
    y: f64,
    order: u64,
    common_shift: i128,
    [re, im]: [Wide; 2],
) -> Option<[Wide; 2]> {
    let [mut refl_re, mut refl_im] = RhpHigh::evaluate_cold(u, y, (order, common_shift))?;
    let [pos_re, pos_im] = RhpHigh::evaluate_cold(plus_g, y, (order, common_shift))?;
    let [mut neg_re, mut neg_im] = RhpHigh::evaluate_cold(minus_g, y, (order, common_shift))?;
    if order & 1 != 0 {
        neg_im = neg_im.negated();
        refl_re = refl_re.negated();
    } else {
        neg_re = neg_re.negated();
        refl_im = refl_im.negated();
    }
    Some([
        re.plus(pos_re).plus(neg_re).plus(refl_re),
        im.plus(pos_im).plus(neg_im).plus(refl_im),
    ])
}

/// Shift the central strip by one, keeping a vanished pole coordinate unscaled.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn shifted_lhp_high<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    let odd = order & 1 != 0;
    let unit_one = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
    let (shift, unshift) = ComplexHigherPolygamma::sum_shift::<M, true>(order, x, y);
    let (sx, sxl) = 1.0_f64.two_sum(x);
    let [reg_re, reg_im] = RhpHigh::evaluate_cold((sx, sxl), y, (order, shift))?;
    let [pole_re, pole_im] =
        FixedComplexScale::evaluate_cold(((x, 0.0), y), (order + 1, unit_one), (shift, odd));
    let [mut re, mut im] = [
        pole_re.plus(reg_re).scale(unshift),
        pole_im.plus(reg_im).scale(unshift),
    ];
    if odd && x.abs().to_bits() == y.to_bits() {
        let regular = if shift == 0 {
            [reg_re, reg_im]
        } else {
            RhpHigh::evaluate_cold((sx, sxl), y, (order, 0))?
        };
        if order & 3 == 1 {
            re = regular[0];
        } else {
            im = regular[1];
        }
    }
    Some(Complex {
        re: re.round(),
        im: im.round(),
    })
}

/// Nonpositive-integer vertical lines $z = -m + iy$ ($g = 0, m \ge 0$ integer)
/// for $n \ge 321$ and $0 < y \le \frac{1}{2}\sqrt{n + 1}$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn pole_line_high<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    let odd = order & 1 != 0;
    let (u, ul) = 1.0_f64.two_sum(-x);
    let (s_hi, s_lo) = Wide::split_u64(order + 1);
    let s_approx = s_hi + s_lo;
    if order >= BRIDGED_ORDER && y * y <= 0.25 * s_approx {
        if y <= (u / s_approx).scale(-59) {
            return Some(near_real_pole_line::<M>(x, y, order, true));
        }
        let regular = if let Some([re, im]) = RhpHigh::evaluate_cold((u, ul), y, (order, 0)) {
            Complex {
                re: re.round(),
                im: im.round(),
            }
        } else {
            let zero = Wide::new((0.0, 0.0), 0);
            ComplexHigherPolygamma::reflected_wedge_overflow((u, ul), y, order, [(zero, zero); 2])
        };
        let pole = if (order & 2 == 0) == odd {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        return Some(if odd {
            Complex {
                re: pole,
                im: regular.im,
            }
        } else {
            Complex {
                re: regular.re,
                im: pole,
            }
        });
    }
    let refl_unshifted = RhpHigh::evaluate_cold((u, ul), y, (order, 0))?;
    let (shift, unshift) = ComplexHigherPolygamma::sum_shift::<M, true>(order, 0.0, y);
    let unit_one = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
    let pole_mag =
        FixedComplexScale::evaluate_cold(((y, 0.0), 0.0), (order + 1, unit_one), (shift, true))[0]
            .size();
    let base_one = if x == 0.0 && shift == 0 {
        refl_unshifted
    } else {
        RhpHigh::evaluate_cold((1.0, 0.0), y, (order, shift))?
    };
    let refl_shifted = if x == 0.0 {
        base_one
    } else if shift == 0 {
        refl_unshifted
    } else {
        RhpHigh::evaluate_cold((u, ul), y, (order, shift))?
    };
    let half_parity = if odd { (order + 1) >> 1 } else { order >> 1 };
    let pole_signed = if half_parity & 1 == 0 {
        pole_mag
    } else {
        pole_mag.negated()
    };
    let (b_part, r_part) = if odd {
        (base_one[0], refl_shifted[0])
    } else {
        (base_one[1], refl_shifted[1])
    };
    let total = if x == 0.0 {
        pole_signed.plus(b_part)
    } else {
        pole_signed.plus(b_part.plus(b_part)).plus(r_part.negated())
    };
    let pole_out = total.scale(unshift).round();
    Some(if odd {
        Complex {
            re: pole_out,
            im: refl_unshifted[1].round(),
        }
    } else {
        Complex {
            re: refl_unshifted[0].round(),
            im: pole_out,
        }
    })
}

/// Near-real integer and half-integer lines: reflect only the pole-free coordinate.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn near_real_pole_line<M: Multiplier>(x: f64, y: f64, order: u64, integer: bool) -> Complex<f64> {
    let (u, ul) = 1.0_f64.two_sum(-x);
    let odd = order & 1 != 0;
    let negative = integer && ((order & 2 == 0) == odd);
    let pole = if negative {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    if odd {
        Complex {
            re: pole,
            im: -HigherPolygamma::scaled_positive_complete::<M>(u, ul, order + 1, y),
        }
    } else {
        Complex {
            re: HigherPolygamma::positive_complete::<M>(u, ul, order),
            im: pole,
        }
    }
}

/// Half-integer vertical lines $z = -m - 1/2 + iy$ ($|g| = 1/2$, $m \ge 0$)
/// for $n \ge 321$ and $0 < y \le \frac{1}{2}\sqrt{n + 1}$, evaluating the
/// $T_{n} = 0$ component unshifted so it never underflows under pole scaling.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn half_line_high<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    let odd = order & 1 != 0;
    let (u, ul) = 1.0_f64.two_sum(-x);
    let refl_unshifted = RhpHigh::evaluate_cold((u, ul), y, (order, 0))?;
    let (shift, unshift) = ComplexHigherPolygamma::sum_shift::<M, true>(order, 0.5, y);
    let unit_one = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
    let pole =
        FixedComplexScale::evaluate_cold(((0.5, 0.0), y), (order + 1, unit_one), (shift, odd));
    let is_first = x.to_bits() == (-0.5_f64).to_bits();
    let p32 = if is_first && shift == 0 {
        refl_unshifted
    } else {
        RhpHigh::evaluate_cold((1.5, 0.0), y, (order, shift))?
    };
    let refl_shifted = if shift == 0 {
        refl_unshifted
    } else if is_first {
        p32
    } else {
        RhpHigh::evaluate_cold((u, ul), y, (order, shift))?
    };
    let (p_val, p32_val, r_val) = if odd {
        (pole[0], p32[0], refl_shifted[0])
    } else {
        (pole[1], p32[1], refl_shifted[1])
    };
    let pole_out = p_val
        .plus(p32_val)
        .scale(1)
        .plus(r_val.negated())
        .scale(unshift)
        .round();
    Some(if odd {
        Complex {
            re: pole_out,
            im: refl_unshifted[1].round(),
        }
    } else {
        Complex {
            re: refl_unshifted[0].round(),
            im: pole_out,
        }
    })
}
