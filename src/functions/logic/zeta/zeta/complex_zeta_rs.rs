//! High-$|t|$ Gaussian-trapezoidal Riemann-Siegel, far-RHP Dirichlet series,
//! and fixed-point functional equation $\chi(z)$ for complex $\zeta(z)$.
//!
//! All paths operate in the upper half plane ($y > 0$) using `FixedPower`
//! (1216-bit fixed-point exponent windows) and hardware FMA when available so
//! every finite binary64 input outside the uncomputable strip
//! ($-6 < x < 7$, $|y| > 2^{28}$) is evaluated without intermediate overflow
//! or phase loss.
//!
//! The proof is in `complex_zeta_rs.md` and `complex_zeta.py` certifies the
//! tables, strip/tail bounds, Dirichlet remainders, and logarithm truncation.

use core::f64::consts::FRAC_1_SQRT_2;

use crate::types::Complex;

use super::{
    Angle, Bearing, Beta, Binary, ComplexGamma, FixedPower, Kernel, Multiplier, NATURAL_LOGARITHM,
    Power, Reduction, Root, Rounding, Tables, Wide,
};

/// A complex value represented as double-word `(re, im)` pairs.
type ComplexDw = [(f64, f64); 2];

/// The sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Maximum imaginary height inside the critical strip $-6 < x < 7$: $2^{28}$.
pub const RS_T_MAX: f64 = 268_435_456.0;

/// Quadrature step $h = 1/24$ and half-count $M = 84$ ($|r| \le 3.5$).
const RS_H: f64 = 1.0 / 24.0;
const RS_M: i32 = 84;

/// $1/3$ and $1/5$ as double words (for 104-bit $2\operatorname{atanh} u$).
const THIRD: [f64; 2] = [
    f64::from_bits(0x3fd5_5555_5555_5555),
    f64::from_bits(0x3c75_5555_5555_5555),
];
const FIFTH: [f64; 2] = [
    f64::from_bits(0x3fc9_9999_9999_999a),
    f64::from_bits(0xbc69_9999_9999_999a),
];

/// $2^{-399}$: below it `0.5 * y` drops below `ComplexGamma::sine`'s floor.
const TINY_SINE_Y: f64 = f64::from_bits(0x2700_0000_0000_0000);

/// Direct Dirichlet series $\sum_{k=1}^{N} k^{-x - iy}$ via `FixedPower`
/// for $x \ge 7$ and $y > 256$ (all finite $y < 2^{1024}$).
#[derive(Clone, Copy, Debug)]
pub struct DirichletFixed;

impl Kernel for DirichletFixed {
    type First = (f64, f64);
    type Second = f64;
    type Third = ();
    type Output = ComplexDw;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, x_low): (f64, f64), y: f64, (): ()) -> ComplexDw {
        if x >= 55.0 {
            let Complex { re, im } = FarRhpFixed::evaluate_cold((x, x_low), y, ());
            return [(re, 0.0), (im, 0.0)];
        }
        let limit: usize = if x >= 32.0 {
            6
        } else if x >= 22.0 {
            10
        } else if x >= 16.0 {
            20
        } else if x >= 12.0 {
            52
        } else if x >= 9.0 {
            256
        } else {
            1750
        };
        let mut re = Wide::new((1.0, 0.0), 0);
        let mut im = Wide::new((0.0, 0.0), 0);
        for k in 2..=limit {
            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "k <= 1750 converts exactly to f64"
            )]
            let kf = k as f64;
            let [t_re, t_im] = FixedPower::exponential_wide::<M>(
                &[((kf, 0.0), (0.0, 0.0), 0, &[(-x, -y), (-x_low, 0.0)])],
                &[],
            );
            re = re.plus(t_re);
            im = im.plus(t_im);
        }
        [re.pair(0), im.pair(0)]
    }
}

/// $\zeta(x + iy)$ for $x \ge 55$, $y > 0$ when $x \ge 1000$ or $y \ge 2^{30}$:
/// real part is $1$; imaginary part sums $-k^{-x}\sin(y\ln k)$ via `FixedPower`.
#[derive(Clone, Copy, Debug)]
pub struct FarRhpFixed;

impl Kernel for FarRhpFixed {
    type First = (f64, f64);
    type Second = f64;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, x_low): (f64, f64), y: f64, (): ()) -> Complex<f64> {
        if x >= 1076.0 {
            return Complex { re: 1.0, im: 0.0 };
        }
        let limit: usize = if x >= 115.0 {
            2
        } else if x >= 96.0 {
            3
        } else {
            5
        };
        let mut im = Wide::new((0.0, 0.0), 0);
        for k in 2..=limit {
            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "k <= 5 converts exactly to f64"
            )]
            let kf = k as f64;
            let [_, term_im] = FixedPower::exponential_wide::<M>(
                &[((kf, 0.0), (0.0, 0.0), 0, &[(-x, -y), (-x_low, 0.0)])],
                &[],
            );
            im = im.plus(term_im);
        }
        Complex {
            re: 1.0,
            im: im.round(),
        }
    }
}

/// $\zeta(x + iy)$ for $-1/2 \le x < 14$ and $256 < y \le 2^{28}$ by the
/// Gaussian-trapezoidal Riemann-Siegel formula:
/// $\zeta(s) = \mathcal{R}(s) + \chi(s)\overline{\mathcal{R}(1 - \bar s)}$.
#[derive(Clone, Copy, Debug)]
pub struct RiemannSiegel;

impl Kernel for RiemannSiegel {
    type First = (f64, f64);
    type Second = f64;
    type Third = ();
    type Output = ComplexDw;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, x_low): (f64, f64), y: f64, (): ()) -> ComplexDw {
        let [tau0, tau1, tau2] = Tables::TWO_PI_TRIPLE;
        let a = Root::sqrt(y / tau0);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "6 <= a <= 6536.3 on 256 < y <= 2^28"
        )]
        let n_int = a as usize;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "n_int <= 6536 converts exactly to f64"
        )]
        let w0 = (n_int as f64) + 0.5;

        let ([s1_re, s1_im], [s2_re, s2_im]) = main_sums::<M>((x, x_low), y, n_int);

        // Contour integral I1, I2 along w = w0 + e^{i*pi/4} r with h = 1/24, |j| <= 84.
        let ln_w0 = ComplexZetaCold::ln_dw::<M>((w0, 0.0));
        let [(bcos_h, bcos_l), (bsin_h, bsin_l)] = phase_cos_sin::<M>(y, ln_w0, 0.25);
        let (bcos, bsin) = (bcos_h + bcos_l, bsin_h + bsin_l);

        // Exact delta = (2 pi w0^2 - y) / w0 using triple-word 2 pi and exact w0^2 (< 2^26).
        let w0_sq = w0 * w0;
        let (tw0, tw0_err) = M::two_product(tau0, w0_sq);
        let (diff_hi, diff_err) = tw0.two_sum(-y);
        let diff_lo = diff_err + M::mul_add(tau1, w0_sq, M::mul_add(tau2, w0_sq, tw0_err));
        let delta = (diff_hi + diff_lo) / w0;
        let t_over_w0_sq = y / w0_sq;
        let t_over_w0_sq_low = M::exact_mul_add(-t_over_w0_sq, w0_sq, y) / w0_sq;

        let (acc1, acc2) = trap_quadrature::<M>(x, y, w0, delta, (t_over_w0_sq, t_over_w0_sq_low));
        let sign_n = if n_int & 1 == 0 { -1.0 } else { 1.0 };
        let (p1_re, p1_im) = (sign_n * bcos, sign_n * bsin);
        let (oh, oe) = 1.0_f64.two_sum(-x);
        let one_minus_x = oh.two_sum(oe - x_low);
        let (e1_hi, e1_lo) = M::double_product((-x, -x_low), ln_w0);
        let (s1_h, s1_l) = e1_hi.two_sum(e1_lo);
        let s1_dw = Power::reduce_sum::<M>(s1_h, s1_l).pair();
        let (e2_hi, e2_lo) = M::double_product((-one_minus_x.0, -one_minus_x.1), ln_w0);
        let (s2_h, s2_l) = e2_hi.two_sum(e2_lo);
        let s2_dw = Power::reduce_sum::<M>(s2_h, s2_l).pair();
        let (scale1, scale2) = (s1_dw.0 + s1_dw.1, s2_dw.0 + s2_dw.1);
        let [a1_re, a1_im] = M::complex_product([acc1.re, acc1.im], [p1_re, p1_im]);
        let [a2_re, a2_im] = M::complex_product([acc2.re, acc2.im], [p1_re, p1_im]);
        let r1_re = Wide::new(s1_re, 0).plus(Wide::new((scale1 * a1_re, 0.0), 0));
        let r1_im = Wide::new(s1_im, 0).plus(Wide::new((scale1 * a1_im, 0.0), 0));
        let r2_re = Wide::new(s2_re, 0).plus(Wide::new((scale2 * a2_re, 0.0), 0));
        let r2_im = Wide::new(s2_im, 0)
            .plus(Wide::new((scale2 * a2_im, 0.0), 0))
            .negated();
        let ([raw_chi_re, raw_chi_im], parity) = ChiFixed::evaluate_cold((x, x_low), y, ());
        let chi = if parity != 0 {
            [raw_chi_re.negated(), raw_chi_im.negated()]
        } else {
            [raw_chi_re, raw_chi_im]
        };
        let [prod_re, prod_im] = Wide::complex_product::<M>(chi, [r2_re, r2_im]);
        [r1_re.plus(prod_re).pair(0), r1_im.plus(prod_im).pair(0)]
    }
}

/// $\zeta(x + iy)$ for $x < 1/2$, $y > 0$ outside the fast LHP rectangle:
/// $\zeta(z) = \chi(z)\overline{\zeta((1 - x) + iy)}$ using `FixedPower`
/// so overflow, near-axis cancellation, and astronomical $|x|, y$ are exact.
#[derive(Clone, Copy, Debug)]
pub struct FarLhp;

impl Kernel for FarLhp {
    type First = f64;
    type Second = f64;
    type Third = fn(f64, f64, f64) -> ComplexDw;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, rhp: fn(f64, f64, f64) -> ComplexDw) -> Complex<f64> {
        if x > -6.0 && y > RS_T_MAX {
            return Complex {
                re: f64::NAN,
                im: f64::NAN,
            };
        }
        // When 1 - x >= 115, |zeta(1 - z) - 1| < 2^-115: chi(z) alone is exact.
        let ([chi_re, chi_im], parity) = ChiFixed::evaluate_cold((x, 0.0), y, ());
        if x <= -114.0 {
            return Complex {
                re: f64::from_bits(chi_re.round().to_bits() ^ parity),
                im: f64::from_bits(chi_im.round().to_bits() ^ parity),
            };
        }
        let (w_re, w_re_low) = 1.0_f64.two_sum(-x);
        let [z_re, z_im] = rhp(w_re, y, w_re_low);
        if z_re.0.is_nan() || z_im.0.is_nan() {
            return Complex {
                re: f64::NAN,
                im: f64::NAN,
            };
        }
        let [prod_re, prod_im] = Wide::complex_product::<M>(
            [chi_re, chi_im],
            [Wide::new(z_re, 0), Wide::new((-z_im.0, -z_im.1), 0)],
        );
        Complex {
            re: f64::from_bits(prod_re.round().to_bits() ^ parity),
            im: f64::from_bits(prod_im.round().to_bits() ^ parity),
        }
    }
}

/// Shared high-$|t|$ helper namespace for `zeta` and `zeta_deriv`.
#[derive(Clone, Copy, Debug)]
pub struct ComplexZetaCold;

impl ComplexZetaCold {
    /// 104-bit natural logarithm $\ln(x + x_{l})$ for a positive normal
    /// binary64 double word via $x = 2^{e}m$, $c = 1 + k/32$,
    /// $u = (m - c)/(m + c)$, $|u| \le 2^{-7}$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn ln_dw<M: Multiplier>((x, x_low): (f64, f64)) -> (f64, f64) {
        let exp_bin = x.exponent();
        let mantissa = x.scale(-exp_bin);
        let index_f = Rounding::round(32.0 * (mantissa - 1.0));
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "0 <= index_f <= 32 for mantissa in [1, 2)"
        )]
        let index = index_f as usize;
        let center = M::mul_add(0.03125, index_f, 1.0);
        let num = mantissa - center;
        let (den, den_low) = mantissa.two_sum(center);
        let raw_u = num / den;
        let rem = M::exact_mul_add(-raw_u, den, num);
        let (arg, arg_low) = raw_u.two_sum(M::mul_add(-raw_u, den_low, rem) / den);

        let (sq, sq_err) = M::two_product(arg, arg);
        let sq_low = M::mul_add(2.0 * arg, arg_low, sq_err);
        let (cub, cub_err) = M::two_product(sq, arg);
        let cub_low = M::mul_add(sq, arg_low, M::mul_add(sq_low, arg, cub_err));
        let (fifth, fifth_err) = M::two_product(cub, sq);
        let fifth_low = M::mul_add(cub, sq_low, M::mul_add(cub_low, sq, fifth_err));

        let (t3, t3_err) = M::two_product(cub, THIRD[0]);
        let t3_low = M::mul_add(cub, THIRD[1], M::mul_add(cub_low, THIRD[0], t3_err));
        let (t5, t5_err) = M::two_product(fifth, FIFTH[0]);
        let t5_low = M::mul_add(fifth, FIFTH[1], M::mul_add(fifth_low, FIFTH[0], t5_err));
        let tail = (fifth * sq)
            * M::mul_add(
                sq,
                M::mul_add(sq, M::mul_add(sq, 1.0 / 13.0, 1.0 / 11.0), 1.0 / 9.0),
                1.0 / 7.0,
            );

        let (a1, e1) = arg.two_sum(t3);
        let (a2, e2) = a1.two_sum(t5);
        let (atanh_hi, atanh_lo) = a2.two_sum(((e1 + e2) + (arg_low + t3_low)) + (t5_low + tail));
        let (s_hi, s_lo) = (2.0 * atanh_hi, 2.0 * atanh_lo);

        let [tab_hi, tab_lo] = Tables::ZETA_LN_ATN.get(index).copied().unwrap_or_default();
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "|exp_bin| <= 1024 converts exactly to f64"
        )]
        let (el_hi, el_lo) = M::scale_double(exp_bin as f64, Tables::LN_2.into());

        let (r1, re1) = el_hi.two_sum(tab_hi);
        let (r2, re2) = r1.two_sum(s_hi);
        let base = r2.two_sum(((re1 + re2) + (el_lo + tab_lo)) + s_lo);
        if x_low == 0.0 {
            base
        } else {
            f64::double_sum_norm(base, (x_low / x, 0.0))
        }
    }
}

/// Compensated sums $S_{1} = \sum_{n=1}^{N} n^{-x - iy}$ and
/// $S_{2} = \sum_{n=1}^{N} n^{-(1-x) - iy}$ with 104-bit phase reduction.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn main_sums<M: Multiplier>(
    (x, x_low): (f64, f64),
    y: f64,
    n_max: usize,
) -> (ComplexDw, ComplexDw) {
    let mut s1_re = (1.0_f64, 0.0_f64);
    let mut s1_im = (0.0_f64, 0.0_f64);
    let mut s2_re = (1.0_f64, 0.0_f64);
    let mut s2_im = (0.0_f64, 0.0_f64);
    let (oh, oe) = 1.0_f64.two_sum(-x);
    let one_minus_x = oh.two_sum(oe - x_low);
    for n in 2..=n_max {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "n <= 6536 converts exactly to f64"
        )]
        let ln_n = ComplexZetaCold::ln_dw::<M>((n as f64, 0.0));
        let [cos_dw, sin_dw] = phase_cos_sin::<M>(y, ln_n, 0.0);
        let (e1_hi, e1_lo) = M::double_product((-x, -x_low), ln_n);
        let (s1_h, s1_l) = e1_hi.two_sum(e1_lo);
        let m1 = Power::reduce_sum::<M>(s1_h, s1_l).pair();
        let (e2_hi, e2_lo) = M::double_product((-one_minus_x.0, -one_minus_x.1), ln_n);
        let (s2_h, s2_l) = e2_hi.two_sum(e2_lo);
        let m2 = Power::reduce_sum::<M>(s2_h, s2_l).pair();
        for (acc, mag, trig) in [
            (&mut s1_re, m1, cos_dw),
            (&mut s1_im, m1, sin_dw),
            (&mut s2_re, m2, cos_dw),
            (&mut s2_im, m2, sin_dw),
        ] {
            *acc = f64::double_sum(*acc, M::double_product(mag, trig));
        }
    }
    ([s1_re, s1_im], [s2_re, s2_im])
}

/// Gaussian-trapezoidal quadrature of the shifted Riemann-Siegel contour integral
/// for $j = -84, \dots, 84$ ($h = 1/24$).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn trap_quadrature<M: Multiplier>(
    x: f64,
    y: f64,
    w0: f64,
    delta: f64,
    (t_w02, t_w02_low): (f64, f64),
) -> (Complex<f64>, Complex<f64>) {
    let mut a1_re = (0.0_f64, 0.0_f64);
    let mut a1_im = (0.0_f64, 0.0_f64);
    let mut a2_re = (0.0_f64, 0.0_f64);
    let mut a2_im = (0.0_f64, 0.0_f64);
    let inv_w0 = 1.0 / w0;
    let one_minus_x = 1.0 - x;
    for j in -RS_M..=RS_M {
        let r = f64::from(j) * RS_H;
        let z_comp = r * FRAC_1_SQRT_2;
        let (ln1p_re, ln1p_im, cub_re, cub_im) = log1p_cubic::<M>(z_comp * inv_w0);
        // Leading quadratic term -i t (-q^2 / 2) = -t / (2 w0^2) * r^2 (purely real).
        let half_r2 = 0.5 * r * r;
        let quad_re = -M::mul_add(t_w02, half_r2, t_w02_low * half_r2);
        let base_re = M::mul_add(y, cub_im, M::mul_add(-delta, z_comp, quad_re));
        let base_im = M::mul_add(delta, z_comp, -y * cub_re);
        let [w_re, w_im] = Tables::ZETA_RS_WEIGHTS
            .get(usize::try_from(j.unsigned_abs()).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let (c1_re, c1_im) = weighted_exp::<M>(
            M::mul_add(-x, ln1p_re, base_re),
            M::mul_add(-x, ln1p_im, base_im),
            w_re,
            w_im,
        );
        let (c2_re, c2_im) = weighted_exp::<M>(
            M::mul_add(-one_minus_x, ln1p_re, base_re),
            M::mul_add(-one_minus_x, ln1p_im, base_im),
            w_re,
            w_im,
        );
        a1_re = f64::double_sum(a1_re, (c1_re, 0.0));
        a1_im = f64::double_sum(a1_im, (c1_im, 0.0));
        a2_re = f64::double_sum(a2_re, (c2_re, 0.0));
        a2_im = f64::double_sum(a2_im, (c2_im, 0.0));
    }
    (
        Complex {
            re: a1_re.0 + a1_re.1,
            im: a1_im.0 + a1_im.1,
        },
        Complex {
            re: a2_re.0 + a2_re.1,
            im: a2_im.0 + a2_im.1,
        },
    )
}

/// $\chi(x + iy) = 2^{z}\pi^{z-1}\sin(\pi z/2)\Gamma(1 - z)$ via `FixedPower`,
/// returning `([re, im], parity_sign_bit)` valid whenever $\max(1 - x, y) \ge 12$.
/// Outlined as a cold `Kernel` so `RiemannSiegel` and `FarLhp` share one
/// instantiation and keep the 3 KB `FixedPower` buffer off their stack frames.
#[derive(Clone, Copy, Debug)]
struct ChiFixed;

impl Kernel for ChiFixed {
    type First = (f64, f64);
    type Second = f64;
    type Third = ();
    type Output = ([Wide; 2], u64);

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, x_low): (f64, f64), y: f64, (): ()) -> ([Wide; 2], u64) {
        let (oh, oe) = 1.0_f64.two_sum(-x);
        let (w_re, w_re_low) = oh.two_sum(oe - x_low);
        let [(mu_re, mu_re_low), (mu_im, mu_im_low)] =
            ComplexGamma::correction::<M>(w_re, w_re_low, y);
        let mut power = FixedPower::new();
        power.base(
            (w_re, w_re_low),
            (-y, 0.0),
            0,
            &[(0.5, 0.0), (-x, -y), (-x_low, 0.0)],
        );
        power.pi_scaled(x, y, Some(&Tables::ZETA_LOG_TWO_PI_FIXED));
        power.pi_scaled(x_low, 0.0, Some(&Tables::ZETA_LOG_TWO_PI_FIXED));
        power.pi_scaled(-0.5, 0.0, Some(&Tables::ZETA_LOG_TWO_PI_FIXED));
        power.term(x, y, 0);
        power.term(x_low, 0.0, 0);
        power.term(-1.0, 0.0, 0);
        power.term(mu_re, -mu_im, 0);
        power.term(mu_re_low, -mu_im_low, 0);
        if y >= 24.0 {
            power.pi_scaled(0.5 * y, 0.5, None);
            power.pi_scaled(0.0, -0.5 * x, None);
            power.pi_scaled(0.0, -0.5 * x_low, None);
            return (power.finish_wide::<M>(), 0);
        }
        // y < 24: x <= -64 (or |x| large). Reduce x/2 = k + g, |g| <= 1/2.
        let half_x = 0.5 * x;
        let k = Rounding::round(half_x);
        let g = half_x - k;
        let k_parity = Beta::parity(k);
        power.base((2.0, 0.0), (0.0, 0.0), 0, &[(1.0, 0.0)]);
        if g == 0.0 {
            // sin(pi(2k + i y)/2) = (-1)^k * i * sinh(pi y / 2): exact phase +pi/2.
            if y >= TINY_SINE_Y {
                let ([(s_re, s_re_low), _], s_parity) =
                    ComplexGamma::sine::<M, false>((0.0, 0.0), (0.5 * y, 0.0));
                power.term(s_re, 0.0, 0);
                power.term(s_re_low, 0.0, 0);
                power.pi_scaled(0.0, 0.5, None);
                return (power.finish_wide::<M>(), k_parity ^ s_parity);
            }
            power.base((y, 0.0), (0.0, 0.0), 0, &[(1.0, 0.0)]);
            power.base(Tables::PI.into(), (0.0, 0.0), 0, &[(1.0, 0.0)]);
            power.base((2.0, 0.0), (0.0, 0.0), 0, &[(-1.0, 0.0)]);
            power.pi_scaled(0.0, 0.5, None);
            return (power.finish_wide::<M>(), k_parity);
        }
        if y >= TINY_SINE_Y {
            let ([(s_re, s_re_low), (s_im, s_im_low)], s_parity) =
                ComplexGamma::sine::<M, false>((g, 0.0), (0.5 * y, 0.0));
            let (im_hi, im_lo) = if g.abs().to_bits() == 0.5_f64.to_bits() {
                (0.0, 0.0)
            } else {
                (s_im, s_im_low)
            };
            power.term(s_re, im_hi, 0);
            power.term(s_re_low, im_lo, 0);
            (power.finish_wide::<M>(), k_parity ^ s_parity)
        } else {
            // sin(pi(g + i y/2)) = sin(pi g) * (1 + i (pi y / 2) cot(pi g)).
            let [(sh, sl), (ch, cl)] = Angle::half_turns::<M>(g).sine_cosine::<M>();
            let s_sum = sh + sl;
            let s_tail = (sh - s_sum) + sl;
            let s_parity = s_sum.to_bits() & SIGN;
            let abs_s = s_sum.abs();
            let abs_s_low = f64::from_bits(s_tail.to_bits() ^ s_parity);
            power.base((abs_s, abs_s_low), (0.0, 0.0), 0, &[(1.0, 0.0)]);
            let cot = (ch + cl) / s_sum;
            power.pi_scaled(0.0, 0.5 * y * cot, None);
            (power.finish_wide::<M>(), k_parity ^ s_parity)
        }
    }
}

/// Double-word $(\cos, \sin)$ of $-y \cdot (\ln_{\text{hi}} + \ln_{\text{lo}}) + \pi \cdot \text{offset}$
/// via 104-bit half-turn modular reduction and first-order residual shift.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn phase_cos_sin<M: Multiplier>(y: f64, ln: (f64, f64), offset: f64) -> ComplexDw {
    let (raw_q, raw_q_lo) = M::double_product(ln, Tables::INV_PI.into());
    let quot = raw_q.two_sum(raw_q_lo);
    let (p_hi, p_lo) = M::scale_double(-y, quot);
    let (phase_hi, phase_lo) = p_hi.two_sum(p_lo);
    let even = 2.0 * Rounding::round(0.5 * phase_hi);
    let (base, err) = (phase_hi - even).two_sum(offset);
    let (red_hi, red_lo) = base.two_sum(err + phase_lo);
    let [(sh, sl), (ch, cl)] = Angle::half_turns::<M>(red_hi).sine_cosine::<M>();
    let delta = red_lo * Tables::PI[0];
    [
        ch.two_sum(M::mul_add(-sh, delta, cl)),
        sh.two_sum(M::mul_add(ch, delta, sl)),
    ]
}

/// `(ln(1 + q), ln(1 + q) - q + q^2/2)` for $q = u(1 + i)$ ($|q| < 0.55$).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn log1p_cubic<M: Multiplier>(u: f64) -> (f64, f64, f64, f64) {
    if 2.0 * u * u < 0.0625 {
        // |q| < 0.25: Horner for sum_{m=3}^{24} (-1)^{m-1} q^{m-3} / m, times q^3.
        let (mut sr, mut si) = (0.0_f64, 0.0_f64);
        let mut m = 24_i32;
        while m >= 3 {
            let next_r = u * (sr - si);
            let next_i = u * (sr + si);
            let coeff = if m & 1 == 1 {
                1.0 / f64::from(m)
            } else {
                -1.0 / f64::from(m)
            };
            sr = next_r + coeff;
            si = next_i;
            m -= 1;
        }
        // q^2 = 2 u^2 i, q^3 = 2 u^3 (-1 + i).
        let c = 2.0 * u * u * u;
        let [cub_re, cub_im] = M::complex_product([-c, c], [sr, si]);
        (u + cub_re, M::mul_add(-u, u, u) + cub_im, cub_re, cub_im)
    } else {
        let xr = 1.0 + u;
        let mod_sq = M::mul_add(xr, xr, u * u);
        let (log_hi, log_lo) =
            Reduction::new::<M, NATURAL_LOGARITHM>(mod_sq.to_bits()).extended::<M>(-0.0);
        let ln1p_re = M::mul_add(0.5, log_lo, 0.5 * log_hi);
        let (ang_hi, ang_lo) = Bearing::extended::<M>(u.abs(), xr);
        let ln1p_im = (ang_hi + ang_lo).copysign(u);
        (ln1p_re, ln1p_im, ln1p_re - u, M::mul_add(u, u, ln1p_im - u))
    }
}

/// `exp(er + i*ei) * (wr + i*wi)` using `Power::exponential_wide` and `Angle::radians`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn weighted_exp<M: Multiplier>(er: f64, ei: f64, wr: f64, wi: f64) -> (f64, f64) {
    if er < -746.0 {
        return (0.0, 0.0);
    }
    let mag = Power::exponential_wide::<M>(er, 0.0);
    let [(sh, sl), (ch, cl)] = Angle::radians::<M>(ei).sine_cosine::<M>();
    M::complex_product([mag * (ch + cl), mag * (sh + sl)], [wr, wi]).into()
}
