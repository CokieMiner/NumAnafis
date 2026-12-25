//! The complex Riemann zeta function $\zeta(z)$.
//!
//! Evaluates in the upper half plane ($y \ge +0$) and conjugates
//! ($\zeta(\bar z) = \overline{\zeta(z)}$). Real-axis operands delegate
//! directly to `ZetaFunction::zeta`.
//! - $(-1.5, 16.5) \times (0, 4]$, $(-1.5, 1.5] \times (4, 64)$, and
//!   $(-64, -1.5]$ cone ($y \le 0.35|c|$): precomputed Taylor-Goertzel and
//!   direct strip Horner (`ComplexZetaSeries`).
//! - $x \ge 55$: $\operatorname{Re}\zeta(z) = 1$; $\operatorname{Im}\zeta(z)$
//!   sums $-k^{-x}\sin(y\ln k)$ for $k \le 5$ (or `FixedPower` for $x \ge 1000$
//!   or $y \ge 2^{30}$), underflowing cleanly for $x \ge 1076$.
//! - $16.5 \le x < 55$, $y < 2^{30}$: prime-factored single-word Dirichlet sum
//!   ($N \le 18$, compensated sum).
//! - $[1.5, 16.5) \times (4, 64]$ and $[-1/2, 16.5) \times [64, 256]$:
//!   prime-factored Euler-Maclaurin (DLMF 25.2.9, $N \le 22$ hot, $N = 84$ cold).
//! - $-64 < x < -1/2$, $2^{-399} \le y \le 256$ outside the LHP cone and strip:
//!   functional equation $\zeta(z) = \chi(z)\overline{\zeta((1 - x) + iy)}$.
//! - High $|y| > 256$ or $x \le -64$: delegates to `complex_zeta_rs.rs`.
//!
//! Binary32 uses the single-word `ComplexZetaF32::eval` path on
//! $(-64, 55) \times (0, 64)$ and narrows binary64 elsewhere. The proof is in
//! `complex_zeta.md`, `complex_zeta_series.md`, and `complex_zeta_f32.md`.

use crate::types::Complex;

use super::{
    Angle, Binary, ComplexGamma, ComplexZetaF32, ComplexZetaSeries, DirichletFixed, FarLhp,
    FarRhpFixed, Kernel, Multiplier, Power, RS_T_MAX, RiemannSiegel, Rounding, Tables, Wide,
    ZetaFunction,
};

/// The sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// $2^{30}$: fast phase reduction limit before delegating to `FixedPower`.
const PHASE_LIMIT: f64 = 1_073_741_824.0;

/// $2^{-399}$ and probe height $2^{-200}$ for LHP tiny-$y$ linearization.
const TINY_SINE_Y: f64 = f64::from_bits(0x2700_0000_0000_0000);
const PROBE_Y: f64 = f64::from_bits(0x3370_0000_0000_0000);

/// Complex `(NaN, NaN)` sentinel.
const NAN_COMPLEX: Complex<f64> = Complex {
    re: f64::NAN,
    im: f64::NAN,
};

/// The complex Riemann zeta function of one native format. Derivatives are
/// the separate `ComplexZetaDerivFunction` trait in `zeta_deriv`.
pub trait ComplexZetaFunction: Sized {
    /// $\zeta(z)$, conjugate-symmetric: real `zeta` on the axis, NaN at $1$,
    /// $-\infty$, finite $x \pm i\infty$, and the uncomputable critical strip
    /// ($-6 < \operatorname{Re} z < 7$, $|\operatorname{Im} z| > 2^{28}$);
    /// $1 \pm 0i$ at $+\infty + iy$.
    fn zeta(self) -> Self;
}

impl ComplexZetaFunction for Complex<f32> {
    #[inline]
    fn zeta(self) -> Self {
        Binary32ComplexZeta::evaluate(self, (), ())
    }
}

impl ComplexZetaFunction for Complex<f64> {
    #[inline]
    fn zeta(self) -> Self {
        Binary64ComplexZeta::evaluate(self, (), ())
    }
}

/// Binary64 $\zeta(z)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexZeta;

impl Kernel for Binary64ComplexZeta {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let sign = z.im.to_bits() & SIGN;
        let (x, y) = (z.re, z.im.abs());
        if x.is_nan() || y.is_nan() {
            return NAN_COMPLEX;
        }
        if y == 0.0 {
            let re = x.zeta();
            return if re.is_nan() {
                NAN_COMPLEX
            } else {
                Complex { re, im: z.im }
            };
        }
        if x == f64::INFINITY {
            return Complex {
                re: 1.0,
                im: 0.0_f64.copysign(z.im),
            };
        }
        if !x.is_finite() || !y.is_finite() {
            return NAN_COMPLEX;
        }
        let Complex { re, im } = eval_upper::<M>(x, y);
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    }
}

/// Binary32 $\zeta(z)$: single-word binary64 path on the moderate rectangle,
/// narrowed binary64 elsewhere.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexZeta;

impl Kernel for Binary32ComplexZeta {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        if z.im == 0.0 {
            let re = z.re.zeta();
            return if re.is_nan() {
                Complex {
                    re: f32::NAN,
                    im: f32::NAN,
                }
            } else {
                Complex { re, im: z.im }
            };
        }
        let sign = z.im.to_bits() & 0x8000_0000;
        let (x, y) = (f64::from(z.re), f64::from(z.im).abs());
        if y > 0.0
            && y < 64.0
            && x > -64.0
            && x < 55.0
            && let Some(val) = ComplexZetaF32::eval::<M>(x, y)
        {
            let im32 = val.im as f32;
            return Complex {
                re: val.re as f32,
                im: f32::from_bits(im32.to_bits() ^ sign),
            };
        }
        let wide = Complex {
            re: f64::from(z.re),
            im: f64::from(z.im),
        }
        .zeta();
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Upper half-plane $\zeta(x + iy)$ for finite $x$ and finite $y > 0$.
/// Hot inline paths are `core_dw` and `lhp_dw`; larger $|y|$, $x \ge 16.5$,
/// and off-cone reflection dispatch to separate `Kernel`s to keep the hot
/// instruction footprint inside L1i/op-cache.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_upper<M: Multiplier>(x: f64, y: f64) -> Complex<f64> {
    if x > -1.5 && x < 16.5 && y <= 4.0 {
        let [re, im] = ComplexZetaSeries::core_dw::<M>(x, y);
        Complex {
            re: re.0 + re.1,
            im: im.0 + im.1,
        }
    } else if x > -1.5 && x <= 1.5 && y < 64.0 {
        let [re, im] = ComplexZetaSeries::strip_dw::<M>(x, y);
        Complex {
            re: re.0 + re.1,
            im: im.0 + im.1,
        }
    } else if x >= -0.5 {
        let [re, im] = ComplexZetaRhp::evaluate(x, y, 0.0);
        Complex {
            re: re.0 + re.1,
            im: im.0 + im.1,
        }
    } else if x > -64.0 && y >= TINY_SINE_Y {
        if x <= -1.5
            && let Some([re, im]) = ComplexZetaSeries::lhp_dw::<M>(x, y)
        {
            return Complex {
                re: re.0 + re.1,
                im: im.0 + im.1,
            };
        }
        if y <= 256.0 {
            let [re, im] = ComplexZetaReflect::evaluate(x, y, ());
            Complex {
                re: re.0 + re.1,
                im: im.0 + im.1,
            }
        } else {
            FarLhp::evaluate_cold(x, y, ComplexZetaRhp::evaluate)
        }
    } else if x > -64.0 && y < TINY_SINE_Y {
        TinyY::evaluate_cold(x, y, ())
    } else {
        FarLhp::evaluate_cold(x, y, ComplexZetaRhp::evaluate)
    }
}

/// Out-of-line FMA-dispatched RHP kernel ($x \ge -1/2$, $y > 4$ or $x \ge 16.5$).
#[derive(Clone, Copy, Debug)]
struct ComplexZetaRhp;

impl Kernel for ComplexZetaRhp {
    type First = f64;
    type Second = f64;
    type Third = f64;
    type Output = [(f64, f64); 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, x_low: f64) -> [(f64, f64); 2] {
        if x < 16.5 && y <= 4.0 && x_low == 0.0 {
            ComplexZetaSeries::core_dw::<M>(x, y)
        } else if x >= 55.0 {
            if x < 1000.0 && y < PHASE_LIMIT {
                let limit = match (x >= 115.0, x >= 96.0) {
                    (true, _) => 2,
                    (_, true) => 3,
                    _ => 5,
                };
                let mut pow = [[(0.0_f64, 0.0_f64); 2]; 6];
                pow[1] = [(1.0, 0.0), (0.0, 0.0)];
                let mut im = (0.0_f64, 0.0_f64);
                for k in 2..=limit {
                    let [t_re, t_im] = next_dirichlet::<M>(k, x, x_low, y, &pow);
                    if let Some(slot) = pow.get_mut(k) {
                        *slot = [t_re, t_im];
                    }
                    im = f64::double_sum(im, t_im);
                }
                [(1.0, 0.0), im]
            } else {
                let Complex { re, im } = FarRhpFixed::evaluate_cold((x, x_low), y, ());
                [(re, 0.0), (im, 0.0)]
            }
        } else if x >= 16.5 && y < PHASE_LIMIT {
            let limit = match (x >= 32.0, x >= 22.0) {
                (true, _) => 6,
                (_, true) => 10,
                _ => 18,
            };
            dirichlet_sum_fast::<M>(x, x_low, y, limit)
        } else if x >= 1.5 && y <= 64.0 {
            let (n, m_terms) = match (y <= 8.0, y <= 16.0, y <= 32.0) {
                (true, _, _) => (10_usize, 18_usize),
                (_, true, _) => (12_usize, 20_usize),
                (_, _, true) => (16_usize, 23_usize),
                _ => (22_usize, 33_usize),
            };
            EulerMaclaurin::<23>::run::<M>((x, x_low), y, (n, m_terms))
        } else if y <= 256.0 {
            EulerMaclaurin::<85>::evaluate_outlined((x, x_low), y, (84, 36))
        } else if x >= 14.0 {
            DirichletFixed::evaluate_cold((x, x_low), y, ())
        } else if y <= RS_T_MAX && (x < 7.0 || y <= 262_144.0) {
            // Riemann-Siegel takes -1/2 <= x < 14 (complex_zeta_rs.md); above
            // 2^18 the Dirichlet series is cheaper and stays in the far-RHP tier.
            RiemannSiegel::evaluate_cold((x, x_low), y, ())
        } else if x >= 7.0 {
            DirichletFixed::evaluate_cold((x, x_low), y, ())
        } else {
            [(f64::NAN, 0.0), (f64::NAN, 0.0)]
        }
    }
}

/// Out-of-line FMA-dispatched reflection kernel ($-64 < x < -1/2$ outside LHP cone).
#[derive(Clone, Copy, Debug)]
struct ComplexZetaReflect;

impl Kernel for ComplexZetaReflect {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = [(f64, f64); 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (): ()) -> [(f64, f64); 2] {
        let (w_re, w_re_low) = 1.0_f64.two_sum(-x);
        let Some(([(lg_re, lg_re_low), (lg_im, lg_im_low)], _turns)) =
            ComplexGamma::right::<M, false>((w_re, w_re_low), (y, 0.0))
        else {
            let Complex { re, im } = FarLhp::evaluate_cold(x, y, ComplexZetaRhp::evaluate);
            return [(re, 0.0), (im, 0.0)];
        };
        let [log_pi, log_pi_low] = Tables::LOG_PI;
        let (real_log, real_log_low) = M::scale_double(x, Tables::LOG_TWO_PI.into());
        let (imag_log, imag_log_low) = M::scale_double(y, Tables::LOG_TWO_PI.into());

        let (r1, re1) = lg_re.two_sum(real_log);
        let (r2, re2) = r1.two_sum(-log_pi);
        let env_re = r2.two_sum((re1 + re2) + ((lg_re_low + real_log_low) - log_pi_low));
        let (i1, ie1) = (-lg_im).two_sum(imag_log);
        let env_im = i1.two_sum(ie1 + (-lg_im_low + imag_log_low));

        let [chi_re, chi_im] = ComplexZetaSeries::exp_times_sine_dw::<M>(x, y, env_re, env_im);
        let [z_re, z_im] = ComplexZetaRhp::evaluate(w_re, y, w_re_low);
        M::double_complex_product([chi_re, chi_im], [z_re, (-z_im.0, -z_im.1)])
    }
}

/// Prime-factored Euler–Maclaurin on $-1/2 \le x < 16.5$, $4 < y \le 256$.
/// Called inline for `CAP = 23` ($N \le 22$) and outlined for `CAP = 85`
/// ($N = 84, M = 36$) so the 2.7 KB power buffer stays out of `ComplexZetaRhp`.
#[derive(Clone, Copy, Debug)]
struct EulerMaclaurin<const CAP: usize>;

impl<const CAP: usize> Kernel for EulerMaclaurin<CAP> {
    type First = (f64, f64);
    type Second = f64;
    type Third = (usize, usize);
    type Output = [(f64, f64); 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the FMA-enabled dispatcher (inline for CAP=23, outlined for CAP=85)"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, x_low): (f64, f64),
        y: f64,
        (n, m_terms): (usize, usize),
    ) -> [(f64, f64); 2] {
        let mut pow = [[(0.0_f64, 0.0_f64); 2]; CAP];
        pow[1] = [(1.0, 0.0), (0.0, 0.0)];
        let mut sum_re = (1.0_f64, 0.0_f64);
        let mut sum_im = (0.0_f64, 0.0_f64);
        let mut np_re = (0.0_f64, 0.0_f64);
        let mut np_im = (0.0_f64, 0.0_f64);
        for k in 2..=n {
            let [t_re, t_im] = next_dirichlet::<M>(k, x, x_low, y, &pow);
            if k < n {
                if let Some(slot) = pow.get_mut(k) {
                    *slot = [t_re, t_im];
                }
                sum_re = f64::double_sum(sum_re, t_re);
                sum_im = f64::double_sum(sum_im, t_im);
            } else {
                np_re = t_re;
                np_im = t_im;
            }
        }
        sum_re = f64::double_sum(sum_re, (0.5 * np_re.0, 0.5 * np_re.1));
        sum_im = f64::double_sum(sum_im, (0.5 * np_im.0, 0.5 * np_im.1));

        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "n <= 84 converts exactly to f64"
        )]
        let nf = n as f64;
        let inv_n = M::double_reciprocal((nf, 0.0));
        let inv_n2 = M::double_product_norm(inv_n, inv_n);

        let c1_n = M::double_product_norm(Tables::ZETA_EM_C1.into(), inv_n);
        let [mut t_re, mut t_im] = M::double_complex_product(
            [
                M::double_product_norm(c1_n, (x, x_low)),
                M::scale_double(y, c1_n),
            ],
            [np_re, np_im],
        );
        let (mut em_re, mut em_im) = (t_re, t_im);
        let y2 = M::two_product(y, y);
        for (idx, &rho) in Tables::ZETA_EM_RATIOS.iter().take(m_terms - 1).enumerate() {
            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "2*idx + 1 <= 71 converts exactly to f64"
            )]
            let k0 = (2 * idx + 1) as f64;
            let x0_raw = x.two_sum(k0);
            let x0 = (x0_raw.0, x0_raw.1 + x_low);
            let x1_raw = x0.0.two_sum(1.0);
            let x1 = (x1_raw.0, x1_raw.1 + x0.1);
            let f_re = f64::double_difference(M::double_product_norm(x0, x1), y2);
            let f_im = M::scale_double(y, f64::double_sum(x0, x1));
            let scale = M::double_product_norm(rho.into(), inv_n2);
            [t_re, t_im] = M::double_complex_product(
                [t_re, t_im],
                [
                    M::double_product_norm(f_re, scale),
                    M::double_product_norm(f_im, scale),
                ],
            );
            em_re = f64::double_sum(em_re, t_re);
            em_im = f64::double_sum(em_im, t_im);
        }
        sum_re = f64::double_sum(sum_re, em_re);
        sum_im = f64::double_sum(sum_im, em_im);

        let (gap_hi, gap_err) = x.two_sum(-1.0);
        let gap = gap_hi.two_sum(gap_err + x_low);
        let (inv_denom, _) = ComplexZetaSeries::inv_norm_dw::<M>(gap, y);
        let inv_re = M::double_product_norm(gap, inv_denom);
        let inv_im = M::double_product_norm((-y, 0.0), inv_denom);
        let [quot_re, quot_im] = M::double_complex_product(
            [M::scale_double(nf, np_re), M::scale_double(nf, np_im)],
            [inv_re, inv_im],
        );
        [
            f64::double_sum(sum_re, quot_re),
            f64::double_sum(sum_im, quot_im),
        ]
    }
}

/// Tiny-$y$ linearization on $(-64, -1.5]$ ($y < 2^{-399}$): exact real part
/// plus scaled $y \cdot \zeta'(x)$ via probe height $2^{-200}$.
#[derive(Clone, Copy, Debug)]
struct TinyY;

impl Kernel for TinyY {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (): ()) -> Complex<f64> {
        let [_, probe_im] = ComplexZetaSeries::lhp_dw::<M>(x, PROBE_Y)
            .unwrap_or_else(|| ComplexZetaReflect::evaluate(x, PROBE_Y, ()));
        Complex {
            re: x.zeta(),
            im: Wide::new(probe_im, 200)
                .times::<M>(Wide::new((y, 0.0), 0))
                .round(),
        }
    }
}

/// Prime-factored single-word Dirichlet sum for $16.5 \le x < 55$, $\text{limit} \le 18$:
/// since $2^{-16.5} u < 2^{-69.5}$, single-word $k^{-z}$ with compensated summation
/// keeps total error below $2^{-65}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dirichlet_sum_fast<M: Multiplier>(x: f64, x_low: f64, y: f64, limit: usize) -> [(f64, f64); 2] {
    let mut pow = [[0.0_f64; 2]; 19];
    pow[1] = [1.0, 0.0];
    let mut re = (1.0_f64, 0.0_f64);
    let mut im = (0.0_f64, 0.0_f64);
    for k in 2..=limit {
        let prime_idx = usize::from(Tables::ZETA_SPF.get(k).copied().unwrap_or(255));
        let factor = usize::from(Tables::ZETA_PRIMES.get(prime_idx).copied().unwrap_or(1));
        let [tr, ti] = if factor < k {
            let [lr, li] = pow.get(factor).copied().unwrap_or_default();
            #[expect(
                clippy::integer_division,
                reason = "factor divides k exactly by construction of ZETA_SPF"
            )]
            let [rr, ri] = pow.get(k / factor).copied().unwrap_or_default();
            M::complex_product([lr, li], [rr, ri])
        } else {
            let [log_hi, log_lo, turns_hi, turns_lo] = Tables::ZETA_PRIME_LOGS
                .get(prime_idx)
                .copied()
                .unwrap_or_default();
            let (mag_raw, mag_err) = M::two_product(-x, log_hi);
            let (exp_hi, exp_lo) =
                mag_raw.two_sum(M::mul_add(-x_low, log_hi, M::mul_add(-x, log_lo, mag_err)));
            let mag = Power::exponential_sum::<M>(exp_hi, exp_lo);
            let (ang_raw, ang_low) = M::scale_double(-y, (turns_hi, turns_lo));
            let (phase_hi, phase_lo) = ang_raw.two_sum(ang_low);
            let even = 2.0 * Rounding::round(0.5 * phase_hi);
            let (red_hi, red_lo) = (phase_hi - even).two_sum(phase_lo);
            let [(sh, sl), (ch, cl)] = Angle::half_turns::<M>(red_hi).sine_cosine::<M>();
            let delta = red_lo * Tables::PI[0];
            let cos_v = ch + M::mul_add(-sh, delta, cl);
            let sin_v = sh + M::mul_add(ch, delta, sl);
            [mag * cos_v, mag * sin_v]
        };
        if let Some(slot) = pow.get_mut(k) {
            *slot = [tr, ti];
        }
        re = f64::double_sum(re, (tr, 0.0));
        im = f64::double_sum(im, (ti, 0.0));
    }
    [re, im]
}

/// Compute $k^{-x - iy}$ for $2 \le k \le 84$: prime-factored multiplication for
/// composites, precomputed $(\ln p, \ln p/\pi)$ for primes.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn next_dirichlet<M: Multiplier>(
    term_idx: usize,
    x: f64,
    x_low: f64,
    y: f64,
    pow: &[[(f64, f64); 2]],
) -> [(f64, f64); 2] {
    let prime_idx = usize::from(Tables::ZETA_SPF.get(term_idx).copied().unwrap_or(255));
    let factor = usize::from(Tables::ZETA_PRIMES.get(prime_idx).copied().unwrap_or(1));
    if factor < term_idx {
        let [l_re, l_im] = pow.get(factor).copied().unwrap_or_default();
        #[expect(
            clippy::integer_division,
            reason = "factor divides term_idx exactly by construction of ZETA_SPF"
        )]
        let quotient = term_idx / factor;
        let [r_re, r_im] = pow.get(quotient).copied().unwrap_or_default();
        return M::double_complex_product([l_re, l_im], [r_re, r_im]);
    }
    let [log_hi, log_lo, turns_hi, turns_lo] = Tables::ZETA_PRIME_LOGS
        .get(prime_idx)
        .copied()
        .unwrap_or_default();
    let (mag_raw, mag_err) = M::two_product(-x, log_hi);
    let (exp_hi, exp_lo) =
        mag_raw.fast_two_sum(M::mul_add(-x_low, log_hi, M::mul_add(-x, log_lo, mag_err)));
    let (mag_hi, mag_lo) = Power::reduce_sum::<M>(exp_hi, exp_lo).pair();
    let (ang_raw, ang_low) = M::scale_double(-y, (turns_hi, turns_lo));
    let (phase_hi, phase_lo) = ang_raw.fast_two_sum(ang_low);
    let even = 2.0 * Rounding::round(0.5 * phase_hi);
    let (red_hi, red_lo) = (phase_hi - even).two_sum(phase_lo);
    let [(sh, sl), (ch, cl)] = Angle::half_turns::<M>(red_hi).sine_cosine::<M>();
    let delta = red_lo * Tables::PI[0];
    let cl_corr = M::mul_add(-sh, delta, cl);
    let sl_corr = M::mul_add(ch, delta, sl);
    let (re_h, re_e) = M::two_product(mag_hi, ch);
    let (im_h, im_e) = M::two_product(mag_hi, sh);
    [
        re_h.two_sum(M::mul_add(mag_hi, cl_corr, M::mul_add(mag_lo, ch, re_e))),
        im_h.two_sum(M::mul_add(mag_hi, sl_corr, M::mul_add(mag_lo, sh, im_e))),
    ]
}
