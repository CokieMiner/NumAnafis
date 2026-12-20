//! Saddle-point trapezoidal quadrature for negative-degree $H_{-p}(x)$
//! ($p \ge 16$, all real $x$) and shifted all-positive upward recurrence for
//! $p \in (0, 16)$, $x \in (0, 12)$ (`hermite_saddle.md`).

use super::{
    Binary, Gamma, HermiteCold, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Tables, Wide,
};

/// $2^{24}$ and $2^{200}$: fast-path limits for negative-degree saddle quadrature.
const TWO_POW_24: f64 = f64::from_bits(0x4170_0000_0000_0000);
const TWO_POW_200: f64 = f64::from_bits(0x4c70_0000_0000_0000);

/// $2^{-8}$: below this $|s|$, $(e^{s} - 1 - s)/s^{2} = \frac{1}{2} + s P(s)$
/// avoids subtracting $s$ from `Power::minus_one`.
const SMALL_S: f64 = 0.003_906_25;

/// Saddle-point quadrature and shifted positive-recurrence kernels for
/// negative-degree $H_{-p}(x)$.
#[derive(Clone, Copy, Debug)]
pub struct HermiteSaddle;

impl HermiteSaddle {
    /// $H_{-p}(x)$ for $p \ge 16$ and finite nonzero $x$ by double-word
    /// saddle-point trapezoidal quadrature at $h = 5/16$ (or
    /// `HermiteCold::neg_saddle_huge` beyond $p \ge 2^{24}$ or $|x| \ge 2^{200}$).
    #[expect(
        clippy::inline_always,
        reason = "Saddle-point kernel stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn eval<M: Multiplier>(x: f64, p: f64) -> f64 {
        if x.abs() >= TWO_POW_200 || p >= TWO_POW_24 {
            return HermiteCold::neg_saddle_huge(x, p);
        }
        let p_dw = (p, 0.0);
        let (t0, t0_sq, n_dw) = saddle_point::<M>(x, p_dw);
        let ln_pre = saddle_log_prefactor::<M>(t0, t0_sq, n_dw, p_dw);
        if ln_pre.0 > 715.0 {
            return f64::INFINITY;
        }
        if ln_pre.0 < -755.0 {
            return 0.0;
        }
        let sig_dw = M::double_reciprocal(M::double_sqrt(n_dw));
        let ((trap_hi, trap_lo), _) = saddle_trap::<M, false>(t0_sq, p_dw, sig_dw);
        let (ln_t_hi, ln_t_lo) = Reduction::new::<M, NATURAL_LOGARITHM>(trap_hi.to_bits())
            .extended_sum::<M>(trap_lo);
        let (tot_hi, tot_lo) = f64::double_sum(ln_pre, (ln_t_hi, ln_t_lo));
        let (sum_hi, sum_lo) = tot_hi.two_sum(tot_lo);
        if sum_hi > -700.0 && sum_hi < 700.0 {
            Power::exponential_sum::<M>(sum_hi, sum_lo)
        } else {
            Power::wide_exp::<M>(sum_hi, sum_lo).round()
        }
    }

    /// Shifted saddle-point pair $(H_{-p - 1}(x), H_{-p}(x))$ in `Wide` for
    /// $p \in (0, 16)$ and $x \in (0, 12)$ via exact double-word $q = p + 16$
    /// and 16 all-positive upward steps.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn shifted_pair<M: Multiplier>(x: f64, p: f64) -> (Wide, Wide) {
        let q_dw = 16.0_f64.two_sum(p);
        let (t0, t0_sq, n_dw) = saddle_point::<M>(x, q_dw);
        let ln_pre = saddle_log_prefactor::<M>(t0, t0_sq, n_dw, q_dw);
        let sig_dw = M::double_reciprocal(M::double_sqrt(n_dw));
        let (j0, j1) = saddle_trap::<M, true>(t0_sq, q_dw, sig_dw);
        let pre = Power::wide_exp::<M>(ln_pre.0, ln_pre.1);
        let mut h_curr = pre.times(Wide::new(j0, 0));
        let mut h_prev = pre
            .times(Wide::new(j1, 0))
            .times(Wide::new(t0, 0))
            .over(Wide::new(q_dw, 0));
        let shift_base = Wide::new(q_dw, 0);
        let two_x = Wide::new((x, 0.0), 1);
        for step in 0..16_u32 {
            let k_w = shift_base.plus(Wide::new((-f64::from(step), 0.0), 0));
            let next = two_x.times(h_curr).plus(k_w.scale(1).times(h_prev));
            h_prev = h_curr;
            h_curr = next;
        }
        (h_prev, h_curr)
    }

    /// Polynomial $(e^{s} - 1 - s - s^{2}/2)/s^{3}$ for $|s| \le 2^{-8}$.
    #[expect(
        clippy::inline_always,
        reason = "Tiny polynomial helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn expm1_sub_poly<M: Multiplier>(s: f64) -> f64 {
        let [c0, c1, c2, c3, c4, c5] = Tables::HERMITE_EXPM1_SUB;
        M::mul_add(
            s,
            M::mul_add(
                s,
                M::mul_add(s, M::mul_add(s, M::mul_add(s, c5, c4), c3), c2),
                c1,
            ),
            c0,
        )
    }
}

/// Normalized double-word sum using `Binary::double_sum` and `two_sum`.
#[expect(
    clippy::inline_always,
    reason = "Tiny normalization wrapper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn sum_norm(first: (f64, f64), second: (f64, f64)) -> (f64, f64) {
    let (high, low) = f64::double_sum(first, second);
    high.two_sum(low)
}

/// Normalized double-word difference using `Binary::double_difference` and `two_sum`.
#[expect(
    clippy::inline_always,
    reason = "Tiny normalization wrapper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn diff_norm(first: (f64, f64), second: (f64, f64)) -> (f64, f64) {
    let (high, low) = f64::double_difference(first, second);
    high.two_sum(low)
}

/// Saddle point $t_{0}$, $t_{0}^{2}$, and $N = 2t_{0}^{2} + p$ as double words
/// for $|x| < 2^{200}$ and $16 \le p < 2^{24}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn saddle_point<M: Multiplier>(x: f64, p_dw: (f64, f64)) -> ((f64, f64), (f64, f64), (f64, f64)) {
    let x2 = M::two_product(x, x);
    let disc = sum_norm(x2, (2.0 * p_dw.0, 2.0 * p_dw.1));
    let r = M::double_sqrt(disc);
    let t0_raw = if x < 0.0 {
        let sum = sum_norm((-x, 0.0), r);
        (0.5 * sum.0, 0.5 * sum.1)
    } else {
        let den = sum_norm((x, 0.0), r);
        M::double_divide(p_dw, den, 1.0 / den.0)
    };
    let t0 = t0_raw.0.two_sum(t0_raw.1);
    let t0_sq = M::double_product_norm(t0, t0);
    let n_dw = sum_norm((2.0 * t0_sq.0, 2.0 * t0_sq.1), p_dw);
    (t0, t0_sq, n_dw)
}

/// $\ln\text{pre} = t_{0}^{2} + p\ln(t_{0}/p) + \frac{1}{2}\ln(p/N) - \ln\sqrt{2\pi} - \mu(p)$
/// as a normalized double word for $16 \le p < 2^{24}$ and $|x| < 2^{200}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn saddle_log_prefactor<M: Multiplier>(
    t0: (f64, f64),
    t0_sq: (f64, f64),
    n_dw: (f64, f64),
    p_dw: (f64, f64),
) -> (f64, f64) {
    let log_t0 =
        Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(t0.0)).extended_sum::<M>(t0.1);
    let log_p = Reduction::new::<M, NATURAL_LOGARITHM>(p_dw.0.to_bits()).extended_sum::<M>(p_dw.1);
    let log_n = Reduction::new::<M, NATURAL_LOGARITHM>(n_dw.0.to_bits()).extended_sum::<M>(n_dw.1);
    let log_ratio = diff_norm(log_t0, log_p);
    let p_log_ratio = M::double_product_norm(p_dw, log_ratio);
    let (diff_hi, diff_lo) = diff_norm(log_p, log_n);
    let (mu_hi, mu_lo) = Gamma::correction::<M>(p_dw.0, p_dw.1);
    let main = sum_norm(t0_sq, p_log_ratio);
    let aux = diff_norm((0.5 * diff_hi, 0.5 * diff_lo), Tables::LOG_ROOT_TWO_PI.into());
    sum_norm(main, diff_norm(aux, (mu_hi, mu_lo)))
}

/// Double-word trapezoidal quadrature at $h = 5/16$ for $J_{0} = h\sum e^{\psi}$
/// (and $J_{1} = h\sum e^{\psi + s}$ when `PAIR` is true).
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn saddle_trap<M: Multiplier, const PAIR: bool>(
    t0_sq: (f64, f64),
    p_dw: (f64, f64),
    sig_dw: (f64, f64),
) -> ((f64, f64), (f64, f64)) {
    let h = 0.3125_f64;
    let mut j0 = (1.0_f64, 0.0_f64);
    let mut j1 = (1.0_f64, 0.0_f64);
    for sign in [1.0_f64, -1.0_f64] {
        for k in 1..256_u32 {
            let u = sign * f64::from(k) * h;
            let s_dw = M::scale_double(u, sig_dw);
            let (em1, em1_sub) = expm1_sub_dw::<M>(s_dw);
            let em1_sq = M::double_product_norm(em1, em1);
            let t1 = M::double_product(t0_sq, em1_sq);
            let t2 = M::double_product(p_dw, em1_sub);
            let (psi_hi, psi_lo) = sum_norm(t1, t2);
            let (npsi_hi, npsi_lo) = (-psi_hi, -psi_lo);
            if !npsi_hi.is_finite() || npsi_hi < -56.0 {
                break;
            }
            let e0 = Power::reduce_sum::<M>(npsi_hi, npsi_lo).pair();
            j0 = sum_norm(j0, e0);
            if PAIR {
                let factor = sum_norm((1.0, 0.0), em1);
                j1 = sum_norm(j1, M::double_product(e0, factor));
            }
        }
    }
    let (j0_hi, j0_lo) = M::scale_double(h, j0);
    let (j1_hi, j1_lo) = M::scale_double(h, j1);
    (j0_hi.two_sum(j0_lo), j1_hi.two_sum(j1_lo))
}

/// Double-word pair $(e^{s} - 1, e^{s} - 1 - s)$ for double-word $s = s_{h} + s_{l}$
/// accurate to $> 70$ bits across every $s \in [-60, 40]$.
#[expect(
    clippy::inline_always,
    reason = "Inner quadrature loop stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn expm1_sub_dw<M: Multiplier>((s_hi, s_lo): (f64, f64)) -> ((f64, f64), (f64, f64)) {
    let s_dw = s_hi.two_sum(s_lo);
    if s_dw.0.abs() <= SMALL_S {
        let s2 = M::double_product_norm(s_dw, s_dw);
        let poly = HermiteSaddle::expm1_sub_poly::<M>(s_dw.0);
        let coeff = 0.5_f64.fast_two_sum(s_dw.0 * poly);
        let em1_sub = M::double_product_norm(s2, coeff);
        (sum_norm(s_dw, em1_sub), em1_sub)
    } else if s_dw.0 < -60.0 {
        ((-1.0, 0.0), diff_norm((-1.0, 0.0), s_dw))
    } else if s_dw.0 > 40.0 {
        ((f64::INFINITY, 0.0), (f64::INFINITY, 0.0))
    } else {
        let (exp_s, (em1_hi, em1_lo)) = Power::minus_one::<M>(s_dw.0);
        let corr = exp_s.value::<M>() * s_dw.1;
        let em1 = sum_norm((em1_hi, em1_lo), (corr, 0.0));
        let em1_sub = diff_norm(em1, s_dw);
        (em1, em1_sub)
    }
}
