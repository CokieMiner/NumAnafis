//! Documented acceptance-gate predicates for real (`Quad`) and complex
//! (pole, Dirichlet window, LHP jet, Cauchy) $\zeta^{(n)}(z)$ references.

use core::f64::consts::{FRAC_PI_2, LN_2, PI, TAU};

use super::{Ball, Disc, ZetaDerivArb, ZetaDerivRef};

/// Cauchy gate quantities at the kernel saddle nodes.
struct CauchyQ {
    rad: f64,
    m_nodes: usize,
    subtract: bool,
    d1: f64,
    log2_hmax: f64,
    log2_cmax: f64,
    log2_fact: f64,
    log2_u2: f64,
}

/// Precision-tier parameters for the four Cauchy gates.
#[derive(Clone, Copy)]
struct CauchyParams {
    saddle_bits: f64,
    target_bits: f64,
    u_add: f64,
    phase_bits: f64,
    em_bits: f64,
    round_bits: f64,
}

const CAUCHY_COLD: CauchyParams = CauchyParams {
    saddle_bits: 16.0,
    target_bits: 62.0,
    u_add: 12.0,
    phase_bits: 95.0,
    em_bits: 84.0,
    round_bits: 90.0,
};

const CAUCHY_FAST32: CauchyParams = CauchyParams {
    saddle_bits: 12.0,
    target_bits: 35.0,
    u_add: 16.0,
    phase_bits: 52.0,
    em_bits: 49.0,
    round_bits: 47.0,
};

/// Acceptance-gate predicates for real and complex $\zeta^{(n)}(z)$.
#[derive(Clone, Copy, Debug)]
pub struct ZetaDerivGate;

impl ZetaDerivGate {
    /// Real acceptance-gate predicate from cached exact log-magnitude and
    /// trapezoidal-envelope ratio (`zeta_deriv_quad.md`, `zeta_deriv_neg_cold.md`).
    pub fn real_allows_nan(
        x: f64,
        order: u64,
        format: usize,
        log2_value: f64,
        log2_ratio: Option<f64>,
    ) -> bool {
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        if !(1..=ZetaDerivRef::QUAD_MAX_ORDER).contains(&order) || x >= -1.0 {
            return false;
        }
        if order >= 20 && (x - 1.0).abs() <= ZetaDerivRef::pole_radius(order) {
            return false;
        }
        if x <= -270.0 {
            if order == 1 {
                if x <= -f64::from_bits(0x4340_0000_0000_0000) {
                    return false;
                }
                let w = 1.0 - x;
                let stirling = (w - 0.5).mul_add(w.ln(), -w);
                let log2_g =
                    f64::mul_add(x, TAU.ln(), 0.5_f64.mul_add(TAU.ln(), stirling) - PI.ln()) / LN_2;
                return log2_value - log2_g < -204.0;
            }
            if log2_value >= 4095.0 {
                return true;
            }
            let jet_ratio = jet_envelope_log2(x, order).map(|env| log2_value - env);
            return jet_ratio.is_none_or(|ratio| ratio < -24.0 + 2.0);
        }
        let jet_attempted = (x <= -64.0 || order > 35) && (order <= 60 || nf <= 2.0 * (1.0 - x));
        let fast_attempted = x > -64.0 && order <= 35;
        let guard_bits: f64 = if jet_attempted {
            if order <= 60 { 28.0 } else { 18.0 }
        } else if fast_attempted {
            28.0
        } else {
            0.0
        };
        let jet_ratio = if jet_attempted || fast_attempted {
            jet_envelope_log2(x, order).map(|env| log2_value - env)
        } else {
            None
        };
        let guard_fail = guard_bits == 0.0
            || log2_value >= 4095.0
            || jet_ratio.is_none_or(|ratio| ratio < -guard_bits + 2.0);
        if !guard_fail {
            return false;
        }
        let w = 1.0 - x;
        let (max_w, sep): (f64, f64) = match order {
            1..=35 => (12.0, 48.0),
            36..=100 => (110.0, 49.0),
            101..=160 => (64.0, 52.0),
            161..=200 => (16.0, 52.0),
            201..=300 => (260.0, 49.0),
            301..=400 => (146.0, 36.0),
            401..=500 => (18.0, 41.0),
            _ => (6.0, 54.0),
        };
        if w <= max_w && log2_ratio.is_some_and(|ratio| ratio >= -sep + 1.0) {
            return false;
        }
        if format == 0 && fast_attempted {
            return jet_ratio.is_none_or(|ratio| ratio < -6.0)
                || log2_ratio.is_none_or(|ratio| ratio < -6.0);
        }
        true
    }

    /// Approximate $\log_{2} E_{\text{Quad}}$ by the binary64 trapezoidal sum
    /// $2h\sum_{k} |f_{n}(kh; x)|$ over the kernel bracket (`zeta_deriv_quad.md`).
    pub fn trap_envelope_log2(x: f64, order: u64) -> Option<f64> {
        let w = 1.0 - x;
        if !w.is_finite() || !(2.0..=4096.0).contains(&w) {
            return None;
        }
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let step: f64 = if order <= 35 {
            1.0 / 16.0
        } else if order <= 200 {
            1.0 / 32.0
        } else {
            1.0 / 64.0
        };
        let neg_peak = -nf / (w - 1.0);
        let t_hi = ((w / TAU).ln() + 3.0).max(8.0);
        let t_lo = (-400.0_f64).min(neg_peak - 8.0);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "(t_hi - t_lo)/0.25 is positive and below 100000 for w in [2, 4096]"
        )]
        let scan_steps = ((t_hi - t_lo) / 0.25).ceil() as u32;
        let scan_at = |idx: u32| trap_log_mag(0.25_f64.mul_add(f64::from(idx), t_lo), w, nf);
        let mut peak = f64::NEG_INFINITY;
        for idx in 0..=scan_steps {
            peak = peak.max(scan_at(idx));
        }
        if !peak.is_finite() {
            return None;
        }
        let cutoff = peak - 195.0;
        let (mut leftmost, mut rightmost) = (t_hi, t_lo);
        for idx in 0..=scan_steps {
            let t = 0.25_f64.mul_add(f64::from(idx), t_lo);
            if scan_at(idx) > cutoff {
                leftmost = leftmost.min(t);
                rightmost = rightmost.max(t);
            }
        }
        if trap_log_mag(neg_peak, w, nf) > cutoff {
            leftmost = leftmost.min(neg_peak);
            rightmost = rightmost.max(neg_peak);
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "bracket endpoints divided by step lie in [-200000, 2000]"
        )]
        let (mut k_lo, mut k_hi) = (
            (leftmost / step).floor() as i32,
            (rightmost / step).ceil() as i32,
        );
        let mut guard_lo = 0_i32;
        while trap_log_mag(f64::from(k_lo) * step, w, nf) > cutoff && guard_lo < 100_000 {
            k_lo -= 16;
            guard_lo += 1;
        }
        let mut guard_hi = 0_i32;
        while trap_log_mag(f64::from(k_hi) * step, w, nf) > cutoff && guard_hi < 100_000 {
            k_hi += 16;
            guard_hi += 1;
        }
        if k_hi.saturating_sub(k_lo) > 500_000 {
            return None;
        }
        let mut scaled = 0.0_f64;
        for k in k_lo..=k_hi {
            let lm = trap_log_mag(f64::from(k) * step, w, nf);
            if lm >= cutoff - 5.0 {
                scaled += (lm - peak).exp();
            }
        }
        (scaled > 0.0).then(|| (peak + (2.0 * step * scaled).ln()) / LN_2)
    }

    /// Kernel-route simulation for complex $\zeta^{(n)}(z)$ returning per-component
    /// gate-NaN flags in `(binary64, binary32)`.
    pub fn complex_gate_flags(
        x: f64,
        y: f64,
        order: u64,
        comp_log2: [f64; 2],
        log2_s: f64,
        shifted_flags: [bool; 2],
    ) -> ([bool; 2], [bool; 2]) {
        if comp_log2.iter().any(|c| c.is_nan()) {
            return ([false, false], [false, false]);
        }
        let radius = (x - 1.0).hypot(y);
        let r2 = radius * radius;
        let nf = f64::from(u32::try_from(order).unwrap_or(0));

        // 1. Pole-only disk.
        let pole_r = ZetaDerivRef::pole_radius(order);
        if order >= 20 && radius <= pole_r {
            if order > ZetaDerivRef::QUAD_MAX_ORDER
                && radius >= pole_r * (-4.0_f64).mul_add(f64::EPSILON, 1.0)
            {
                return ([true, true], [true, true]);
            }
            if order <= 26
                && x.abs() < 64.0
                && y < 64.0
                && r2 >= f64::from_bits(0x3d90_0000_0000_0000)
                && (nf + 1.0) * (1.0 / radius).log2() <= 769.0
            {
                return ([false, false], [false, false]);
            }
            let flags = pole_component_flags(x, y, order);
            return (flags, flags);
        }
        // 2. Remaining Stieltjes disk.
        if radius <= 2.0 && order <= 26 {
            return ([false, false], [false, false]);
        }
        // 3. Shifted high-n peak.
        if order >= 50_000 && x > 1.0 {
            return (shifted_flags, shifted_flags);
        }
        // 4. Orders above 600: Dirichlet window or contractual NaN.
        if order > ZetaDerivRef::QUAD_MAX_ORDER {
            return if ZetaDerivRef::in_complex_high_window(x, order) {
                let flags = window_gate_flags(x, y, order, comp_log2, log2_s);
                (flags, flags)
            } else {
                ([true, true], [true, true])
            };
        }
        // 5. Direct Dirichlet window (n <= 600).
        let strip_edge = 0.7_f64.mul_add(nf, 23.5);
        if x >= 180.0 || (x > 1.0 && x >= strip_edge) {
            let flags = window_gate_flags(x, y, order, comp_log2, log2_s);
            let gate32 = if order <= 35 && y < 64.0 && x < 64.0 && x >= 0.7_f64.mul_add(nf, 16.0) {
                [false, false]
            } else {
                flags
            };
            return (flags, gate32);
        }
        // 6. Contractual NaN strip.
        if y > ZetaDerivRef::RS_T_MAX && x > -strip_edge {
            return ([true, true], [true, true]);
        }
        // 7. Explicit NaN after a failed LHP jet (x <= -270 or y > 2^28) or
        //    per-component overflow gap (< max_exp - 45) inside `lhp_jet`.
        let lhp_domain = x <= -strip_edge || (x < -0.5 && y <= 256.0);
        if lhp_domain && (x <= -270.0 || y > ZetaDerivRef::RS_T_MAX) {
            if (1.0 - x) < 0.7_f64.mul_add(nf, 24.5) && (order > 35 || y > 256.0) {
                return ([true, true], [true, true]);
            }
            let [cl0, cl1] = comp_log2;
            let [sf0, sf1] = shifted_flags;
            let ovf = log2_s >= 1023.0;
            let classify = [
                ovf && (cl0 < log2_s - 43.0 || (log2_s >= 4095.0 && sf0)),
                ovf && (cl1 < log2_s - 43.0 || (log2_s >= 4095.0 && sf1)),
            ];
            if y > ZetaDerivRef::RS_T_MAX {
                return (classify, classify);
            }
            let q = cauchy_quantities(x, y, order, log2_s, false, true);
            let saddle_log2 = nf.mul_add(-q.rad.log2(), q.log2_fact) + q.log2_hmax;
            let proxy_bad = !q.log2_hmax.is_finite() || q.log2_hmax.abs() > 1.0e6;
            let flags = if saddle_log2 - log2_s > 26.0 || (proxy_bad && log2_s >= 4095.0) {
                [true, true]
            } else {
                classify
            };
            return (flags, flags);
        }
        // 8. Cold Cauchy final stage (all fallthrough domains).
        let fast32_region = order <= 35
            && x.abs() < 64.0
            && y < 64.0
            && r2 > 4.0
            && (x >= -1.0 || y > f64::from_bits(0x3d20_0000_0000_0000));
        let want32 = fast32_region && x < 0.7_f64.mul_add(nf, 16.0);
        let q = cauchy_quantities(x, y, order, log2_s, want32, false);
        let fail64 = cauchy_gates_fail(&q, x, order, q.m_nodes, log2_s, CAUCHY_COLD);
        let gate64 = [fail64, fail64];
        let (_, m_nodes32, _) = saddle_radius_and_nodes(x, y, order, 54.0);
        let gate32 = if fast32_region && x >= 0.7_f64.mul_add(nf, 16.0) {
            [false, false]
        } else if fast32_region
            && y + q.rad <= 96.0
            && 1.0 - x + q.rad <= 114.0
            && m_nodes32 <= 400
            && log2_s < 1024.0
        {
            let fail32 = cauchy_gates_fail(&q, x, order, m_nodes32, log2_s, CAUCHY_FAST32);
            [fail64 && fail32, fail64 && fail32]
        } else {
            gate64
        };
        (gate64, gate32)
    }
}

/// $\log |f_{n}(t; x)|$ of the `Quad` Riemann integral integrand ($w = 1 - x$).
fn trap_log_mag(t: f64, w: f64, nf: f64) -> f64 {
    let u = TAU * t.exp();
    let denom_log = if u > 40.0 {
        u
    } else if u < 1.0e-12 {
        TAU.ln() + t
    } else {
        u.exp_m1().ln()
    };
    w.mul_add(t, 0.5 * nf * (t.mul_add(t, FRAC_PI_2 * FRAC_PI_2)).ln()) - denom_log
}

/// $\log_{2}$ of the real `Wide` / `neg_fast` functional-equation jet envelope
/// $n! G(x) 2^{\text{shift}\cdot n} G_{n}$ (`zeta_deriv_neg_cold.md`).
fn jet_envelope_log2(x: f64, order: u64) -> Option<f64> {
    let w = 1.0 - x;
    let n_ord = usize::try_from(order).ok()?;
    if !w.is_finite() || w <= 2.0 || !(1..=600).contains(&n_ord) {
        return None;
    }
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=14 for w > 2"
    )]
    let shifts = if w < 16.0 {
        (16.0 - w).ceil().max(0.0) as usize
    } else {
        0
    };
    let u = w + f64::from(u32::try_from(shifts).unwrap_or(0));
    let mut psi = u.ln() - 0.5 / u - 1.0 / (12.0 * u * u);
    let mut lg_w = 0.5_f64.mul_add(TAU.ln(), (u - 0.5).mul_add(u.ln(), -u)) + 1.0 / (12.0 * u);
    for j in 0..shifts {
        let wj = w + f64::from(u32::try_from(j).unwrap_or(0));
        psi -= 1.0 / wj;
        lg_w -= wj.ln();
    }
    let l1 = TAU.ln() - psi;
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "log2(|l1| + pi/2) lies in [0, 11] for finite w > 2"
    )]
    let shift = (l1.abs() + FRAC_PI_2).log2().floor() as i32 + 1;
    let step = f64::from(-shift).exp2();

    let mut log2_a = [f64::NEG_INFINITY; 601];
    log2_a[1] = ((l1 * step).hypot(FRAC_PI_2 * step) * 1.000_01).log2();
    let u8 = w + 8.0;
    let r8 = step / u8;
    for j in 2..=n_ord {
        let jf = f64::from(u32::try_from(j).unwrap_or(2));
        let j_i32 = i32::try_from(j).unwrap_or(2);
        let mut tot = 0.5_f64.mul_add(r8.powi(j_i32), (step / (jf - 1.0)) * r8.powi(j_i32 - 1));
        for m in 0_u32..8 {
            tot += (step / (w + f64::from(m))).powi(j_i32);
        }
        if tot > 0.0
            && let Some(slot) = log2_a.get_mut(j)
        {
            *slot = tot.log2();
        }
    }

    let mut lg = [f64::NEG_INFINITY; 601];
    lg[0] = 0.0;
    for k in 1..=n_ord {
        let mut acc = f64::NEG_INFINITY;
        for j in 1..=k {
            let aj = log2_a.get(j).copied().unwrap_or(f64::NEG_INFINITY);
            let prev = lg.get(k - j).copied().unwrap_or(f64::NEG_INFINITY);
            if aj.is_finite() && prev.is_finite() {
                acc = log2_sum2(acc, aj + prev);
            }
        }
        if let Some(slot) = lg.get_mut(k) {
            *slot = acc - f64::from(u32::try_from(k).unwrap_or(1)).log2();
        }
    }

    let log2_g = if x <= -270.0 || w >= 0.35_f64.mul_add(nf, 120.0) {
        lg.get(n_ord).copied().unwrap_or(f64::NEG_INFINITY)
    } else {
        convolve_zeta_envelope_log2(w, step, n_ord, &lg)
    };
    let log2_fac = Ball::factorial_u64(order, 64).log2_abs_upper();
    let log2_gx = x.mul_add(TAU.ln(), lg_w - PI.ln()) / LN_2;
    let total = f64::from(shift).mul_add(nf, log2_fac + log2_gx) + log2_g;
    total.is_finite().then_some(total)
}

/// Convolve `lg[j] = log2(g_j)` with `log2(|z_{n - j}|)` for $-270 < x < -1$.
fn convolve_zeta_envelope_log2(w: f64, step: f64, n_ord: usize, lg: &[f64; 601]) -> f64 {
    let mut lz = [f64::NEG_INFINITY; 601];
    lz[0] = 0.0;
    let mut lm_fac = 0.0_f64;
    let width = (w - 1.0) * 16.0_f64.ln();
    let base_scale = (1.0 - w).mul_add(4.0, -(w - 1.0).log2());
    let step_wm1 = (step / (w - 1.0)).log2();
    for m in 1..=n_ord {
        let mf = f64::from(u32::try_from(m).unwrap_or(1));
        lm_fac += mf.log2();
        let mut acc = f64::NEG_INFINITY;
        for k in 2_u32..16 {
            let kf = f64::from(k);
            let term = (-w).mul_add(kf.log2(), mf * (step * kf.ln()).log2()) - lm_fac;
            acc = log2_sum2(acc, term);
        }
        let mut term_r = 0.0_f64;
        let mut sum_r = 0.0_f64;
        for r in 1..=m {
            term_r += (width / f64::from(u32::try_from(r).unwrap_or(1))).log2();
            sum_r = log2_sum2(sum_r, term_r);
        }
        acc = log2_sum2(acc, mf.mul_add(step_wm1, base_scale) + sum_r);
        if let Some(slot) = lz.get_mut(m) {
            *slot = acc;
        }
    }
    let mut total = f64::NEG_INFINITY;
    for j in 0..=n_ord {
        let a = lg.get(j).copied().unwrap_or(f64::NEG_INFINITY);
        let b = lz.get(n_ord - j).copied().unwrap_or(f64::NEG_INFINITY);
        if a.is_finite() && b.is_finite() {
            total = log2_sum2(total, a + b);
        }
    }
    total
}

/// $\log_{2}(2^{a} + 2^{b})$ in binary64.
fn log2_sum2(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    if !hi.is_finite() {
        return hi;
    }
    let diff = a.min(b) - hi;
    if diff < -60.0 {
        hi
    } else {
        hi + (1.0 + diff.exp2()).log2()
    }
}

/// Saddle radius $R$, node count $M$, and pole-subtraction flag at `alias_bits`.
fn saddle_radius_and_nodes(x: f64, y: f64, order: u64, alias_bits: f64) -> (f64, usize, bool) {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let inv_two_pi = 1.0 / TAU;
    let r_times_l =
        |r: f64| -> f64 { r * ((1.0 - x + r).max(0.0).hypot(y) * inv_two_pi).max(1.8).ln() };
    let (mut lo, mut hi) = (0.75_f64, (2.0 * nf).max(1.5));
    let mut rad = if r_times_l(lo) >= nf {
        lo
    } else {
        for _ in 0..28 {
            let mid = f64::midpoint(lo, hi);
            if r_times_l(mid) < nf {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f64::midpoint(lo, hi)
    };
    if x > 1.0 && rad < x - 0.5 {
        rad = (x - 0.5).min((nf / LN_2).max(0.75));
    }
    let d1 = (x - 1.0).hypot(y);
    if (rad - d1).abs() < 0.75 {
        rad = if rad >= d1 {
            d1 + 0.75
        } else {
            (d1 - 0.75).max(0.5)
        };
        if (rad - d1).abs() < 0.75 {
            rad = d1 + 0.75;
        }
    }
    let n_ord = usize::try_from(order).unwrap_or(0);
    let m_nodes = if 2.0_f64.mul_add(-rad, x) >= 2.0 {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rad + alias_bits + 5 is positive and bounded by 6000 for n <= 600"
        )]
        let needed = (rad + alias_bits + 5.0).ceil() as usize;
        needed.saturating_sub(n_ord).max((n_ord + 48).max(64))
    } else {
        let l2 = (2.0_f64.mul_add(rad, 1.0 - x).max(0.0).hypot(y) * inv_two_pi)
            .max(2.0)
            .ln();
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "bits_growth + alias_bits is positive and bounded by 60000 for n <= 600"
        )]
        let needed = (rad * (l2 + 2.2) / LN_2 + alias_bits).ceil() as usize;
        let min_extra = if alias_bits < 60.0 { 32 } else { 56 };
        needed.saturating_sub(n_ord).max(n_ord + min_extra)
    };
    (rad, m_nodes, d1 <= 2.0 * rad)
}

/// Unified $2R$-circle alias majorant $\log_{2} U_{2}$ (`complex_zeta_deriv_cauchy.md`).
fn cauchy_log2_u2(x: f64, y: f64, rad: f64, d1: f64, subtract_pole: bool) -> f64 {
    let two_r = 2.0 * rad;
    let big_w = x.hypot(y) + two_r;
    let mut log2_u2 = 2.0_f64.mul_add((big_w + 2.0).log2(), -3.0);
    if x < two_r {
        let big_d = d1 + two_r;
        let a_max = (1.0 - x) + two_r;
        let ln_ratio = (big_d.ln() - TAU.ln()).max(0.0);
        let lhp_chi = a_max.mul_add(ln_ratio, 2.62) / LN_2 + f64::midpoint(big_d, 3.0).log2();
        log2_u2 = log2_u2.max(log2_sum2(lhp_chi, 1.0));
    }
    if !subtract_pole {
        let denom = d1 - two_r;
        log2_u2 = if denom <= 0.0 {
            f64::INFINITY
        } else {
            log2_sum2(log2_u2, -denom.log2())
        };
    }
    log2_u2
}

/// $\log_{2}|\chi(\sigma + it)|$ via Stirling in binary64 for $|t| \ge 32$.
fn log2_chi_stirling(point_re: f64, point_im: f64) -> f64 {
    let cosh_arg = PI * point_im.abs();
    let ln_cosh = if cosh_arg > 20.0 {
        cosh_arg - LN_2 + (-2.0 * cosh_arg).exp().ln_1p()
    } else {
        cosh_arg.cosh().ln()
    };
    let ln_sin = f64::midpoint(
        ln_cosh - LN_2,
        (PI * point_re).cos().mul_add(-(-ln_cosh).exp(), 1.0).ln(),
    );
    let (u, v) = (1.0 - point_re, -point_im);
    let r2 = f64::mul_add(u, u, v * v);
    let mut re_lgamma = 0.5_f64.mul_add(
        TAU.ln(),
        (u - 0.5).mul_add(0.5 * r2.ln(), -v * v.atan2(u)) - u,
    );
    let (inv_re, inv_im) = (u / r2, -v / r2);
    let (sq_re, sq_im) = (
        inv_im.mul_add(-inv_im, inv_re * inv_re),
        2.0 * inv_re * inv_im,
    );
    let (mut pow_re, mut pow_im) = (inv_re, inv_im);
    for coeff in [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 16800.0,
        1.0 / 1188.0,
    ] {
        re_lgamma = f64::mul_add(coeff, pow_re, re_lgamma);
        let next_re = f64::mul_add(pow_im, -sq_im, pow_re * sq_re);
        let next_im = f64::mul_add(pow_re, sq_im, pow_im * sq_re);
        (pow_re, pow_im) = (next_re, next_im);
    }
    (f64::mul_add(point_re, LN_2 + PI.ln(), ln_sin + re_lgamma) - PI.ln()) / LN_2
}

/// Evaluate Cauchy gate node maxima with early exit once failure is guaranteed.
fn cauchy_quantities(
    x: f64,
    y: f64,
    order: u64,
    log2_s: f64,
    want32: bool,
    full_scan: bool,
) -> CauchyQ {
    let (rad, m_nodes, subtract) = saddle_radius_and_nodes(x, y, order, 85.0);
    let d1 = (x - 1.0).hypot(y);
    let log2_fact: f64 = (2..=order)
        .map(|k| f64::from(u32::try_from(k).unwrap_or(2)).log2())
        .sum();
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let m_f64 = f64::from(u32::try_from(m_nodes).unwrap_or(1));
    let log2_u2 = cauchy_log2_u2(x, y, rad, d1, subtract);
    let log2_fact_nr = nf.mul_add(-rad.log2(), log2_fact);
    let factor64 = log2_sum2(
        (d1 + rad + CAUCHY_COLD.u_add).log2() - CAUCHY_COLD.phase_bits,
        -CAUCHY_COLD.round_bits,
    );
    let factor32 = log2_sum2(
        (d1 + rad + CAUCHY_FAST32.u_add).log2() - CAUCHY_FAST32.phase_bits,
        -CAUCHY_FAST32.round_bits,
    );
    let pole_fail64 = subtract
        && (nf + 1.0).mul_add(-d1.log2(), log2_fact) + 4.0 > log2_s + CAUCHY_COLD.saddle_bits;
    let alias_fail64 = 2.0_f64.mul_add(-rad, x) < 2.0
        && log2_fact_nr + log2_u2 - (nf + m_f64) + 5.0 > log2_s - CAUCHY_COLD.target_bits;
    let (mut h_max_log2, mut chi_max_log2) = (f64::NEG_INFINITY, 0.0_f64);
    if full_scan || (!pole_fail64 && (!alias_fail64 || want32)) {
        (h_max_log2, chi_max_log2) = scan_cauchy_nodes(
            x,
            y,
            rad,
            m_nodes,
            m_f64,
            subtract,
            log2_fact_nr,
            log2_s,
            factor64,
            factor32,
            want32,
            full_scan,
        );
    }
    CauchyQ {
        rad,
        m_nodes,
        subtract,
        d1,
        log2_hmax: if h_max_log2.is_finite() {
            h_max_log2 + 1.0
        } else {
            h_max_log2
        },
        log2_cmax: if chi_max_log2 > 0.0 {
            chi_max_log2 + 1.0
        } else {
            chi_max_log2
        },
        log2_fact,
        log2_u2,
    }
}

/// Sweep Cauchy circle nodes from leftmost outward until maxima certify failure.
#[expect(
    clippy::too_many_arguments,
    reason = "Passes precomputed saddle thresholds into the Arb node sweep"
)]
fn scan_cauchy_nodes(
    x: f64,
    y: f64,
    rad: f64,
    m_nodes: usize,
    m_f64: f64,
    subtract: bool,
    log2_fact_nr: f64,
    log2_s: f64,
    factor64: f64,
    factor32: f64,
    want32: bool,
    full_scan: bool,
) -> (f64, f64) {
    let working: i64 = 64;
    let two_pi = Ball::pi(working).scale(1);
    let inv_m = Ball::of_u64(u64::try_from(m_nodes).unwrap_or(1)).inv(working);
    let (zc, neg_one) = (Disc::of(x, y), Disc::of(-1.0, 0.0));
    let (mut h_max, mut c_max) = (f64::NEG_INFINITY, 0.0_f64);
    let half_nodes = m_nodes.div_euclid(2);
    'nodes: for delta in 0..m_nodes {
        let first_k = (half_nodes + delta) % m_nodes;
        let second_k = (half_nodes + m_nodes - delta) % m_nodes;
        for (slot, &k) in [first_k, second_k].iter().enumerate() {
            if slot == 1 && (delta == 0 || k == first_k) {
                continue;
            }
            let theta_f = TAU * f64::from(u32::try_from(k).unwrap_or(0)) / m_f64;
            let (node_re, node_im) = (
                f64::mul_add(rad, theta_f.cos(), x),
                f64::mul_add(rad, theta_f.sin(), y),
            );
            let theta = two_pi
                .mul(&Ball::of_u64(u64::try_from(k).unwrap_or(0)), working)
                .mul(&inv_m, working);
            let rot = Disc::from_balls(&Ball::of(0.0), &theta).exp(working);
            let w = zc.add(&rot.mul_ball(&Ball::of(rad), working), working);
            let zeta_m1 = w.zeta(working).add(&neg_one, working);
            let h_val = if subtract {
                zeta_m1.add(&w.add(&neg_one, working).inv(working).neg(), working)
            } else {
                zeta_m1
            };
            h_max = h_max.max(h_val.log2_abs_upper(working));
            if node_re < 0.5 {
                let chi_log2 = if node_im.abs() >= 32.0 {
                    log2_chi_stirling(node_re, node_im)
                } else {
                    ZetaDerivArb::chi_disc(&w, working).log2_abs_upper(working)
                };
                c_max = c_max.max(chi_log2);
            }
            let saddle64 = log2_fact_nr + h_max + 4.0 > log2_s + CAUCHY_COLD.saddle_bits;
            let node64 = log2_fact_nr + h_max + factor64 + 4.0 > log2_s - CAUCHY_COLD.target_bits
                || log2_fact_nr - CAUCHY_COLD.em_bits + c_max + 4.0
                    > log2_s - CAUCHY_COLD.target_bits;
            let both_fail = if want32 {
                let node32 = log2_fact_nr + h_max + factor32 + 4.0
                    > log2_s - CAUCHY_FAST32.target_bits
                    || log2_fact_nr - CAUCHY_FAST32.em_bits + c_max + 4.0
                        > log2_s - CAUCHY_FAST32.target_bits;
                saddle64 || (node64 && node32)
            } else {
                saddle64 || node64
            };
            if both_fail && !full_scan {
                break 'nodes;
            }
        }
    }
    (h_max, c_max)
}

/// Whether any of the four Cauchy gates fails for `params` (with $4$-bit margin).
fn cauchy_gates_fail(
    q: &CauchyQ,
    x: f64,
    order: u64,
    m_nodes: usize,
    log2_s: f64,
    params: CauchyParams,
) -> bool {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let m_f64 = f64::from(u32::try_from(m_nodes).unwrap_or(1));
    if !log2_s.is_finite() {
        return true;
    }
    let log2_fact_nr = nf.mul_add(-q.rad.log2(), q.log2_fact);
    if log2_fact_nr + q.log2_hmax + 4.0 > log2_s + params.saddle_bits {
        return true;
    }
    if q.subtract
        && (nf + 1.0).mul_add(-q.d1.log2(), q.log2_fact) + 4.0 > log2_s + params.saddle_bits
    {
        return true;
    }
    let u_max = q.d1 + q.rad + params.u_add;
    let factor_log2 = log2_sum2(u_max.log2() - params.phase_bits, -params.round_bits);
    let log2_delta = log2_sum2(
        -params.em_bits + q.log2_cmax,
        log2_sum2(q.log2_hmax, 3.0_f64.log2()) + factor_log2,
    );
    if log2_fact_nr + log2_delta + 4.0 > log2_s - params.target_bits {
        return true;
    }
    2.0_f64.mul_add(-q.rad, x) < 2.0
        && log2_fact_nr + q.log2_u2 - (nf + m_f64) + 5.0 > log2_s - params.target_bits
}

/// Per-component flags of the non-shifted `positive_dirichlet_complex` window.
fn window_gate_flags(x: f64, y: f64, order: u64, comp_log2: [f64; 2], log2_s: f64) -> [bool; 2] {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let est = |k: u32| -> f64 {
        let lk = f64::from(k).ln();
        nf.mul_add(lk.ln(), -x * lk)
    };
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "n/x <= 8.8 so exp(n/x) < 6700 fits cleanly in u32"
    )]
    let k_star = (((nf / x).exp()).round() as u32).max(2);
    let peak = est(k_star);
    let cutoff = peak - 68.0;
    let mut scaled = 1.0_f64;
    let mut up_k = k_star + 1;
    while up_k <= k_star.saturating_add(4_000_000) && est(up_k) >= cutoff {
        scaled += (est(up_k) - peak).exp();
        up_k += 1;
    }
    let mut down_k = k_star;
    while down_k > 2 {
        down_k -= 1;
        let e = est(down_k);
        if e < cutoff {
            break;
        }
        scaled += (e - peak).exp();
    }
    let log2_env = (peak + scaled.ln()) / LN_2;
    if peak <= 760.0 {
        let both = log2_s.is_finite() && log2_env - log2_s > 23.0;
        [both, both]
    } else if y > ZetaDerivRef::TINY_DIRICHLET_Y {
        let peak_log2 = peak / LN_2;
        comp_log2.map(|c| c < peak_log2 - 49.0)
    } else {
        [false, false]
    }
}

/// Per-component pole-only flags via the Arb pole disc.
fn pole_component_flags(x: f64, y: f64, order: u64) -> [bool; 2] {
    let working: i64 = 256;
    let disc = if order <= ZetaDerivRef::QUAD_MAX_ORDER {
        ZetaDerivArb::pole_disc(x, y, order, working)
    } else {
        ZetaDerivArb::complex_super_pole_disc(x, y, order, working)
    };
    disc.components_below_modulus(ZetaDerivRef::pole_gap(order), working)
}
