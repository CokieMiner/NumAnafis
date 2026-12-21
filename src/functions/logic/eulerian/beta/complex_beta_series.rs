//! Fixed-point series, recurrence, reflection, and separated-scale evaluation
//! of the cold complex beta path (`complex_beta.rs`).
//!
//! Canonicalized operands $(p, q)$ with $\lVert p\rVert_{\infty} \ge \lVert q\rVert_{\infty}$ enter
//! `ComplexGamma::cold_beta`. When $e_{p} \ge 200$ and $2e_{q} \le e_{p} - 60$,
//! `separated` expands $\ln(\Gamma(p)/\Gamma(p + q))$ directly around $p$ so
//! $p + q$ never loses low-binade offsets at scale $|p|$. Otherwise each of
//! $\ln\Gamma(p)$, $\ln\Gamma(q)$, and $-\ln\Gamma(p + q)$ decomposes into
//! 106-bit `Wide` recurrence products, Euler reflection factors
//! $\pi/\sin(\pi\zeta)$, and Stirling terms. `FixedPower` accumulates the
//! exponent in two windows with 4544 fractional bits each. The proofs are in
//! `complex_beta_series.md`.

use crate::types::Complex;

use super::{
    Angle, Beta, Binary, ComplexGamma, DIGAMMA, Dekker, FixedPower, Gamma, Multiplier, Polygamma,
    Rounding, SHIFT, TRIGAMMA, Tables, Wide,
};

/// The sign bit, $2^{-60}$, $128$, and $32$.
const SIGN: u64 = 0x8000_0000_0000_0000;
const POLE: f64 = f64::from_bits(0x3c30_0000_0000_0000);
const STIRLING: f64 = 128.0;
const STIRLING_HEIGHT: f64 = 32.0;

/// Last power of $d/a$ in the separated-scale series.
const RATIO_ORDER: i32 = 48;

impl ComplexGamma {
    /// $B(p, q)$ for finite non-pole canonicalized cold operands with
    /// $\lVert p\rVert_{\infty} \ge \lVert q\rVert_{\infty}$.
    #[cold]
    pub fn cold_beta(p: Complex<f64>, q: Complex<f64>) -> Option<Complex<f64>> {
        let p_size = p.re.abs().max(p.im.abs());
        let q_size = q.re.abs().max(q.im.abs());
        let ep = p_size.exponent();
        let eq = if q_size == 0.0 {
            -2000
        } else {
            q_size.exponent()
        };
        if ep >= 200 && 2 * eq <= ep - 60 {
            return separated(p, q);
        }
        let mut builder = Builder::new();
        push_lgamma(&mut builder, (p.re, 0.0), (p.im, 0.0), 1.0, None)?;
        push_lgamma(&mut builder, (q.re, 0.0), (q.im, 0.0), 1.0, None)?;
        let sum_re = p.re.two_sum(q.re);
        let sum_im = p.im.two_sum(q.im);
        if sum_re.0.is_finite()
            && sum_re.1.is_finite()
            && sum_im.0.is_finite()
            && sum_im.1.is_finite()
        {
            push_lgamma(&mut builder, sum_re, sum_im, -1.0, None)?;
        } else {
            let half_re = (0.5 * p.re).two_sum(0.5 * q.re);
            let half_im = (0.5 * p.im).two_sum(0.5 * q.im);
            push_lgamma(&mut builder, half_re, half_im, -1.0, Some([p, q]))?;
        }
        Some(builder.finish())
    }
}

/// $e_{p} \ge 200$ and $2e_{q} \le e_{p} - 60$: evaluate $\ln\Gamma(q)$ and
/// expand $\ln(\Gamma(p)/\Gamma(p + q))$ directly around $p$.
fn separated(p: Complex<f64>, q: Complex<f64>) -> Option<Complex<f64>> {
    let mut builder = Builder::new();
    push_lgamma(&mut builder, (q.re, 0.0), (q.im, 0.0), 1.0, None)?;
    if p.re >= 0.0 || p.im.abs() >= (-p.re).scale(-40) {
        push_ratio(&mut builder, (p.re, 0.0), (p.im, 0.0), q, 1.0);
    } else {
        // p.re <= -2^200 is an even integer: Gamma(p)/Gamma(p + q) =
        // (sin(pi(p + q)) / sin(pi p)) * Gamma(1 - p - q) / Gamma(1 - p).
        let r_q = Rounding::round(q.re);
        let g_q = q.re - r_q;
        builder.parity ^= Beta::parity(r_q);
        if p.im.abs() < 24.0 && g_q.abs().max(q.im.abs()) <= p.im.abs().scale(-60) {
            let [sh, ch] = sinh_cosh_pi_wide(p.im.abs(), 0.0);
            let sign_p = if p.im < 0.0 { -1.0 } else { 1.0 };
            let coth = ch.over(sh);
            let pi = Wide::new(Tables::PI.into(), 0);
            let (pz_re, pz_im) = (
                Wide::new((g_q, 0.0), 0).times(pi),
                Wide::new((q.im, 0.0), 0).times(pi),
            );
            let [sq_re, sq_im] = Wide::complex_square([pz_re, pz_im]);
            let inv_sh2 = Wide::new((0.5, 0.0), 0).over(sh.times(sh));
            builder.term_wide(
                pz_im.times(coth).times(Wide::new((sign_p, 0.0), 0)),
                pz_re.times(coth).times(Wide::new((-sign_p, 0.0), 0)),
            );
            builder.term_wide(sq_re.times(inv_sh2), sq_im.times(inv_sh2));
        } else {
            push_pi_over_sin(&mut builder, (0.0, 0.0), (p.im, 0.0), 1.0)?;
            push_pi_over_sin(&mut builder, (g_q, 0.0), p.im.two_sum(q.im), -1.0)?;
        }
        push_ratio(&mut builder, 1.0_f64.two_sum(-p.re), (-p.im, 0.0), -q, -1.0);
    }
    Some(builder.finish())
}

/// Fixed-point exponent windows and the sign from reflection.
struct Builder {
    power: FixedPower,
    parity: u64,
}

impl Builder {
    const fn new() -> Self {
        Self {
            power: FixedPower::new(),
            parity: 0,
        }
    }

    fn term_wide(&mut self, re: Wide, im: Wide) {
        for (val, is_im) in [(re, false), (im, true)] {
            if val.high() != 0.0 {
                let exp = val.exponent();
                let words: [f64; 2] = val.pair(-exp).into();
                for word in words {
                    if is_im {
                        self.power.term(0.0, word, exp);
                    } else {
                        self.power.term(word, 0.0, exp);
                    }
                }
            }
        }
    }

    fn finish(&self) -> Complex<f64> {
        let value = self.power.finish();
        Complex {
            re: f64::from_bits(value.re.to_bits() ^ self.parity),
            im: f64::from_bits(value.im.to_bits() ^ self.parity),
        }
    }
}

/// Append `sign * ln(Gamma(a) / Gamma(a + d))` for $e_{a} \ge 200$ and
/// $2e_{d} \le e_{a} - 60$ in the Stirling domain, pushing each power $r^{k}$
/// ($r = d/a$) at its own exponent down to $2^{-4560}$.
fn push_ratio(
    builder: &mut Builder,
    a_re: (f64, f64),
    a_im: (f64, f64),
    d: Complex<f64>,
    sign: f64,
) {
    builder
        .power
        .base(a_re, a_im, 0, &[(-sign * d.re, -sign * d.im)]);
    if d.re == 0.0 && d.im == 0.0 {
        return;
    }
    let wa = [Wide::new(a_re, 0), Wide::new(a_im, 0)];
    let wd = [Wide::new((d.re, 0.0), 0), Wide::new((d.im, 0.0), 0)];
    let inv_a = Wide::complex_reciprocal(wa[0], wa[1]);
    let ratio = Wide::complex_product(wd, inv_a);
    let [r_re, r_im] = ratio;
    let half = Wide::new((0.5 * sign, 0.0), 0);
    builder.term_wide(r_re.times(half), r_im.times(half));
    let scale_12 = Wide::new((sign, 0.0), 0).over(Wide::new((12.0, 0.0), 0));
    let inv_12a = inv_a.map(|w| w.times(scale_12));
    let [first_mu_re, first_mu_im] = Wide::complex_product(inv_12a, ratio);
    builder.term_wide(first_mu_re, first_mu_im);
    let mut power = ratio;
    for k in 2..=RATIO_ORDER {
        power = Wide::complex_product(power, ratio);
        let [p_re, p_im] = power;
        let alt = if k % 2 == 0 { 1.0 } else { -1.0 };
        let c_main =
            Wide::new((-sign * alt, 0.0), 0).over(Wide::new((f64::from(k * (k - 1)), 0.0), 0));
        let [main_re, main_im] = Wide::complex_product(wa, power);
        let (t_re, t_im) = (main_re.times(c_main), main_im.times(c_main));
        builder.term_wide(t_re, t_im);
        let c_half = Wide::new((-0.5 * sign * alt, 0.0), 0).over(Wide::new((f64::from(k), 0.0), 0));
        builder.term_wide(p_re.times(c_half), p_im.times(c_half));
        let [step_mu_re, step_mu_im] = Wide::complex_product(inv_12a, power);
        let mu_sign = Wide::new((-alt, 0.0), 0);
        builder.term_wide(step_mu_re.times(mu_sign), step_mu_im.times(mu_sign));
        if (t_re.high() == 0.0 && t_im.high() == 0.0)
            || t_re.exponent().max(t_im.exponent()) < -4560
        {
            break;
        }
    }
}

/// Append `weight * ln Gamma((x + xl) + i(y + yl))` (modulo $2\pi i$ with sign)
/// to `builder`, using 106-bit `Wide` recurrence below 128.
fn push_lgamma(
    builder: &mut Builder,
    (x, xl): (f64, f64),
    (y, yl): (f64, f64),
    weight: f64,
    inputs: Option<[Complex<f64>; 2]>,
) -> Option<()> {
    let shift = i64::from(inputs.is_some());
    if shift == 0 && x <= 0.5 && y.abs() < POLE {
        let (frac, frac_l, nearest, r_parity) = split_integer(x, xl);
        if nearest <= 0.0 && frac.abs() < POLE && 1.0 - nearest <= STIRLING {
            if frac == 0.0 && frac_l == 0.0 && y == 0.0 && yl == 0.0 {
                return None;
            }
            let next = 1.0 - nearest;
            builder.parity ^= r_parity;
            push_pi_over_sin(builder, (frac, frac_l), (y, yl), weight)?;
            let (lg, lg_l) = Gamma::lgamma::<Dekker, false>(next, 0.0);
            builder.power.term(-weight * lg, 0.0, 0);
            builder.power.term(-weight * lg_l, 0.0, 0);
            let psi = if next < 16.0 {
                Polygamma::value::<Dekker, DIGAMMA, false>(next, 0.0)
            } else {
                Polygamma::asymptotic::<Dekker, DIGAMMA, false>(next, 0.0)
            };
            let psi_w = Wide::new(psi, 0).times(Wide::new((weight, 0.0), 0));
            let (off_re, off_im) = (Wide::new((frac, frac_l), 0), Wide::new((y, yl), 0));
            let [sq_re, sq_im] = Wide::complex_square([off_re, off_im]);
            let d1 = if next < 16.0 {
                Polygamma::value::<Dekker, TRIGAMMA, false>(next, 0.0)
            } else {
                Polygamma::asymptotic::<Dekker, TRIGAMMA, false>(next, 0.0)
            };
            let quad = Wide::new((-0.5 * weight, 0.0), 0).times(Wide::new(d1, 0));
            builder.term_wide(off_re.times(psi_w), off_im.times(psi_w));
            builder.term_wide(sq_re.times(quad), sq_im.times(quad));
            return Some(());
        }
    }
    if shift == 0 && x.abs().max(y.abs()) < STIRLING {
        let ((mut ux, mut uxl), (uy, uyl), u_weight) = if x < 0.5 {
            let (frac, frac_l, _, r_parity) = split_integer(x, xl);
            builder.parity ^= r_parity;
            push_pi_over_sin(builder, (frac, frac_l), (y, yl), weight)?;
            let (h, err) = 1.0_f64.two_sum(-x);
            ((h, err - xl), (-y, -yl), -weight)
        } else {
            ((x, xl), (y, yl), weight)
        };
        let mut prod = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let mut stepped = false;
        loop {
            if ux >= STIRLING {
                break;
            }
            prod = Wide::complex_product(prod, [Wide::new((ux, uxl), 0), Wide::new((uy, uyl), 0)]);
            let (nx, err) = ux.two_sum(1.0);
            ux = nx;
            uxl += err;
            stepped = true;
        }
        if stepped {
            let [pr, pi] = prod;
            let ep = pr.exponent().max(pi.exponent());
            builder
                .power
                .base(pr.pair(-ep), pi.pair(-ep), ep, &[(-u_weight, 0.0)]);
        }
        push_stirling(builder, (ux, uxl), (uy, uyl), 0, u_weight, -0.5, None);
        return Some(());
    }
    if x >= -y.abs() || y.abs() >= STIRLING_HEIGHT {
        push_stirling(builder, (x, xl), (y, yl), shift, weight, -0.5, inputs);
        return Some(());
    }
    let (frac, frac_l, r_parity) = if shift == 0 {
        let (frac, frac_l, _, par) = split_integer(x, xl);
        (frac, frac_l, par)
    } else {
        (0.0, 0.0, 0)
    };
    let height = inputs.map_or((y, yl), |[a, b]| a.im.two_sum(b.im));
    builder.parity ^= r_parity;
    push_pi_over_sin(builder, (frac, frac_l), height, weight)?;
    push_stirling(
        builder,
        (-x, -xl),
        (-y, -yl),
        shift,
        -weight,
        0.5,
        inputs.map(|[a, b]| [-a, -b]),
    );
    Some(())
}

/// Append `weight * ((z + half) ln z - z + ln sqrt(2pi) + mu(z))` to `builder`:
/// `half = -0.5` for $\ln\Gamma(z)$ and `half = 0.5` for $\ln(z\Gamma(z))$.
fn push_stirling(
    builder: &mut Builder,
    (x, xl): (f64, f64),
    (y, yl): (f64, f64),
    shift: i64,
    weight: f64,
    half: f64,
    inputs: Option<[Complex<f64>; 2]>,
) {
    let [head, tail] = inputs.map_or([(x, y), (xl, yl)], |[a, b]| [(a.re, a.im), (b.re, b.im)]);
    // When shift == 1 (|s_re| >= 2^1024) and |a.im|, |b.im| < 2^-500, halving
    // subnormal imaginary parts loses bits; yet |s_im / s_re| < 2^-1523, so
    // s_re * arg(s) - s_im cancels to within 2^-1524.
    let tiny_im = shift != 0
        && inputs.is_some_and(|[a, b]| {
            a.im.abs().max(b.im.abs()) < f64::from_bits(0x20b0_0000_0000_0000)
        });
    let [w0, w1] = Tables::LOG_ROOT_TWO_PI;
    builder.power.base(
        (x, xl),
        if tiny_im { (0.0, 0.0) } else { (y, yl) },
        shift,
        &[
            (weight * head.0, weight * head.1),
            (weight * tail.0, weight * tail.1),
            (half * weight, 0.0),
        ],
    );
    builder.power.term(
        -weight * head.0,
        if tiny_im { 0.0 } else { -weight * head.1 },
        0,
    );
    builder.power.term(
        -weight * tail.0,
        if tiny_im { 0.0 } else { -weight * tail.1 },
        0,
    );
    builder.power.term(weight * w0, 0.0, 0);
    builder.power.term(weight * w1, 0.0, 0);
    if shift == 0 {
        let [mu_re, mu_im] = stirling_mu((x, xl), (y, yl));
        let scale = Wide::new((weight, 0.0), 0);
        builder.term_wide(mu_re.times(scale), mu_im.times(scale));
    }
}

/// Exact integer split $x + x_{l} = r + (g + g_{l})$ with $|g + g_{l}| \le 1/2$
/// and sign bit of $(-1)^{r}$.
fn split_integer(x: f64, xl: f64) -> (f64, f64, f64, u64) {
    let i1 = Rounding::round(x);
    let i2 = Rounding::round(xl);
    let (r_sum, r_err) = (x - i1).two_sum(xl - i2);
    let i3 = Rounding::round(r_sum);
    let (g, gl) = (r_sum - i3).two_sum(r_err);
    (
        g,
        gl,
        (i1 + i2) + i3,
        Beta::parity(i1) ^ Beta::parity(i2) ^ Beta::parity(i3),
    )
}

/// 106-bit Stirling remainder $\mu(x + x_{l} + i(y + y_{l}))$ for $\lVert z\rVert_{\infty} \ge 128$,
/// evaluating $c_{0}/z$, $c_{1}/z^{3}$, and $c_{2}/z^{5}$ in `Wide` and the
/// remaining odd powers in binary64 (`< 2^-112` error).
fn stirling_mu((x, xl): (f64, f64), (y, yl): (f64, f64)) -> [Wide; 2] {
    let inv = Wide::complex_reciprocal(Wide::new((x, xl), 0), Wide::new((y, yl), 0));
    let square = Wide::complex_square(inv);
    let cube = Wide::complex_product(square, inv);
    let fifth = Wide::complex_product(cube, square);
    let [c0_hi, c0_lo, _, _, c3, c4, c5, c6, c7, c8, c9, c10, c11] = Tables::GAMMA_STIRLING;
    let c0 = Wide::new((c0_hi, c0_lo), 0);
    let c1 = Wide::new((-1.0, 0.0), 0).over(Wide::new((360.0, 0.0), 0));
    let c2 = Wide::new((1.0, 0.0), 0).over(Wide::new((1260.0, 0.0), 0));
    let [first_re, first_im] = inv;
    let [third_re, third_im] = cube;
    let [fifth_re, fifth_im] = fifth;
    let lead_re = first_re
        .times(c0)
        .plus(third_re.times(c1))
        .plus(fifth_re.times(c2));
    let lead_im = first_im
        .times(c0)
        .plus(third_im.times(c1))
        .plus(fifth_im.times(c2));
    if x.abs().max(y.abs()) >= f64::from_bits(0x47f0_0000_0000_0000) {
        return [lead_re, lead_im];
    }
    let [sq_re, sq_im] = square;
    let step = [sq_re.pair(0).0, sq_im.pair(0).0];
    let s2 = Dekker::complex_square(step);
    let s4 = Dekker::complex_square(s2);
    let b0 = ComplexGamma::real_block4::<Dekker>(step, s2, [c3, c4, c5, c6]);
    let b1 = ComplexGamma::real_block4::<Dekker>(step, s2, [c7, c8, c9, c10]);
    let b2 = [c11, 0.0];
    let [poly_re, poly_im] = Dekker::complex_mul_add(s4, Dekker::complex_mul_add(s4, b2, b1), b0);
    let seventh = Wide::complex_product(fifth, square);
    let [tail_re, tail_im] = Wide::complex_product(
        seventh,
        [Wide::new((poly_re, 0.0), 0), Wide::new((poly_im, 0.0), 0)],
    );
    [lead_re.plus(tail_re), lead_im.plus(tail_im)]
}

/// Append `weight * ln(pi / sin(pi * ((g + gl) + i(y + yl))))` (modulo $2\pi i$
/// with sign) to `builder` to 106+ bits of precision.
fn push_pi_over_sin(
    builder: &mut Builder,
    (g, gl): (f64, f64),
    (y, yl): (f64, f64),
    weight: f64,
) -> Option<()> {
    if g == 0.0 && gl == 0.0 && y == 0.0 && yl == 0.0 {
        return None;
    }
    if g.abs() < POLE && y.abs() < POLE {
        if y == 0.0 {
            builder.parity ^= g.to_bits() & SIGN;
            let abs_gl = if g < 0.0 { -gl } else { gl };
            builder
                .power
                .base((g.abs(), abs_gl), (0.0, 0.0), 0, &[(-weight, 0.0)]);
        } else {
            builder.power.base((g, gl), (y, yl), 0, &[(-weight, 0.0)]);
        }
        let zeta = [Wide::new((g, gl), 0), Wide::new((y, yl), 0)];
        let [sq_re, sq_im] = Wide::complex_square(zeta);
        let coeff = Wide::new(Tables::POLYGAMMA_PI[1].into(), 0)
            .over(Wide::new((6.0, 0.0), 0))
            .times(Wide::new((weight, 0.0), 0));
        builder.term_wide(sq_re.times(coeff), sq_im.times(coeff));
        return Some(());
    }
    if y.abs() >= 24.0 {
        let [w0, w1] = Tables::LOG_TWO_PI;
        builder.power.term(weight * w0, 0.0, 0);
        builder.power.term(weight * w1, 0.0, 0);
        let sign = if y < 0.0 { -1.0 } else { 1.0 };
        builder.power.base(
            (0.0, 0.0),
            (1.0, 0.0),
            0,
            &[
                (2.0 * weight * sign * g, 2.0 * weight * y.abs()),
                (2.0 * weight * sign * gl, 2.0 * weight * sign * yl),
                (-weight * sign, 0.0),
            ],
        );
        return Some(());
    }
    let [p0, p1] = Tables::LOG_PI;
    builder.power.term(weight * p0, 0.0, 0);
    builder.power.term(weight * p1, 0.0, 0);
    let [sg, cg] = Beta::sin_cos_pi_wide(g, gl);
    if y == 0.0 {
        if sg.high() < 0.0 {
            builder.parity ^= SIGN;
        }
        let abs_s = sg.size();
        let es = abs_s.exponent();
        builder
            .power
            .base(abs_s.pair(-es), (0.0, 0.0), es, &[(-weight, 0.0)]);
        return Some(());
    }
    let sign = if y < 0.0 { -1.0 } else { 1.0 };
    let [sh, ch] = sinh_cosh_pi_wide(y.abs(), sign * yl);
    let sh_signed = if y < 0.0 { sh.negated() } else { sh };
    if g == 0.0 && gl == 0.0 {
        let es = sh.exponent();
        builder
            .power
            .base((0.0, 0.0), sh_signed.pair(-es), es, &[(-weight, 0.0)]);
        return Some(());
    }
    let (sin_re, sin_im) = (sg.times(ch), cg.times(sh_signed));
    let es = sin_re.exponent().max(sin_im.exponent());
    builder
        .power
        .base(sin_re.pair(-es), sin_im.pair(-es), es, &[(-weight, 0.0)]);
    Some(())
}

impl Beta {
    /// 106-bit $\sin\pi(g + g_{l})$ and $\cos\pi(g + g_{l})$ for $|g| \le 1/2$.
    pub fn sin_cos_pi_wide(g: f64, gl: f64) -> [Wide; 2] {
        let one = Wide::new((1.0, 0.0), 0);
        if g.abs() < POLE {
            let t = Wide::new((g, gl), 0).times(Wide::new(Tables::PI.into(), 0));
            let t2 = t.times(t);
            return [
                t.plus(t.times(t2).over(Wide::new((-6.0, 0.0), 0))),
                one.plus(t2.scale(-1).negated()),
            ];
        }
        let angle = Angle::half_turns::<Dekker>(g);
        let r = Wide::new((angle.high, angle.low), 0)
            .plus(Wide::new((gl, 0.0), 0).times(Wide::new(Tables::PI.into(), 0)));
        let r2 = r.times(r);
        let (mut sin_r, mut cos_r, mut pow_s, mut pow_c, mut fact) = (r, one, r, one, 1.0);
        for k in 1..=7_u32 {
            let alt = if k % 2 == 1 { -1.0 } else { 1.0 };
            fact *= f64::from(2 * k - 1) * f64::from(2 * k);
            pow_c = pow_c.times(r2);
            cos_r = cos_r.plus(pow_c.over(Wide::new((alt * fact, 0.0), 0)));
            pow_s = pow_s.times(r2);
            sin_r = sin_r.plus(pow_s.over(Wide::new((alt * fact * f64::from(2 * k + 1), 0.0), 0)));
        }
        let s_pair = Tables::SINE_TABLE
            .get(angle.index & 127)
            .copied()
            .unwrap_or_default();
        let c_pair = Tables::SINE_TABLE
            .get((angle.index + 32) & 127)
            .copied()
            .unwrap_or_default();
        let (ts, tc) = (Wide::new(s_pair.into(), 0), Wide::new(c_pair.into(), 0));
        [
            ts.times(cos_r).plus(tc.times(sin_r)),
            tc.times(cos_r).plus(ts.times(sin_r).negated()),
        ]
    }
}

/// 106-bit $\sinh\pi(y + y_{l})$ and $\cosh\pi(y + y_{l})$ for $0 < y < 32$.
fn sinh_cosh_pi_wide(y: f64, yl: f64) -> [Wide; 2] {
    let one = Wide::new((1.0, 0.0), 0);
    if y < 0.125 {
        let t = Wide::new((y, yl), 0).times(Wide::new(Tables::PI.into(), 0));
        let t2 = t.times(t);
        let (mut sh, mut ch, mut pow_s, mut pow_c, mut fact) = (t, one, t, one, 1.0);
        for k in 1..=12_u32 {
            fact *= f64::from(2 * k - 1) * f64::from(2 * k);
            pow_c = pow_c.times(t2);
            ch = ch.plus(pow_c.over(Wide::new((fact, 0.0), 0)));
            pow_s = pow_s.times(t2);
            sh = sh.plus(pow_s.over(Wide::new((fact * f64::from(2 * k + 1), 0.0), 0)));
        }
        return [sh, ch];
    }
    let [pi, pi_low] = Tables::PI;
    let (scaled, scaled_err) = Dekker::two_product(pi, y);
    let scaled_low = Dekker::mul_add(pi, yl, Dekker::mul_add(pi_low, y, scaled_err));
    let [grid, first, second, third] = Tables::EXP_NATURAL;
    let shifted = Dekker::mul_add(scaled, grid, SHIFT);
    let nearest = shifted - SHIFT;
    let index = shifted
        .to_bits()
        .wrapping_sub(SHIFT.to_bits())
        .cast_signed();
    let r_high = Dekker::mul_add(-nearest, first, scaled);
    let r_mid = Dekker::mul_add(-nearest, second, 0.0);
    let r = Wide::new(r_high.two_sum(r_mid), 0).plus(Wide::new(
        (Dekker::mul_add(-nearest, third, scaled_low), 0.0),
        0,
    ));
    let (mut exp_r, mut pow, mut fact) = (one, one, 1.0);
    for k in 1..=9_u32 {
        fact *= f64::from(k);
        pow = pow.times(r);
        exp_r = exp_r.plus(pow.over(Wide::new((fact, 0.0), 0)));
    }
    let [up_word, up_tail] = Tables::EXP_TABLE
        .get(usize::try_from(index & 127).unwrap_or(0))
        .copied()
        .unwrap_or([0x3ff0_0000_0000_0000, 0]);
    let up = f64::from_bits(up_word);
    let exp_pos = Wide::new((up, up * f64::from_bits(up_tail)), index >> 7).times(exp_r);
    let exp_neg = one.over(exp_pos);
    [
        exp_pos.plus(exp_neg.negated()).scale(-1),
        exp_pos.plus(exp_neg).scale(-1),
    ]
}
