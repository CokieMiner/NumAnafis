//! Arb references and mixed-bound magnitudes for general-order real and
//! complex `polygamma` ($0 \le n \le 2^{63} - 1$, `polygamma_higher.md` and
//! `complex_polygamma_higher.md`).

use rug::{Complex as Mpc, Float};

use super::{Ball, ComplexEulerian, Disc, HigherPolygammaArb, RealEulerian};

/// Exclusive upper bound $2^{63}$ on rounded integer polygamma orders, and
/// integer-spacing / super-overflow thresholds.
const ORDER_LIMIT: f64 = f64::from_bits(0x43e0_0000_0000_0000);
const INTEGERS: f64 = f64::from_bits(0xc330_0000_0000_0000);
const BRIDGED_ORDER: u64 = 16_384;
const REAL_OVERFLOW_ORDER: u64 = 15_000;

impl RealEulerian {
    /// Real $\psi^{(n)}(x)$ for rounded integer order $n \ge 0$ (`polygamma_higher.md`).
    pub fn polygamma(x: f64, order_f: f64, precision: u32) -> Float {
        let Some(order) = decode_order(order_f) else {
            return Float::with_val(precision, f64::NAN);
        };
        match order {
            0 => return Float::with_val(precision, Float::with_val(precision, x).digamma_ref()),
            1 => return Self::Trigamma.reference(x, precision),
            2 => return Self::Tetragamma.reference(x, precision),
            _ => {}
        }
        if x.is_nan() {
            return Float::with_val(precision, f64::NAN);
        }
        let odd = order & 1 != 0;
        if x == 0.0 {
            return Float::with_val(precision, if odd { f64::INFINITY } else { -1.0 / x });
        }
        if x.is_infinite() {
            return Float::with_val(
                precision,
                if x > 0.0 {
                    if odd { 0.0 } else { -0.0 }
                } else {
                    f64::NAN
                },
            );
        }
        if x < 0.0 && (x <= INTEGERS || x.fract() == 0.0) {
            return Float::with_val(precision, if odd { f64::INFINITY } else { f64::NAN });
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "Threshold estimate uses float approximation of s = n + 1"
        )]
        let s_f = (order + 1) as f64;
        if x >= 0.5 {
            let rad = (11.0 / 32.0_f64).mul_add(s_f, 9.0);
            if order >= REAL_OVERFLOW_ORDER && x < rad {
                return Float::with_val(
                    precision,
                    if odd {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    },
                );
            }
            if order >= 1100 && x >= 2.0 * s_f {
                return Float::with_val(precision, Float::i_exp(if odd { 1 } else { -1 }, -4096));
            }
            return Ball::converge(precision, precision, |working| {
                HigherPolygammaArb::rhp(order, &Ball::of(x), &Ball::of(0.0), x, 0.0, working).real()
            });
        }
        if x < -0.25 {
            let g = x - x.round();
            if !odd && g.abs().to_bits() == 0x3fe0_0000_0000_0000 {
                let u_approx = 1.0 - x;
                let rad = (11.0 / 32.0_f64).mul_add(s_f, 9.0);
                if order >= REAL_OVERFLOW_ORDER && u_approx < rad {
                    return Float::with_val(precision, f64::NEG_INFINITY);
                }
                if order >= 1100 && u_approx >= 2.0 * s_f {
                    return Float::with_val(precision, Float::i_exp(-1, -4096));
                }
                return Ball::converge(precision, precision, |working| {
                    let u = Ball::of(1.0).add(&Ball::of(-x), working);
                    HigherPolygammaArb::rhp(order, &u, &Ball::of(0.0), u_approx, 0.0, working)
                        .real()
                });
            }
            if (odd && order >= 151) || (!odd && order >= 156) {
                return Float::with_val(
                    precision,
                    if odd {
                        f64::INFINITY
                    } else {
                        -f64::INFINITY.copysign(g)
                    },
                );
            }
        }
        if x >= -0.25 && order >= REAL_OVERFLOW_ORDER {
            return Float::with_val(
                precision,
                if odd {
                    f64::INFINITY
                } else if x > 0.0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
            );
        }
        Ball::converge(precision, precision, |working| {
            real_lhp_arb(order, x, working)
        })
    }
}

impl ComplexEulerian {
    /// Outside the real axis, an overflowing coordinate may have an unresolved
    /// sign inside the super-overflow wedge.
    pub fn polygamma_nan_on_overflow(&[re, im, order, ..]: &[f64; 6], _: usize) -> bool {
        re.is_finite()
            && im.is_finite()
            && im != 0.0
            && decode_order(order).is_some_and(|n| in_super_overflow_wedge(n, re, im.abs()))
    }

    /// Complex $\psi^{(n)}(z)$ for rounded integer order $n \ge 0$
    /// (`complex_polygamma_higher.md`).
    pub fn polygamma(z: &Mpc, order_c: &Mpc, precision: u32) -> Mpc {
        let nan = Mpc::with_val(precision, (f64::NAN, f64::NAN));
        let order_re = order_c.real().to_f64();
        let Some(order) = decode_order(order_re) else {
            return nan;
        };
        match order {
            0 => return Self::Digamma.reference(z, precision),
            1 => return Self::Trigamma.reference(z, precision),
            2 => return Self::Tetragamma.reference(z, precision),
            _ => {}
        }
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        if re.is_nan() || im.is_nan() {
            return nan;
        }
        let y = im.abs();
        if y == 0.0 {
            let real_val = RealEulerian::polygamma(re, order_c.real().to_f64(), precision);
            if real_val.is_nan() {
                return nan;
            }
            let imag_zero = if im.is_sign_negative() { -0.0 } else { 0.0 };
            return Mpc::with_val(precision, (real_val, imag_zero));
        }
        let flip = |v: f64| if im.is_sign_negative() { -v } else { v };
        if re == f64::NEG_INFINITY {
            return nan;
        }
        if re == f64::INFINITY {
            let odd = order & 1 != 0;
            let (zr, zi) = if odd { (0.0, -0.0) } else { (-0.0, 0.0) };
            return Mpc::with_val(precision, (zr, flip(zi)));
        }
        if y == f64::INFINITY {
            let side = re - 0.5;
            let (zr, zi) = match order & 3 {
                0 => (-0.0, -0.0_f64.copysign(side)),
                1 => (0.0_f64.copysign(side), -0.0),
                2 => (0.0, 0.0_f64.copysign(side)),
                _ => (-0.0_f64.copysign(side), 0.0),
            };
            return Mpc::with_val(precision, (zr, flip(zi)));
        }
        let (first, second) = Disc::converge(precision, |working| {
            complex_higher_arb(order, re, y, working)
        });
        Mpc::with_val(
            precision,
            (
                first,
                if im.is_sign_negative() {
                    -second
                } else {
                    second
                },
            ),
        )
    }

    /// Mixed magnitude $S_{n}(z)$ off the real axis for complex `polygamma`.
    pub fn polygamma_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, ord, _] = operands;
        let Some(order) = decode_order(ord.real().to_f64()) else {
            return [None, None];
        };
        match order {
            0 => return Self::Digamma.magnitude(operands, precision),
            1 => return Self::Trigamma.magnitude(operands, precision),
            2 => return Self::Tetragamma.magnitude(operands, precision),
            _ => {}
        }
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        if !(re.is_finite() && im.is_finite()) || im == 0.0 {
            return [None, None];
        }
        let y = im.abs();
        if in_super_overflow_wedge(order, re, y) {
            return [None, None];
        }
        let value = Ball::converge(precision, 64, |working| {
            HigherPolygammaArb::complex_mag(order, re, y, working)
        });
        let half_line =
            re.to_bits() == 0.5_f64.to_bits() && y >= HigherPolygammaArb::fourier_height(order);
        let odd = order & 1 != 0;
        [
            (!(half_line && odd)).then(|| value.clone()),
            (!half_line || odd).then_some(value),
        ]
    }
}

/// Whether $n \ge 16384$ places any RHP evaluation of $\psi^{(n)}(x + iy)$
/// inside the super-overflow wedge $\frac{1}{2}\sqrt{s} < |w| < R_{n}$.
fn in_super_overflow_wedge(order: u64, re: f64, y: f64) -> bool {
    if order < BRIDGED_ORDER {
        return false;
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Float bounds check on s = n + 1"
    )]
    let s_f = (order + 1) as f64;
    let rad = (11.0 / 32.0_f64).mul_add(s_f, 9.0);
    let in_wedge =
        |a: f64| !HigherPolygammaArb::hypot_ge(a, y, rad) && a.mul_add(a, y * y) > 0.25 * s_f;
    if re >= 0.5 {
        return in_wedge(re);
    }
    let n_f = s_f - 1.0;
    if y >= 0.125_f64.mul_add(n_f, 9.0) {
        return in_wedge(1.0 - re);
    }
    let g = if re <= INTEGERS { 0.0 } else { re - re.round() };
    if g == 0.0 {
        return in_wedge(1.0) || (re != 0.0 && in_wedge(1.0 - re));
    }
    if re > -0.5 {
        return in_wedge(1.0 + re);
    }
    in_wedge(1.0 - re) || in_wedge(1.0 + g) || in_wedge(1.0 - g)
}

/// Real left-half-plane $\psi^{(n)}(x)$ ($x < 1/2$, $3 \le n < 15000$) in `Ball`.
fn real_lhp_arb(order: u64, x: f64, working: i64) -> Ball {
    if x > -0.5 {
        let sx = Ball::of(1.0).add(&Ball::of(x), working);
        let reg = HigherPolygammaArb::rhp(order, &sx, &Ball::of(0.0), 1.0 + x, 0.0, working).real();
        let pole = HigherPolygammaArb::pole(order, x, 0.0, working).real();
        return reg.add(&pole, working);
    }
    let u = Ball::of(1.0).add(&Ball::of(-x), working);
    let refl_raw = HigherPolygammaArb::rhp(order, &u, &Ball::of(0.0), 1.0 - x, 0.0, working).real();
    let refl = if order & 1 != 0 {
        refl_raw.neg()
    } else {
        refl_raw
    };
    let g = x - x.round();
    if order & 1 == 0 && g.abs().to_bits() == 0x3fe0_0000_0000_0000 {
        return refl;
    }
    refl.add(&real_trig_arb(order, g, working), working)
}

/// Real $T_{n}(g) = (-1)^{n + 1}n!g^{-(n + 1)} + \psi^{(n)}(1 + g) + (-1)^{n + 1}\psi^{(n)}(1 - g)$
/// for $0 < |g| \le 1/2$.
fn real_trig_arb(order: u64, g: f64, working: i64) -> Ball {
    let gp = Ball::of(1.0).add(&Ball::of(g), working);
    let gm = Ball::of(1.0).add(&Ball::of(-g), working);
    let pos = HigherPolygammaArb::rhp(order, &gp, &Ball::of(0.0), 1.0 + g, 0.0, working).real();
    let neg_raw = HigherPolygammaArb::rhp(order, &gm, &Ball::of(0.0), 1.0 - g, 0.0, working).real();
    let neg = if order & 1 != 0 {
        neg_raw
    } else {
        neg_raw.neg()
    };
    let pole = HigherPolygammaArb::pole(order, g, 0.0, working).real();
    pole.add(&pos, working).add(&neg, working)
}

/// Complex $\psi^{(n)}(x + iy)$ ($y > 0$, $3 \le n \le 2^{63} - 1$) in `Disc`.
fn complex_higher_arb(order: u64, x: f64, y: f64, working: i64) -> Disc {
    let y_ball = Ball::of(y);
    let odd = order & 1 != 0;
    let q_thresh = HigherPolygammaArb::fourier_height(order);
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Rounded height threshold only decides the independent evaluation"
    )]
    let lower_fourier = order >= BRIDGED_ORDER && y * y >= 0.25 * ((order + 1) as f64);
    if x >= 0.5 {
        let value = HigherPolygammaArb::rhp(order, &Ball::of(x), &y_ball, x, y, working);
        if x.to_bits() == 0.5_f64.to_bits() && (y >= q_thresh || lower_fourier) {
            let part = HigherPolygammaArb::half_line_fourier(order, y, working);
            return if odd {
                Disc::from_balls(&part, &value.imag())
            } else {
                Disc::from_balls(&value.real(), &part)
            };
        }
        return value;
    }
    let g = if x <= INTEGERS { 0.0 } else { x - x.round() };
    if y >= q_thresh || (lower_fourier && x < -0.5) {
        let u = Ball::of(1.0).add(&Ball::of(-x), working);
        let r_val = HigherPolygammaArb::rhp(order, &u, &y_ball, 1.0 - x, y, working);
        let refl = if odd {
            r_val.conj().neg()
        } else {
            r_val.conj()
        };
        let trig = HigherPolygammaArb::q_series(order, g, y, working);
        return refl.add(&trig, working);
    }
    if lower_fourier && x >= -0.5 {
        return HigherPolygammaArb::rhp(order, &Ball::of(x), &y_ball, x, y, working);
    }
    if g == 0.0 {
        return pole_line_arb(order, x, y, working);
    }
    if x > -0.5 {
        let sx = Ball::of(1.0).add(&Ball::of(x), working);
        let reg = HigherPolygammaArb::rhp(order, &sx, &y_ball, 1.0 + x, y, working);
        let pole = HigherPolygammaArb::pole(order, x, y, working);
        return reg.add(&pole, working);
    }
    let u = Ball::of(1.0).add(&Ball::of(-x), working);
    let r_val = HigherPolygammaArb::rhp(order, &u, &y_ball, 1.0 - x, y, working);
    let refl = if odd {
        r_val.conj().neg()
    } else {
        r_val.conj()
    };
    let gp = Ball::of(1.0).add(&Ball::of(g), working);
    let gm = Ball::of(1.0).add(&Ball::of(-g), working);
    let pos = HigherPolygammaArb::rhp(order, &gp, &y_ball, 1.0 + g, y, working);
    let neg_raw = HigherPolygammaArb::rhp(order, &gm, &y_ball, 1.0 - g, y, working).conj();
    let neg = if odd { neg_raw } else { neg_raw.neg() };
    let raw_trig = HigherPolygammaArb::pole(order, g, y, working)
        .add(&pos, working)
        .add(&neg, working);
    let trig = if g.abs().to_bits() == 0x3fe0_0000_0000_0000 {
        if odd {
            Disc::from_balls(&raw_trig.real(), &Ball::of(0.0))
        } else {
            Disc::from_balls(&Ball::of(0.0), &raw_trig.imag())
        }
    } else {
        raw_trig
    };
    refl.add(&trig, working)
}

/// Exact nonpositive-integer vertical line $z = -m + iy$ ($g = 0, m \ge 0$).
fn pole_line_arb(order: u64, x: f64, y: f64, working: i64) -> Disc {
    let odd = order & 1 != 0;
    let y_ball = Ball::of(y);
    let p1 = HigherPolygammaArb::rhp(order, &Ball::of(1.0), &y_ball, 1.0, y, working);
    let pm = if x == 0.0 {
        Disc::from_balls(&p1.real(), &p1.imag())
    } else {
        let u = Ball::of(1.0).add(&Ball::of(-x), working);
        HigherPolygammaArb::rhp(order, &u, &y_ball, 1.0 - x, y, working)
    };
    let s = order + 1;
    let lg = Ball::of_u64(s).lgamma(working);
    let ln_y = Disc::from_balls(&y_ball, &Ball::of(0.0)).ln(working).real();
    let pole_mag = lg
        .add(&ln_y.mul(&Ball::of_u64(s), working).neg(), working)
        .exp(working);
    if odd {
        let pole = if (s >> 1) & 1 == 0 {
            pole_mag
        } else {
            pole_mag.neg()
        };
        let reg = if x == 0.0 {
            p1.real()
        } else {
            p1.real().scale(1).add(&pm.real().neg(), working)
        };
        Disc::from_balls(&pole.add(&reg, working), &pm.imag())
    } else {
        let pole = if (order >> 1) & 1 == 0 {
            pole_mag
        } else {
            pole_mag.neg()
        };
        let reg = if x == 0.0 {
            p1.imag()
        } else {
            p1.imag().scale(1).add(&pm.imag().neg(), working)
        };
        Disc::from_balls(&pm.real(), &pole.add(&reg, working))
    }
}

/// Round `order_re` (ties away from zero) and validate $0 \le n < 2^{63}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Rounded order is an integer verified in [0, 2^63)"
)]
fn decode_order(order_re: f64) -> Option<u64> {
    let rounded = order_re.round();
    (0.0..ORDER_LIMIT)
        .contains(&rounded)
        .then_some(rounded as u64)
}
