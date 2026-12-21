//! Public `ZetaReference` entry points, thread-local gate caches, and shared
//! domain helpers for real and complex $\zeta^{(n)}(z)$.

use core::cell::RefCell;

use rug::{Complex as Mpc, Float, float::Special};

use super::{Ball, Disc, ZetaDerivArb, ZetaDerivGate, ZetaReference};

/// Cached operand, mixed scale, shifted Dirichlet sign tests, and per-component
/// gate-NaN flags in binary64 (`gate64`) and binary32 (`gate32`).
struct DerivCache {
    key: [u64; 3],
    scale: Option<Float>,
    unresolved: [bool; 2],
    comp_log2: [f64; 2],
    gate64: Option<[bool; 2]>,
    gate32: Option<[bool; 2]>,
}

/// Cached real gate quantities: key, $\log_{2}|\zeta^{(n)}(x)|$, and
/// $\log_{2}(|\zeta^{(n)}(x)| / E_{\text{approx}})$.
struct RealGateCache {
    key: [u64; 2],
    log2_value: f64,
    log2_ratio: Option<f64>,
    trap_done: bool,
}

thread_local! {
    static LAST_DERIV_SCALE: RefCell<Option<DerivCache>> = const { RefCell::new(None) };
    static LAST_REAL_GATE: RefCell<Option<RealGateCache>> = const { RefCell::new(None) };
}

/// First unsupported rounded order: $2^{63}$.
const ORDER_LIMIT: f64 = f64::from_bits(0x43e0_0000_0000_0000);

/// Shared constants and domain helpers for `zeta_deriv` references and gates.
#[derive(Clone, Copy, Debug)]
pub struct ZetaDerivRef;

impl ZetaReference {
    /// Real $\zeta^{(n)}(x)$ via Arb for all $0 \le n \le 2^{63} - 1$.
    pub fn real_deriv(x: f64, order_f: f64, precision: u32) -> Float {
        let value = eval_real_deriv(x, order_f, precision);
        if let Some(order) = ZetaDerivRef::decode_order(order_f)
            && x.is_finite()
        {
            let log2_value = ZetaDerivRef::float_log2_abs(&value);
            LAST_REAL_GATE.with(|cell| {
                *cell.borrow_mut() = Some(RealGateCache {
                    key: [x.to_bits(), order],
                    log2_value,
                    log2_ratio: None,
                    trap_done: false,
                });
            });
        }
        value
    }

    /// Whether real $\zeta^{(n)}(x)$ may return `NaN` in `format` (`0` f32, `1` f64)
    /// due to a documented acceptance gate or unresolved overflow sign.
    pub fn real_deriv_allows_nan(&[x, order_f, ..]: &[f64; 6], _: usize, format: usize) -> bool {
        let Some(order) = ZetaDerivRef::decode_order(order_f) else {
            return false;
        };
        if !x.is_finite() || order == 0 {
            return false;
        }
        let snapshot = || {
            LAST_REAL_GATE.with(|cell| {
                cell.borrow().as_ref().and_then(|cache| {
                    (cache.key == [x.to_bits(), order]).then_some((
                        cache.log2_value,
                        cache.log2_ratio,
                        cache.trap_done,
                    ))
                })
            })
        };
        let (log2_value, cached_ratio, trap_done) = snapshot().unwrap_or_else(|| {
            let value = Self::real_deriv(x, order_f, 128);
            let computed = ZetaDerivRef::float_log2_abs(&value);
            snapshot().unwrap_or((computed, None, false))
        });
        let log2_ratio = if trap_done {
            cached_ratio
        } else {
            let ratio = if (1..=ZetaDerivRef::QUAD_MAX_ORDER).contains(&order)
                && x < -1.0
                && !(order >= 20 && (x - 1.0).abs() <= ZetaDerivRef::pole_radius(order))
            {
                ZetaDerivGate::trap_envelope_log2(x, order).map(|log2_env| log2_value - log2_env)
            } else {
                None
            };
            LAST_REAL_GATE.with(|cell| {
                if let Some(cache) = cell.borrow_mut().as_mut()
                    && cache.key == [x.to_bits(), order]
                {
                    cache.log2_ratio = ratio;
                    cache.trap_done = true;
                }
            });
            ratio
        };
        ZetaDerivGate::real_allows_nan(x, order, format, log2_value, log2_ratio)
    }

    /// Complex $\zeta^{(n)}(z)$ via Arb for all $0 \le n \le 2^{63} - 1$.
    pub fn complex_deriv(z: &Mpc, order_c: &Mpc, precision: u32) -> Mpc {
        let mut unresolved = [false; 2];
        let res = eval_complex_deriv(z, order_c, precision, &mut unresolved);
        if let Some(order) = ZetaDerivRef::decode_order(order_c.real().to_f64())
            && order != 0
        {
            let (re, im) = (z.real().to_f64(), z.imag().to_f64());
            let scale = (!res.real().is_nan() && !res.imag().is_nan()).then(|| {
                let ra = Float::with_val(precision, res.real().abs_ref());
                let ia = Float::with_val(precision, res.imag().abs_ref());
                if ra >= ia { ra } else { ia }
            });
            let comp_log2 = [
                ZetaDerivRef::float_log2_abs(&Float::with_val(precision, res.real().abs_ref())),
                ZetaDerivRef::float_log2_abs(&Float::with_val(precision, res.imag().abs_ref())),
            ];
            LAST_DERIV_SCALE.with(|cell| {
                *cell.borrow_mut() = Some(DerivCache {
                    key: [re.to_bits(), im.to_bits(), order],
                    scale,
                    unresolved,
                    comp_log2,
                    gate64: None,
                    gate32: None,
                });
            });
        }
        res
    }

    /// Mixed-bound magnitude $M(z, n) = \max(|\operatorname{Re}\zeta^{(n)}(z)|, |\operatorname{Im}\zeta^{(n)}(z)|)$.
    pub fn deriv_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, order_c, ..] = operands;
        let Some(order) = ZetaDerivRef::decode_order(order_c.real().to_f64()) else {
            return [None, None];
        };
        if order == 0 {
            return Self::magnitude(operands, precision);
        }
        let (x, im) = (z.real().to_f64(), z.imag().to_f64());
        let y = im.abs();
        if !x.is_finite() || !y.is_finite() || y == 0.0 {
            return [None, None];
        }
        let cached = LAST_DERIV_SCALE.with(|cell| {
            let guard = cell.borrow();
            match &*guard {
                Some(cache) if cache.key == [x.to_bits(), im.to_bits(), order] => {
                    Some(cache.scale.as_ref().map(|v| Float::with_val(precision, v)))
                }
                _ => None,
            }
        });
        if let Some(scale_opt) = cached {
            return scale_opt
                .map_or_else(|| [None, None], |scale| [Some(scale.clone()), Some(scale)]);
        }
        let val = eval_complex_deriv(z, order_c, 64, &mut [false; 2]);
        if val.real().is_nan() || val.imag().is_nan() {
            return [None, None];
        }
        let re_abs = Float::with_val(precision, val.real().abs_ref());
        let im_abs = Float::with_val(precision, val.imag().abs_ref());
        let scale = if re_abs >= im_abs { re_abs } else { im_abs };
        [Some(scale.clone()), Some(scale)]
    }

    /// Whether complex $\zeta^{(n)}(z)$ may return `NaN` for `component` in
    /// `format` (`0` f32, `1` f64) due to a documented acceptance gate or
    /// unresolved overflow sign.
    pub fn complex_deriv_allows_nan(
        &[re, im, order_f, ..]: &[f64; 6],
        component: usize,
        format: usize,
    ) -> bool {
        let Some(order) = ZetaDerivRef::decode_order(order_f) else {
            return false;
        };
        if !re.is_finite() || !im.is_finite() || order == 0 {
            return false;
        }
        if im == 0.0 {
            return Self::real_deriv_allows_nan(&[re, order_f, 0.0, 0.0, 0.0, 0.0], 0, format);
        }
        let snapshot = || {
            LAST_DERIV_SCALE.with(|cell| {
                cell.borrow().as_ref().and_then(|cache| {
                    (cache.key == [re.to_bits(), im.to_bits(), order]).then_some((
                        cache.unresolved,
                        cache.comp_log2,
                        cache.gate64,
                        cache.gate32,
                    ))
                })
            })
        };
        let (unresolved, comp_log2, gate64, gate32) = snapshot().unwrap_or_else(|| {
            let z = Mpc::with_val(128, (re, im));
            let order_c = Mpc::with_val(128, (order_f, 0.0));
            drop(Self::complex_deriv(&z, &order_c, 128));
            snapshot().unwrap_or(([false, false], [f64::NAN, f64::NAN], None, None))
        });
        if let (Some(g64), Some(g32)) = (gate64, gate32) {
            let flags = if format == 0 { g32 } else { g64 };
            return flags.get(component).copied().unwrap_or(false);
        }
        let log2_s = comp_log2[0].max(comp_log2[1]);
        let (g64, g32) =
            ZetaDerivGate::complex_gate_flags(re, im.abs(), order, comp_log2, log2_s, unresolved);
        LAST_DERIV_SCALE.with(|cell| {
            if let Some(cache) = cell.borrow_mut().as_mut()
                && cache.key == [re.to_bits(), im.to_bits(), order]
            {
                cache.gate64 = Some(g64);
                cache.gate32 = Some(g32);
            }
        });
        let flags = if format == 0 { g32 } else { g64 };
        flags.get(component).copied().unwrap_or(false)
    }
}

/// Inner Arb dispatcher for real $\zeta^{(n)}(x)$.
fn eval_real_deriv(x: f64, order_f: f64, precision: u32) -> Float {
    let Some(order) = ZetaDerivRef::decode_order(order_f) else {
        return Float::with_val(precision, Special::Nan);
    };
    if order == 0 {
        return ZetaReference::real(x, precision);
    }
    if x.is_nan() || x == f64::NEG_INFINITY {
        return Float::with_val(precision, Special::Nan);
    }
    let odd = order & 1 != 0;
    if x == f64::INFINITY {
        return Float::with_val(precision, if odd { -0.0 } else { 0.0 });
    }
    if x.to_bits() == 1.0_f64.to_bits() {
        return Float::with_val(
            precision,
            if odd {
                Special::NegInfinity
            } else {
                Special::Nan
            },
        );
    }
    let radius = (x - 1.0).abs();

    if order >= 20 && radius <= ZetaDerivRef::pole_radius(order) {
        if order > ZetaDerivRef::QUAD_MAX_ORDER {
            let neg = odd || x < 1.0;
            return Float::with_val(precision, Float::i_exp(if neg { -1 } else { 1 }, 4096));
        }
        return ZetaDerivArb::real_pole(x, order, precision);
    }
    if order > ZetaDerivRef::QUAD_MAX_ORDER && x <= 1.0 {
        return Float::with_val(precision, Special::Nan);
    }
    if order >= 50_000 {
        return ZetaDerivArb::real_peak(x, order, precision);
    }

    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let ratio_limit = if order >= 1500 { 8.0 } else { 5.8 };
    if order >= 1500 || x >= 180.0 {
        if nf > ratio_limit * x {
            return Float::with_val(precision, Float::i_exp(if odd { -1 } else { 1 }, 4096));
        }
        return ZetaDerivArb::real_dirichlet_window(x, order, precision);
    }
    if x >= 0.7_f64.mul_add(nf, 23.5) {
        return ZetaDerivArb::real_dirichlet_window(x, order, precision);
    }
    if x <= -270.0 {
        return ZetaDerivArb::real_far_neg(x, order, precision);
    }

    let n_ord = usize::try_from(order).unwrap_or(0);
    let start = i64::from(precision) + 128 + i64::try_from(n_ord).unwrap_or(0) * 2;
    Ball::converge(precision, precision, |working| {
        let prec = working.max(start);
        if x >= -0.5 {
            let jet = Disc::of(x, 0.0).zeta_jet(n_ord + 1, prec, false);
            let fac = Ball::factorial_u64(order, prec);
            jet.get(n_ord)
                .map_or_else(|| Ball::of(f64::NAN), |entry| entry.real().mul(&fac, prec))
        } else {
            ZetaDerivArb::reflected_zeta_deriv(x, 0.0, order, precision, prec).real()
        }
    })
}

/// Inner Arb dispatcher for complex $\zeta^{(n)}(z)$.
fn eval_complex_deriv(z: &Mpc, order_c: &Mpc, precision: u32, unresolved: &mut [bool; 2]) -> Mpc {
    let nan = Mpc::with_val(precision, (f64::NAN, f64::NAN));
    let Some(order) = ZetaDerivRef::decode_order(order_c.real().to_f64()) else {
        return nan;
    };
    if order == 0 {
        return ZetaReference::complex(z, precision);
    }
    let (re, im) = (z.real().to_f64(), z.imag().to_f64());
    if re.is_nan() || im.is_nan() {
        return nan;
    }
    let y = im.abs();
    if y == 0.0 {
        let rv = ZetaReference::real_deriv(re, order_c.real().to_f64(), precision);
        return if rv.is_nan() {
            nan
        } else {
            Mpc::with_val(precision, (rv, im))
        };
    }
    let odd = order & 1 != 0;
    if re == f64::INFINITY && y.is_finite() {
        return Mpc::with_val(
            precision,
            (if odd { -0.0 } else { 0.0 }, 0.0_f64.copysign(im)),
        );
    }
    if !re.is_finite() || !y.is_finite() {
        return nan;
    }
    let radius = (re - 1.0).hypot(y);

    let pole_r = ZetaDerivRef::pole_radius(order);
    let pole_limit = if order > ZetaDerivRef::QUAD_MAX_ORDER {
        pole_r * 4.0_f64.mul_add(f64::EPSILON, 1.0)
    } else {
        pole_r
    };
    if order >= 20 && radius <= pole_limit {
        return ZetaDerivArb::complex_pole(re, y, im, order, precision, unresolved);
    }
    if order > ZetaDerivRef::QUAD_MAX_ORDER {
        if re > 1.0 && order >= 50_000 {
            return ZetaDerivArb::complex_peak(re, y, im, order, precision, unresolved);
        }
        if ZetaDerivRef::in_complex_high_window(re, order) {
            if order < 1500 && y <= 4096.0 {
                return ZetaDerivArb::complex_general(re, y, im, order, precision, unresolved);
            }
            let (value, flags) =
                ZetaDerivArb::complex_dirichlet_window(re, y, im, order, precision);
            *unresolved = flags;
            return value;
        }
        return nan;
    }

    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let strip_edge = 0.7_f64.mul_add(nf, 23.5);
    if re >= 180.0
        || (re > 1.0 && re >= strip_edge)
        || (y > 4096.0 && y <= ZetaDerivRef::RS_T_MAX && re >= 60.0 && nf <= 3.5 * re)
    {
        let (value, flags) = ZetaDerivArb::complex_dirichlet_window(re, y, im, order, precision);
        *unresolved = flags;
        return value;
    }
    if y > ZetaDerivRef::RS_T_MAX && re > -strip_edge {
        return nan;
    }
    ZetaDerivArb::complex_general(re, y, im, order, precision, unresolved)
}

impl ZetaDerivRef {
    /// Maximum order with general strip / LHP evaluation.
    pub const QUAD_MAX_ORDER: u64 = 600;

    /// Maximum imaginary height inside the critical strip: $2^{28}$.
    pub const RS_T_MAX: f64 = 268_435_456.0;

    /// Dirichlet height threshold $2^{-34}$ (`TINY_DIRICHLET_Y`).
    pub const TINY_DIRICHLET_Y: f64 = f64::from_bits(0x3dd0_0000_0000_0000);

    /// Decode rounded integer order in $[0, 2^{63} - 1]$ (ties away from zero).
    pub fn decode_order(order_f: f64) -> Option<u64> {
        if !order_f.is_finite() {
            return None;
        }
        let rounded = order_f.round();
        if !(0.0..ORDER_LIMIT).contains(&rounded) {
            return None;
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "rounded is an integer in [0, 2^63 - 1]"
        )]
        Some(rounded as u64)
    }

    /// Pole-dominance radius matching `ZetaDeriv::pole_radius`.
    pub fn pole_radius(order: u64) -> f64 {
        if order < 20 {
            0.0
        } else if order < 27 {
            1.0
        } else if order < 50 {
            2.0
        } else {
            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "0.199 * n / ln(n) is a smooth radius estimate"
            )]
            let nf = order as f64;
            (0.199 * nf) / nf.ln()
        }
    }

    /// Pole-only component gap (`complex_zeta_deriv_cold.md`).
    pub fn pole_gap(order: u64) -> i64 {
        let bits = i64::from(64 - order.leading_zeros());
        (91 - bits).clamp(8, 50)
    }

    /// Supported complex high-order Dirichlet window ($601 \le n < 50000$, $x > 1$):
    /// $(n \ge 1500 \land n \le 8x) \lor (x \ge 68 \land n \le 8.8x)$, matching
    /// `ComplexZetaDeriv::complete`.
    pub fn in_complex_high_window(x: f64, order: u64) -> bool {
        if x <= 1.0 || !((Self::QUAD_MAX_ORDER + 1)..50_000).contains(&order) {
            return false;
        }
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        (order >= 1500 && nf <= 8.0 * x) || (x >= 68.0 && nf <= 8.8 * x)
    }

    /// $\log_{2}|v|$ of an exact reference component (`-∞` for zero, NaN for NaN).
    pub fn float_log2_abs(value: &Float) -> f64 {
        if value.is_nan() {
            f64::NAN
        } else if value.is_zero() {
            f64::NEG_INFINITY
        } else {
            let magnitude = Float::with_val(64, value.abs_ref());
            Float::with_val(64, magnitude.log2_ref()).to_f64()
        }
    }
}
