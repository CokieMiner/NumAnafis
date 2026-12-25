//! Signed overflow for the high-order Hurwitz sum where its terms decay
//! geometrically. Steep-angle tests live in `complex_polygamma_steep.rs`.
//! The component tests are proved in `complex_polygamma_overflow.md`.

use core::marker::PhantomData;

use crate::types::Complex;

use super::{
    Binary, ComplexHigherPolygamma, FixedPower, FourierWindowOverflow, Kernel, Multiplier, Root,
    SteepOverflow, Wide,
};

/// Absolute error allowance in units of the leading term's magnitude.
pub const WEDGE_MARGIN: f64 = f64::from_bits(0x3d40_0000_0000_0000); // 2^-43
const LONG_SUM_MARGIN: f64 = f64::from_bits(0x3d60_0000_0000_0000); // 2^-41
const ORIENTED_MARGIN: f64 = f64::from_bits(0x3a70_0000_0000_0000); // 2^-88
const DIRECT_WIDTH: f64 = 3072.0;
const EXTENDED_SHIFTS: i32 = 32_760;
const FINE_WIDTH: f64 = 32768.0;
const FINE_SHIFTS: i32 = 393_216;
/// Smallest height ratio used by the Euler–Maclaurin overflow sign test.
const EM_HEIGHT: f64 = 0.1875;

/// Mutable certification state shared across steep and direct overflow passes,
/// avoiding closure parameters across `Multiplier`-generic helpers.
pub struct OverflowState {
    pub mask: u8,
    pub overflow: [f64; 2],
    pub margins: [f64; 2],
}

impl OverflowState {
    /// Certify any uncertified components whose magnitude clears `tail + margin`.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn certify(&mut self, parts: [Wide; 2], tail: f64, errors: Option<[f64; 2]>) -> bool {
        let margins = errors.unwrap_or(self.margins);
        for (bit, ((part, out), margin)) in [1, 2]
            .into_iter()
            .zip(parts.into_iter().zip(&mut self.overflow).zip(margins))
        {
            if self.mask & bit != 0 && part.round().abs() > tail + margin {
                *out = f64::INFINITY.copysign(part.high());
                self.mask &= !bit;
            }
        }
        self.mask == 0
    }
}

/// Anchor for shifted Hurwitz ratios $(z / (z + k))^{s}$ or oriented terms
/// $|z|^{s} (z + k)^{-s}$ in `FixedPower`.
pub struct HurwitzTerms {
    anchor: FixedPower,
    x: (f64, f64),
    y: f64,
    factors: [(f64, f64); 2],
}

impl HurwitzTerms {
    /// Build the shared `FixedPower` anchor for shifted Hurwitz ratios.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn new(x: (f64, f64), y: f64, power: (f64, f64), oriented: bool) -> Self {
        let factors = [(-power.0, 0.0), (-power.1, 0.0)];
        let mut anchor = FixedPower::new();
        if oriented {
            let halves = [(0.5 * power.0, 0.0), (0.5 * power.1, 0.0)];
            anchor.base(x, (y, 0.0), 0, &halves);
            anchor.base(x, (-y, 0.0), 0, &halves);
        } else {
            anchor.base(x, (y, 0.0), 0, &[(power.0, 0.0), (power.1, 0.0)]);
        }
        Self {
            anchor,
            x,
            y,
            factors,
        }
    }
}

/// Outlined evaluator for the $k$-th shifted Hurwitz term in `[Wide; 2]`,
/// keeping the working `FixedPower` copy off callers that hold `HurwitzTerms`.
#[derive(Clone, Copy, Debug)]
pub struct HurwitzTerm<'buf>(PhantomData<&'buf ()>);

impl<'buf> Kernel for HurwitzTerm<'buf> {
    type First = &'buf HurwitzTerms;
    type Second = i32;
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(terms: &'buf HurwitzTerms, k: i32, (): ()) -> [Wide; 2] {
        let mut term = terms.anchor;
        let (high, low) = terms.x.0.two_sum(f64::from(k));
        term.base((high, low + terms.x.1), (terms.y, 0.0), 0, &terms.factors);
        term.finish_wide::<M>()
    }
}

/// Certify each signed overflow for $n \ge 16384$ and
/// $\frac{1}{2}\sqrt{n + 1} < |z| < 9 + \frac{11}{32}(n + 1)$ (and on
/// $-1/2 \le x < 1/2$ below the upper Fourier cutoff), dispatched via
/// `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct ComplexWedgeOverflow;

impl Kernel for ComplexWedgeOverflow {
    type First = f64;
    type Second = f64;
    type Third = (u64, bool);
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (order, half_line_fourier): (u64, bool)) -> Complex<f64> {
        let sign = if order & 1 != 0 { 1.0 } else { -1.0 };
        let [re, im] = if order & 1 != 0 && x.to_bits() == y.to_bits() {
            // The leading term is on an axis. Determine the other sign using
            // the first nonzero term as the scale of that component.
            let quarter = ((order + 1) >> 1) & 3;
            let real_axis = quarter & 1 == 0;
            let [re, im] = OverflowComponents::evaluate_cold(
                (x.two_sum(1.0), y, order),
                (if real_axis { 2 } else { 1 }, 0.0),
                None,
            );
            let major = if matches!(quarter, 1 | 2) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            if real_axis { [major, im] } else { [re, major] }
        } else {
            let mask = if half_line_fourier {
                1 << (order & 1)
            } else {
                0b11
            };
            OverflowComponents::evaluate_cold(((x, 0.0), y, order), (mask, 0.0), None)
        };
        let mut result = Complex {
            re: sign * re,
            im: sign * im,
        };
        if !half_line_fourier && x.to_bits() == 0.5_f64.to_bits() {
            let odd = order & 1 != 0;
            let part = if odd { &mut result.re } else { &mut result.im };
            if part.is_nan() {
                let [real, imaginary] =
                    FourierWindowOverflow::evaluate_cold((0.5, y), order, false);
                *part = if odd { real } else { imaginary };
            }
        }
        result
    }
}

impl ComplexHigherPolygamma {
    /// Reflection in the wedge with the Fourier term in units of the leading Hurwitz term.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reflected_wedge_overflow(
        x: (f64, f64),
        y: f64,
        order: u64,
        [(real, real_scale), imaginary]: [(Wide, Wide); 2],
    ) -> Complex<f64> {
        let [re, im] = OverflowComponents::evaluate_cold(
            (x, y, order),
            (0b11, 0.0),
            Some([(real.negated(), real_scale), imaginary]),
        );
        Complex { re: -re, im }
    }

    /// Sum the Hurwitz terms in both directions from the nearest pole.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn lower_wedge_overflow(x: f64, g: f64, y: f64, order: u64) -> [f64; 2] {
        let odd = order & 1 != 0;
        let axis = g == 0.0 || g.abs().to_bits() == 0.5_f64.to_bits();
        let mask = if axis { 1 << u32::from(!odd) } else { 0b11 };
        let [re, im] = OverflowComponents::evaluate_cold(((g, 0.0), y, order), (mask, g - x), None);
        if odd {
            [re, if axis { 0.0 } else { im }]
        } else {
            [if axis { 0.0 } else { -re }, -im]
        }
    }
}

/// Out-of-line cold dispatcher testing overflow in units of $n!|z|^{-s}$,
/// returning NaN for uncertified components.
#[derive(Clone, Copy, Debug)]
struct OverflowComponents;

impl Kernel for OverflowComponents {
    type First = ((f64, f64), f64, u64);
    type Second = (u8, f64);
    type Third = Option<[(Wide, Wide); 2]>;
    type Output = [f64; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, y, order): ((f64, f64), f64, u64),
        (mask, left): (u8, f64),
        correction: Option<[(Wide, Wide); 2]>,
    ) -> [f64; 2] {
        let power = Wide::split_u64(order + 1);
        let s = power.0 + power.1;
        let (mut shifts, sum_margin) = match x.0 {
            real if real >= y => (48, WEDGE_MARGIN),
            real if real >= y * 0.0625 => (256, WEDGE_MARGIN),
            real if s <= 32_768.0 || real >= y / 256.0 || y * y <= 4096.0 * s => {
                (2048, WEDGE_MARGIN)
            }
            real if y < EM_HEIGHT * s && (real >= y / 1024.0 || y * y <= 65_536.0 * s) => {
                (8192, LONG_SUM_MARGIN)
            }
            _ => (0, WEDGE_MARGIN),
        };
        let mut state = OverflowState {
            mask,
            overflow: [f64::NAN; 2],
            margins: [if left > 0.0 {
                2.0 * sum_margin
            } else {
                sum_margin
            }; 2],
        };
        if let Some(parts) = correction {
            // The sum of the absolute Hurwitz term magnitudes is below 2^32.
            for (bit, (((part, scale), out), margin)) in [1, 2].into_iter().zip(
                parts
                    .into_iter()
                    .zip(&mut state.overflow)
                    .zip(&mut state.margins),
            ) {
                let error = scale.scale(-40);
                let guard = Wide::new((-8_589_934_592.0, 0.0), 0);
                if part.size().plus(error.negated()).plus(guard).high() > 0.0 {
                    *out = f64::INFINITY.copysign(part.high());
                    state.mask &= !bit;
                } else {
                    *margin += error.round();
                }
            }
        }
        if state.mask == 0 {
            return state.overflow;
        }
        let phase = WedgePhase::evaluate_cold(x, y, power);
        let (q_parts, correction_error) = match correction {
            Some([(r_val, r_sc), (i_val, i_sc)]) => (
                [r_val, i_val],
                [r_sc.scale(-39).round(), i_sc.scale(-39).round()],
            ),
            None => ([Wide::new((0.0, 0.0), 0); 2], [0.0; 2]),
        };
        if shifts == 0 {
            let width = y / Root::sqrt(s);
            if left == 0.0
                && SteepOverflow::evaluate_cold(
                    &mut state,
                    ((x, y), (order, power, width)),
                    (phase, q_parts, correction_error),
                )
            {
                return state.overflow;
            }
            shifts = if width <= DIRECT_WIDTH {
                EXTENDED_SHIFTS
            } else if width <= FINE_WIDTH && left == 0.0 {
                FINE_SHIFTS
            } else {
                return state.overflow;
            };
        }
        DirectOverflow::evaluate_cold(
            &mut state,
            (x, y, order + 1, left),
            ((shifts, sum_margin), phase, q_parts, correction),
        );
        state.overflow
    }
}

/// Subtract conjugate logarithms before exponentiation to keep only the phase,
/// outlined so `FixedPower` stays off `OverflowComponents`.
#[derive(Clone, Copy, Debug)]
struct WedgePhase;

impl Kernel for WedgePhase {
    type First = (f64, f64);
    type Second = f64;
    type Third = (f64, f64);
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: (f64, f64), y: f64, power: (f64, f64)) -> [Wide; 2] {
        let (half_high, half_low) = (0.5 * power.0, 0.5 * power.1);
        let mut fixed = FixedPower::new();
        fixed.base(x, (y, 0.0), 0, &[(-half_high, 0.0), (-half_low, 0.0)]);
        fixed.base(x, (-y, 0.0), 0, &[(half_high, 0.0), (half_low, 0.0)]);
        let (quadrant, angle) = fixed.phase_quadrant::<M>();
        if angle.size().round() < 1.0_f64.scale(-58) {
            // Keep the full fixed-point displacement when the angle is almost on an axis.
            return fixed.finish_wide::<M>();
        }
        let [cosine_m1, sine] =
            ComplexHigherPolygamma::steep_expm1::<M>([Wide::new((0.0, 0.0), 0), angle], 4);
        let cosine = cosine_m1.plus(Wide::new((1.0, 0.0), 0));
        match quadrant {
            0 => [cosine, sine],
            1 => [sine.negated(), cosine],
            2 => [cosine.negated(), sine.negated()],
            _ => [sine, cosine.negated()],
        }
    }
}

/// Retry uncertain signs with ratio, integer-power, or term-wise oriented
/// phase reduction, outlined so `HurwitzTerms` stays off `OverflowComponents`.
#[derive(Clone, Copy, Debug)]
struct DirectOverflow<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for DirectOverflow<'buf> {
    type First = &'buf mut OverflowState;
    type Second = ((f64, f64), f64, u64, f64);
    type Third = ((i32, f64), [Wide; 2], [Wide; 2], Option<[(Wide, Wide); 2]>);
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        state: &'buf mut OverflowState,
        (x, y, exponent, left): ((f64, f64), f64, u64, f64),
        ((shifts, min_tail), phase, q_parts, correction): (
            (i32, f64),
            [Wide; 2],
            [Wide; 2],
            Option<[(Wide, Wide); 2]>,
        ),
    ) {
        let power = Wide::split_u64(exponent);
        let s = power.0 + power.1;
        let geometry = (x.0, y, s, left);
        let fine_only = shifts == FINE_SHIFTS;
        if !fine_only {
            let ratio = HurwitzTerms::new(x, y, power, false);
            let unit = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
            let extra_margin = if shifts == EXTENDED_SHIFTS {
                16.0 * LONG_SUM_MARGIN
            } else {
                0.0
            };
            if sum_overflow::<M, false>(
                state,
                geometry,
                (shifts, min_tail),
                unit,
                OverflowTerm::Ratio(&ratio, phase, q_parts, extra_margin),
            ) {
                return;
            }
        }
        let retry_shifts = if shifts == 48 { 64 } else { shifts };
        let tiny_correction = match correction {
            Some([(r_val, r_sc), (i_val, i_sc)]) => {
                let bound = f64::from_bits(0x39b0_0000_0000_0000); // 2^-100
                r_val.size().plus(r_sc.scale(-40)).round() < bound
                    && i_val.size().plus(i_sc.scale(-40)).round() < bound
            }
            None => true,
        };
        if exponent <= 1_u64 << 40
            && tiny_correction
            && RecipPowerOverflow::evaluate_cold(
                state,
                (x, y, exponent, left),
                (retry_shifts, fine_only),
            )
        {
            return;
        }
        if !fine_only && correction.is_none() {
            let oriented = HurwitzTerms::new(x, y, power, true);
            let leading = HurwitzTerm::evaluate_cold(&oriented, 0, ());
            let _ = sum_overflow::<M, true>(
                state,
                geometry,
                (retry_shifts, ORIENTED_MARGIN),
                leading,
                OverflowTerm::Oriented(&oriented),
            );
        }
    }
}

/// Outlined integer-power retry pass for `DirectOverflow` ($s \le 2^{40}$ with
/// absent or negligible Fourier correction), keeping its `Wide::complex_power`
/// loop spills separate from `HurwitzTerms`'s stack frame.
#[derive(Clone, Copy, Debug)]
struct RecipPowerOverflow<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for RecipPowerOverflow<'buf> {
    type First = &'buf mut OverflowState;
    type Second = ((f64, f64), f64, u64, f64);
    type Third = (i32, bool);
    type Output = bool;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        state: &'buf mut OverflowState,
        (x, y, exponent, left): ((f64, f64), f64, u64, f64),
        (retry_shifts, fine_only): (i32, bool),
    ) -> bool {
        let power = Wide::split_u64(exponent);
        let s = power.0 + power.1;
        let (real, imag) = (Wide::new(x, 0), Wide::new((y, 0.0), 0));
        let leading = Wide::complex_power::<M>(Wide::complex_reciprocal::<M>(real, imag), exponent);
        let mut max_exp = i64::MIN;
        for v in leading {
            if v.high() != 0.0 {
                max_exp = max_exp.max(v.exponent());
            }
        }
        let scale = if max_exp == i64::MIN { 0 } else { -max_exp };
        let margin = s.scale(if fine_only { -81 } else { -84 });
        sum_overflow::<M, false>(
            state,
            (x.0, y, s, left),
            (retry_shifts, margin.scale(-2)),
            [leading[0].scale(scale), leading[1].scale(scale)],
            OverflowTerm::ReciprocalPower(real, imag, exponent, scale, margin),
        )
    }
}

/// Term generator and certification rule for the three `DirectOverflow` passes.
#[derive(Clone, Copy)]
enum OverflowTerm<'buf> {
    Ratio(&'buf HurwitzTerms, [Wide; 2], [Wide; 2], f64),
    ReciprocalPower(Wide, Wide, u64, i64, f64),
    Oriented(&'buf HurwitzTerms),
}

/// Walk the terms and bound each uncomputed tail by the first term and an integral.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside DirectOverflow's cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn sum_overflow<M: Multiplier, const TRACK_MAGNITUDES: bool>(
    state: &mut OverflowState,
    (x, y, s, left): (f64, f64, f64, f64),
    (shifts, min_tail): (i32, f64),
    mut total: [Wide; 2],
    mode: OverflowTerm<'_>,
) -> bool {
    let mut sizes = if TRACK_MAGNITUDES {
        [total[0].size().round(), total[1].size().round()]
    } else {
        [0.0; 2]
    };
    for k in 1..=shifts {
        let distance = f64::from(k);
        let mut step_parts = [None; 2];
        let mut tail = 0.0;
        for (slot, (offset, real, active)) in step_parts.iter_mut().zip([
            (k, x + distance, true),
            (-k, distance - x, distance <= left),
        ]) {
            if !active {
                continue;
            }
            let parts = match mode {
                OverflowTerm::Ratio(terms, ..) | OverflowTerm::Oriented(terms) => {
                    HurwitzTerm::evaluate_cold(terms, offset, ())
                }
                OverflowTerm::ReciprocalPower(base_re, imag, exponent, scale, _) => {
                    let shifted = base_re.plus(Wide::new((f64::from(offset), 0.0), 0));
                    let [r_val, i_val] = Wide::complex_power::<M>(
                        Wide::complex_reciprocal::<M>(shifted, imag),
                        exponent,
                    );
                    [r_val.scale(scale), i_val.scale(scale)]
                }
            };
            let factor = match shifts {
                48 | 64 => 4.0,
                256 => 16.0,
                _ => 4.0 * M::mul_add(y / s, y / real, 1.0 + real / s),
            };
            tail = M::mul_add(
                factor,
                parts[0].size().round().max(parts[1].size().round()),
                tail,
            );
            *slot = Some(parts);
        }
        let certified = match mode {
            OverflowTerm::Ratio(_, phase, q_parts, extra_margin) => {
                let [rot_re, rot_im] = Wide::complex_product::<M>(phase, total);
                state.certify(
                    [rot_re.plus(q_parts[0]), rot_im.plus(q_parts[1])],
                    tail + extra_margin,
                    None,
                )
            }
            OverflowTerm::ReciprocalPower(_, _, _, _, margin) => {
                state.certify(total, tail, Some([margin; 2]))
            }
            OverflowTerm::Oriented(_) => state.certify(
                total,
                tail,
                Some([
                    sizes[0].scale(-49) + ORIENTED_MARGIN,
                    sizes[1].scale(-49) + ORIENTED_MARGIN,
                ]),
            ),
        };
        if certified {
            return true;
        }
        if tail <= min_tail {
            break;
        }
        for parts in step_parts.into_iter().flatten() {
            for ((value, part), size) in total.iter_mut().zip(parts).zip(&mut sizes) {
                *value = value.plus(part);
                if TRACK_MAGNITUDES {
                    *size += part.size().round();
                }
            }
        }
    }
    false
}
