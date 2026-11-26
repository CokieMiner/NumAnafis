//! Safe RAII wrapper over Arb (FLINT 3), linked from the system library
//! (Johansson, *Arb: efficient arbitrary-precision midpoint-radius interval
//! arithmetic*, IEEE Trans. Comput. 66(8), 2017).
//!
//! This is the only module in `num_anafis_ulp` that uses `unsafe`. Callers
//! compose `Ball` and `Disc` values inside `Ball::converge` / `Disc::converge`,
//! which double working precision until each ball is narrower than $2^{-p-16}$
//! of its midpoint (or exact / below underflow), then round the midpoint once.

#![expect(
    unsafe_code,
    reason = "Arb is reached through its C interface; each call keeps the balls initialized and owned"
)]

use gmp_mpfr_sys::mpfr::{
    mpfr_t,
    rnd_t::{self, RNDN},
};
use rug::Float;

/// An initialized real ball, cleared on drop.
pub struct Ball(ArbStruct);

impl Ball {
    /// Evaluate `compute` at doubling working precisions until accurate to
    /// `accuracy` bits, then round its midpoint to `precision` bits.
    pub fn converge(precision: u32, accuracy: u32, mut compute: impl FnMut(i64) -> Self) -> Float {
        let mut result = Self::new();
        for doubling in 0..10 {
            let working = (i64::from(precision) + 64) << doubling;
            result = compute(working);
            if accurate(&result.0, accuracy) {
                break;
            }
        }
        midpoint(&result.0, precision)
    }

    /// Evaluate a pair of balls until `second` (and `first` when `check_first`)
    /// are accurate to `accuracy` bits, rounding midpoints to `precision` bits.
    pub fn converge_pair(
        precision: u32,
        accuracy: u32,
        check_first: bool,
        mut compute: impl FnMut(i64) -> (Self, Self),
    ) -> [Option<Float>; 2] {
        let mut first = Self::new();
        let mut second = Self::new();
        for doubling in 0..10 {
            let working = (i64::from(precision) + 64) << doubling;
            (first, second) = compute(working);
            let ok_first = !check_first || accurate(&first.0, accuracy);
            if ok_first && accurate(&second.0, accuracy) {
                break;
            }
        }
        [
            check_first.then(|| midpoint(&first.0, precision)),
            Some(midpoint(&second.0, precision)),
        ]
    }

    pub fn new() -> Self {
        let mut ball = Self(ArbStruct([0; 6]));
        // SAFETY: `arb_init` writes an empty ball into storage of the size of `arb_struct`.
        unsafe {
            arb_init(&raw mut ball.0);
        }
        ball
    }

    pub fn of(value: f64) -> Self {
        let mut ball = Self::new();
        // SAFETY: the ball is initialized; a finite double is set exactly.
        unsafe {
            arb_set_d(&raw mut ball.0, value);
        }
        ball
    }

    pub fn of_u64(value: u64) -> Self {
        let mut ball = Self::new();
        // SAFETY: the ball is initialized; an unsigned 64-bit integer is set exactly.
        unsafe {
            arb_set_ui(&raw mut ball.0, value);
        }
        ball
    }

    pub fn ln(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_log(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn zeta(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_zeta(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn zeta_u64(s: u64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: `result` is initialized.
        unsafe {
            arb_zeta_ui(&raw mut result.0, s, precision);
        }
        result
    }

    pub fn below_shift(&self, shift: i64) -> bool {
        let mut upper = Self::new();
        // SAFETY: both balls are initialized; `arf_struct` is the first field of `ArbStruct`.
        unsafe {
            arb_get_abs_ubound_arf(&raw mut upper.0, &raw const self.0, 64);
            arf_cmpabs_2exp_si(&raw const upper.0, shift) < 0
        }
    }

    pub fn sqrt_pi(precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: `result` is initialized.
        unsafe {
            arb_const_sqrt_pi(&raw mut result.0, precision);
        }
        result
    }

    pub fn pi(precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: `result` is initialized.
        unsafe {
            arb_const_pi(&raw mut result.0, precision);
        }
        result
    }

    pub fn lgamma(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_lgamma(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn neg(&self) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_neg(&raw mut result.0, &raw const self.0);
        }
        result
    }

    /// Enlarge the ball by the upper bound of `error`'s absolute magnitude.
    pub fn add_error(&mut self, error: &Self) {
        // SAFETY: both balls are initialized and uniquely borrowed where mutated.
        unsafe {
            arb_add_error(&raw mut self.0, &raw const error.0);
        }
    }

    pub fn add(&self, other: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            arb_add(
                &raw mut result.0,
                &raw const self.0,
                &raw const other.0,
                precision,
            );
        }
        result
    }

    pub fn add_u64(&self, value: u64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_add_ui(&raw mut result.0, &raw const self.0, value, precision);
        }
        result
    }

    pub fn min(&self, other: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            arb_min(
                &raw mut result.0,
                &raw const self.0,
                &raw const other.0,
                precision,
            );
        }
        result
    }

    pub fn mul(&self, other: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            arb_mul(
                &raw mut result.0,
                &raw const self.0,
                &raw const other.0,
                precision,
            );
        }
        result
    }

    pub fn sqr(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_sqr(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn inv(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_inv(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn exp(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_exp(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn erfc(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_hypgeom_erfc(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn erfi(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_hypgeom_erfi(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn scale(&self, shift: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_mul_2exp_si(&raw mut result.0, &raw const self.0, shift);
        }
        result
    }
}

impl Drop for Ball {
    fn drop(&mut self) {
        // SAFETY: the ball was initialized by `Ball::new` and is cleared once.
        unsafe {
            arb_clear(&raw mut self.0);
        }
    }
}

/// An initialized complex ball, cleared on drop.
pub struct Disc(AcbStruct);

impl Disc {
    /// Evaluate `compute` at doubling working precisions until both components
    /// are accurate to `precision` bits, then round their midpoints once.
    pub fn converge(precision: u32, compute: impl FnMut(i64) -> Self) -> (Float, Float) {
        Self::converge_with(precision, precision, i64::from(precision) + 64, 10, compute)
    }

    /// Evaluate `compute` starting at `start_working` bits for at most
    /// `max_doublings` iterations until both components are accurate to
    /// `accuracy` bits, rounding midpoints to `precision` bits.
    pub fn converge_with(
        precision: u32,
        accuracy: u32,
        start_working: i64,
        max_doublings: u32,
        mut compute: impl FnMut(i64) -> Self,
    ) -> (Float, Float) {
        let mut result = Self::new();
        for doubling in 0..max_doublings {
            let working = start_working << doubling;
            result = compute(working);
            let [real, imaginary] = &result.0.0;
            if accurate(real, accuracy) && accurate(imaginary, accuracy) {
                break;
            }
        }
        let [real, imaginary] = &result.0.0;
        (midpoint(real, precision), midpoint(imaginary, precision))
    }

    pub fn new() -> Self {
        let mut disc = Self(AcbStruct([ArbStruct([0; 6]), ArbStruct([0; 6])]));
        // SAFETY: `acb_init` writes an empty ball into storage of the size of `acb_struct`.
        unsafe {
            acb_init(&raw mut disc.0);
        }
        disc
    }

    pub fn of(re: f64, im: f64) -> Self {
        let mut disc = Self::new();
        let [real, imaginary] = &mut disc.0.0;
        // SAFETY: both parts of the initialized ball are set exactly.
        unsafe {
            arb_set_d(real, re);
            arb_set_d(imaginary, im);
        }
        disc
    }

    pub fn real(&self) -> Ball {
        let [real, _] = &self.0.0;
        let mut result = Ball::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_set(&raw mut result.0, real);
        }
        result
    }

    pub fn imag(&self) -> Ball {
        let [_, imaginary] = &self.0.0;
        let mut result = Ball::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_set(&raw mut result.0, imaginary);
        }
        result
    }

    pub fn from_balls(re: &Ball, im: &Ball) -> Self {
        let mut disc = Self::new();
        let [real, imaginary] = &mut disc.0.0;
        // SAFETY: all four balls are initialized.
        unsafe {
            arb_set(real, &raw const re.0);
            arb_set(imaginary, &raw const im.0);
        }
        disc
    }

    pub fn conj(&self) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_conj(&raw mut result.0, &raw const self.0);
        }
        result
    }

    pub fn inv(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_inv(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn ln(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_log(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn zeta(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_zeta(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn polygamma_u64(&self, order: u64, precision: i64) -> Self {
        let index = Self::from_balls(&Ball::of_u64(order), &Ball::of(0.0));
        let mut result = Self::new();
        // SAFETY: all three balls are initialized and distinct.
        unsafe {
            acb_polygamma(
                &raw mut result.0,
                &raw const index.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn parts_abs(&self) -> (Ball, Ball) {
        let [real, imaginary] = &self.0.0;
        let mut first = Ball::new();
        let mut second = Ball::new();
        // SAFETY: all four balls are initialized.
        unsafe {
            arb_abs(&raw mut first.0, real);
            arb_abs(&raw mut second.0, imaginary);
        }
        (first, second)
    }

    pub fn abs(&self, precision: i64) -> Ball {
        let mut result = Ball::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_abs(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn neg(&self) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_neg(&raw mut result.0, &raw const self.0);
        }
        result
    }

    pub fn div_i(&self) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_div_onei(&raw mut result.0, &raw const self.0);
        }
        result
    }

    pub fn add(&self, other: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            acb_add(
                &raw mut result.0,
                &raw const self.0,
                &raw const other.0,
                precision,
            );
        }
        result
    }

    pub fn mul(&self, other: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            acb_mul(
                &raw mut result.0,
                &raw const self.0,
                &raw const other.0,
                precision,
            );
        }
        result
    }

    pub fn mul_ball(&self, factor: &Ball, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            acb_mul_arb(
                &raw mut result.0,
                &raw const self.0,
                &raw const factor.0,
                precision,
            );
        }
        result
    }

    pub fn sqr(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_sqr(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn exp(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_exp(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn erf(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_hypgeom_erf(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn erfc(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_hypgeom_erfc(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn erfi(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_hypgeom_erfi(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn gamma(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_gamma(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn rgamma(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_rgamma(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn lgamma(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_lgamma(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn polygamma(&self, order: u8, precision: i64) -> Self {
        let index = Self::of(f64::from(order), 0.0);
        let mut result = Self::new();
        // SAFETY: all three balls are initialized and distinct.
        unsafe {
            acb_polygamma(
                &raw mut result.0,
                &raw const index.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn cot_pi(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_cot_pi(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn sin_pi(&self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_sin_pi(&raw mut result.0, &raw const self.0, precision);
        }
        result
    }

    pub fn pow_i64(&self, power: i64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_pow_si(&raw mut result.0, &raw const self.0, power, precision);
        }
        result
    }
}

impl Drop for Disc {
    fn drop(&mut self) {
        // SAFETY: the ball was initialized by `Disc::new` and is cleared once.
        unsafe {
            acb_clear(&raw mut self.0);
        }
    }
}

/// Whether a ball is exact, narrower than $2^{-p-16}$ of its midpoint,
/// enclosed strictly inside $(-2^{-2000}, 2^{-2000})$, or strictly outside
/// $[-2^{1100}, 2^{1100}]$ with definite sign.
fn accurate(ball: &ArbStruct, precision: u32) -> bool {
    // SAFETY: the ball is initialized.
    let bits = unsafe { arb_rel_accuracy_bits(ball) };
    bits >= i64::from(precision) + 16 || below_underflow(ball) || above_overflow(ball)
}

/// The midpoint of a ball rounded to nearest at `precision` bits. Magnitudes
/// beyond $[2^{-4096}, 2^{4096}]$ (including nonzero balls enclosed inside
/// $(-2^{-2000}, 2^{-2000})$) are clamped to those exponents with their sign:
/// far beyond binary64's range, while staying inside `i32` exponents for
/// `Float::get_exp` and avoiding underflow to an exact zero.
fn midpoint(ball: &ArbStruct, precision: u32) -> Float {
    // SAFETY: `ball` is an initialized ball whose midpoint is its first field.
    let (exact_zero, sign) = unsafe { (arb_is_zero(ball) != 0, arf_sgn(ball)) };
    if exact_zero {
        return Float::with_val(precision, 0.0);
    }
    if below_underflow(ball) {
        return Float::with_val(
            precision,
            Float::i_exp(if sign < 0 { -1 } else { 1 }, -4096),
        );
    }
    if sign != 0 {
        // SAFETY: `ball` is initialized.
        let (above, below) = unsafe {
            (
                arf_cmpabs_2exp_si(ball, 4096) > 0,
                arf_cmpabs_2exp_si(ball, -4096) < 0,
            )
        };
        if above {
            return Float::with_val(precision, Float::i_exp(sign, 4096));
        }
        if below {
            return Float::with_val(precision, Float::i_exp(sign, -4096));
        }
    }
    let mut value = Float::new(precision);
    // SAFETY: `value` is an initialized MPFR number and `ball` an initialized
    // ball, whose midpoint is its first field.
    let _ = unsafe { arf_get_mpfr(value.as_raw_mut(), ball, RNDN) };
    value
}

/// Whether the entire ball lies strictly inside $(-2^{-2000}, 2^{-2000})$,
/// far below half the least binary64 subnormal ($2^{-1075}$).
fn below_underflow(ball: &ArbStruct) -> bool {
    let mut upper = Ball::new();
    // SAFETY: both balls are initialized; `arf_struct` is the first field of `ArbStruct`.
    unsafe {
        arb_get_abs_ubound_arf(&raw mut upper.0, ball, 64);
        arf_cmpabs_2exp_si(&raw const upper.0, -2000) < 0
    }
}

/// Whether the entire ball lies strictly outside $[-2^{1100}, 2^{1100}]$ with
/// definite sign, far above binary64 overflow ($2^{1024}$).
fn above_overflow(ball: &ArbStruct) -> bool {
    // SAFETY: `ball` is initialized; `arf_struct` is its first field.
    unsafe { arb_rel_accuracy_bits(ball) >= 2 && arf_cmpabs_2exp_si(ball, 1100) > 0 }
}

/// `arb_struct`: the midpoint (`arf_struct`, 32 bytes) and the radius
/// (`mag_struct`, 16 bytes).
#[repr(C)]
struct ArbStruct([u64; 6]);

/// `acb_struct`: the real and imaginary balls.
#[repr(C)]
struct AcbStruct([ArbStruct; 2]);

#[link(name = "flint")]
unsafe extern "C" {
    fn arb_init(x: *mut ArbStruct);
    fn arb_clear(x: *mut ArbStruct);
    fn acb_init(z: *mut AcbStruct);
    fn acb_clear(z: *mut AcbStruct);
    fn arb_set(result: *mut ArbStruct, x: *const ArbStruct);
    fn arb_set_d(x: *mut ArbStruct, value: f64);
    fn arb_set_ui(x: *mut ArbStruct, value: u64);
    fn arb_zeta(result: *mut ArbStruct, s: *const ArbStruct, precision: i64);
    fn arb_zeta_ui(result: *mut ArbStruct, s: u64, precision: i64);
    fn arb_abs(result: *mut ArbStruct, x: *const ArbStruct);
    fn arb_neg(result: *mut ArbStruct, x: *const ArbStruct);
    fn arb_add(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_add_error(result: *mut ArbStruct, error: *const ArbStruct);
    fn arb_add_ui(result: *mut ArbStruct, x: *const ArbStruct, y: u64, precision: i64);
    fn arb_min(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_mul(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_sqr(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_inv(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_exp(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_log(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_hypgeom_erfc(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_hypgeom_erfi(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_const_pi(result: *mut ArbStruct, precision: i64);
    fn arb_const_sqrt_pi(result: *mut ArbStruct, precision: i64);
    fn arb_lgamma(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_mul_2exp_si(result: *mut ArbStruct, x: *const ArbStruct, exponent: i64);
    fn arb_rel_accuracy_bits(x: *const ArbStruct) -> i64;
    fn arb_is_zero(x: *const ArbStruct) -> i32;
    fn arb_get_abs_ubound_arf(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn acb_abs(result: *mut ArbStruct, z: *const AcbStruct, precision: i64);
    fn acb_add(result: *mut AcbStruct, z: *const AcbStruct, w: *const AcbStruct, precision: i64);
    fn acb_mul(result: *mut AcbStruct, z: *const AcbStruct, w: *const AcbStruct, precision: i64);
    fn acb_mul_arb(
        result: *mut AcbStruct,
        z: *const AcbStruct,
        x: *const ArbStruct,
        precision: i64,
    );
    fn acb_sqr(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_neg(result: *mut AcbStruct, z: *const AcbStruct);
    fn acb_conj(result: *mut AcbStruct, z: *const AcbStruct);
    fn acb_inv(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_log(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_div_onei(result: *mut AcbStruct, z: *const AcbStruct);
    fn acb_exp(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_hypgeom_erf(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_hypgeom_erfc(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_hypgeom_erfi(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_gamma(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_rgamma(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_lgamma(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_zeta(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_polygamma(
        result: *mut AcbStruct,
        order: *const AcbStruct,
        z: *const AcbStruct,
        precision: i64,
    );
    fn acb_cot_pi(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_sin_pi(result: *mut AcbStruct, z: *const AcbStruct, precision: i64);
    fn acb_pow_si(result: *mut AcbStruct, z: *const AcbStruct, power: i64, precision: i64);
    fn arf_sgn(x: *const ArbStruct) -> i32;
    fn arf_cmpabs_2exp_si(x: *const ArbStruct, exponent: i64) -> i32;
    fn arf_get_mpfr(result: *mut mpfr_t, x: *const ArbStruct, rounding: rnd_t) -> i32;
}
