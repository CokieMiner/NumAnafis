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

macro_rules! unary_prec {
    ($($name:ident => $ffi:ident),* $(,)?) => {
        $(
            pub fn $name(&self, precision: i64) -> Self {
                let mut result = Self::new();
                // SAFETY: both balls are initialized.
                unsafe {
                    $ffi(&raw mut result.0, &raw const self.0, precision);
                }
                result
            }
        )*
    };
}

macro_rules! unary_exact {
    ($($name:ident => $ffi:ident),* $(,)?) => {
        $(
            pub fn $name(&self) -> Self {
                let mut result = Self::new();
                // SAFETY: both balls are initialized.
                unsafe {
                    $ffi(&raw mut result.0, &raw const self.0);
                }
                result
            }
        )*
    };
}

macro_rules! binary_prec {
    ($($name:ident => $ffi:ident),* $(,)?) => {
        $(
            pub fn $name(&self, other: &Self, precision: i64) -> Self {
                let mut result = Self::new();
                // SAFETY: all three balls are initialized.
                unsafe {
                    $ffi(&raw mut result.0, &raw const self.0, &raw const other.0, precision);
                }
                result
            }
        )*
    };
}

macro_rules! const_prec {
    ($($name:ident => $ffi:ident),* $(,)?) => {
        $(
            pub fn $name(precision: i64) -> Self {
                let mut result = Self::new();
                // SAFETY: `result` is initialized.
                unsafe {
                    $ffi(&raw mut result.0, precision);
                }
                result
            }
        )*
    };
}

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
            if (!check_first || accurate(&first.0, accuracy)) && accurate(&second.0, accuracy) {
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

    pub fn zeta_u64(s: u64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: `result` is initialized.
        unsafe {
            arb_zeta_ui(&raw mut result.0, s, precision);
        }
        result
    }

    pub fn factorial_u64(n: u64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: `result` is initialized.
        unsafe {
            arb_fac_ui(&raw mut result.0, n, precision);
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

    /// $\log_{2}$ of an upper bound on $|x|$ (`-∞` for the exact zero ball).
    pub fn log2_abs_upper(&self) -> f64 {
        let mut upper = Self::new();
        let mut value = Float::new(128);
        // SAFETY: both balls are initialized; `arf_struct` is the first field of `ArbStruct`.
        unsafe {
            arb_get_abs_ubound_arf(&raw mut upper.0, &raw const self.0, 64);
            let _ = arf_get_mpfr(value.as_raw_mut(), &raw const upper.0, RNDN);
        }
        if value.is_zero() {
            f64::NEG_INFINITY
        } else {
            Float::with_val(64, value.log2_ref()).to_f64()
        }
    }

    /// Enlarge the ball by the upper bound of `error`'s absolute magnitude.
    pub fn add_error(&mut self, error: &Self) {
        // SAFETY: both balls are initialized and uniquely borrowed where mutated.
        unsafe {
            arb_add_error(&raw mut self.0, &raw const error.0);
        }
    }

    pub fn add_u64(&self, value: u64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_add_ui(&raw mut result.0, &raw const self.0, value, precision);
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

    pub fn lambertw(&self, flags: i32, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            arb_lambertw(&raw mut result.0, &raw const self.0, flags, precision);
        }
        result
    }

    pub fn hermite_h(&self, degree: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized; Arb takes (res, n, z, prec).
        unsafe {
            arb_hypgeom_hermite_h(
                &raw mut result.0,
                &raw const degree.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn legendre_p(&self, degree: &Self, order: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all four balls are initialized; `type = 0` selects the Ferrers
        // function on (-1, 1) with the Condon-Shortley phase (DLMF 14.3.1).
        unsafe {
            arb_hypgeom_legendre_p(
                &raw mut result.0,
                &raw const degree.0,
                &raw const order.0,
                &raw const self.0,
                0,
                precision,
            );
        }
        result
    }

    pub fn bessel_j(&self, order: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized; Arb takes (res, nu, z, prec).
        unsafe {
            arb_hypgeom_bessel_j(
                &raw mut result.0,
                &raw const order.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn bessel_y(&self, order: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized; Arb takes (res, nu, z, prec).
        unsafe {
            arb_hypgeom_bessel_y(
                &raw mut result.0,
                &raw const order.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn bessel_i(&self, order: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized; Arb takes (res, nu, z, prec).
        unsafe {
            arb_hypgeom_bessel_i(
                &raw mut result.0,
                &raw const order.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn bessel_k(&self, order: &Self, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: all three balls are initialized; Arb takes (res, nu, z, prec).
        unsafe {
            arb_hypgeom_bessel_k(
                &raw mut result.0,
                &raw const order.0,
                &raw const self.0,
                precision,
            );
        }
        result
    }

    pub fn sin_cos(&self, precision: i64) -> (Self, Self) {
        let mut s = Self::new();
        let mut c = Self::new();
        // SAFETY: all three balls are initialized.
        unsafe {
            arb_sin_cos(&raw mut s.0, &raw mut c.0, &raw const self.0, precision);
        }
        (s, c)
    }

    pub fn is_accurate(&self, precision: u32) -> bool {
        accurate(&self.0, precision)
    }

    const_prec!(sqrt_pi => arb_const_sqrt_pi, pi => arb_const_pi);
    unary_exact!(neg => arb_neg, abs => arb_abs);
    unary_prec!(
        ln => arb_log,
        acos => arb_acos,
        sqrt => arb_sqrt,
        zeta => arb_zeta,
        lgamma => arb_lgamma,
        rgamma => arb_rgamma,
        sin_pi => arb_sin_pi,
        sqr => arb_sqr,
        inv => arb_inv,
        exp => arb_exp,
        erfc => arb_hypgeom_erfc,
        erfi => arb_hypgeom_erfi,
    );
    binary_prec!(add => arb_add, sub => arb_sub, min => arb_min, mul => arb_mul, div => arb_div, pow => arb_pow);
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
#[repr(transparent)]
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

    /// Evaluate `compute` starting at `start_working` bits for at most
    /// `max_doublings` iterations until each component is `accuracy`-accurate
    /// or its whole ball lies below $2^{-(\text{accuracy} + 20)}$ of the
    /// modulus lower bound, then round midpoints.
    pub fn converge_with_modulus(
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
            if modulus_accurate(&result, accuracy, working) {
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

    pub fn polygamma(&self, order: u8, precision: i64) -> Self {
        self.polygamma_u64(u64::from(order), precision)
    }

    /// Whether each component's absolute upper bound is below
    /// $2^{-\text{drop bits}}$ times the modulus lower bound.
    pub fn components_below_modulus(&self, drop_bits: i64, working: i64) -> [bool; 2] {
        let threshold = modulus_threshold(self, drop_bits, working);
        let [real, imaginary] = &self.0.0;
        [real, imaginary].map(|ball| ball_below_threshold(ball, &threshold))
    }

    pub fn parts_abs(&self) -> (Ball, Ball) {
        let [real, imaginary] = &self.0.0;
        let (mut first, mut second) = (Ball::new(), Ball::new());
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

    /// $\log_{2}$ of an upper bound on $|z|$ (`-∞` for the exact zero ball).
    pub fn log2_abs_upper(&self, precision: i64) -> f64 {
        self.abs(precision).log2_abs_upper()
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

    pub fn pow_i64(&self, power: i64, precision: i64) -> Self {
        let mut result = Self::new();
        // SAFETY: both balls are initialized.
        unsafe {
            acb_pow_si(&raw mut result.0, &raw const self.0, power, precision);
        }
        result
    }

    /// Taylor jet $\lbrace \zeta^{(k)}(s)/k! \rbrace_{k = 0}^{\text{len} - 1}$ via
    /// `acb_dirichlet_zeta_jet_rs` ($O(\sqrt{|t|})$ for large $|t|$).
    pub fn zeta_jet_rs(&self, len: usize, precision: i64) -> Vec<Self> {
        let mut out: Vec<Self> = (0..len).map(|_| Self::new()).collect();
        let len_i64 = i64::try_from(len).unwrap_or(0);
        // SAFETY: `Disc` is `repr(transparent)` over `AcbStruct`, and all `len` elements are initialized.
        unsafe {
            acb_dirichlet_zeta_jet_rs(
                out.as_mut_ptr().cast(),
                &raw const self.0,
                len_i64,
                precision,
            );
        }
        out
    }

    /// Taylor jet $\lbrace \zeta^{(k)}(s)/k! \rbrace_{k = 0}^{\text{len} - 1}$ via
    /// `acb_dirichlet_zeta_jet` (for $\operatorname{Re} s \ge 0$) or
    /// `_acb_poly_zeta_cpx_series` with $a = 1$ (for $\operatorname{Re} s < 0$,
    /// avoiding FLINT's reflection-near-$0$ blowup); with `deflate`, the jet of
    /// $\zeta(s) - 1/(s - 1)$.
    pub fn zeta_jet(&self, len: usize, precision: i64, deflate: bool) -> Vec<Self> {
        let mut out: Vec<Self> = (0..len).map(|_| Self::new()).collect();
        let len_i64 = i64::try_from(len).unwrap_or(0);
        // SAFETY: `Disc` is `repr(transparent)` over `AcbStruct`, `self.0.0[0]`
        // is an initialized `arb_struct`, and all `len` output elements are initialized.
        unsafe {
            // Avoid FLINT's reflection-near-0 blowup when Re(s) < 0 and |s| < 1.
            let near_zero_lhp = arf_sgn(&raw const self.0.0[0]) < 0
                && arf_cmpabs_2exp_si(&raw const self.0.0[0], 0) < 0
                && arf_cmpabs_2exp_si(&raw const self.0.0[1], 0) < 0;
            if near_zero_lhp {
                let one = Self::of(1.0, 0.0);
                _acb_poly_zeta_cpx_series(
                    out.as_mut_ptr().cast(),
                    &raw const self.0,
                    &raw const one.0,
                    i32::from(deflate),
                    len_i64,
                    precision,
                );
            } else {
                acb_dirichlet_zeta_jet(
                    out.as_mut_ptr().cast(),
                    &raw const self.0,
                    i32::from(deflate),
                    len_i64,
                    precision,
                );
            }
        }
        out
    }

    /// Power series $\ln\Gamma(h(t))$ truncated to `len` terms.
    pub fn lgamma_series(input: &[Self], len: usize, precision: i64) -> Vec<Self> {
        let mut out: Vec<Self> = (0..len).map(|_| Self::new()).collect();
        let (in_len, out_len) = (
            i64::try_from(input.len()).unwrap_or(0),
            i64::try_from(len).unwrap_or(0),
        );
        // SAFETY: `Disc` is `repr(transparent)` over `AcbStruct`; both slices are initialized and disjoint.
        unsafe {
            _acb_poly_lgamma_series(
                out.as_mut_ptr().cast(),
                input.as_ptr().cast(),
                in_len,
                out_len,
                precision,
            );
        }
        out
    }

    /// Power series $\exp(h(t))$ truncated to `len` terms.
    pub fn exp_series(input: &[Self], len: usize, precision: i64) -> Vec<Self> {
        let mut out: Vec<Self> = (0..len).map(|_| Self::new()).collect();
        let (in_len, out_len) = (
            i64::try_from(input.len()).unwrap_or(0),
            i64::try_from(len).unwrap_or(0),
        );
        // SAFETY: `Disc` is `repr(transparent)` over `AcbStruct`; both slices are initialized and disjoint.
        unsafe {
            _acb_poly_exp_series(
                out.as_mut_ptr().cast(),
                input.as_ptr().cast(),
                in_len,
                out_len,
                precision,
            );
        }
        out
    }

    /// Truncated polynomial product $a(t)b(t) \bmod t^{\text{len}}$.
    pub fn poly_mullow(a: &[Self], b: &[Self], len: usize, precision: i64) -> Vec<Self> {
        let (lhs, rhs) = if a.len() >= b.len() { (a, b) } else { (b, a) };
        let mut out: Vec<Self> = (0..len).map(|_| Self::new()).collect();
        let l1 = i64::try_from(lhs.len()).unwrap_or(0);
        let l2 = i64::try_from(rhs.len()).unwrap_or(0);
        let out_len = i64::try_from(len).unwrap_or(0);
        // SAFETY: `Disc` is `repr(transparent)` over `AcbStruct`, `l1 >= l2`, and buffers are disjoint.
        unsafe {
            _acb_poly_mullow(
                out.as_mut_ptr().cast(),
                lhs.as_ptr().cast(),
                l1,
                rhs.as_ptr().cast(),
                l2,
                out_len,
                precision,
            );
        }
        out
    }

    unary_exact!(conj => acb_conj, neg => acb_neg, div_i => acb_div_onei);
    unary_prec!(
        inv => acb_inv,
        ln => acb_log,
        zeta => acb_zeta,
        sqr => acb_sqr,
        exp => acb_exp,
        erf => acb_hypgeom_erf,
        erfc => acb_hypgeom_erfc,
        erfi => acb_hypgeom_erfi,
        gamma => acb_gamma,
        rgamma => acb_rgamma,
        lgamma => acb_lgamma,
        cot_pi => acb_cot_pi,
        sin_pi => acb_sin_pi,
        elliptic_k => acb_elliptic_k,
        elliptic_e => acb_elliptic_e,
    );
    binary_prec!(add => acb_add, mul => acb_mul);
}

impl Drop for Disc {
    fn drop(&mut self) {
        // SAFETY: the ball was initialized by `Disc::new` and is cleared once.
        unsafe {
            acb_clear(&raw mut self.0);
        }
    }
}

/// Lower bound on $|z| \cdot 2^{-\text{drop bits}}$ used by modulus tests.
fn modulus_threshold(disc: &Disc, drop_bits: i64, working: i64) -> Ball {
    let modulus = disc.abs(working);
    let mut lower = Ball::new();
    // SAFETY: both balls are initialized; `arf_struct` is the first field of `ArbStruct`.
    unsafe {
        arb_get_abs_lbound_arf(&raw mut lower.0, &raw const modulus.0, 64);
    }
    lower.scale(-drop_bits)
}

/// Whether a ball's absolute upper bound lies strictly below `threshold`.
fn ball_below_threshold(ball: &ArbStruct, threshold: &Ball) -> bool {
    let mut upper = Ball::new();
    // SAFETY: both balls are initialized; `arf_struct` is the first field of `ArbStruct`.
    unsafe {
        arb_get_abs_ubound_arf(&raw mut upper.0, ball, 64);
        arf_cmpabs(&raw const upper.0, &raw const threshold.0) < 0
    }
}

/// Whether each component of `disc` is `accuracy`-accurate or below
/// $2^{-(\text{accuracy} + 20)}$ of the modulus lower bound.
fn modulus_accurate(disc: &Disc, accuracy: u32, working: i64) -> bool {
    let threshold = modulus_threshold(disc, i64::from(accuracy) + 20, working);
    let [real, imaginary] = &disc.0.0;
    [real, imaginary].into_iter().all(|ball| {
        accurate(ball, accuracy)
            || (!midpoint(ball, 64).is_nan() && ball_below_threshold(ball, &threshold))
    })
}

/// Whether a ball is exact, narrower than $2^{-p - 16}$ of its midpoint,
/// below $2^{-2000}$, or above $2^{1100}$ with definite sign.
fn accurate(ball: &ArbStruct, precision: u32) -> bool {
    // SAFETY: the ball is initialized.
    let bits = unsafe { arb_rel_accuracy_bits(ball) };
    bits >= i64::from(precision) + 16 || below_underflow(ball) || above_overflow(ball)
}

/// Midpoint rounded to nearest at `precision` bits, clamping beyond $[2^{-4096}, 2^{4096}]$.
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
    // SAFETY: `value` and `ball` are initialized.
    let _ = unsafe { arf_get_mpfr(value.as_raw_mut(), ball, RNDN) };
    value
}

fn below_underflow(ball: &ArbStruct) -> bool {
    let mut upper = Ball::new();
    // SAFETY: both balls are initialized; `arf_struct` is the first field of `ArbStruct`.
    unsafe {
        arb_get_abs_ubound_arf(&raw mut upper.0, ball, 64);
        arf_cmpabs_2exp_si(&raw const upper.0, -2000) < 0
    }
}

fn above_overflow(ball: &ArbStruct) -> bool {
    // SAFETY: `ball` is initialized; `arf_struct` is the first field of `ArbStruct`.
    unsafe { arb_rel_accuracy_bits(ball) >= 2 && arf_cmpabs_2exp_si(ball, 1100) > 0 }
}

/// `arb_struct`: the midpoint (`arf_struct`, 32 bytes) and the radius (`mag_struct`, 16 bytes).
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
    fn arb_fac_ui(result: *mut ArbStruct, n: u64, precision: i64);
    fn arb_abs(result: *mut ArbStruct, x: *const ArbStruct);
    fn arb_neg(result: *mut ArbStruct, x: *const ArbStruct);
    fn arb_add(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_sub(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_add_error(result: *mut ArbStruct, error: *const ArbStruct);
    fn arb_add_ui(result: *mut ArbStruct, x: *const ArbStruct, y: u64, precision: i64);
    fn arb_min(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_mul(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_div(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_pow(result: *mut ArbStruct, x: *const ArbStruct, y: *const ArbStruct, precision: i64);
    fn arb_sqrt(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_acos(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_sin_cos(s: *mut ArbStruct, c: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_sin_pi(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_rgamma(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_sqr(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_inv(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_exp(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_log(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_lambertw(result: *mut ArbStruct, x: *const ArbStruct, flags: i32, precision: i64);
    fn arb_hypgeom_hermite_h(
        result: *mut ArbStruct,
        n: *const ArbStruct,
        z: *const ArbStruct,
        precision: i64,
    );
    fn arb_hypgeom_legendre_p(
        result: *mut ArbStruct,
        n: *const ArbStruct,
        m: *const ArbStruct,
        z: *const ArbStruct,
        kind: i32,
        precision: i64,
    );
    fn arb_hypgeom_bessel_j(
        result: *mut ArbStruct,
        nu: *const ArbStruct,
        z: *const ArbStruct,
        precision: i64,
    );
    fn arb_hypgeom_bessel_y(
        result: *mut ArbStruct,
        nu: *const ArbStruct,
        z: *const ArbStruct,
        precision: i64,
    );
    fn arb_hypgeom_bessel_i(
        result: *mut ArbStruct,
        nu: *const ArbStruct,
        z: *const ArbStruct,
        precision: i64,
    );
    fn arb_hypgeom_bessel_k(
        result: *mut ArbStruct,
        nu: *const ArbStruct,
        z: *const ArbStruct,
        precision: i64,
    );
    fn arb_hypgeom_erfc(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_hypgeom_erfi(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_const_pi(result: *mut ArbStruct, precision: i64);
    fn arb_const_sqrt_pi(result: *mut ArbStruct, precision: i64);
    fn arb_lgamma(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_mul_2exp_si(result: *mut ArbStruct, x: *const ArbStruct, exponent: i64);
    fn arb_rel_accuracy_bits(x: *const ArbStruct) -> i64;
    fn arb_is_zero(x: *const ArbStruct) -> i32;
    fn arb_get_abs_ubound_arf(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
    fn arb_get_abs_lbound_arf(result: *mut ArbStruct, x: *const ArbStruct, precision: i64);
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
    fn acb_elliptic_k(result: *mut AcbStruct, m: *const AcbStruct, precision: i64);
    fn acb_elliptic_e(result: *mut AcbStruct, m: *const AcbStruct, precision: i64);
    fn acb_pow_si(result: *mut AcbStruct, z: *const AcbStruct, power: i64, precision: i64);
    fn acb_dirichlet_zeta_jet_rs(res: *mut AcbStruct, s: *const AcbStruct, len: i64, prec: i64);
    fn acb_dirichlet_zeta_jet(
        res: *mut AcbStruct,
        s: *const AcbStruct,
        deflate: i32,
        len: i64,
        prec: i64,
    );
    fn _acb_poly_zeta_cpx_series(
        z: *mut AcbStruct,
        s: *const AcbStruct,
        a: *const AcbStruct,
        deflate: i32,
        d: i64,
        prec: i64,
    );
    fn _acb_poly_lgamma_series(
        res: *mut AcbStruct,
        h: *const AcbStruct,
        hlen: i64,
        len: i64,
        prec: i64,
    );
    fn _acb_poly_exp_series(f: *mut AcbStruct, h: *const AcbStruct, hlen: i64, n: i64, prec: i64);
    fn _acb_poly_mullow(
        res: *mut AcbStruct,
        poly1: *const AcbStruct,
        len1: i64,
        poly2: *const AcbStruct,
        len2: i64,
        n: i64,
        prec: i64,
    );
    fn arf_sgn(x: *const ArbStruct) -> i32;
    fn arf_cmpabs(x: *const ArbStruct, y: *const ArbStruct) -> i32;
    fn arf_cmpabs_2exp_si(x: *const ArbStruct, exponent: i64) -> i32;
    fn arf_get_mpfr(result: *mut mpfr_t, x: *const ArbStruct, rounding: rnd_t) -> i32;
}
