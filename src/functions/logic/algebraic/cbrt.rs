//! Cube root $\sqrt[3]{x}$, odd and correctly signed, and the principal
//! complex cube root.
//!
//! The magnitude is reduced to $t = M 2^j \in [1, 8)$, $M \in [1, 2)$, with
//! $x = t 2^{3k}$. A 64-bin table at midpoints $c_{k} = 1 + (2k + 1)/128$
//! stores $(c_{k}^{-1}, c_{k}^{1/3})$, and a degree-4 Chebyshev polynomial in
//! $r = (M - c_{k}) c_{k}^{-1} \in [-1/129, 1/129]$ gives
//! $y = c_{k}^{1/3} 2^{j/3} (1 + r Q(r)) \approx t^{1/3}$ directly to $> 50$
//! bits without a first Newton step. Binary32 scales and narrows $y$ once;
//! binary64 refines $y$ with one Newton step on the exact cubic residual
//! $y^3 - t$ and slope $1/(3 y^2)$ computed in parallel with the residual.
//! Subnormal binary64 operands are scaled by $2^{54}$.
//!
//! Off the real axis, conjugation reduces $z = a + ib$ to $b > 0$. The four
//! octants factor $(a' + iB')^{1/3}$ (scaled by $2^{-3k}$ so
//! $X = \max(|a'|, B') \in [1, 8)$) into $X^{1/3}$, an octant rotation in
//! $\lbrace 1, e^{i\pi/6}, e^{i\pi/3}\rbrace$, and $(1 \pm it)^{1/3}$ with
//! $t = \min(|a|, |b|) / \max(|a|, |b|) \in [0, 1]$. A 17-row degree-7
//! Chebyshev table gives $(1 + it)^{1/3}$, so one complex multiply forms
//! $W \approx (a' + iB')^{1/3}$ to $> 45$ bits. Binary32 scales and narrows
//! $W$; binary64 refines $W$ with one complex Newton step on the exact
//! cubic residual $W^3 - (a' + iB')$ and $S = \overline{W^2}/(3|W|^4)$
//! computed in parallel with the residual. Operands outside
//! $[2^{-450}, 2^{450})$ are scaled by a power of eight; for $a > 0$ and
//! $|b| < 2^{-450} a$ the imaginary part uses the direct quotient
//! $b\sqrt[3]{a}/(3a)$ so subnormal results round at most twice. The proofs
//! are in `cbrt.md`, and `cbrt.py` certifies the constants and every bound.

use core::hint::select_unpredictable;

use crate::types::Complex;

use super::{Binary, Kernel, Multiplier, SHIFT, Tables};

/// $2^{-450}$: the least magnitude of the fast path of the complex root, and
/// the ratio below which a component is negligible.
const MINIMUM: f64 = f64::from_bits(0x23d0_0000_0000_0000);

/// The span of words from $2^{-450}$ to $2^{450}$.
const WINDOW: u64 = 0x3840_0000_0000_0000;

/// Cube root in one native format.
pub trait CubeRoot: Sized {
    /// $\sqrt[3]{x}$ for every real $x$, with the sign of $x$; zeros,
    /// infinities, and NaN are returned unchanged. A complex value with a
    /// zero imaginary part gives the real root of its real part and keeps
    /// that zero; any other gives the principal root, of argument
    /// $\arg z/3$, with $\sqrt[3]{\bar z} = \overline{\sqrt[3]{z}}$.
    fn cbrt(self) -> Self;
}

/// The binary64 estimate before its correction, narrowed once.
impl CubeRoot for f32 {
    #[inline]
    fn cbrt(self) -> Self {
        Binary32Cbrt::evaluate(self, (), ())
    }
}

impl CubeRoot for f64 {
    #[inline]
    fn cbrt(self) -> Self {
        Binary64Cbrt::evaluate(self, (), ())
    }
}

impl CubeRoot for Complex<f32> {
    #[inline]
    fn cbrt(self) -> Self {
        Binary32ComplexCbrt::evaluate(self, (), ())
    }
}

impl CubeRoot for Complex<f64> {
    #[inline]
    fn cbrt(self) -> Self {
        Binary64ComplexCbrt::evaluate(self, (), ())
    }
}

/// Binary32 cube root, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Cbrt;

impl Kernel for Binary32Cbrt {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 root to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: f32, (): (), (): ()) -> f32 {
        let magnitude = value.to_bits() & 0x7fff_ffff;
        if magnitude.wrapping_sub(1) >= 0x7f7f_ffff {
            return value + value;
        }
        let (_, root, _) = estimate::<M, true>(f64::from(value).to_bits());
        root as f32
    }
}

/// Binary64 cube root, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Cbrt;

impl Kernel for Binary64Cbrt {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: f64, (): (), (): ()) -> f64 {
        let magnitude = value.to_bits() & 0x7fff_ffff_ffff_ffff;
        if magnitude.wrapping_sub(0x0010_0000_0000_0000) < 0x7fe0_0000_0000_0000 {
            let (root, residual, slope, power) = cube_residual::<M>(value.to_bits());
            M::mul_add(-residual, slope, root) * power
        } else {
            ExtremeCbrt::evaluate_cold(value, (), ())
        }
    }
}

/// Binary32 complex cube root: the binary32 real root on the real axis,
/// evaluated in binary64 elsewhere, and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexCbrt;

impl Kernel for Binary32ComplexCbrt {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        if value.im == 0.0 {
            return Complex {
                re: Binary32Cbrt::run::<M>(value.re, (), ()),
                im: value.im,
            };
        }
        // Finite components, the imaginary part nonzero.
        if value.re.abs() < f32::INFINITY && value.im.abs() < f32::INFINITY {
            let re = f64::from(value.re);
            let abs_re = re.abs();
            let abs_im = f64::from(value.im).abs();
            let swapped = abs_im > abs_re;
            let big = select_unpredictable(swapped, abs_im, abs_re);
            let small = select_unpredictable(swapped, abs_re, abs_im);
            let t = small / big;
            let (_, big_cbrt, _) = estimate::<M, true>(big.to_bits());
            let [u, v] = octant_rotated::<M>(t, swapped, re < 0.0, big_cbrt);
            Complex {
                re: u as f32,
                im: (v as f32).copysign(value.im),
            }
        } else {
            extreme_binary32(value)
        }
    }
}

/// Binary64 complex cube root, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexCbrt;

impl Kernel for Binary64ComplexCbrt {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        // Both magnitudes in [2^-450, 2^450).
        let along = value.re.to_bits() & 0x7fff_ffff_ffff_ffff;
        let across = value.im.to_bits() & 0x7fff_ffff_ffff_ffff;
        if along.wrapping_sub(MINIMUM.to_bits()) < WINDOW
            && across.wrapping_sub(MINIMUM.to_bits()) < WINDOW
        {
            octant_cbrt::<M>(value.re, value.im)
        } else {
            ExtremeComplexCbrt::evaluate_cold(value, (), ())
        }
    }
}

/// Zeros, infinities, and NaN unchanged; subnormals scaled by $2^{54}$, whose
/// cube root $2^{18}$ is removed exactly.
#[derive(Clone, Copy, Debug)]
struct ExtremeCbrt;

impl Kernel for ExtremeCbrt {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: f64, (): (), (): ()) -> f64 {
        if !value.is_finite() || value == 0.0 {
            return value + value;
        }
        let (root, residual, slope, power) =
            cube_residual::<M>((value * f64::from_bits(0x4350_0000_0000_0000)).to_bits());
        M::mul_add(-residual, slope, root) * power * f64::from_bits(0x3ed0_0000_0000_0000)
    }
}

/// The binary64 root of the widened operand at infinite and NaN components,
/// narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_binary32(value: Complex<f32>) -> Complex<f32> {
    let wide = ExtremeComplexCbrt::evaluate_cold(
        Complex {
            re: f64::from(value.re),
            im: f64::from(value.im),
        },
        (),
        (),
    );
    Complex {
        re: wide.re as f32,
        im: wide.im as f32,
    }
}

/// Complex operands $a + ib$ outside the fast range. A zero $b$ gives the real
/// root and is kept; an infinite component gives $+\infty$ with the limit of
/// the imaginary part ($\pm\infty$, or $\pm 0$ for $a = +\infty$ and finite
/// $b$; NaN for a NaN $b$); another NaN gives NaN. Finite operands are scaled
/// by the power of eight that puts the larger in $[1, 8)$. For $a > 0$ and
/// $|B'| < 2^{-450}$, the root is $(\sqrt[3]{a}, b\sqrt[3]{a}/(3a))$;
/// otherwise `octant_cbrt` applies directly.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexCbrt;

impl Kernel for ExtremeComplexCbrt {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re, im } = value;
        if im == 0.0 {
            return Complex {
                re: Binary64Cbrt::run::<M>(re, (), ()),
                im,
            };
        }
        if re.is_infinite() || im.is_infinite() {
            return Complex {
                re: f64::INFINITY,
                im: if im.is_nan() {
                    im
                } else if im.is_infinite() || re < 0.0 {
                    f64::INFINITY.copysign(im)
                } else {
                    0.0_f64.copysign(im)
                },
            };
        }
        if re.is_nan() || im.is_nan() {
            return Complex {
                re: f64::NAN,
                im: f64::NAN,
            };
        }
        let third = re.abs().max(im.abs()).exponent().div_euclid(3);
        let (real, imaginary) = (re.scale(-3 * third), im.scale(-3 * third));
        if re > 0.0 && imaginary.abs() < MINIMUM {
            // b rho/(3a) with b scaled to [1, 2): the quotient of two double
            // words, then one scaling, which rounds a subnormal result again.
            let (root, residual, slope, _) = cube_residual::<M>(real.to_bits());
            let correction = -residual * slope;
            let exponent = im.abs().exponent();
            let numerator = im.abs().scale(-exponent);
            // Fast2Sum: |gamma| <= |y|.
            let (product, low) = M::scale_double(numerator, root.fast_two_sum(correction));
            let (triple, triple_error) = M::two_product(3.0, real);
            let quotient = M::divide((product, low), (triple, triple_error), 1.0 / triple);
            return Complex {
                re: M::mul_add(-residual, slope, root).scale(third),
                im: quotient.scale(exponent - 2 * third).copysign(im),
            };
        }
        let root = octant_cbrt::<M>(real, imaginary);
        Complex {
            re: root.re.scale(third),
            im: root.im.scale(third).copysign(im),
        }
    }
}

/// The initial cube root estimate $y \approx t^{1/3}$, its exact cubic
/// residual $y^3 - t$, the Newton slope $1/(3 y^2)$, and $\pm 2^k$ for the
/// word of a normal binary64 value.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn cube_residual<M: Multiplier>(word: u64) -> (f64, f64, f64, f64) {
    let (reduced, root, power) = estimate::<M, false>(word);
    let (square, square_error) = M::two_product(root, root);
    let slope = 1.0 / (3.0 * square);
    let residual = M::mul_add(root, square_error, M::exact_mul_add(root, square, -reduced));
    (root, residual, slope, power)
}

/// $\sqrt[3]{a + ib}$ by direct octant reduction and one exact cubic-residual
/// Newton step: $W = u + iv \approx (a' + iB')^{1/3}$ from `octant_rotated`,
/// exact residual
/// $R = W^3 - (a' + iB') = u(u^2 - 3v^2) - a' + i\bigl(v(3u^2 - v^2) - B'\bigr)$,
/// and $S = \overline{W^2}/(3|W|^4)$ computed in parallel with $R$.
#[expect(
    clippy::integer_division,
    reason = "Quotient by 3 recovers the scaling exponent k from the biased exponent"
)]
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn octant_cbrt<M: Multiplier>(re: f64, im: f64) -> Complex<f64> {
    let abs_re = re.abs();
    let abs_im = im.abs();
    let swapped = abs_im > abs_re;
    let big = select_unpredictable(swapped, abs_im, abs_re);
    let small = select_unpredictable(swapped, abs_re, abs_im);
    let ratio = small / big;
    let big_bits = big.to_bits();
    let (_, big_cbrt, power) = estimate::<M, false>(big_bits);
    let [u0, v0] = octant_rotated::<M>(ratio, swapped, re < 0.0, big_cbrt);
    let shift_scale = f64::from_bits((2046 - 3 * (((big_bits >> 52) & 0x7ff) / 3)) << 52);
    let (a_scaled, b_scaled) = (re * shift_scale, abs_im * shift_scale);
    let (re_sq, re_sq_err) = M::two_product(u0, u0);
    let (im_sq, im_sq_err) = M::two_product(v0, v0);
    let norm_sq = re_sq + im_sq;
    let inv_slope = 1.0 / (3.0 * (norm_sq * norm_sq));
    let slope = [(re_sq - im_sq) * inv_slope, -((u0 + u0) * v0) * inv_slope];
    let (triple_re, triple_re_err) = (re_sq + re_sq).fast_two_sum(re_sq);
    let (triple_im, triple_im_err) = (im_sq + im_sq).fast_two_sum(im_sq);
    let (real_factor, real_factor_err) = re_sq.two_sum(-triple_im);
    let real_low = real_factor_err + (re_sq_err - M::mul_add(3.0, im_sq_err, triple_im_err));
    // Near arg(W) = pi/3 (negative real axis), 3*u0^2 and v0^2 can tie or invert
    // under rounding of W0, so TwoSum guarantees exactness unconditionally.
    let (imag_factor, imag_factor_err) = triple_re.two_sum(-im_sq);
    let imag_low = imag_factor_err + (M::mul_add(3.0, re_sq_err, triple_re_err) - im_sq_err);
    let res_re = M::mul_add(u0, real_low, M::exact_mul_add(u0, real_factor, -a_scaled));
    let res_im = M::mul_add(v0, imag_low, M::exact_mul_add(v0, imag_factor, -b_scaled));
    let [du, dv] = M::complex_product([res_re, res_im], slope);
    Complex {
        re: (u0 - du) * power,
        im: ((v0 - dv) * power).copysign(im),
    }
}

/// `scale * e^{i theta / 3} * (1 +/- i t)^{1/3}` for $t \in [0, 1]$ from the
/// 17-row degree-7 Chebyshev table `CBRT_OCTANT`, evaluated by Estrin's scheme
/// in $h = t - k/16$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn octant_rotated<M: Multiplier>(ratio: f64, swapped: bool, neg_re: bool, scale: f64) -> [f64; 2] {
    let shifted = M::mul_add(ratio, 16.0, SHIFT);
    let index = usize::try_from(shifted.to_bits().wrapping_sub(SHIFT.to_bits()))
        .unwrap_or(0)
        .min(16);
    // h = t - k/16, exact (Sterbenz for k >= 1, h = t for k = 0).
    let step = M::mul_add(shifted - SHIFT, -0.0625, ratio);
    let [
        [u0, v0],
        [u1, v1],
        [u2, v2],
        [u3, v3],
        [u4, v4],
        [u5, v5],
        [u6, v6],
        [u7, v7],
    ] = Tables::CBRT_OCTANT
        .get(index)
        .copied()
        .unwrap_or([[0.0; 2]; 8]);
    let square = step * step;
    let fourth = square * square;
    let real = M::mul_add(
        M::mul_add(M::mul_add(u7, step, u6), square, M::mul_add(u5, step, u4)),
        fourth,
        M::mul_add(M::mul_add(u3, step, u2), square, M::mul_add(u1, step, u0)),
    );
    let imag_raw = M::mul_add(
        M::mul_add(M::mul_add(v7, step, v6), square, M::mul_add(v5, step, v4)),
        fourth,
        M::mul_add(M::mul_add(v3, step, v2), square, M::mul_add(v1, step, v0)),
    );
    // Conjugate (1 + it)^(1/3) in octants 1 and 2 (swapped != neg_re).
    let flip = (u64::from(swapped) ^ u64::from(neg_re)) << 63;
    let imag = f64::from_bits(imag_raw.to_bits() ^ flip);
    // Octant rotation e^(i theta / 3), read without a branch.
    let octant = usize::from(swapped) + 2 * usize::from(neg_re);
    let [cos_oct, sin_oct] = Tables::CBRT_ROTATIONS
        .get(octant)
        .copied()
        .unwrap_or([1.0, 0.0]);
    M::complex_product([cos_oct * scale, sin_oct * scale], [real, imag])
}

/// For the word of a normal binary64 value: `(t, y, ±2^k)` with
/// $|x| = t 2^{3k}$, $t \in [1, 8)$, and $y \approx t^{1/3}$ (or
/// $y \approx \pm |x|^{1/3}$ when `APPLY_POWER` is true) from the 64-bin
/// table `CBRT_TABLE` and degree-4 polynomial `CBRT_POLYNOMIAL`.
#[expect(
    clippy::integer_division,
    reason = "Quotient and remainder by 3 split the biased exponent exactly"
)]
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn estimate<M: Multiplier, const APPLY_POWER: bool>(word: u64) -> (f64, f64, f64) {
    let fraction = word & 0x000f_ffff_ffff_ffff;
    // The biased exponent is 3(k + 341) + j, since 1023 = 3 * 341.
    let field = (word >> 52) & 0x7ff;
    let (third, remainder) = (field / 3, field % 3);
    // Carry the input sign bit on 2^k off the polynomial critical path.
    let power = f64::from_bits(((third + 682) << 52) | (word & 0x8000_0000_0000_0000));
    let reduced = f64::from_bits(fraction | ((1023 + remainder) << 52));
    let index = usize::try_from(fraction >> 46).unwrap_or(0);
    let [c_inv, c_cbrt] = Tables::CBRT_TABLE.get(index).copied().unwrap_or([1.0, 1.0]);
    let mantissa = f64::from_bits(fraction | 0x3ff0_0000_0000_0000);
    let center = f64::from_bits((fraction & 0x000f_c000_0000_0000) | 0x3ff0_2000_0000_0000);
    // M - c_k is exact by Sterbenz's lemma; |r| <= 1/129.
    let ratio = (mantissa - center) * c_inv;
    let square = ratio * ratio;
    let [q0, q1, q2, q3, q4] = Tables::CBRT_POLYNOMIAL;
    let poly = M::mul_add(
        M::mul_add(q4, square, M::mul_add(q3, ratio, q2)),
        square,
        M::mul_add(q1, ratio, q0),
    );
    let residue_scale = Tables::CBRT_SCALES
        .get(usize::try_from(remainder).unwrap_or(0))
        .copied()
        .unwrap_or(1.0);
    let base = if APPLY_POWER {
        c_cbrt * (residue_scale * power)
    } else {
        c_cbrt * residue_scale
    };
    let root = M::mul_add(base * ratio, poly, base);
    (reduced, root, power)
}
