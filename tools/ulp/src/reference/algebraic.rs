//! Complex algebraic references: Annex G products and quotients, reciprocals,
//! roots, direction, fused multiply-add, and complex `hypot`.
//!
//! Infinite or NaN operands of products and quotients, and zero divisors, take
//! the textbook formula in binary64 (where the binary32 kernels evaluate it
//! too) with the C11 Annex G recovery of infinities and zeros (G.5.1,
//! `_Cmultd` and `_Cdivd`), as `product.md` and `quotient.md` state: no
//! recovery from overflow and no scaling of the divisor. The cube root, which
//! MPC and Annex G do not define, follows `cbrt.md`.

use rug::{Complex as Mpc, Float};

/// Complex algebraic reference evaluations and Annex G conventions.
#[derive(Clone, Copy, Debug)]
pub struct AlgebraicReference;

impl AlgebraicReference {
    /// The components in binary64. MPFR keeps no NaN sign, so a NaN component is
    /// the positive `f64::NAN` that the kernels return.
    pub fn parts(z: &Mpc) -> (f64, f64) {
        let component = |x: &Float| {
            let value = x.to_f64();
            if value.is_nan() { f64::NAN } else { value }
        };
        (component(z.real()), component(z.imag()))
    }

    /// $\sqrt{z^2 + w^2}$ (complex `hypot`): the real `hypot` on the real axis,
    /// with a zero imaginary part signed as the IEEE sum of the zeros $ab$ and
    /// $cd$; the principal root of $z \cdot z + w \cdot w$ with `product` and
    /// binary64 sums for infinite or NaN components; otherwise the root of
    /// $z^2 + w^2$ formed exactly.
    pub fn hypotenuse(left: &Mpc, other: &Mpc, precision: u32) -> Mpc {
        let ((a, b), (c, d)) = (Self::parts(left), Self::parts(other));
        if b == 0.0 && d == 0.0 {
            let modulus = Float::with_val(precision, left.real().hypot_ref(other.real()));
            let zero = 0.0_f64.copysign(c).mul_add(d, 0.0_f64.copysign(a) * b);
            return Mpc::with_val(precision, (modulus, zero));
        }
        if !(left.real().is_finite()
            && left.imag().is_finite()
            && other.real().is_finite()
            && other.imag().is_finite())
        {
            let (first, second) = (
                Self::parts(&Self::product(left, left, precision)),
                Self::parts(&Self::product(other, other, precision)),
            );
            let sum = Mpc::with_val(precision, (first.0 + second.0, first.1 + second.1));
            return Mpc::with_val(precision, sum.sqrt_ref());
        }
        // Squares of binary64 values lie on the grid 2^-2148 below 2^2048.
        let exact = 4400;
        let first = Mpc::with_val(exact, left.square_ref());
        let second = Mpc::with_val(exact, other.square_ref());
        let sum = Mpc::with_val(exact, &first + &second);
        Mpc::with_val(precision, sum.sqrt_ref())
    }

    /// $zw + v$: exact for finite operands. With finite factors, a component whose
    /// addend is infinite or NaN is that addend; infinite or NaN factors give the
    /// Annex G product plus the addend.
    pub fn fused(z: &Mpc, multiplier: &Mpc, addend: &Mpc, precision: u32) -> Mpc {
        if !(z.real().is_finite()
            && z.imag().is_finite()
            && multiplier.real().is_finite()
            && multiplier.imag().is_finite())
        {
            let (product_re, product_im) = annex_product(Self::parts(z), Self::parts(multiplier));
            let (addend_re, addend_im) = Self::parts(addend);
            return Mpc::with_val(precision, (product_re + addend_re, product_im + addend_im));
        }
        let kept = |part: &Float| {
            if part.is_finite() {
                Float::with_val(precision, part)
            } else {
                Float::new(precision)
            }
        };
        let finite_addend = Mpc::with_val(precision, (kept(addend.real()), kept(addend.imag())));
        let (re, im) =
            Mpc::with_val(precision, z.mul_add_ref(multiplier, &finite_addend)).into_real_imag();
        let pick = |computed: Float, part: &Float| {
            if part.is_finite() {
                computed
            } else {
                Float::with_val(precision, part)
            }
        };
        Mpc::with_val(
            precision,
            (pick(re, addend.real()), pick(im, addend.imag())),
        )
    }

    /// $zw$: MPC for finite operands, Annex G otherwise.
    pub fn product(z: &Mpc, other: &Mpc, precision: u32) -> Mpc {
        if z.real().is_finite()
            && z.imag().is_finite()
            && other.real().is_finite()
            && other.imag().is_finite()
        {
            Mpc::with_val(precision, z * other)
        } else {
            Mpc::with_val(precision, annex_product(Self::parts(z), Self::parts(other)))
        }
    }

    /// $z/w$: MPC for finite operands and a nonzero divisor, Annex G otherwise.
    pub fn quotient(z: &Mpc, divisor: &Mpc, precision: u32) -> Mpc {
        if z.real().is_finite()
            && z.imag().is_finite()
            && divisor.real().is_finite()
            && divisor.imag().is_finite()
            && !(divisor.real().is_zero() && divisor.imag().is_zero())
        {
            Mpc::with_val(precision, z / divisor)
        } else {
            Mpc::with_val(
                precision,
                Self::annex_quotient(Self::parts(z), Self::parts(divisor)),
            )
        }
    }

    /// `reciprocal`, except $\pm\infty \mp i\infty$ with the signs of $x$ and $-y$
    /// at $x + iy = \pm 0 \pm i0$: the argument of the inverse cosecants, secants,
    /// and cotangents, whose MPC values there are their limits along the real axis.
    pub fn reciprocal_limit(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = Self::parts(z);
        if re == 0.0 && im == 0.0 {
            Mpc::with_val(
                precision,
                (f64::INFINITY.copysign(re), f64::INFINITY.copysign(-im)),
            )
        } else {
            Self::reciprocal(z, precision)
        }
    }

    /// $1/z$ with the component signs of $\bar z/|z|^2$, zeros and infinities
    /// included.
    pub fn reciprocal(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = (z.real(), z.imag());
        if re.is_finite() && im.is_finite() && !(re.is_zero() && im.is_zero()) {
            let norm = Float::with_val(precision, re * re) + Float::with_val(precision, im * im);
            return Mpc::with_val(
                precision,
                (
                    Float::with_val(precision, re / &norm),
                    -Float::with_val(precision, im / &norm),
                ),
            );
        }
        let (divisor_re, divisor_im) = Self::parts(z);
        let (quotient_re, quotient_im) = Self::annex_quotient((1.0, 0.0), (divisor_re, divisor_im));
        Mpc::with_val(
            precision,
            (
                quotient_re.copysign(divisor_re),
                quotient_im.copysign(-divisor_im),
            ),
        )
    }

    /// $z/|z|$ with the special values of `norm.md`: zeros unchanged, NaN
    /// propagated, and the limits $(\pm1, \pm0)$, $(\pm0, \pm1)$, or
    /// $(\pm 2^{-1/2}, \pm 2^{-1/2})$ at infinities.
    pub fn direction(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = (z.real(), z.imag());
        if re.is_nan() || im.is_nan() {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        if re.is_zero() && im.is_zero() {
            return Mpc::with_val(precision, z);
        }
        if re.is_infinite() || im.is_infinite() {
            let unit = |part: &Float, other: &Float| {
                let magnitude = match (part.is_infinite(), other.is_infinite()) {
                    (true, true) => Float::with_val(precision, 0.5).sqrt(),
                    (true, false) => Float::with_val(precision, 1),
                    (false, _) => Float::with_val(precision, 0),
                };
                if part.is_sign_negative() {
                    -magnitude
                } else {
                    magnitude
                }
            };
            return Mpc::with_val(precision, (unit(re, im), unit(im, re)));
        }
        let modulus = Float::with_val(precision, z.abs_ref());
        Mpc::with_val(precision, z / &modulus)
    }

    /// $\sqrt[3]{z}$: for a zero imaginary part, the real cube root with that
    /// zero; $+\infty$ with the limit of the imaginary part for an infinite
    /// component ($\pm\infty$, or $\pm 0$ for $x = +\infty$ and finite $y$; NaN
    /// for a NaN $y$); NaN for another NaN; otherwise
    /// $|z|^{1/3}(\cos\phi + i\sin\phi)$ with $\phi = \arg z/3$, at 64 more bits.
    pub fn cube_root(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = Self::parts(z);
        if im == 0.0 {
            return Mpc::with_val(
                precision,
                (Float::with_val(precision, z.real().cbrt_ref()), z.imag()),
            );
        }
        if re.is_infinite() || im.is_infinite() {
            let imaginary = if im.is_nan() {
                f64::NAN
            } else if im.is_infinite() || re < 0.0 {
                f64::INFINITY.copysign(im)
            } else {
                0.0_f64.copysign(im)
            };
            return Mpc::with_val(precision, (f64::INFINITY, imaginary));
        }
        if re.is_nan() || im.is_nan() {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        let wide = precision + 64;
        let modulus = Float::with_val(wide, z.abs_ref()).cbrt();
        let angle = Float::with_val(wide, z.arg_ref()) / 3_u32;
        let cosine = Float::with_val(wide, angle.cos_ref());
        let sine = Float::with_val(wide, angle.sin_ref());
        Mpc::with_val(
            precision,
            (
                Float::with_val(wide, &modulus * &cosine),
                Float::with_val(wide, &modulus * &sine),
            ),
        )
    }

    /// The textbook quotient; when both components are NaN, Annex G recovers
    /// infinities over a zero divisor or from an infinite dividend, and zeros
    /// over an infinite divisor.
    #[expect(clippy::suboptimal_flops, reason = "Annex G's own unfused formula")]
    pub fn annex_quotient((a, b): (f64, f64), (c, d): (f64, f64)) -> (f64, f64) {
        let denominator = c * c + d * d;
        let textbook = ((a * c + b * d) / denominator, (b * c - a * d) / denominator);
        if !(textbook.0.is_nan() && textbook.1.is_nan()) {
            return textbook;
        }
        let boxed = |x: f64| (if x.is_infinite() { 1.0 } else { 0.0_f64 }).copysign(x);
        if denominator == 0.0 && !(a.is_nan() && b.is_nan()) {
            let infinity = f64::INFINITY.copysign(c);
            (infinity * a, infinity * b)
        } else if (a.is_infinite() || b.is_infinite()) && c.is_finite() && d.is_finite() {
            let (re, im) = (boxed(a), boxed(b));
            (
                f64::INFINITY * (re * c + im * d),
                f64::INFINITY * (im * c - re * d),
            )
        } else if (c.is_infinite() || d.is_infinite()) && a.is_finite() && b.is_finite() {
            let (re, im) = (boxed(c), boxed(d));
            (0.0 * (a * re + b * im), 0.0 * (b * re - a * im))
        } else {
            textbook
        }
    }
}

/// The textbook product; when both components are NaN and a factor is
/// infinite, Annex G boxes the infinite factor and clears NaNs in the other.
#[expect(clippy::suboptimal_flops, reason = "Annex G's own unfused formula")]
fn annex_product((mut a, mut b): (f64, f64), (mut c, mut d): (f64, f64)) -> (f64, f64) {
    let textbook = (a * c - b * d, a * d + b * c);
    let (first, second) = (
        a.is_infinite() || b.is_infinite(),
        c.is_infinite() || d.is_infinite(),
    );
    if !(textbook.0.is_nan() && textbook.1.is_nan()) || !(first || second) {
        return textbook;
    }
    let boxed = |x: f64| (if x.is_infinite() { 1.0 } else { 0.0_f64 }).copysign(x);
    let cleared = |x: f64| if x.is_nan() { 0.0_f64.copysign(x) } else { x };
    if first {
        (a, b, c, d) = (boxed(a), boxed(b), cleared(c), cleared(d));
    }
    if second {
        (a, b, c, d) = (cleared(a), cleared(b), boxed(c), boxed(d));
    }
    (
        f64::INFINITY * (a * c - b * d),
        f64::INFINITY * (a * d + b * c),
    )
}
