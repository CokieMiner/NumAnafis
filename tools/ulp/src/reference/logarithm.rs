//! Complex logarithm references and magnitudes: `ln_1p` and `log`.

use rug::{Complex as Mpc, Float};

use super::AlgebraicReference;

/// Complex logarithm reference evaluations and mixed-bound magnitudes.
#[derive(Clone, Copy, Debug)]
pub struct LogarithmReference;

impl LogarithmReference {
    /// $\ln(1 + z)$: exact sums at 2200 bits (spanning every binary64 operand),
    /// using $\ln|1 + z| = \tfrac{1}{2}\ln(1 + 2x + x^2 + y^2)$ and $\arg(1 + z)$;
    /// non-finite operands take $\ln(1 + z)$ directly.
    pub fn ln_1p(z: &Mpc, precision: u32) -> Mpc {
        let (x, y) = (
            Float::with_val(2200, z.real()),
            Float::with_val(2200, z.imag()),
        );
        if x.is_finite() && y.is_finite() {
            let shifted = Float::with_val(2200, &x + 1_u32);
            let difference = Float::with_val(2200, &x * &x)
                + Float::with_val(2200, &y * &y)
                + Float::with_val(2200, &x * 2_u32);
            let re = if y.is_zero() && x > -0.5 {
                Float::with_val(precision, x.ln_1p_ref())
            } else {
                Float::with_val(precision, difference.ln_1p_ref()) / 2_u32
            };
            let im = Float::with_val(precision, y.atan2_ref(&shifted));
            Mpc::with_val(precision, (re, im))
        } else {
            let shifted = Mpc::with_val(2200, z) + 1_u32;
            Mpc::with_val(precision, shifted.ln_ref())
        }
    }

    /// $\ln z/\ln b$ (complex `log`).
    pub fn base_logarithm(z: &Mpc, base: &Mpc, precision: u32) -> Mpc {
        let regular = |w: &Mpc| {
            w.real().is_finite()
                && w.imag().is_finite()
                && !(w.real().is_zero() && w.imag().is_zero())
        };
        let unit = base.real() == &1 && base.imag().is_zero();
        if !(regular(z) && regular(base)) || unit {
            let (first, second) = (
                Mpc::with_val(precision, z.ln_ref()),
                Mpc::with_val(precision, base.ln_ref()),
            );
            return Mpc::with_val(
                precision,
                AlgebraicReference::annex_quotient(
                    AlgebraicReference::parts(&first),
                    AlgebraicReference::parts(&second),
                ),
            );
        }
        let cancels = |wide: u32| {
            let (lambda, theta) = Mpc::with_val(wide, z.ln_ref()).into_real_imag();
            let (mu, phi) = Mpc::with_val(wide, base.ln_ref()).into_real_imag();
            let product = |x: &Float, y: &Float| Float::with_val(wide, x * y);
            [
                (product(&lambda, &mu), product(&theta, &phi)),
                (product(&theta, &mu), -product(&lambda, &phi)),
            ]
            .iter()
            .any(|(first, second)| {
                let sum = Float::with_val(wide, first + second);
                let size = Float::with_val(wide, first.abs_ref())
                    + Float::with_val(wide, second.abs_ref());
                sum.abs() < size >> (wide - precision)
            })
        };
        let wide = if cancels(precision + 64) {
            precision + 4400
        } else {
            precision + 64
        };
        let numerator = Mpc::with_val(wide, z.ln_ref());
        let denominator = Mpc::with_val(wide, base.ln_ref());
        let (re, im) = Mpc::with_val(precision, &numerator / &denominator).into_real_imag();
        let ((lambda, theta), (mu, phi)) = (
            AlgebraicReference::parts(&numerator),
            AlgebraicReference::parts(&denominator),
        );
        let signed = |value: Float, sign: f64| {
            if value.is_zero() {
                Float::with_val(precision, 0.0_f64.copysign(sign))
            } else {
                value
            }
        };
        let products = [lambda * mu, theta * phi, theta * mu, lambda * phi];
        Mpc::with_val(
            precision,
            (
                signed(re, products[0] + products[1]),
                signed(im, products[2] - products[3]),
            ),
        )
    }

    /// Mixed-bound magnitudes for complex `log`.
    pub fn base_logarithm_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, b, ..] = operands;
        let regular = |w: &Mpc| {
            w.real().is_finite()
                && w.imag().is_finite()
                && !(w.real().is_zero() && w.imag().is_zero())
        };
        if !(regular(z) && regular(b)) || (b.real() == &1 && b.imag().is_zero()) {
            return [None, None];
        }
        let wide = precision + 64;
        let (lambda, theta) = Mpc::with_val(wide, z.ln_ref()).into_real_imag();
        let (mu, phi) = Mpc::with_val(wide, b.ln_ref()).into_real_imag();
        let term = |x: &Float, y: &Float| Float::with_val(wide, x * y).abs();
        let norm = Float::with_val(wide, &mu * &mu) + Float::with_val(wide, &phi * &phi);
        let real = (term(&lambda, &mu) + term(&theta, &phi)) / &norm;
        let imaginary = (term(&theta, &mu) + term(&lambda, &phi)) / &norm;
        [
            Some(Float::with_val(precision, real)),
            Some(Float::with_val(precision, imaginary)),
        ]
    }
}
