//! The complex kernels beside textbook formulas, and the exact paths of
//! complex `mul_add`.
//!
//! The textbook formulas use the platform functions and have neither
//! componentwise bounds nor the Annex G special values; `functions` times the
//! kernels on the same binary64 operands.

use num_anafis::Complex;

use num_anafis_bench::{Domain, Format, Measure};

fn main() {
    divan::main();
}

/// Binary64 complex operands of `functions`.
fn operands() -> Vec<Complex<f64>> {
    Complex::<f64>::operands(Domain::Moderate)
}

/// Binary64 complex operand pairs of `functions`.
fn pairs() -> Vec<(Complex<f64>, Complex<f64>)> {
    Complex::<f64>::pairs(Domain::Moderate, Domain::Moderate)
}

/// Formulas from the platform functions, without componentwise bounds.
mod textbook {
    use divan::Bencher;
    use num_anafis::Complex;

    use super::{Domain, Format, Measure, operands, pairs};

    #[divan::bench]
    #[expect(
        clippy::suboptimal_flops,
        reason = "the unfused textbook formula is the baseline"
    )]
    fn product(bencher: Bencher<'_, '_>) {
        Measure::binary(bencher, &pairs(), |z, w| Complex {
            re: z.re * w.re - z.im * w.im,
            im: z.re * w.im + z.im * w.re,
        });
    }

    /// Smith's algorithm (CACM 5(8), 1962), the usual scaled quotient.
    #[divan::bench]
    #[expect(
        clippy::suboptimal_flops,
        reason = "the unfused textbook formula is the baseline"
    )]
    fn quotient(bencher: Bencher<'_, '_>) {
        Measure::binary(bencher, &pairs(), |z, w| {
            if w.re.abs() >= w.im.abs() {
                let ratio = w.im / w.re;
                let denominator = w.re + w.im * ratio;
                Complex {
                    re: (z.re + z.im * ratio) / denominator,
                    im: (z.im - z.re * ratio) / denominator,
                }
            } else {
                let ratio = w.re / w.im;
                let denominator = w.re * ratio + w.im;
                Complex {
                    re: (z.re * ratio + z.im) / denominator,
                    im: (z.im * ratio - z.re) / denominator,
                }
            }
        });
    }

    #[divan::bench]
    #[expect(
        clippy::suboptimal_flops,
        reason = "the unfused textbook formula is the baseline"
    )]
    fn recip(bencher: Bencher<'_, '_>) {
        Measure::unary(bencher, &operands(), |z| {
            let denominator = z.re * z.re + z.im * z.im;
            Complex {
                re: z.re / denominator,
                im: -z.im / denominator,
            }
        });
    }

    /// Nested fused operations per component.
    #[divan::bench]
    fn mul_add(bencher: Bencher<'_, '_>) {
        Measure::ternary(
            bencher,
            &Complex::<f64>::triples(Domain::Moderate, Domain::Moderate, Domain::Moderate),
            |z, w, v| Complex {
                re: z.re.mul_add(w.re, (-z.im).mul_add(w.im, v.re)),
                im: z.re.mul_add(w.im, z.im.mul_add(w.re, v.im)),
            },
        );
    }

    /// Kahan's formula with the platform `hypot` and `sqrt`.
    #[divan::bench]
    #[expect(
        clippy::manual_midpoint,
        reason = "the textbook formula is the baseline"
    )]
    fn sqrt(bencher: Bencher<'_, '_>) {
        Measure::unary(bencher, &operands(), |z| {
            let root = ((z.re.abs() + z.re.hypot(z.im)) * 0.5).sqrt();
            let small = z.im.abs() / (root + root);
            if z.re >= 0.0 {
                Complex {
                    re: root,
                    im: small.copysign(z.im),
                }
            } else {
                Complex {
                    re: small,
                    im: root.copysign(z.im),
                }
            }
        });
    }

    /// The polar formula from the platform `hypot`, `cbrt`, `atan2`, and
    /// `sin_cos`.
    #[divan::bench]
    fn cbrt(bencher: Bencher<'_, '_>) {
        Measure::unary(bencher, &operands(), |z| {
            let modulus = z.re.hypot(z.im).cbrt();
            let (sine, cosine) = (z.im.atan2(z.re) / 3.0).sin_cos();
            Complex {
                re: modulus * cosine,
                im: modulus * sine,
            }
        });
    }

    /// $e^a(\cos b + i\sin b)$ from the platform `exp` and `sin_cos`.
    #[divan::bench]
    fn exp(bencher: Bencher<'_, '_>) {
        Measure::unary(bencher, &operands(), |z| {
            let (sine, cosine) = z.im.sin_cos();
            let scale = z.re.exp();
            Complex {
                re: scale * cosine,
                im: scale * sine,
            }
        });
    }

    /// Kahan's formulas with the platform `ln_1p` and `atan2`.
    #[divan::bench]
    #[expect(
        clippy::suboptimal_flops,
        reason = "the textbook formula is the baseline"
    )]
    fn atanh(bencher: Bencher<'_, '_>) {
        Measure::unary(bencher, &operands(), |z| {
            let complement = 1.0 - z.re;
            Complex {
                re: 0.25 * (4.0 * z.re / (complement * complement + z.im * z.im)).ln_1p(),
                im: 0.5 * (2.0 * z.im).atan2(complement * (1.0 + z.re) - z.im * z.im),
            }
        });
    }

    /// Hull, Fairgrieve, and Tang's $A = (|z + 1| + |z - 1|)/2$ with the
    /// platform `hypot`, `asin`, and `ln`.
    #[divan::bench]
    fn asin(bencher: Bencher<'_, '_>) {
        Measure::unary(bencher, &operands(), |z| {
            let big = (z.re + 1.0).hypot(z.im).midpoint((z.re - 1.0).hypot(z.im));
            Complex {
                re: (z.re / big).asin(),
                im: (big + big.mul_add(big, -1.0).sqrt()).ln().copysign(z.im),
            }
        });
    }
}

/// The exact path of complex `mul_add`, which `functions` does not reach.
mod exact_path {
    use divan::Bencher;
    use num_anafis::{Complex, Numeric};

    use super::{Domain, Format, Measure};

    /// The addend cancels the rounded textbook product past every bit.
    #[divan::bench]
    #[expect(
        clippy::suboptimal_flops,
        reason = "the addend is the rounded textbook product, which the kernel must cancel"
    )]
    fn mul_add_cancelling(bencher: Bencher<'_, '_>) {
        let inputs: Vec<_> =
            Complex::<f64>::triples(Domain::Moderate, Domain::Moderate, Domain::Moderate)
                .into_iter()
                .map(|(z, w, _)| {
                    let addend = Complex {
                        re: -(z.re * w.re - z.im * w.im),
                        im: -(z.re * w.im + z.im * w.re),
                    };
                    (z, w, addend)
                })
                .collect();
        Measure::ternary(bencher, &inputs, |z, w, v| Numeric::mul_add(&z, &w, &v));
    }

    /// Factors scaled by $2^{450}$ and $2^{-450}$, outside the window of the
    /// fast path.
    #[divan::bench]
    fn mul_add_extreme(bencher: Bencher<'_, '_>) {
        let scale = |value: Complex<f64>, factor: f64| Complex {
            re: value.re * factor,
            im: value.im * factor,
        };
        let inputs: Vec<_> =
            Complex::<f64>::triples(Domain::Moderate, Domain::Moderate, Domain::Moderate)
                .into_iter()
                .map(|(z, w, v)| (scale(z, 2.0_f64.powi(450)), scale(w, 2.0_f64.powi(-450)), v))
                .collect();
        Measure::ternary(bencher, &inputs, |z, w, v| Numeric::mul_add(&z, &w, &v));
    }
}
