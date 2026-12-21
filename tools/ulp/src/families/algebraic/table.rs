//! The algebraic functions: complex arithmetic, the reciprocal, roots,
//! magnitudes, signs, and rounding.

#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
use std::arch::is_x86_feature_detected;

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float};

use super::{AlgebraicHard, AlgebraicReference, Bound, Function};

/// A function computed componentwise and exactly: a rounding function.
macro_rules! exact {
    ($name:ident, |$x:ident, $precision:ident| $reference:expr) => {
        Function {
            name: stringify!($name),
            real: Some(
                real!([$x] => Numeric::$name(&$x), |$precision| $reference)
                    .bounded(Bound::EXACT, Bound::EXACT),
            ),
            complex: Some(
                complex!([z] => Numeric::$name(&z), |$precision| {
                    let componentwise = |$x: &Float| $reference;
                    Mpc::with_val($precision, (componentwise(z.real()), componentwise(z.imag())))
                })
                .bounded(Bound::EXACT, Bound::EXACT),
            ),
        }
    };
}

impl Function {
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn algebraic() -> Vec<Self> {
        let product = if fused_hardware() {
            Bound::at_most(1.5)
        } else {
            Bound::below(2.0)
        };
        vec![
            Self {
                name: "mul",
                real: None,
                complex: Some(
                    complex!([z, w] => z * w, |precision| AlgebraicReference::product(z, w, precision))
                        .bounded(Bound::half_plus(29), product)
                        .subnormal(Bound::at_most(1.25))
                        .hard(AlgebraicHard::cancelling_product),
                ),
            },
            Self {
                name: "div",
                real: None,
                complex: Some(
                    complex!([z, w] => z / w, |precision| AlgebraicReference::quotient(z, w, precision))
                        .bounded(Bound::half_plus(27), Bound::half_plus(47))
                        .subnormal(Bound::plus(0.75, 48.0))
                        .hard(AlgebraicHard::cancelling_quotient),
                ),
            },
            Self {
                name: "mul_add",
                real: Some(
                    real!([x, y, z] => Numeric::mul_add(&x, &y, &z),
                          |precision| Float::with_val(precision, x.mul_add_ref(y, z)))
                    .bounded(Bound::HALF, Bound::HALF)
                    .hard(|rng, draw| {
                        let (x, y) = (draw(rng), draw(rng));
                        [x, y, -(x * y), 0.0, 0.0, 0.0]
                    }),
                ),
                complex: Some(
                    complex!([z, w, v] => Numeric::mul_add(&z, &w, &v),
                             |precision| AlgebraicReference::fused(z, w, v, precision))
                    .bounded(Bound::half_plus(28), Bound::half_plus(33))
                    .subnormal(Bound::HALF)
                    .hard(AlgebraicHard::cancelling_complex_fma),
                ),
            },
            Self {
                name: "recip",
                real: Some(
                    real!([x] => Numeric::recip(&x), |precision| Float::with_val(precision, x.recip_ref()))
                        .bounded(Bound::HALF, Bound::HALF),
                ),
                complex: Some(
                    complex!([z] => Numeric::recip(&z), |precision| AlgebraicReference::reciprocal(z, precision))
                        .bounded(Bound::half_plus(27), Bound::half_plus(47))
                        .subnormal(Bound::plus(0.75, 48.0)),
                ),
            },
            Self {
                name: "sqrt",
                real: Some(
                    real!([x] => Numeric::sqrt(&x), |precision| Float::with_val(precision, x.sqrt_ref()))
                        .bounded(Bound::HALF, Bound::HALF),
                ),
                complex: Some(
                    complex!([z] => Numeric::sqrt(&z), |precision| Mpc::with_val(precision, z.sqrt_ref()))
                        .bounded(Bound::half_plus(27), Bound::half_plus(47))
                        .subnormal(Bound::plus(0.75, 48.0))
                        .hard(AlgebraicHard::root_limits),
                ),
            },
            Self {
                name: "rsqrt",
                real: Some(
                    real!([x] => Numeric::rsqrt(&x),
                          |precision| Float::with_val(precision, x.sqrt_ref()).recip())
                    .bounded(Bound::below(0.854), Bound::below(0.854)),
                ),
                complex: Some(
                    complex!([z] => Numeric::rsqrt(&z), |precision| {
                        AlgebraicReference::reciprocal(&Mpc::with_val(precision, z.sqrt_ref()), precision)
                    })
                    .bounded(Bound::half_plus(26), Bound::half_plus(46))
                    .subnormal(Bound::plus(0.75, 47.0))
                    .hard(AlgebraicHard::root_limits),
                ),
            },
            Self {
                name: "cbrt",
                real: Some(
                    real!([x] => Numeric::cbrt(&x), |precision| Float::with_val(precision, x.cbrt_ref()))
                        .bounded(Bound::half_plus(26), Bound::half_plus(46))
                        .hard(|rng, draw| {
                            let root = draw(rng);
                            [root * root * root, 0.0, 0.0, 0.0, 0.0, 0.0]
                        }),
                ),
                complex: Some(
                    complex!([z] => Numeric::cbrt(&z), |precision| AlgebraicReference::cube_root(z, precision))
                        .bounded(Bound::half_plus(22), Bound::half_plus(38))
                        .subnormal(Bound::plus(0.75, 46.0))
                        .hard(AlgebraicHard::complex_cube_roots),
                ),
            },
            Self {
                name: "hypot",
                real: Some(
                    real!([x, y] => Numeric::hypot(&x, &y),
                          |precision| Float::with_val(precision, x.hypot_ref(y)))
                    .bounded(Bound::half_plus(28), Bound::half_plus(49))
                    .subnormal(Bound::HALF),
                ),
                complex: Some(
                    complex!([z, w] => Numeric::hypot(&z, &w), |precision| AlgebraicReference::hypotenuse(z, w, precision))
                        .bounded(Bound::half_plus(25), Bound::half_plus(37))
                        .subnormal(Bound::plus(0.75, 47.0))
                        .hard(AlgebraicHard::complex_hypotenuse),
                ),
            },
            Self {
                name: "abs",
                real: Some(
                    real!([x] => Numeric::abs(&x), |precision| Float::with_val(precision, x.abs_ref()))
                        .bounded(Bound::EXACT, Bound::EXACT),
                ),
                complex: Some(
                    complex!([z] => Numeric::abs(&z), |precision| {
                        Mpc::with_val(precision, (Float::with_val(precision, z.abs_ref()), 0))
                    })
                    .bounded(Bound::half_plus(28), Bound::half_plus(49))
                    .subnormal(Bound::HALF),
                ),
            },
            Self {
                name: "signum",
                real: Some(
                    real!([x] => Numeric::signum(&x), |precision| {
                        if x.is_zero() || x.is_nan() {
                            Float::with_val(precision, x)
                        } else {
                            Float::with_val(precision, if x.is_sign_negative() { -1 } else { 1 })
                        }
                    })
                    .bounded(Bound::EXACT, Bound::EXACT),
                ),
                complex: Some(
                    complex!([z] => Numeric::signum(&z), |precision| AlgebraicReference::direction(z, precision))
                        .bounded(Bound::half_plus(27), Bound::half_plus(47))
                        .subnormal(Bound::plus(0.75, 48.0)),
                ),
            },
            exact!(floor, |x, precision| Float::with_val(precision, x.floor_ref())),
            exact!(ceil, |x, precision| Float::with_val(precision, x.ceil_ref())),
            exact!(round, |x, precision| Float::with_val(precision, x.round_ref())),
            exact!(trunc, |x, precision| Float::with_val(precision, x.trunc_ref())),
            exact!(fract, |x, precision| {
                Float::with_val(precision, x - Float::with_val(precision, x.trunc_ref()))
            }),
        ]
    }
}

/// Whether the kernels run with fused multiply-add hardware.
#[cfg_attr(
    not(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64"))),
    expect(
        clippy::missing_const_for_fn,
        reason = "x86 with `std` tests the CPU at run time"
    )
)]
fn fused_hardware() -> bool {
    #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
    let fused = is_x86_feature_detected!("fma");
    #[cfg(all(feature = "std", target_arch = "aarch64"))]
    let fused = true;
    #[cfg(not(all(
        feature = "std",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let fused = false;
    fused
}
