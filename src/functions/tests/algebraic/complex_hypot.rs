//! Complex `hypot`: symmetries, binary64 against the exact root of
//! $z^2 + w^2$, binary32 against binary64, special values, and branch points.
//!
//! The reference forms $X = a^2 + c^2 - b^2 - d^2$ and $Y = 2(ab + cd)$ as
//! double words from the exact squares and products, and the principal root
//! of the double word $X + iY$ to about $2^{-100}$ relative.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexHypotenuse,
    support::{
        CASES, accurate_sum, binade64, double_distance, double_quotient, double_root,
        exact_product, within32,
    },
};

/// The exact sum of `terms` as a double word.
fn double_sum<const N: usize>(terms: [f64; N]) -> (f64, f64) {
    let high = accurate_sum(terms);
    let mut rest = [0.0; 9];
    for (slot, term) in rest.iter_mut().zip(terms) {
        *slot = term;
    }
    if let Some(last) = rest.last_mut() {
        *last = -high;
    }
    (high, accurate_sum(rest))
}

/// The real and imaginary parts of $\sqrt{z^2 + w^2}$ as double words, for
/// components whose products are normal; zeros where $z^2 + w^2$ vanishes.
fn reference(left: Complex<f64>, right: Complex<f64>) -> [(f64, f64); 2] {
    let [a, b, c, d] = [left.re, left.im, right.re, right.im];
    let square = |x: f64| exact_product(x, x);
    let [(a2, a2e), (b2, b2e), (c2, c2e), (d2, d2e)] = [a, b, c, d].map(square);
    let real = double_sum([a2, a2e, c2, c2e, -b2, -b2e, -d2, -d2e]);
    let (first, first_error) = exact_product(a + a, b);
    let (second, second_error) = exact_product(c + c, d);
    let imaginary = double_sum([first, first_error, second, second_error]);
    if real.0 == 0.0 && imaginary.0 == 0.0 {
        return [(0.0, 0.0), (0.0, 0.0)];
    }
    // |Q|^2 = x^2 + y^2 to the cross terms of the low words.
    let (xh, xhe) = exact_product(real.0, real.0);
    let (yh, yhe) = exact_product(imaginary.0, imaginary.0);
    let (xc, xce) = exact_product(real.0 + real.0, real.1);
    let (yc, yce) = exact_product(imaginary.0 + imaginary.0, imaginary.1);
    let modulus = double_root(double_sum([xh, xhe, yh, yhe, xc, xce, yc, yce]));
    let along = if real.0 < 0.0 {
        (-real.0, -real.1)
    } else {
        real
    };
    let (sum, sum_low) = double_sum([along.0, along.1, modulus.0, modulus.1]);
    let large = double_root((sum * 0.5, sum_low * 0.5));
    let across = if imaginary.0 < 0.0 {
        (-imaginary.0, -imaginary.1)
    } else {
        imaginary
    };
    let small = double_quotient(across, (2.0 * large.0, 2.0 * large.1));
    let signed = |(high, low): (f64, f64)| {
        if imaginary.0 < 0.0 {
            (-high, -low)
        } else {
            (high, low)
        }
    };
    if real.0 < 0.0 {
        [small, signed(large)]
    } else {
        [large, signed(small)]
    }
}

/// Whether `computed`, a result for operands scaled by $2^{n}$, is within its
/// bound of $2^{n}$ times the double word `part`: $0.5 + \text{excess}$ ulp, or
/// $0.75 + \text{excess}$ ulp of the subnormal grid for a subnormal result.
fn within_scaled(computed: f64, part: (f64, f64), shift: i64, excess: f64) -> bool {
    let unscale = f64::from_bits((1023 - shift).cast_unsigned() << 52);
    if computed.abs() >= f64::MIN_POSITIVE || computed == 0.0 && part.0 == 0.0 {
        double_distance(computed * unscale, part) <= 0.5 + excess
    } else {
        let grid = f64::from_bits((1023 - 1074 - shift).cast_unsigned() << 52);
        accurate_sum([computed * unscale, -part.0, -part.1]).abs() / grid <= 0.75 + excess
    }
}

/// A second operand from moderate components: random, $\pm iz$ moved by
/// `word`'s low bits in ulps (the branch points), or with $ab + cd$ or
/// $a^2 + c^2 - b^2 - d^2$ cancelling.
fn companion(z: Complex<f64>, c: f64, d: f64, word: u64, kind: u8) -> Complex<f64> {
    let step = |value: f64, bits: u64| {
        f64::from_bits(value.to_bits().wrapping_add((bits & 7).wrapping_sub(3)))
    };
    match kind {
        0 => Complex { re: c, im: d },
        1 => Complex {
            re: step(-z.im, word),
            im: step(z.re, word >> 3),
        },
        2 => Complex {
            re: c,
            im: step(-(z.re * z.im) / c, word),
        },
        _ => {
            let square = z.im.mul_add(-z.im, z.re.mul_add(z.re, c * c));
            Complex {
                re: c,
                im: step(square.abs().sqrt(), word),
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// `hypot` is symmetric in its operands, even in each, and commutes with
    /// conjugation off the zeros, bit for bit.
    #[test]
    fn hypot_is_symmetric_even_and_conjugate(
        a in binade64(-32..32),
        b in binade64(-32..32),
        c in binade64(-32..32),
        d in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..4_u8,
    ) {
        let z = Complex { re: a, im: b };
        let w = companion(z, c, d, word, kind);
        let result = ComplexHypotenuse::hypot(z, w);
        let bits = |value: Complex<f64>| (value.re.to_bits(), value.im.to_bits());
        prop_assert_eq!(bits(ComplexHypotenuse::hypot(w, z)), bits(result));
        prop_assert_eq!(bits(ComplexHypotenuse::hypot(-z, w)), bits(result));
        // An exact zero imaginary part is the IEEE sum +0 on both sides.
        if result.im != 0.0 {
            let conjugate = |value: Complex<f64>| Complex { re: value.re, im: -value.im };
            prop_assert_eq!(
                bits(ComplexHypotenuse::hypot(conjugate(z), conjugate(w))),
                bits(conjugate(result))
            );
        }
    }

    /// Moderate operands, random, near the branch points, and with either
    /// part of $z^2 + w^2$ cancelling, at scales that take the fast path and
    /// the exact path: within $0.5 + 2^{-29}$ ulp.
    #[test]
    fn binary64_hypot_stays_within_its_bound(
        a in binade64(-32..32),
        b in binade64(-32..32),
        c in binade64(-32..32),
        d in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..4_u8,
    ) {
        let z = Complex { re: a, im: b };
        let w = companion(z, c, d, word, kind);
        let exact = reference(z, w);
        if exact[0].0 != 0.0 || exact[1].0 != 0.0 {
            for scale in [0_i64, 150, -150, 450, -450] {
                let up = f64::from_bits((1023 + 2 * scale).cast_unsigned() << 52);
                let value = ComplexHypotenuse::hypot(
                    Complex { re: z.re * up, im: z.im * up },
                    Complex { re: w.re * up, im: w.im * up },
                );
                for (computed, part) in [value.re, value.im].into_iter().zip(exact) {
                    prop_assert!(
                        within_scaled(computed, part, 2 * scale, 2e-9),
                        "scale {scale}: hypot({z:?}, {w:?}) = {value:?}, exact {exact:?}"
                    );
                }
            }
        }
    }

    /// The binary32 kernel is within $0.5 + 2^{-25}$ binary32 ulp of the
    /// binary64 one, itself within $2^{-29}$ binary64 ulp of the exact value.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing moderate binary64 values gives moderate binary32 values"
    )]
    fn binary32_hypot_follows_binary64(
        a in binade64(-32..32),
        b in binade64(-32..32),
        c in binade64(-32..32),
        d in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..4_u8,
    ) {
        let wide = companion(Complex { re: a, im: b }, c, d, word, kind);
        let narrow = |value: f64| f64::from(value as f32);
        let z = Complex { re: narrow(a), im: narrow(b) };
        let w = Complex { re: narrow(wide.re), im: narrow(wide.im) };
        let reference = ComplexHypotenuse::hypot(z, w);
        let value = ComplexHypotenuse::hypot(
            Complex { re: z.re as f32, im: z.im as f32 },
            Complex { re: w.re as f32, im: w.im as f32 },
        );
        prop_assert!(within32(value.re, reference.re, f64::from_bits(0x3e60_0000_0000_0000)));
        prop_assert!(within32(value.im, reference.im, f64::from_bits(0x3e60_0000_0000_0000)));
    }
}

#[test]
fn special_values_follow_the_real_hypot_and_the_textbook_root() {
    let hypot = |a: f64, b: f64, c: f64, d: f64| {
        let value = ComplexHypotenuse::hypot(Complex { re: a, im: b }, Complex { re: c, im: d });
        (value.re.to_bits(), value.im.to_bits())
    };
    let pair = |re: f64, im: f64| (re.to_bits(), im.to_bits());
    // The real axis: the real hypot, the zero signed as the sum of ab and cd.
    assert_eq!(hypot(3.0, 0.0, 4.0, 0.0), pair(5.0, 0.0));
    assert_eq!(hypot(-3.0, 0.0, 4.0, -0.0), pair(5.0, -0.0));
    assert_eq!(hypot(-3.0, 0.0, -4.0, 0.0), pair(5.0, -0.0));
    assert_eq!(
        hypot(f64::INFINITY, 0.0, f64::NAN, 0.0).0,
        f64::INFINITY.to_bits()
    );
    // The imaginary axes: z^2 + w^2 = -25, whose root is 5i with the zero sign.
    assert_eq!(hypot(0.0, 3.0, 0.0, 4.0), pair(0.0, 5.0));
    assert_eq!(hypot(0.0, -3.0, -0.0, 4.0), pair(0.0, -5.0));
    // Branch points: +0 and the IEEE sign of RN(ab) + RN(cd).
    assert_eq!(hypot(1.0, 2.0, -2.0, 1.0), pair(0.0, 0.0));
    assert_eq!(hypot(1e300, 2e300, -2e300, 1e300), pair(0.0, 0.0));
    assert_eq!(hypot(1.0, 0.0, -0.0, 1.0), pair(0.0, 0.0));
    assert_eq!(hypot(1.0, -0.0, -0.0, 1.0), pair(0.0, -0.0));
    // Infinite and NaN components: the root of z z + w w.
    assert_eq!(
        hypot(f64::INFINITY, 1.0, 1.0, 1.0),
        pair(f64::INFINITY, f64::INFINITY)
    );
    let nan = ComplexHypotenuse::hypot(
        Complex {
            re: f64::NAN,
            im: 1.0,
        },
        Complex { re: 1.0, im: 1.0 },
    );
    assert!(nan.re.is_nan() && nan.im.is_nan());
    let narrow = ComplexHypotenuse::hypot(
        Complex {
            re: -3.0_f32,
            im: 0.0,
        },
        Complex { re: 4.0, im: -0.0 },
    );
    assert_eq!(
        (narrow.re, narrow.im.to_bits()),
        (5.0, (-0.0_f32).to_bits())
    );
}

/// Operands at and next to the branch points across the whole range, where
/// $z^2 + w^2$ cancels to its last bits: within $0.5 + 2^{-45}$ ulp, or
/// $0.75 + 2^{-45}$ of the subnormal grid, after rescaling.
#[test]
fn branch_points_keep_the_cancelled_square() {
    for (a, b, scale) in [
        (1.0_f64, 2.0_f64, 0_i64),
        (0.75, -1.5, 500),
        (3.0, 1.0e-10, -500),
        (1.25, 1.0, -1000),
        (1.5, 0.375, 1000),
    ] {
        for nudge in [1_u64, 2, 0x10_0000] {
            let up = f64::from_bits((1023 + scale).cast_unsigned() << 52);
            let z = Complex { re: a, im: b };
            let w = Complex {
                re: -b,
                im: f64::from_bits(a.to_bits() + nudge),
            };
            let exact = reference(z, w);
            let value = ComplexHypotenuse::hypot(
                Complex {
                    re: a * up,
                    im: b * up,
                },
                Complex {
                    re: w.re * up,
                    im: w.im * up,
                },
            );
            for (computed, part) in [value.re, value.im].into_iter().zip(exact) {
                assert!(
                    within_scaled(computed, part, scale, 1e-9),
                    "({a}, {b}) at 2^{scale}, nudge {nudge}: {value:?}, exact {exact:?}"
                );
            }
        }
    }
}
