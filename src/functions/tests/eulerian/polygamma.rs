//! The polygamma functions of order 0, 1, 2: the recurrence and the
//! duplication formula, binary64 against exact values at the integers and
//! half-integers, binary32 against binary64, special values and thresholds,
//! and the values next to the zeros of $\psi$ and $\psi''$.

use proptest::prelude::*;

use super::{
    PolygammaFunction,
    support::{CASES, accurate_sum, any32, double_distance, same32, same64, ulp, ulp32, within32},
};

/// The Euler–Mascheroni constant $\gamma$, $\ln 2$, $\pi^2/6$, and
/// $\zeta(3)$ as double words.
const EULER: (f64, f64) = (
    f64::from_bits(0x3fe2_788c_fc6f_b619),
    f64::from_bits(0xbc56_cb90_701f_bfab),
);
const LN_2: (f64, f64) = (
    f64::from_bits(0x3fe6_2e42_fefa_39ef),
    f64::from_bits(0x3c7a_bc9e_3b39_803f),
);
const ZETA_2: (f64, f64) = (
    f64::from_bits(0x3ffa_51a6_6253_07d3),
    f64::from_bits(0x3c81_873d_8912_200c),
);
const ZETA_3: (f64, f64) = (
    f64::from_bits(0x3ff3_3ba0_04f0_0621),
    f64::from_bits(0x3c8c_1b8b_8ae2_cf35),
);

/// The binary64 values nearest the positive zero of $\psi$ and its zeros in
/// $(-n - 1, -n)$, $0 \le n \le 6$, and $\psi$ there as double words (Arb).
const DIGAMMA_ZEROS: [(u64, u64, u64); 8] = [
    (
        0x3ff7_62d8_6356_be3f,
        0xbc9a_a2d9_b3ce_29e0,
        0xb92a_e75b_5193_5d5b,
    ),
    (
        0xbfe0_2172_b05e_e260,
        0x3c95_02e5_780c_52da,
        0x3934_1336_4ccb_4299,
    ),
    (
        0xbff9_2d0c_bc28_9d4a,
        0x3ca6_8dc0_bb58_132f,
        0xb934_91ee_7e92_7f9a,
    ),
    (
        0xc004_e2c1_9f67_9e5a,
        0xbcd3_4fda_cb52_af39,
        0xb970_30f1_725b_5583,
    ),
    (
        0xc00d_1514_b041_b2a8,
        0xbcc6_e558_8902_67e6,
        0x3953_4109_7674_8973,
    ),
    (
        0xc012_9cea_5c1c_cbd0,
        0x3cec_6723_103d_c2cb,
        0xb988_9324_a78e_ee5c,
    ),
    (
        0xc016_ab2c_a18e_6ce3,
        0x3c88_2298_8de8_6981,
        0xb92d_6e60_5581_f392,
    ),
    (
        0xc01a_b6b3_4398_a4ff,
        0xbcf5_49a9_ca2f_20b1,
        0xb996_ab34_6ee1_d252,
    ),
];

/// The binary64 values nearest the zeros of $\psi''$ in $(-n - 1, -n)$,
/// $0 \le n \le 3$, and $\psi''$ there as double words (Arb).
const TETRAGAMMA_ZEROS: [(u64, u64, u64); 4] = [
    (
        0xbfdf_b9ce_3f1d_2f24,
        0xbcf3_a204_9fb4_ba31,
        0xb96b_5234_37e5_722b,
    ),
    (
        0xbff7_fb07_3b6f_7e21,
        0xbd16_2478_13f9_6b1a,
        0x39ac_dfb1_9381_f7e6,
    ),
    (
        0xc003_fedc_b375_01a9,
        0xbce2_0dd0_8a04_43b1,
        0x3987_2623_f27b_af8d,
    ),
    (
        0xc00b_ff5a_5098_451e,
        0x3d21_cb55_63f3_b343,
        0x39a6_1e51_db72_071d,
    ),
];

/// $\psi^{(m)}(x)$ for $m = 0, 1, 2$.
fn polygamma(m: u8, x: f64) -> f64 {
    match m {
        0 => PolygammaFunction::digamma(x),
        1 => PolygammaFunction::trigamma(x),
        _ => PolygammaFunction::tetragamma(x),
    }
}

/// $(-1)^{m + 1}m!/x^{m + 1}$, the term of the recurrence.
fn pole(m: u8, x: f64) -> f64 {
    match m {
        0 => -1.0 / x,
        1 => 1.0 / (x * x),
        _ => -2.0 / (x * x * x),
    }
}

/// The double word of $1/k^{p}$ for $p = 1, 2, 3$ and $k \le 79$ (so $k^{p}$
/// is exact), to about $2^{-100}$.
fn inverse_power(k: f64, p: i32) -> (f64, f64) {
    let power = k.powi(p);
    let estimate = 1.0 / power;
    (estimate, (-estimate).mul_add(power, 1.0) / power)
}

/// The double word of a sum of double words, the last entry left for the
/// negated high word.
fn double_sum(mut terms: [f64; 85]) -> (f64, f64) {
    let high = accurate_sum(terms);
    if let Some(last) = terms.last_mut() {
        *last = -high;
    }
    (high, accurate_sum(terms))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\psi^{(m)}(x) - \psi^{(m)}(x + 1) = (-1)^{m + 1}m!/x^{m + 1}$ and
    /// $2^{m + 1}\psi^{(m)}(2x) = \psi^{(m)}(x) + \psi^{(m)}(x + 1/2) + 2\ln 2\thinspace[m = 0]$
    /// (DLMF 5.15.5, 5.15.7) within 3 ulps of the largest term,
    /// for $x$ in $[-40, 40)$ on the grid $2^{-32}$, where $x + 1$ and $x + 1/2$
    /// are exact.
    #[test]
    fn recurrence_and_duplication(integer in -40..40_i32, fraction in any::<u32>()) {
        let x = f64::from(fraction).mul_add(f64::from_bits(0x3df0_0000_0000_0000), f64::from(integer));
        let next = x + 1.0;
        let half = x + 0.5;
        for (m, scale, constant) in [(0, 2.0, 2.0 * LN_2.0), (1, 4.0, 0.0), (2, 8.0, 0.0)] {
            let (value, after, term) = (polygamma(m, x), polygamma(m, next), pole(m, x));
            if value.is_finite() && after.is_finite() && term.is_finite() {
                let largest = value.abs().max(after.abs()).max(term.abs());
                prop_assert!(
                    (value - after - term).abs() <= 3.0 * ulp(largest),
                    "psi^({m})({x}) - psi^({m})({x} + 1) = {} against {term}", value - after
                );
            }
            let (double, shifted) = (polygamma(m, 2.0 * x), polygamma(m, half));
            if double.is_finite() && value.is_finite() && shifted.is_finite() {
                let largest = (scale * double).abs().max(value.abs()).max(shifted.abs());
                prop_assert!(
                    (scale.mul_add(double, -value) - shifted - constant).abs() <= 3.0 * ulp(largest),
                    "psi^({m}) duplication at {x}"
                );
            }
        }
    }

    /// At the integers $n$ and half-integers $n + 1/2$, $1 \le n \le 40$:
    /// $\psi(n) = H_{n - 1} - \gamma$, $\psi'(n) = \pi^2/6 - H_{n - 1}^{(2)}$,
    /// $\psi''(n) = 2H_{n - 1}^{(3)} - 2\zeta(3)$, and
    /// $\psi(n + 1/2) = 2\sum_{k \le n} 1/(2k - 1) - \gamma - 2\ln 2$, within
    /// $0.5 + 2^{-4}$ ulps of the double words of the sums.
    #[test]
    fn binary64_matches_exact_values(n in 1..41_u32) {
        let integer = f64::from(n);
        let none = (0.0, 0.0);
        for (m, half, scale, constants) in [
            (0, false, 1.0, [(-EULER.0, -EULER.1), none]),
            (1, false, -1.0, [ZETA_2, none]),
            (2, false, 2.0, [(-2.0 * ZETA_3.0, -2.0 * ZETA_3.1), none]),
            (0, true, 2.0, [(-EULER.0, -EULER.1), (-2.0 * LN_2.0, -2.0 * LN_2.1)]),
        ] {
            let operand = if half { integer + 0.5 } else { integer };
            let mut terms = [0.0; 85];
            for (k, [high, low]) in (1..).zip(terms.as_chunks_mut::<2>().0) {
                if k < n || (half && k == n) {
                    let (term, term_low) = if half {
                        inverse_power(f64::from(2 * k - 1), 1)
                    } else {
                        inverse_power(f64::from(k), i32::from(m) + 1)
                    };
                    (*high, *low) = (scale * term, scale * term_low);
                } else if let Some(&constant) = constants.get(usize::try_from(k).unwrap_or(0).wrapping_sub(41)) {
                    (*high, *low) = constant;
                }
            }
            let distance = double_distance(polygamma(m, operand), double_sum(terms));
            prop_assert!(distance <= 0.5 + 1.0 / 16.0, "psi^({m})({operand}): {distance} ulp");
        }
    }

    /// Binary32 within $0.5 + 2^{-10}$ binary32 ULP of the binary64 kernels;
    /// below $-1/4$, for $\psi$ and $\psi''$, within that plus $2^{-20}$ ULP of
    /// $S = |\psi^{(m)}(1 - x)| + |\psi^{(m)}(x) - \psi^{(m)}(1 - x)|$.
    #[test]
    fn binary32_agrees_with_binary64(x in any32()) {
        let wide = f64::from(x);
        let values = [
            PolygammaFunction::digamma(x),
            PolygammaFunction::trigamma(x),
            PolygammaFunction::tetragamma(x),
        ];
        for (m, value) in (0..).zip(values) {
            let reference = polygamma(m, wide);
            let mixed = if wide < -0.25 && m != 1 && reference.is_finite() {
                let reflected = polygamma(m, 1.0 - wide);
                ulp32(reflected.abs() + (reference - reflected).abs()) / 1_048_576.0
            } else {
                0.0
            };
            prop_assert!(
                within32(value, reference, 1.0 / 1024.0)
                    || (f64::from(value) - reference).abs() <= (0.5 + 1.0 / 1024.0_f64).mul_add(ulp32(reference), mixed),
                "psi^({m})({x}) = {value} against {reference}"
            );
        }
    }
}

/// Special values and thresholds of both formats: NaN, signed zeros and
/// infinities, the poles, tiny and huge operands, and the order of
/// `polygamma`.
#[test]
fn special_values_and_thresholds() {
    let values: [(f64, [f64; 3]); 11] = [
        (f64::NAN, [f64::NAN; 3]),
        (0.0, [f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY]),
        (-0.0, [f64::INFINITY, f64::INFINITY, f64::INFINITY]),
        (f64::INFINITY, [f64::INFINITY, 0.0, -0.0]),
        (f64::NEG_INFINITY, [f64::NAN; 3]),
        (-1.0, [f64::NAN, f64::INFINITY, f64::NAN]),
        (-1e15, [f64::NAN, f64::INFINITY, f64::NAN]),
        (
            -f64::from_bits(0x4330_0000_0000_0001),
            [f64::NAN, f64::INFINITY, f64::NAN],
        ),
        (
            f64::from_bits(1),
            [f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY],
        ),
        (
            f64::MAX,
            [f64::from_bits(0x4086_2e42_fefa_39ef), 1.0 / f64::MAX, -0.0],
        ),
        (
            f64::from_bits(0x2000_0000_0000_0000),
            [
                -f64::from_bits(0x5fe0_0000_0000_0000),
                f64::from_bits(0x7fd0_0000_0000_0000),
                f64::NEG_INFINITY,
            ],
        ),
    ];
    for (x, expected) in values {
        for (m, value) in (0..).zip(expected) {
            assert!(
                same64(polygamma(m, x), value),
                "psi^({m})({x}) = {}",
                polygamma(m, x)
            );
        }
    }
    assert!(same64(
        PolygammaFunction::digamma(-0.5),
        PolygammaFunction::digamma(1.5)
    ));
    assert!(same64(
        PolygammaFunction::polygamma(2.5, 0.4),
        PolygammaFunction::digamma(2.5)
    ));
    assert!(same64(
        PolygammaFunction::polygamma(2.5, 1.5),
        PolygammaFunction::tetragamma(2.5)
    ));
    assert!(PolygammaFunction::polygamma(2.5_f64, -0.6).is_nan());
    assert!(PolygammaFunction::polygamma(2.5_f64, f64::NAN).is_nan());
    let narrow: [(f32, [f32; 3]); 5] = [
        (f32::NAN, [f32::NAN; 3]),
        (0.0, [f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY]),
        (-0.0, [f32::INFINITY, f32::INFINITY, f32::INFINITY]),
        (f32::INFINITY, [f32::INFINITY, 0.0, -0.0]),
        (-3.0, [f32::NAN, f32::INFINITY, f32::NAN]),
    ];
    for (x, expected) in narrow {
        let computed = [
            PolygammaFunction::digamma(x),
            PolygammaFunction::trigamma(x),
            PolygammaFunction::tetragamma(x),
        ];
        for (m, (value, wanted)) in (0..).zip(computed.into_iter().zip(expected)) {
            assert!(same32(value, wanted), "psi^({m})({x}) = {value}");
        }
    }
}

/// $\psi$ and $\psi''$ at the binary64 values nearest their zeros: at the
/// positive zero of $\psi$ within the proved $0.5 + 2^{-5}$ ULP of the double
/// word of Arb; at the negative ones within $2^{-48}$ of it, the mixed bound
/// with $S \le 8$.
#[test]
fn values_next_to_zeros() {
    for (index, (word, high, low)) in DIGAMMA_ZEROS.into_iter().enumerate() {
        let x = f64::from_bits(word);
        let exact = (f64::from_bits(high), f64::from_bits(low));
        let value = PolygammaFunction::digamma(x);
        if index == 0 {
            let distance = double_distance(value, exact);
            assert!(distance <= 0.5 + 1.0 / 32.0, "digamma({x}): {distance} ulp");
        } else {
            let error = accurate_sum([value, -exact.0, -exact.1]).abs();
            assert!(
                error <= f64::from_bits(0x3cf0_0000_0000_0000),
                "digamma({x}): {error}"
            );
        }
    }
    for (word, high, low) in TETRAGAMMA_ZEROS {
        let x = f64::from_bits(word);
        let value = PolygammaFunction::tetragamma(x);
        let error = accurate_sum([value, -f64::from_bits(high), -f64::from_bits(low)]).abs();
        assert!(
            error <= f64::from_bits(0x3d10_0000_0000_0000),
            "tetragamma({x}): {error}"
        );
    }
}
