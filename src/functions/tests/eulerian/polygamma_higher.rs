//! Real `polygamma` of integer orders $n \ge 3$: recurrence and duplication,
//! binary64 against exact harmonic / Bernoulli values at positive integers,
//! binary32 against binary64, special values and exact `i64` order forwarding,
//! and cold regimes against Arb.

use proptest::prelude::*;

use super::{
    PolygammaFunction,
    support::{
        CASES, accurate_sum, any32, double_distance, double_quotient, exact_product, same32,
        same64, ulp, ulp32, within32,
    },
};

/// Double word of $\pi$.
const PI: (f64, f64) = (
    f64::from_bits(0x4009_21fb_5444_2d18),
    f64::from_bits(0x3ca1_a626_3314_5c07),
);

/// Orders, operands, and Arb double words across fast, wide, reflection, and
/// fixed-point regimes.
const ARB: [(i64, f64, (u64, u64)); 9] = [
    (3, 1.5, (0x3ff6_8ba3_0a42_0963, 0x3c8f_9905_a02f_0c8e)),
    (3, 6.25, (0x3f85_3a59_4599_0c6d, 0xbc1d_c423_ec56_507c)),
    (4, 0.75, (0xc059_b33d_202c_8d26, 0xbcea_db03_aa8d_8b4f)),
    (5, -0.375, (0x40e6_0e6f_e976_fd6d, 0xbd85_50da_f586_4173)),
    (4, -1.25, (0x40d7_e844_13e4_a8c5, 0xbd73_ea53_35f9_a621)),
    (12, -3.375, (0x42e2_c0cb_3e52_bc1d, 0xbf41_0c1e_1449_4277)),
    (35, 31.125, (0x3d1e_8db3_27bf_b450, 0xb9b4_ba42_669b_53b3)),
    (40, 2.5, (0xc67f_1fee_4a1c_467e, 0x42f3_79d9_c53a_542a)),
    (160, 65.0, (0xbe72_4aad_8a2c_3c31, 0xbafa_6323_9de0_2482)),
];

/// Double-word product $(a_{h} + a_{l})(b_{h} + b_{l})$ to $\approx 2^{-103}$.
fn double_mul((ah, al): (f64, f64), (bh, bl): (f64, f64)) -> (f64, f64) {
    let (prod, err) = exact_product(ah, bh);
    let low = ah.mul_add(bl, al.mul_add(bh, err));
    let sum = prod + low;
    (sum, low - (sum - prod))
}

/// Double word of $1/k^{p}$ for exact $k^{p} < 2^{53}$.
fn inverse_power(k: f64, p: i32) -> (f64, f64) {
    let power = k.powi(p);
    let est = 1.0 / power;
    (est, (-est).mul_add(power, 1.0) / power)
}

/// Exact double word of $\psi^{(n)}(1)$ for $n \in \lbrace 3, 5, 7\rbrace$:
/// $\pi^4/15$, $8\pi^6/63$, and $8\pi^8/15$.
fn unit_value(order: u8) -> (f64, f64) {
    let pi2 = double_mul(PI, PI);
    let pi4 = double_mul(pi2, pi2);
    match order {
        3 => double_quotient(pi4, (15.0, 0.0)),
        5 => {
            let pi6 = double_mul(pi4, pi2);
            double_quotient((8.0 * pi6.0, 8.0 * pi6.1), (63.0, 0.0))
        }
        _ => {
            let pi8 = double_mul(pi4, pi4);
            double_quotient((8.0 * pi8.0, 8.0 * pi8.1), (15.0, 0.0))
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\psi^{(n)}(x) - \psi^{(n)}(x + 1) = (-1)^{n + 1}n!/x^{n + 1}$ and
    /// $2^{n + 1}\psi^{(n)}(2x) = \psi^{(n)}(x) + \psi^{(n)}(x + 1/2)$
    /// (DLMF 5.15.5, 5.15.7) within 4 ulps of the largest term for $3 \le n \le 18$
    /// on the exact $2^{-32}$ grid in $[-20, 20)$.
    #[test]
    fn recurrence_and_duplication(order in 3..=18_u8, integer in -20..20_i32, fraction in any::<u32>()) {
        let x = f64::from(fraction).mul_add(f64::from_bits(0x3df0_0000_0000_0000), f64::from(integer));
        let n_i64 = i64::from(order);
        let value = PolygammaFunction::polygamma_order(x, n_i64);
        let after = PolygammaFunction::polygamma_order(x + 1.0, n_i64);
        let mut factorial = 1.0_f64;
        let mut x_pow = (1.0_f64, 0.0_f64);
        for step in 1..=(order + 1) {
            if step >= 2 && step <= order {
                factorial *= f64::from(step);
            }
            x_pow = double_mul(x_pow, (x, 0.0));
        }
        let sign = if order & 1 != 0 { 1.0 } else { -1.0 };
        let pole_dw = double_quotient((sign * factorial, 0.0), x_pow);
        if value.is_finite()
            && after.is_finite()
            && pole_dw.0.is_finite()
            && x_pow.0.abs() >= f64::MIN_POSITIVE * 1024.0
        {
            let largest = value.abs().max(after.abs()).max(pole_dw.0.abs());
            prop_assert!(
                accurate_sum([value, -after, -pole_dw.0, -pole_dw.1]).abs() <= 4.0 * ulp(largest),
                "psi^({order})({x}) recurrence: {value} - {after} vs {}",
                pole_dw.0
            );
        }
        let scale = f64::from(1_u32 << (u32::from(order) + 1));
        let doubled = PolygammaFunction::polygamma_order(2.0 * x, n_i64);
        let half = PolygammaFunction::polygamma_order(x + 0.5, n_i64);
        if doubled.is_finite() && value.is_finite() && half.is_finite() {
            let scaled = scale * doubled;
            if scaled.is_finite() {
                let largest = scaled.abs().max(value.abs()).max(half.abs());
                prop_assert!(
                    accurate_sum([scaled, -value, -half]).abs() <= 4.0 * ulp(largest),
                    "psi^({order})({x}) duplication"
                );
            }
        }
    }

    /// At integers $1 \le k \le 30$ and odd orders $n \in \lbrace 3, 5, 7\rbrace$,
    /// $\psi^{(n)}(k) = \psi^{(n)}(1) - n!\sum_{j = 1}^{k - 1} j^{-(n + 1)}$
    /// within $0.5 + 2^{-3}$ ULP of the exact double-word sum.
    #[test]
    fn binary64_matches_exact_values(k in 1..31_u32, idx in 0..3_u8) {
        let (order, factorial) = match idx {
            0 => (3_u8, 6.0_f64),
            1 => (5, 120.0),
            _ => (7, 5040.0),
        };
        let base = unit_value(order);
        let mut terms = [0.0_f64; 65];
        for (slot_idx, [high_slot, low_slot]) in (0_u32..).zip(terms.as_chunks_mut::<2>().0) {
            if slot_idx == 0 {
                (*high_slot, *low_slot) = base;
            } else if slot_idx < k {
                let (inv_h, inv_l) = inverse_power(f64::from(slot_idx), i32::from(order) + 1);
                let (prod_h, prod_e) = exact_product(-factorial, inv_h);
                *high_slot = prod_h;
                *low_slot = (-factorial).mul_add(inv_l, prod_e);
            }
        }
        let high = accurate_sum(terms);
        if let Some(last) = terms.last_mut() {
            *last = -high;
        }
        let exact = (high, accurate_sum(terms));
        let computed = PolygammaFunction::polygamma_order(f64::from(k), i64::from(order));
        let distance = double_distance(computed, exact);
        prop_assert!(distance <= 0.5 + 0.125, "psi^({order})({k}): {distance} ulp");
    }

    /// Binary32 within $0.5 + 2^{-13}$ binary32 ULP of binary64 (plus
    /// $2^{-13}\operatorname{ulp_{32}}(S_{n})$ for even $n$ below $-1/4$).
    #[test]
    fn binary32_agrees_with_binary64(x in any32(), order in 3..45_u16) {
        let wide_x = f64::from(x);
        let value = PolygammaFunction::polygamma(x, f32::from(order));
        let reference = PolygammaFunction::polygamma_order(wide_x, i64::from(order));
        let mixed = if wide_x < -0.25 && order & 1 == 0 && reference.is_finite() {
            let reflected = PolygammaFunction::polygamma_order(1.0 - wide_x, i64::from(order));
            ulp32(reflected.abs() + (reference - reflected).abs()) / 8192.0
        } else {
            0.0
        };
        prop_assert!(
            within32(value, reference, 1.0 / 8192.0)
                || (f64::from(value) - reference).abs()
                    <= (0.5 + 1.0 / 8192.0_f64).mul_add(ulp32(reference), mixed),
            "psi^({order})({x}) = {value} vs {reference}"
        );
    }
}

/// Special values, pole parities, fractional order rounding, and lossless
/// `i64` order forwarding up to `i64::MAX`.
#[test]
fn special_values_and_order_forwarding() {
    for &odd_order in &[3_i64, 35, 157, 15_001, i64::MAX] {
        assert!(same64(
            PolygammaFunction::polygamma_order(0.0, odd_order),
            f64::INFINITY
        ));
        assert!(same64(
            PolygammaFunction::polygamma_order(-0.0, odd_order),
            f64::INFINITY
        ));
        assert!(same64(
            PolygammaFunction::polygamma_order(-4.0, odd_order),
            f64::INFINITY
        ));
        assert!(same64(
            PolygammaFunction::polygamma_order(-f64::from_bits(0x4340_0000_0000_0000), odd_order),
            f64::INFINITY
        ));
        assert!(same64(
            PolygammaFunction::polygamma_order(f64::INFINITY, odd_order),
            0.0
        ));
        assert!(PolygammaFunction::polygamma_order(f64::NEG_INFINITY, odd_order).is_nan());
        assert!(PolygammaFunction::polygamma_order(f64::NAN, odd_order).is_nan());
    }
    for &even_order in &[4_i64, 34, 156, 15_000, i64::MAX - 1] {
        assert!(same64(
            PolygammaFunction::polygamma_order(0.0, even_order),
            f64::NEG_INFINITY
        ));
        assert!(same64(
            PolygammaFunction::polygamma_order(-0.0, even_order),
            f64::INFINITY
        ));
        assert!(PolygammaFunction::polygamma_order(-4.0_f64, even_order).is_nan());
        assert!(
            PolygammaFunction::polygamma_order(-f64::from_bits(0x4340_0000_0000_0000), even_order)
                .is_nan()
        );
        assert!(same64(
            PolygammaFunction::polygamma_order(f64::INFINITY, even_order),
            -0.0
        ));
    }
    assert!(same64(
        PolygammaFunction::polygamma(1.5_f64, 2.5),
        PolygammaFunction::polygamma_order(1.5, 3)
    ));
    assert!(PolygammaFunction::polygamma(1.5_f64, -1.0).is_nan());
    assert!(PolygammaFunction::polygamma(1.5_f64, f64::INFINITY).is_nan());
    assert!(PolygammaFunction::polygamma_order(1.5_f64, -1).is_nan());
    assert!(same32(
        PolygammaFunction::polygamma(0.0_f32, 4.0),
        f32::NEG_INFINITY
    ));
    assert!(same32(
        PolygammaFunction::polygamma(-0.0_f32, 4.0),
        f32::INFINITY
    ));
}

/// Values against Arb double words and high-order overflow / underflow edges.
#[test]
fn cold_regimes_and_arb_values() {
    for (order, x, (high, low)) in ARB {
        let computed = PolygammaFunction::polygamma_order(x, order);
        let distance = double_distance(computed, (f64::from_bits(high), f64::from_bits(low)));
        assert!(
            distance <= 0.5 + 0.125,
            "psi^({order})({x}): {distance} ulp"
        );
    }
    for (order, radius) in [(3, 6.25_f32), (35, 22.75)] {
        for x in [radius.next_down(), radius, radius.next_up()] {
            let value = PolygammaFunction::polygamma_order(x, order);
            let reference = PolygammaFunction::polygamma_order(f64::from(x), order);
            assert!(
                within32(value, reference, 1.0 / 8192.0),
                "{order} {x}: {value}"
            );
        }
    }
    assert!(same64(
        PolygammaFunction::polygamma_order(100.0, 15_000),
        f64::NEG_INFINITY
    ));
    assert!(same64(
        PolygammaFunction::polygamma_order(100.0, 15_001),
        f64::INFINITY
    ));
    assert!(same64(
        PolygammaFunction::polygamma_order(50_000.0, 15_000),
        -0.0
    ));
    assert!(same64(
        PolygammaFunction::polygamma_order(50_000.0, 15_001),
        0.0
    ));
    assert!(same64(
        PolygammaFunction::polygamma_order(766.0, 1_000),
        f64::from_bits(0x8000_0000_0000_21a6)
    ));
}
