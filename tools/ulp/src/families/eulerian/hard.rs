//! Hard operands of the gamma, log-gamma, polygamma, and beta functions.

use core::f64::consts::PI;

use super::{Draw, Operands, Rng};

/// The binary64 values nearest the zeros of $\ln|\Gamma|$ in $(-n - 1, -n)$,
/// $2 \le n \le 16$, the left one first.
const EULERIAN_ZEROS: [u64; 30] = [
    0xc005_fb41_0a1b_d901,
    0xc003_a7fc_9600_f86c,
    0xc00f_a471_547c_2fe5,
    0xc009_260d_bc9e_59af,
    0xc013_f757_7a6e_eafd,
    0xc010_284e_7859_9581,
    0xc017_fe92_f591_f40d,
    0xc014_086a_57f0_b6d9,
    0xc01b_ffcb_f76b_86f0,
    0xc018_016b_2589_7c8d,
    0xc01f_fff9_7f81_59cf,
    0xc01c_0033_fded_fe1f,
    0xc021_ffff_a388_4bd0,
    0xc020_0003_4028_b3f9,
    0xc023_ffff_f6c0_d7c0,
    0xc022_0000_5c77_68fb,
    0xc025_ffff_ff28_cdd4,
    0xc024_0000_093f_2777,
    0xc027_ffff_ffee_1127,
    0xc026_0000_00d7_322a,
    0xc029_ffff_fffe_9edc,
    0xc028_0000_0011_eed9,
    0xc02b_ffff_ffff_e6c7,
    0xc02a_0000_0001_6124,
    0xc02d_ffff_ffff_fe52,
    0xc02c_0000_0000_1939,
    0xc02f_ffff_ffff_ffe5,
    0xc02e_0000_0000_01ae,
    0xc030_ffff_ffff_ffff,
    0xc030_0000_0000_000d,
];

/// Thresholds and regime edges of `gamma.rs` and `gamma_reflection.rs`.
const EULERIAN_EDGES: [u64; 13] = [
    0x4065_73fa_e561_f648, // OVERFLOW
    0x7f57_54d9_278b_51a8, // LOG_OVERFLOW
    0x4041_8522_0000_0000, // OVERFLOW32
    0x4788_95f1_c000_0000, // LOG_OVERFLOW32
    0x4065_2000_0000_0000, // 169
    0x4020_0000_0000_0000, // 8
    0x3fe0_0000_0000_0000, // 1/2
    0x7830_0000_0000_0000, // 2^900
    0x0020_0000_0000_0000, // 2^-1021
    0x4064_8000_0000_0000, // 164
    0x4032_0000_0000_0000, // 18
    0x4006_8000_0000_0000, // 2.8125
    0x4003_0000_0000_0000, // 2.375
];

/// The binary64 values nearest the positive zero of $\psi$ and its zeros in
/// $(-n - 1, -n)$, then the zeros of $\psi''$ there, $0 \le n < 20$.
const POLYGAMMA_ZEROS: [u64; 41] = [
    0x3ff7_62d8_6356_be3f,
    0xbfe0_2172_b05e_e260,
    0xbff9_2d0c_bc28_9d4a,
    0xc004_e2c1_9f67_9e5a,
    0xc00d_1514_b041_b2a8,
    0xc012_9cea_5c1c_cbd0,
    0xc016_ab2c_a18e_6ce3,
    0xc01a_b6b3_4398_a4ff,
    0xc01e_c04b_952a_5368,
    0xc021_643b_3352_a3f5,
    0xc023_67c4_b1f6_35e4,
    0xc025_6ae0_1443_4848,
    0xc027_6da2_d93d_f103,
    0xc029_701c_f864_ba95,
    0xc02b_725a_9912_0b77,
    0xc02d_7465_2d34_1c14,
    0xc02f_7644_2d8c_e088,
    0xc030_bbfe_cd60_fcd2,
    0xc031_bccb_2c0d_b753,
    0xc032_bd89_365e_9bbc,
    0xc033_be3a_99ba_082f,
    0xbfdf_b9ce_3f1d_2f24,
    0xbff7_fb07_3b6f_7e21,
    0xc003_fedc_b375_01a9,
    0xc00b_ff5a_5098_451e,
    0xc011_ffca_b2d8_84e6,
    0xc015_ffda_e05f_0df8,
    0xc019_ffe4_ad42_7379,
    0xc01d_ffeb_0e66_1743,
    0xc020_fff7_b822_2e5b,
    0xc022_fff9_49ea_e211,
    0xc024_fffa_737d_54c5,
    0xc026_fffb_55fc_cc8f,
    0xc028_fffc_065b_a917,
    0xc02a_fffc_925d_c5ce,
    0xc02c_fffd_035b_e1b2,
    0xc02e_fffd_5fdc_c8f5,
    0xc030_7ffe_d645_dc55,
    0xc031_7ffe_f668_fd57,
    0xc032_7fff_119c_ccd5,
    0xc033_7fff_28d7_40f9,
];

/// Thresholds and regime edges of `polygamma.rs`.
const POLYGAMMA_EDGES: [u64; 16] = [
    0x3fe0_0000_0000_0000, // 1/2
    0x4030_0000_0000_0000, // 16
    0xbfd0_0000_0000_0000, // -1/4
    0x3ff4_0000_0000_0000, // 1.25, the least 1 - x of the reflection
    0x0020_0000_0000_0000, // 2^-1021
    0x21b0_0000_0000_0000, // 2^-484
    0x2bc0_0000_0000_0000, // 2^-323
    0x2aa0_0000_0000_0000, // 2^-341
    0x1ff0_0000_0000_0000, // 2^-512
    0x7c80_0000_0000_0000, // 2^969
    0x5e30_0000_0000_0000, // 2^484
    0x5ff0_0000_0000_0000, // 2^512
    0x6190_0000_0000_0000, // 2^538
    0xc320_0000_0000_0000, // -2^51
    0xc330_0000_0000_0000, // -2^52
    0xc160_0000_0000_0000, // -2^23
];

/// Hard operand generators of the Eulerian family.
#[derive(Clone, Copy, Debug)]
pub struct EulerianHard;

impl EulerianHard {
    /// Operands of the gamma function and `lgamma`.
    pub fn eulerian(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let reach: i64 = if rng.next() & 1 == 0 { 4 } else { 4 << 29 };
        let sign = if rng.next() & 1 == 0 { 1.0_f64 } else { -1.0 };
        let value = match rng.next() % 8 {
            0 => {
                let zero = f64::from_bits(rng.pick(&EULERIAN_ZEROS));
                rng.neighbour(zero, reach)
            }
            1 => {
                let edge = f64::from_bits(rng.pick(&EULERIAN_EDGES));
                sign * rng.neighbour(edge, reach)
            }
            2 => {
                let pole = -f64::from(rng.between(1, 41));
                rng.neighbour(pole, reach)
            }
            3 => {
                let zero = f64::from(rng.between(1, 3));
                rng.neighbour(zero, reach)
            }
            4 => sign * rng.power_in(-1074, -1000).abs(),
            5 => -rng.unit() * 18.0,
            6 => rng.unit() * 8.0,
            _ => draw(rng),
        };
        [value, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operands of the polygamma functions.
    pub fn polygamma(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let reach: i64 = if rng.next() & 1 == 0 { 4 } else { 4 << 29 };
        let sign = if rng.next() & 1 == 0 { 1.0_f64 } else { -1.0 };
        let value = match rng.next() % 10 {
            0 => {
                let zero = f64::from_bits(rng.pick(&POLYGAMMA_ZEROS));
                rng.neighbour(zero, reach)
            }
            1 => {
                let edge = f64::from_bits(rng.pick(&POLYGAMMA_EDGES));
                sign * rng.neighbour(edge, reach)
            }
            2 => {
                let pole = -f64::from(rng.between(0, 1 << 20));
                let half = if rng.next() & 1 == 0 { 0.0 } else { -0.5 };
                rng.neighbour(pole + half, reach)
            }
            3 => {
                let n = f64::from(rng.between(2, 1 << 30));
                let offset = (PI / n.ln()).atan() / PI;
                rng.neighbour(offset - n, reach << 8)
            }
            4 => sign * rng.power_in(-1074, -300).abs(),
            5 => rng.power_in(400, 1024).abs(),
            6 => -rng.unit() * 40.0,
            7 => rng.unit() * 16.0,
            8 => -rng.power_in(5, 52).abs(),
            _ => draw(rng),
        };
        [value, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Complex operands of the gamma / polygamma family.
    pub fn complex_eulerian(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        const IMAG_EDGES: [f64; 5] = [
            f64::from_bits(0x26f0_0000_0000_0000),
            12.0,
            64.0,
            100.0,
            f64::from_bits(0x58f0_0000_0000_0000),
        ];
        const REAL_EDGES: [f64; 7] = [
            0.5,
            8.0,
            10.0,
            64.0,
            128.0,
            -64.0,
            -f64::from_bits(0x4320_0000_0000_0000),
        ];
        let sign = if rng.next() & 1 == 0 { 1.0_f64 } else { -1.0 };
        let small = |generator: &mut Rng| generator.power_in(-1074, -1).abs();
        let (re, im) = match rng.next() % 9 {
            0 => {
                let pole = -f64::from(rng.between(0, 200));
                (sign.mul_add(small(rng), pole), small(rng))
            }
            1 => {
                let edge = rng.pick(&IMAG_EDGES);
                (draw(rng) * 8.0, rng.neighbour(edge, 4))
            }
            2 => {
                let edge = rng.pick(&REAL_EDGES);
                (rng.neighbour(edge, 4), rng.unit() * 20.0)
            }
            3 => (sign * small(rng), small(rng)),
            4 => {
                let exponent = rng.between(6, 1023);
                let across = rng.between(-20, exponent);
                (
                    sign * rng.power(exponent).abs() * rng.unit(),
                    rng.power(across).abs(),
                )
            }
            5 => (sign * rng.unit() * 200.0, rng.unit() * 200.0),
            6 => (rng.unit().mul_add(10.0, -5.0), rng.unit() * 10.0),
            7 => (-rng.unit() * 1000.0, rng.power_in(-60, 2).abs()),
            _ => (draw(rng), draw(rng)),
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operands `(x, order)` of general-order real `polygamma`.
    pub fn higher_polygamma(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let [x, ..] = Self::polygamma(rng, draw);
        let order = draw_polygamma_order(rng);
        [x, order, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operands `(z, order)` of general-order complex `polygamma`.
    pub fn complex_higher_polygamma(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        if rng.next().is_multiple_of(48) {
            let order = f64::from(rng.between(16_384, 40_000));
            let (height, minimum_left) = if rng.next() & 1 == 0 {
                let height = rng.unit().mul_add(0.10, 0.02) * order;
                (height, height)
            } else {
                let height = rng.unit().mul_add(0.35, 0.1) * order.sqrt();
                (height, 2.0 * height)
            };
            let left = rng.unit().mul_add(0.30 * order, minimum_left);
            let x = match rng.next() % 3 {
                0 => -left.ceil(),
                1 => -left.ceil() - 0.5,
                _ => -left,
            };
            let y = if rng.next() & 1 == 0 { height } else { -height };
            return [x, y, order, 0.0, 0.0, 0.0];
        }
        if rng.next().is_multiple_of(16) {
            let (integer_order, height) = if rng.next() & 1 == 0 {
                (rng.between(16_384, 19_000), rng.unit().mul_add(0.19, 0.126))
            } else {
                (rng.between(32_768, 40_000), rng.unit().mul_add(0.125, 0.19))
            };
            let order = f64::from(integer_order);
            let y = height * order;
            let x = match rng.next() % 3 {
                0 => 0.5,
                1 => -rng.unit() * 0.125 * order,
                _ => rng.unit().mul_add(0.125 * order, 0.5),
            };
            let sign = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
            return [x, sign * y, order, 0.0, 0.0, 0.0];
        }
        if rng.next().is_multiple_of(64) {
            let order = f64::from(rng.between(16_384, 80_000));
            let height = rng.unit().mul_add(0.115, 0.01) * order;
            let left = rng.unit().mul_add(0.85, 0.005) * height;
            let x = match rng.next() % 4 {
                0 => -left.ceil() - 0.25,
                1 => -left.ceil() - 0.5,
                2 => -left.ceil(),
                _ => -left,
            };
            let y = if rng.next() & 1 == 0 { height } else { -height };
            return [x, y, order, 0.0, 0.0, 0.0];
        }
        let order = draw_polygamma_order(rng);
        let sign = if rng.next() & 1 == 0 { 1.0_f64 } else { -1.0 };
        let (re, im) = match rng.next() % 6 {
            0 => {
                let m = -f64::from(rng.between(0, 30));
                let half = if rng.next() & 1 == 0 { 0.0 } else { -0.5 };
                (m + half, sign * rng.power_in(-1074, 5).abs())
            }
            1 => {
                let thresh = 0.125_f64.mul_add(order.abs().min(1.0e6), 9.0);
                (
                    rng.unit().mul_add(20.0, -15.0),
                    sign * rng.neighbour(thresh, 8),
                )
            }
            2 => {
                let height = 0.125_f64.mul_add(order.abs().min(1.0e6), 9.0);
                (0.5, sign * rng.unit().mul_add(128.0, height))
            }
            _ => {
                let [a, b, ..] = Self::complex_eulerian(rng, draw);
                (a, b)
            }
        };
        [re, im, order, draw(rng), 0.0, 0.0]
    }
}

/// Hard discrete / near-integer orders across fast, wide, bridged, and
/// asymptotic regimes.
fn draw_polygamma_order(rng: &mut Rng) -> f64 {
    const CLIFFS: [f64; 16] = [
        0.0, 1.0, 2.0, 3.0, 12.0, 35.0, 36.0, 155.0, 156.0, 320.0, 321.0, 1024.0, 14_999.0,
        15_000.0, 16_383.0, 16_384.0,
    ];
    match rng.next() % 6 {
        0 => rng.pick(&CLIFFS),
        1 => f64::from(rng.between(3, 36)),
        2 => f64::from(rng.between(36, 325)),
        3 => f64::from(rng.between(325, 16_384)),
        4 => {
            let base = f64::from(rng.between(0, 40));
            (rng.unit() - 0.5).mul_add(0.99, base)
        }
        _ => rng.power_in(14, 62).abs().round(),
    }
}
