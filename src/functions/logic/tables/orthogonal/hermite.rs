//! Certified constants of the real Hermite kernel (`hermite.md`,
//! `hermite_saddle.md`, `hermite_cold.md`), generated and certified by
//! `orthogonal/hermite/hermite.py`.

use super::Tables;

impl Tables {
    /// Normalized 256-bit significand words of $\sqrt{\pi}$ (`exp = 0`).
    pub const HERMITE_SQRT_PI_QUAD: [u64; 4] = [
        0xe2df_c48d_a77b_553c,
        0xe1d8_2906_aedc_9c1f,
        0xf1c9_0aa3_7b1d_9296,
        0xe508_05e9_f50a_3a37,
    ];

    /// $\operatorname{RN_{64}}(1/k!)$ for $k = 3, \dots, 8$ in
    /// $(e^s - 1 - s)/s^2 = 1/2 + s P(s)$ on $|s| \le 2^{-8}$.
    pub const HERMITE_EXPM1_SUB: [f64; 6] = Self::f64_1d([
        0x3fc5_5555_5555_5555,
        0x3fa5_5555_5555_5555,
        0x3f81_1111_1111_1111,
        0x3f56_c16c_16c1_6c17,
        0x3f2a_01a0_1a01_a01a,
        0x3efa_01a0_1a01_a01a,
    ]);
}
