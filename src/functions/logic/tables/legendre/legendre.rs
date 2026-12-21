//! Certified 256-bit constants of the real associated Legendre kernel
//! (`legendre.md`, `legendre_cold.md`), generated and certified by
//! `legendre/legendre.py`.

use super::Tables;

impl Tables {
    /// Normalized 256-bit significand words of $\gamma$ (`exp = -1`).
    pub const LEGENDRE_EULER_GAMMA_QUAD: [u64; 4] = [
        0x93c4_67e3_7db0_c7a4,
        0xd1be_3f81_0152_cb56,
        0xa1ce_cc3a_f65c_c019,
        0x0c03_df34_709a_ffbd,
    ];

    /// Normalized 256-bit significand words of $\ln\sqrt{2\pi}$ (`exp = -1`).
    pub const LEGENDRE_LOG_ROOT_TWO_PI_QUAD: [u64; 4] = [
        0xeb3f_8e43_25f5_a534,
        0x94bc_9001_4419_2023,
        0xcfb0_8f8d_1345_8b4d,
        0xdec6_a313_3daa_155d,
    ];
}
