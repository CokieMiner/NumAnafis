//! The constants of the argument reduction of the circular kernels
//! (`circular/reduction.rs`), certified by `circular/reduction.py`.

use super::Tables;

impl Tables {
    /// $\operatorname{RN}(64/\pi)$.
    pub const REDUCTION_GRID: f64 = f64::from_bits(0x4034_5f30_6dc9_c883);

    /// $\pi/64$ rounded to 30 bits, then the remainder in two binary64 parts.
    pub const REDUCTION_STEP: [f64; 3] = [
        f64::from_bits(0x3fa9_21fb_5480_0000),
        f64::from_bits(0xbdbd_e973_dcb3_b39a),
        f64::from_bits(0x3a44_5c06_e0e6_8948),
    ];

    /// $\pi/64$ in parts of 30, 30, 30, and 53 bits for portable `Dekker`
    /// reduction without Veltkamp splitting.
    pub const REDUCTION_STEP_PORTABLE: [f64; 4] = [
        f64::from_bits(0x3fa9_21fb_5480_0000),
        f64::from_bits(0xbdbd_e973_dc80_0000),
        f64::from_bits(0xbbc9_d9cc_eb80_0000),
        f64::from_bits(0xb9d1_fc8f_8cbb_5bf7),
    ];

    /// $\pi/64$ in parts of 30, 30, and 53 bits.
    pub const REDUCTION_STEP32: [f64; 3] = [
        f64::from_bits(0x3fa9_21fb_5480_0000),
        f64::from_bits(0xbdbd_e973_dc80_0000),
        f64::from_bits(0xbbc9_d9cc_eba3_f91f),
    ];

    /// $\pi/64$ as a double word.
    pub const REDUCTION_SPACING: [f64; 2] = [
        f64::from_bits(0x3fa9_21fb_5444_2d18),
        f64::from_bits(0x3c41_a626_3314_5c07),
    ];

    /// $64\ln 2/\pi$ and $64\ln 10/\pi$ in three binary64 parts, each the nearest
    /// value of the remainder.
    pub const REDUCTION_GRIDS: [[f64; 3]; 2] = [
        [
            f64::from_bits(0x402c_3dc9_8f7e_969c),
            f64::from_bits(0xbcc1_349f_7a7d_1aa0),
            f64::from_bits(0xb940_c227_1ec4_132e),
        ],
        [
            f64::from_bits(0x4047_7435_5b68_5cb4),
            f64::from_bits(0x3cd9_72f8_9d7e_49e4),
            f64::from_bits(0x397b_1857_645d_fc43),
        ],
    ];

    /// The bits of $1/\pi$, $\ln 2/\pi$, and $\ln 10/\pi$ (rows by the base index
    /// of `exp.rs`): word $w \ge 1$ holds bits $64w - 63$ to $64w$ after the
    /// binary point, and word 0 the zero integer part.
    pub const REDUCTION_TURNS: &[[u64; 20]; 3] = {
        static WORDS: [[u64; 20]; 3] = [
            [
                0x0000_0000_0000_0000,
                0x517c_c1b7_2722_0a94,
                0xfe13_abe8_fa9a_6ee0,
                0x6db1_4acc_9e21_c820,
                0xff28_b1d5_ef5d_e2b0,
                0xdb92_371d_2126_e970,
                0x0324_9775_04e8_c90e,
                0x7f0e_f58e_5894_d39f,
                0x7441_1afa_975d_a242,
                0x74ce_3813_5a2f_bf20,
                0x9cc8_eb1c_c1a9_9cfa,
                0x4e42_2fc5_defc_941d,
                0x8ffc_4bff_ef02_cc07,
                0xf797_88c5_ad05_368f,
                0xb69b_3f67_93e5_84db,
                0xa7a3_1fb3_4f2f_f516,
                0xba93_dd63_f5f2_f8bd,
                0x9e83_9cfb_c529_4975,
                0x35fd_afd8_8fc6_ae84,
                0x2b01_9823_7e3d_b5d5,
            ],
            [
                0x0000_0000_0000_0000,
                0x387b_931e_fd2d_3776,
                0x5b04_2c17_2aff_79ee,
                0xc709_df66_8ea4_ae1b,
                0x0eb9_009d_754f_c7e5,
                0x3b74_337e_4da4_5f24,
                0x0afa_e5b7_ec5f_7108,
                0x81ca_6d98_106b_75a9,
                0x187f_d4d7_4865_e39a,
                0xa89a_c676_b3e0_6d9e,
                0x2486_8ade_ec8d_14fa,
                0xb412_0157_af47_ce11,
                0xdff8_ae5e_38f8_2ff6,
                0xff05_d831_1546_47b3,
                0xb984_e22d_3a81_1415,
                0x7568_6121_ae2a_93dd,
                0xbacf_9a2f_1683_1474,
                0x58d2_b1d1_29f3_148c,
                0x752f_fed5_f560_6a3c,
                0xe7f6_d8db_7e3c_5a1c,
            ],
            [
                0x0000_0000_0000_0000,
                0xbba1_aadb_42e5_a197,
                0x2f89_d7e4_9e46_c615,
                0xd917_7f10_cde1_568e,
                0x15e7_e671_fdb2_1928,
                0xc1b9_a4f9_96a1_526b,
                0x3876_78d3_fcff_9b23,
                0x0f0a_b1db_14ba_ffc3,
                0x9ab6_1097_29e9_b0ff,
                0x4403_ab81_4824_1578,
                0x9e74_8931_1ea9_826b,
                0xc2f4_5d67_3519_768b,
                0xff2b_9a0f_53c3_30cc,
                0xd3cf_26e2_dccc_c225,
                0x7885_9f7c_f6c3_9f9c,
                0xaa8a_e61e_62ea_f4d2,
                0x2926_949f_dfab_5f54,
                0x75be_b269_65a9_c436,
                0x13ea_83b0_c869_d8e3,
                0xb82c_064b_1fee_c0ce,
            ],
        ];
        &WORDS
    };
}
