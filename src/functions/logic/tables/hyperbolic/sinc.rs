//! The Taylor coefficients of the complex cardinal sine kernels
//! (`hyperbolic/complex_sinc.rs`), certified by `hyperbolic/complex_sinc.py`.

use super::Tables;

impl Tables {
    /// $c_{1} = -1/6$, $c_{2} = 1/120$, and $c_{3} = -1/5040$ of
    /// $\sin z/z = \sum_{k} c_{k} z^{2k}$, $c_{k} = (-1)^k/(2k + 1)!$, as double
    /// words.
    pub const SINC_LEADING: [[f64; 2]; 3] = [
        [
            f64::from_bits(0xbfc5_5555_5555_5555),
            f64::from_bits(0xbc65_5555_5555_5555),
        ],
        [
            f64::from_bits(0x3f81_1111_1111_1111),
            f64::from_bits(0x3c01_1111_1111_1111),
        ],
        [
            f64::from_bits(0xbf2a_01a0_1a01_a01a),
            f64::from_bits(0xbb6a_01a0_1a01_a01a),
        ],
    ];

    /// The nearest binary64 values of $c_{4}, \dots, c_{10}$.
    pub const SINC_SERIES: [f64; 7] = [
        f64::from_bits(0x3ec7_1de3_a556_c734),
        f64::from_bits(0xbe5a_e645_67f5_44e4),
        f64::from_bits(0x3de6_1246_13a8_6d09),
        f64::from_bits(0xbd6a_e7f3_e733_b81f),
        f64::from_bits(0x3ce9_52c7_7030_ad4a),
        f64::from_bits(0xbc62_f49b_4681_4157),
        f64::from_bits(0x3bd7_1b8e_f6dc_f572),
    ];
}
