//! The reciprocal square roots of the integer binary64 square root
//! (`shared/root.rs`), certified by `shared/root.py`.

use super::Tables;

impl Tables {
    /// $\operatorname{RN}(2^{17}/(\sqrt{a} + \sqrt{b}))$ on the cell
    /// $[a, b)$ of $m \in [1, 4)$ with index $i$: $[2 + j/32, 2 + (j + 1)/32)$
    /// for $i = j < 64$, and $[1 + j/64, 1 + (j + 1)/64)$ for $i = 64 + j$.
    /// Each word is $r_{0} 2^{16}$, with $r_{0} \approx 1/\sqrt{m}$ balancing the
    /// relative error at both ends of the cell.
    pub const ROOT_RECIPROCALS: &[u16; 128] = {
        static WORDS: [u16; 128] = [
            0xb451, 0xb2f0, 0xb196, 0xb044, 0xaef9, 0xadb6, 0xac79, 0xab43, 0xaa14, 0xa8eb, 0xa7c8,
            0xa6aa, 0xa592, 0xa480, 0xa373, 0xa26b, 0xa168, 0xa06a, 0x9f70, 0x9e7b, 0x9d8a, 0x9c9d,
            0x9bb5, 0x9ad1, 0x99f0, 0x9913, 0x983a, 0x9765, 0x9693, 0x95c4, 0x94f8, 0x9430, 0x936b,
            0x92a9, 0x91ea, 0x912e, 0x9075, 0x8fbe, 0x8f0a, 0x8e59, 0x8daa, 0x8cfe, 0x8c54, 0x8bac,
            0x8b07, 0x8a64, 0x89c4, 0x8925, 0x8889, 0x87ee, 0x8756, 0x86c0, 0x862b, 0x8599, 0x8508,
            0x8479, 0x83ec, 0x8361, 0x82d8, 0x8250, 0x81c9, 0x8145, 0x80c2, 0x8040, 0xff02, 0xfd0e,
            0xfb25, 0xf947, 0xf773, 0xf5aa, 0xf3ea, 0xf234, 0xf087, 0xeee3, 0xed47, 0xebb3, 0xea27,
            0xe8a3, 0xe727, 0xe5b2, 0xe443, 0xe2dc, 0xe17a, 0xe020, 0xdecb, 0xdd7d, 0xdc34, 0xdaf1,
            0xd9b3, 0xd87b, 0xd748, 0xd61a, 0xd4f1, 0xd3cd, 0xd2ad, 0xd192, 0xd07b, 0xcf69, 0xce5b,
            0xcd51, 0xcc4a, 0xcb48, 0xca4a, 0xc94f, 0xc858, 0xc764, 0xc674, 0xc587, 0xc49d, 0xc3b7,
            0xc2d4, 0xc1f4, 0xc116, 0xc03c, 0xbf65, 0xbe90, 0xbdbe, 0xbcef, 0xbc23, 0xbb59, 0xba91,
            0xb9cc, 0xb90a, 0xb84a, 0xb78c, 0xb6d0, 0xb617, 0xb560,
        ];
        &WORDS
    };

    /// Exact squares $r_{0}^2 2^{32}$ of `ROOT_RECIPROCALS`, letting the first
    /// Goldschmidt product $d_{0} = H(m, r_{0}^2)$ run in parallel with
    /// $s_{0} = H(m, r_{0})$.
    pub const ROOT_RECIPROCAL_SQUARES: &[u32; 128] = {
        #[expect(
            clippy::indexing_slicing,
            reason = "Const loop bounds index strictly within the 128-entry tables"
        )]
        static SQUARES: [u32; 128] = {
            let mut out = [0_u32; 128];
            let mut index = 0;
            while index < 128 {
                let [lo, hi] = Tables::ROOT_RECIPROCALS[index].to_le_bytes();
                let word = u32::from_le_bytes([lo, hi, 0, 0]);
                out[index] = word * word;
                index += 1;
            }
            out
        };
        &SQUARES
    };
}
