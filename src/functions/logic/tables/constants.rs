//! The namespace of the certified constants, and the constants shared by
//! kernels of several families: multiples of $\pi$ (`circular/arctangent.py`),
//! $2\pi$ in three words and $1/\pi$, $1/(2\pi)$
//! (`eulerian/polygamma_higher/polygamma_higher.py`), $\operatorname{RN}(1/3)$
//! (`algebraic/cbrt.py`), $\ln 2$ (`exponential/exp.py`), $\ln\pi$
//! (`eulerian/beta/beta.py`), $\ln\sqrt{2\pi}$ and $\ln(2\pi)$
//! (`eulerian/gamma/gamma.py`), $2/\sqrt\pi$ (`error/erf.py`), $\sqrt\pi$
//! (`orthogonal/hermite/hermite.py`), $\gamma$, 256-bit $\pi$, and 256-bit $\ln 2$
//! (`orthogonal/legendre/legendre.py`, `orthogonal/hermite/hermite.py`).

/// The certified constants of the kernels. A constant of one kernel carries
/// the name of the kernel as a prefix.
#[derive(Clone, Copy, Debug)]
pub struct Tables;

impl Tables {
    /// $\pi$ as a double word.
    pub const PI: [f64; 2] = [
        f64::from_bits(0x4009_21fb_5444_2d18),
        f64::from_bits(0x3ca1_a626_3314_5c07),
    ];

    /// $\pi/2$ as a double word.
    pub const HALF_PI: [f64; 2] = [
        f64::from_bits(0x3ff9_21fb_5444_2d18),
        f64::from_bits(0x3c91_a626_3314_5c07),
    ];

    /// $3\pi/4$ as a double word.
    pub const THREE_QUARTERS_PI: [f64; 2] = [
        f64::from_bits(0x4002_d97c_7f33_21d2),
        f64::from_bits(0x3c9a_7939_4c9e_8a0a),
    ];

    /// $2\pi$ as a three-word expansion.
    pub const TWO_PI_TRIPLE: [f64; 3] = [
        f64::from_bits(0x4019_21fb_5444_2d18),
        f64::from_bits(0x3cb1_a626_3314_5c07),
        f64::from_bits(0xb93f_1976_b7ed_8fbc),
    ];

    /// $1/\pi$ as a double word.
    pub const INV_PI: [f64; 2] = [
        f64::from_bits(0x3fd4_5f30_6dc9_c883),
        f64::from_bits(0xbc76_b01e_c541_7056),
    ];

    /// $1/(2\pi)$ as a double word.
    pub const INV_TWO_PI: [f64; 2] = [
        f64::from_bits(0x3fc4_5f30_6dc9_c883),
        f64::from_bits(0xbc66_b01e_c541_7056),
    ];

    /// $\operatorname{RN}(1/3)$.
    pub const THIRD: f64 = f64::from_bits(0x3fd5_5555_5555_5555);

    /// $\ln 2$ as a double word.
    pub const LN_2: [f64; 2] = [
        f64::from_bits(0x3fe6_2e42_fefa_39ef),
        f64::from_bits(0x3c7a_bc9e_3b39_803f),
    ];

    /// $\ln\pi$ as a double word.
    pub const LOG_PI: [f64; 2] = [
        f64::from_bits(0x3ff2_50d0_48e7_a1bd),
        f64::from_bits(0x3c67_abf2_ad8d_5088),
    ];

    /// $\ln\sqrt{2\pi}$ as a double word.
    pub const LOG_ROOT_TWO_PI: [f64; 2] = [
        f64::from_bits(0x3fed_67f1_c864_beb5),
        f64::from_bits(0xbc86_5b5a_1b7f_f5df),
    ];

    /// $\ln(2\pi)$ as a double word.
    pub const LOG_TWO_PI: [f64; 2] = [
        f64::from_bits(0x3ffd_67f1_c864_beb5),
        f64::from_bits(0xbc96_5b5a_1b7f_f5df),
    ];

    /// $2/\sqrt\pi$ as a double word.
    pub const TWO_OVER_ROOT_PI: [f64; 2] = [
        f64::from_bits(0x3ff2_0dd7_5042_9b6d),
        f64::from_bits(0x3c71_ae3a_914f_ed80),
    ];

    /// $\sqrt\pi$ as a double word.
    pub const SQRT_PI: [f64; 2] = [
        f64::from_bits(0x3ffc_5bf8_91b4_ef6b),
        f64::from_bits(0xbc96_18f1_3eb7_ca89),
    ];

    /// Euler–Mascheroni constant $\gamma$ as a double word.
    pub const EULER_GAMMA: [f64; 2] = [
        f64::from_bits(0x3fe2_788c_fc6f_b619),
        f64::from_bits(0xbc56_cb90_701f_bfab),
    ];

    /// Normalized 256-bit significand words of $\pi$ (`exp = 1`).
    pub const PI_QUAD: [u64; 4] = [
        0xc90f_daa2_2168_c234,
        0xc4c6_628b_80dc_1cd1,
        0x2902_4e08_8a67_cc74,
        0x020b_bea6_3b13_9b22,
    ];

    /// Normalized 256-bit significand words of $\ln 2$ (`exp = -1`).
    pub const LN_2_QUAD: [u64; 4] = [
        0xb172_17f7_d1cf_79ab,
        0xc9e3_b398_03f2_f6af,
        0x40f3_4326_7298_b62d,
        0x8a0d_175b_8baa_fa2b,
    ];

    /// Normalized 256-bit significand words of $\gamma$ (`exp = -1`).
    pub const EULER_GAMMA_QUAD: [u64; 4] = [
        0x93c4_67e3_7db0_c7a4,
        0xd1be_3f81_0152_cb56,
        0xa1ce_cc3a_f65c_c019,
        0x0c03_df34_709a_ffbd,
    ];

    /// Normalized 256-bit significand words of $\ln\sqrt{2\pi}$ (`exp = -1`).
    pub const LOG_ROOT_TWO_PI_QUAD: [u64; 4] = [
        0xeb3f_8e43_25f5_a534,
        0x94bc_9001_4419_2023,
        0xcfb0_8f8d_1345_8b4d,
        0xdec6_a313_3daa_155d,
    ];

    /// Reinterpret a 1D array of IEEE 754 bit patterns as `f64` at compile time.
    #[expect(
        clippy::indexing_slicing,
        reason = "Index i is strictly below N inside the const loop"
    )]
    pub const fn f64_1d<const N: usize>(words: [u64; N]) -> [f64; N] {
        let mut out = [0.0; N];
        let mut i = 0;
        while i < N {
            out[i] = f64::from_bits(words[i]);
            i += 1;
        }
        out
    }

    /// Reinterpret a 2D array of IEEE 754 bit patterns as `f64` at compile time.
    #[expect(
        clippy::indexing_slicing,
        reason = "Index r is strictly below R inside the const loop"
    )]
    pub const fn f64_2d<const R: usize, const C: usize>(words: [[u64; C]; R]) -> [[f64; C]; R] {
        let mut out = [[0.0; C]; R];
        let mut r = 0;
        while r < R {
            out[r] = Self::f64_1d(words[r]);
            r += 1;
        }
        out
    }

    /// Reinterpret a 3D array of IEEE 754 bit patterns as `f64` at compile time.
    #[expect(
        clippy::indexing_slicing,
        reason = "Index d is strictly below D inside the const loop"
    )]
    pub const fn f64_3d<const D: usize, const R: usize, const C: usize>(
        words: [[[u64; C]; R]; D],
    ) -> [[[f64; C]; R]; D] {
        let mut out = [[[0.0; C]; R]; D];
        let mut d = 0;
        while d < D {
            out[d] = Self::f64_2d(words[d]);
            d += 1;
        }
        out
    }
}
