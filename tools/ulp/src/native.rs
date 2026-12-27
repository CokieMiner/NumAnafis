//! The two native formats: encoding, exact conversion to MPFR, and the
//! parameters of the ULP measure.

use core::fmt::{Debug, LowerExp};

use rug::Float;

use super::Case;

/// Up to six scalar operand components (at most three real or three complex operands).
pub type Operands<T> = [T; 6];

/// Up to four scalar result components (one real, one real pair, one complex, or one complex pair).
pub type Components<T> = [T; 4];

/// One of the four measured numeric formats.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    /// Real binary32 (`f32`).
    F32,
    /// Real binary64 (`f64`).
    F64,
    /// Complex binary32 (`Complex<f32>`).
    C32,
    /// Complex binary64 (`Complex<f64>`).
    C64,
}

impl Format {
    /// All four formats in CLI display order.
    pub const ALL: [Self; 4] = [Self::F32, Self::F64, Self::C32, Self::C64];

    /// Name used by `--formats` and reports.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::C32 => "c32",
            Self::C64 => "c64",
        }
    }

    /// Parse a format name from `--formats`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "c32" => Ok(Self::C32),
            "c64" => Ok(Self::C64),
            _ => Err(format!("unknown format {name}")),
        }
    }
}

/// A native binary format whose values the tool samples and measures.
pub trait Native: Copy + Debug + Default + LowerExp + PartialEq + Send + Sync + 'static {
    /// Real and complex `Format` identifiers for this scalar type.
    const FORMATS: [Format; 2];
    /// Position of the format in the binary32 and binary64 pairs of a `Case`.
    const INDEX: usize;
    /// Significand bits $p$.
    const PRECISION: u32;
    /// Exponent of the least normal binade, $e_{\min}$.
    const MIN_EXPONENT: i32;
    /// Exponent of the greatest binade, $e_{\max}$.
    const MAX_EXPONENT: i32;
    /// Precision of the reference values, in bits.
    const REFERENCE: u32;
    /// Zeros, infinities, NaN, the extreme subnormal and normal values, and small integers.
    const SPECIAL: [Self; 20];

    /// The real or complex `Format` of this scalar type.
    fn format(complex: bool) -> Format {
        let [real, imaginary] = Self::FORMATS;
        if complex { imaginary } else { real }
    }

    /// The value with this encoding (the low bits of `word`).
    fn from_word(word: u64) -> Self;
    /// The encoding of the value.
    fn word(self) -> u64;
    /// `value` rounded to nearest.
    fn from_f64(value: f64) -> Self;
    /// The value in binary64 (exact).
    fn to_f64(self) -> f64;
    /// `value` rounded to nearest, with overflow to infinity and gradual underflow.
    fn round(value: &Float) -> Self;
    /// The exact value.
    fn exact(self) -> Float;
    /// The kernel of `case` in this format.
    fn evaluate(case: &Case, operands: &Operands<Self>) -> Components<Self>;

    /// The exponent of the ULP of `x`: $\max(e, e_{\min}) - p + 1$ for
    /// $2^e \le |x| < 2^{e+1}$, and the subnormal spacing for zero.
    fn unit(x: &Float) -> i32 {
        let binade = x.get_exp().map_or(Self::MIN_EXPONENT, |exponent| {
            (exponent - 1).clamp(Self::MIN_EXPONENT, Self::MAX_EXPONENT)
        });
        binade - Self::PRECISION.cast_signed() + 1
    }

    /// Whether the exact component lies below the normal range, including zero.
    fn is_subnormal_exact(x: &Float) -> bool {
        x.is_zero()
            || x.get_exp()
                .is_some_and(|exponent| exponent <= Self::MIN_EXPONENT)
    }
}

impl Native for f32 {
    const FORMATS: [Format; 2] = [Format::F32, Format::C32];
    const INDEX: usize = 0;
    const PRECISION: u32 = 24;
    const MIN_EXPONENT: i32 = -126;
    const MAX_EXPONENT: i32 = 127;
    const REFERENCE: u32 = 128;
    const SPECIAL: [Self; 20] = [
        0.0,
        -0.0,
        Self::INFINITY,
        Self::NEG_INFINITY,
        Self::NAN,
        1.0,
        -1.0,
        0.5,
        -2.0,
        3.0,
        Self::MAX,
        -Self::MAX,
        Self::MIN_POSITIVE,
        -Self::MIN_POSITIVE,
        Self::from_bits(1),
        Self::from_bits(0x8000_0001),
        Self::from_bits(0x007f_ffff),
        Self::from_bits(0x807f_ffff),
        Self::EPSILON,
        -Self::EPSILON,
    ];

    fn from_word(word: u64) -> Self {
        Self::from_bits(u32::try_from(word & 0xffff_ffff).unwrap_or_default())
    }

    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "binary64 to binary32 conversion rounds to nearest"
    )]
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn round(value: &Float) -> Self {
        value.to_f32()
    }

    fn exact(self) -> Float {
        Float::with_val(Self::PRECISION, self)
    }

    fn evaluate(case: &Case, operands: &Operands<Self>) -> Components<Self> {
        (case.binary32)(operands)
    }
}

impl Native for f64 {
    const FORMATS: [Format; 2] = [Format::F64, Format::C64];
    const INDEX: usize = 1;
    const PRECISION: u32 = 53;
    const MIN_EXPONENT: i32 = -1022;
    const MAX_EXPONENT: i32 = 1023;
    const REFERENCE: u32 = 256;
    const SPECIAL: [Self; 20] = [
        0.0,
        -0.0,
        Self::INFINITY,
        Self::NEG_INFINITY,
        Self::NAN,
        1.0,
        -1.0,
        0.5,
        -2.0,
        3.0,
        Self::MAX,
        -Self::MAX,
        Self::MIN_POSITIVE,
        -Self::MIN_POSITIVE,
        Self::from_bits(1),
        Self::from_bits(0x8000_0000_0000_0001),
        Self::from_bits(0x000f_ffff_ffff_ffff),
        Self::from_bits(0x800f_ffff_ffff_ffff),
        Self::EPSILON,
        -Self::EPSILON,
    ];

    fn from_word(word: u64) -> Self {
        Self::from_bits(word)
    }

    fn word(self) -> u64 {
        self.to_bits()
    }

    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn round(value: &Float) -> Self {
        value.to_f64()
    }

    fn exact(self) -> Float {
        Float::with_val(Self::PRECISION, self)
    }

    fn evaluate(case: &Case, operands: &Operands<Self>) -> Components<Self> {
        (case.binary64)(operands)
    }
}
