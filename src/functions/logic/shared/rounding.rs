//! Rounding to integral values: `floor`, `ceil`, `round`, `trunc`, `fract`.
//!
//! Every result is exact. Where the target rounds to an integer in one
//! instruction (SSE4.1 `roundsd`, `AArch64` `frint*`, `WebAssembly`), these are
//! the IEEE 754 roundToIntegral operations of `std`. Without `std`, and on x86
//! without SSE4.1, where `std` calls the platform `floor`, the kernel clears
//! the fraction bits of the word and corrects by one: an inline integer kernel
//! that runs in about half the time of that call. The proof is in
//! `rounding.md`.

/// Exact rounding of a native float to an integral value.
pub trait Rounding: Sized {
    /// Greatest integral value not above `self`.
    fn floor(self) -> Self;

    /// Least integral value not below `self`.
    fn ceil(self) -> Self;

    /// Nearest integral value, with halfway cases away from zero.
    fn round(self) -> Self;

    /// Integral part, rounding toward zero.
    fn trunc(self) -> Self;

    /// `self - trunc(self)`; NaN for infinite values.
    fn fract(self) -> Self;
}

/// Bind `Rounding` to the IEEE operations of `std`.
#[cfg(all(
    feature = "std",
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "sse4.1")
    ))
))]
macro_rules! impl_rounding {
    ($float:ty, $bits:ty, $fraction:literal, $bias:literal) => {
        impl Rounding for $float {
            #[inline]
            fn floor(self) -> Self {
                <$float>::floor(self)
            }

            #[inline]
            fn ceil(self) -> Self {
                <$float>::ceil(self)
            }

            #[inline]
            fn round(self) -> Self {
                <$float>::round(self)
            }

            #[inline]
            fn trunc(self) -> Self {
                <$float>::trunc(self)
            }

            #[inline]
            fn fract(self) -> Self {
                self - <$float>::trunc(self)
            }
        }
    };
}

/// Bind `Rounding` to the integer kernel of one binary format.
///
/// The arguments are the float, its bit word, the number of fraction bits, and
/// the exponent bias.
#[cfg(not(all(
    feature = "std",
    not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "sse4.1")
    ))
)))]
macro_rules! impl_rounding {
    ($float:ty, $bits:ty, $fraction:literal, $bias:literal) => {
        impl Rounding for $float {
            #[inline]
            fn floor(self) -> Self {
                let truncated = Rounding::trunc(self);
                if truncated > self {
                    truncated - 1.0
                } else {
                    truncated
                }
            }

            #[inline]
            fn ceil(self) -> Self {
                let truncated = Rounding::trunc(self);
                if truncated < self {
                    truncated + 1.0
                } else {
                    truncated
                }
            }

            #[inline]
            fn round(self) -> Self {
                let truncated = Rounding::trunc(self);
                let fraction = self - truncated;
                if fraction >= 0.5 {
                    truncated + 1.0
                } else if fraction <= -0.5 {
                    truncated - 1.0
                } else {
                    truncated
                }
            }

            #[inline]
            fn trunc(self) -> Self {
                let bits = self.to_bits();
                let exponent = ((bits << 1) >> ($fraction + 1)).cast_signed() - $bias;
                if exponent >= $fraction {
                    self
                } else if exponent < 0 {
                    <$float>::from_bits(bits & !(<$bits>::MAX >> 1))
                } else {
                    <$float>::from_bits(
                        bits & !((<$bits>::MAX >> (<$bits>::BITS - $fraction)) >> exponent),
                    )
                }
            }

            #[inline]
            fn fract(self) -> Self {
                self - Rounding::trunc(self)
            }
        }
    };
}

impl_rounding!(f32, u32, 23, 127);
impl_rounding!(f64, u64, 52, 1023);
