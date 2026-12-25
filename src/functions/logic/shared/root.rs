//! Square root and reciprocal square root.
//!
//! `sqrt` is correctly rounded. With `std` it is the IEEE operation. Without
//! `std`, targets with a root instruction in `core::arch` (x86 SSE2, `AArch64`
//! NEON, wasm32 SIMD128) use it; elsewhere, and in the unit tests of that
//! build, binary64 refines a tabulated reciprocal root by Goldschmidt's
//! iteration in 64-bit fixed point and rounds by an exact remainder, and
//! binary32 rounds that binary64 root. `rsqrt` is $\sqrt{1/x}$ in the same
//! format, with exact power-of-two scaling where $1/x$ would leave the normal
//! range. The proofs are in `root.md`.

#![cfg_attr(
    all(
        not(any(feature = "std", test)),
        any(
            target_feature = "sse2",
            all(target_arch = "aarch64", target_feature = "neon")
        )
    ),
    expect(
        unsafe_code,
        reason = "A function with a target feature is unsafe to call outside a function that names it"
    )
)]

#[cfg(all(
    not(any(feature = "std", test)),
    target_arch = "aarch64",
    target_feature = "neon"
))]
use core::arch::aarch64::{
    vdup_n_f32, vdup_n_f64, vget_lane_f32, vget_lane_f64, vsqrt_f32, vsqrt_f64,
};
#[cfg(all(
    not(any(feature = "std", test)),
    target_arch = "wasm32",
    target_feature = "simd128"
))]
use core::arch::wasm32::{
    f32x4_extract_lane, f32x4_splat, f32x4_sqrt, f64x2_extract_lane, f64x2_splat, f64x2_sqrt,
};
#[cfg(all(
    not(any(feature = "std", test)),
    target_arch = "x86",
    target_feature = "sse2"
))]
use core::arch::x86::{
    _mm_cvtsd_f64, _mm_cvtss_f32, _mm_set_sd, _mm_set_ss, _mm_sqrt_sd, _mm_sqrt_ss,
};
#[cfg(all(
    not(any(feature = "std", test)),
    target_arch = "x86_64",
    target_feature = "sse2"
))]
use core::arch::x86_64::{
    _mm_cvtsd_f64, _mm_cvtss_f32, _mm_set_sd, _mm_set_ss, _mm_sqrt_sd, _mm_sqrt_ss,
};

#[cfg(all(
    not(feature = "std"),
    any(
        test,
        not(any(
            target_feature = "sse2",
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    )
))]
use super::Tables;

/// Square root and its reciprocal in one native format.
pub trait Root: Sized {
    /// Correctly rounded $\sqrt{x}$; NaN below zero, and $-0$ for $-0$.
    fn sqrt(self) -> Self;

    /// $1/\sqrt{x}$ within 1 ULP; $\pm\infty$ for $\pm 0$.
    fn rsqrt(self) -> Self;
}

/// `rsqrt` for one format: $\sqrt{1/x}$ where $x$ and $1/x$ are normal,
/// otherwise the same on $x 2^{\mp 2k}$, scaled back by $2^{\mp k}$.
///
/// The arguments are the words of the least and greatest normal-range inputs
/// $2^{e_{\min}}$ and $2^{-e_{\min}}$, then the words of $2^{2k}$,
/// $2^k$, $2^{-2k}$, and $2^{-k}$.
macro_rules! rsqrt {
    ($float:ty, $least:literal, $greatest:literal, $lift:literal, $raise:literal, $drop:literal, $lower:literal) => {
        #[inline]
        fn rsqrt(self) -> Self {
            #[cold]
            #[inline(never)]
            fn extreme(value: $float) -> $float {
                if value.is_nan() || value < 0.0 {
                    return <$float>::NAN;
                }
                if value == 0.0 || value.is_infinite() {
                    return 1.0 / Root::sqrt(value);
                }
                let (scale, unscale) = if value < 1.0 {
                    (<$float>::from_bits($lift), <$float>::from_bits($raise))
                } else {
                    (<$float>::from_bits($drop), <$float>::from_bits($lower))
                };
                Root::sqrt(1.0 / (value * scale)) * unscale
            }
            if self.to_bits().wrapping_sub($least) <= $greatest - $least {
                Root::sqrt(1.0 / self)
            } else {
                extreme(self)
            }
        }
    };
}

impl Root for f32 {
    /// The integer kernel takes the binary64 root and rounds it to binary32.
    #[cfg_attr(
        all(
            not(feature = "std"),
            any(
                test,
                not(any(
                    target_feature = "sse2",
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                ))
            )
        ),
        expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Narrowing rounds the binary64 root to nearest binary32"
        )
    )]
    #[inline]
    fn sqrt(self) -> Self {
        #[cfg(feature = "std")]
        {
            Self::sqrt(self)
        }
        #[cfg(all(not(feature = "std"), not(test), target_feature = "sse2"))]
        {
            // SAFETY: the build enables SSE2, which implies the SSE these
            // intrinsics require.
            unsafe { _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(self))) }
        }
        #[cfg(all(
            not(feature = "std"),
            not(test),
            target_arch = "aarch64",
            target_feature = "neon"
        ))]
        {
            // SAFETY: the build enables NEON, the feature these intrinsics
            // require.
            unsafe { vget_lane_f32::<0>(vsqrt_f32(vdup_n_f32(self))) }
        }
        #[cfg(all(
            not(feature = "std"),
            not(test),
            target_arch = "wasm32",
            target_feature = "simd128"
        ))]
        {
            f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(self)))
        }
        #[cfg(not(any(
            feature = "std",
            all(
                not(test),
                any(
                    target_feature = "sse2",
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            )
        )))]
        {
            Root::sqrt(f64::from(self)) as Self
        }
    }

    // [2^-126, 2^126]; k = 24.
    rsqrt!(
        f32,
        0x0080_0000,
        0x7e80_0000,
        0x5780_0000,
        0x4b80_0000,
        0x2780_0000,
        0x3380_0000
    );
}

impl Root for f64 {
    #[inline]
    fn sqrt(self) -> Self {
        #[cfg(feature = "std")]
        {
            Self::sqrt(self)
        }
        #[cfg(all(not(feature = "std"), not(test), target_feature = "sse2"))]
        {
            // SAFETY: the build enables SSE2, the feature these intrinsics
            // require.
            unsafe { _mm_cvtsd_f64(_mm_sqrt_sd(_mm_set_sd(self), _mm_set_sd(self))) }
        }
        #[cfg(all(
            not(feature = "std"),
            not(test),
            target_arch = "aarch64",
            target_feature = "neon"
        ))]
        {
            // SAFETY: the build enables NEON, the feature these intrinsics
            // require.
            unsafe { vget_lane_f64::<0>(vsqrt_f64(vdup_n_f64(self))) }
        }
        #[cfg(all(
            not(feature = "std"),
            not(test),
            target_arch = "wasm32",
            target_feature = "simd128"
        ))]
        {
            f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(self)))
        }
        #[cfg(not(any(
            feature = "std",
            all(
                not(test),
                any(
                    target_feature = "sse2",
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            )
        )))]
        {
            let bits = self.to_bits();
            // A subnormal input is lifted by 2^54; its root is lowered by 2^27.
            let (word, lift) = if (bits >> 52).wrapping_sub(1) < 0x7fe {
                (bits, 0)
            } else if bits.wrapping_sub(1) < 0x000f_ffff_ffff_ffff {
                (
                    (self * Self::from_bits(0x4350_0000_0000_0000)).to_bits(),
                    27,
                )
            } else {
                return if self < 0.0 { Self::NAN } else { self };
            };
            let field = word >> 52;
            // m in [1, 4) with 62 fraction bits; r = 1/sqrt(m) and s = sqrt(m)
            // approximated by Goldschmidt's iteration on high products.
            let m = ((word << 11) | 1 << 63) >> (field & 1);
            let index = usize::try_from((word >> 46) & 127).unwrap_or(0);
            let mut r = u64::from(
                Tables::ROOT_RECIPROCALS
                    .get(index)
                    .copied()
                    .unwrap_or_default(),
            ) << 48;
            let r2 = u64::from(
                Tables::ROOT_RECIPROCAL_SQUARES
                    .get(index)
                    .copied()
                    .unwrap_or_default(),
            ) << 32;
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "The upper 64 bits of a 64x64->128 product fit u64"
            )]
            let high_product = |a: u64, b: u64| ((u128::from(a) * u128::from(b)) >> 64) as u64;
            let mut s = high_product(m, r);
            let mut u = (3 << 62) - high_product(m, r2);
            (r, s) = (high_product(r, u) << 1, high_product(s, u) << 1);
            u = (3 << 62) - high_product(s, r);
            (r, s) = (high_product(r, u), high_product(s, u));
            u = (3 << 60) - high_product(s, r);
            // The floor of sqrt(N), N = m 2^104, or one less; N - estimate^2
            // is below 2^64, so its low word is exact.
            let estimate = (high_product(s, u) - 1) >> 6;
            let remainder = (m << 42).wrapping_sub(estimate.wrapping_mul(estimate));
            let rounded = estimate + u64::from(remainder > estimate);
            // The exponent field halves the unbiased exponent; the significand
            // carries its leading one into it.
            Self::from_bits(((u64::midpoint(field, 1023) - 1 - lift) << 52) + rounded)
        }
    }

    // [2^-1022, 2^1022]; k = 54.
    rsqrt!(
        f64,
        0x0010_0000_0000_0000,
        0x7fd0_0000_0000_0000,
        0x46b0_0000_0000_0000,
        0x4350_0000_0000_0000,
        0x3930_0000_0000_0000,
        0x3c90_0000_0000_0000
    );
}
