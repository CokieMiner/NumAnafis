//! Fused multiply-add $\operatorname{RN}(xy + z)$, rounded once.
//!
//! With a compile-time fused instruction (`std`, or non-test `no_std` via
//! `core::arch` on x86/x86-64 `+fma`, `AArch64` NEON, RISC-V `f`/`d`,
//! `LoongArch` `f`/`d`, ARM `vfp4` (`+fp64` for binary64), `PowerPC64`, and s390x
//! hard-float), `Fused::mul_add` emits that instruction directly. On x86
//! builds with `std` and without compile-time `+fma`, `Fused::mul_add` checks
//! `is_x86_feature_detected!("fma")` once and dispatches to a single
//! `#[target_feature(enable = "fma")]` leaf (`mul_add_fma` / `mul_add_fma_f32`)
//! or to the Boldo–Melquiond software kernel — never to the platform `fma`.
//! Without `std` and without a compile-time fused instruction (and in `no_std`
//! unit tests), binary64 uses Dekker's exact product with Boldo–Melquiond
//! round-to-odd in the normal window and sums integer significands (`Scaled`)
//! elsewhere, while binary32 narrows an odd-rounded binary64 sum inline.
//! The proofs are in `fused.md`.

#![cfg_attr(
    any(hw_fma_runtime, all(hw_fma32, not(any(feature = "std", test)))),
    expect(
        unsafe_code,
        reason = "Calling target-feature FMA intrinsics or inline instructions requires unsafe blocks guarded by cfg or runtime CPU detection"
    )
)]

#[cfg(all(
    hw_fma32,
    not(any(feature = "std", test)),
    target_arch = "aarch64",
    target_feature = "neon"
))]
use core::arch::aarch64::{
    vdup_n_f32, vdup_n_f64, vfma_f32, vfma_f64, vget_lane_f32, vget_lane_f64,
};
#[cfg(all(hw_fma_asm, not(any(feature = "std", test))))]
use core::arch::asm;
#[cfg(all(hw_fma, not(any(feature = "std", test)), target_arch = "x86"))]
use core::arch::x86::{
    _mm_cvtsd_f64, _mm_cvtss_f32, _mm_fmadd_sd, _mm_fmadd_ss, _mm_set_sd, _mm_set_ss,
};
#[cfg(all(hw_fma, not(any(feature = "std", test)), target_arch = "x86_64"))]
use core::arch::x86_64::{
    _mm_cvtsd_f64, _mm_cvtss_f32, _mm_fmadd_sd, _mm_fmadd_ss, _mm_set_sd, _mm_set_ss,
};
#[cfg(hw_fma_runtime)]
use std::arch::is_x86_feature_detected;

#[cfg(not(all(hw_fma, any(feature = "std", not(test)))))]
use super::{Binary, Dekker, Multiplier, Scaled};

/// Correctly rounded fused multiply-add.
pub trait Fused: Sized {
    /// `self * multiplier + addend`, rounded once to nearest, ties to even.
    fn mul_add(self, multiplier: Self, addend: Self) -> Self;
}

#[cfg(all(hw_fma32, any(feature = "std", not(test))))]
impl Fused for f32 {
    #[expect(
        clippy::inline_always,
        reason = "Hardware fused multiply-add lowers to a single instruction"
    )]
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        #[cfg(feature = "std")]
        {
            Self::mul_add(self, multiplier, addend)
        }
        #[cfg(all(
            not(feature = "std"),
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ))]
        {
            // SAFETY: `target_feature = "fma"` implies SSE and FMA are enabled at compile time.
            unsafe {
                _mm_cvtss_f32(_mm_fmadd_ss(
                    _mm_set_ss(self),
                    _mm_set_ss(multiplier),
                    _mm_set_ss(addend),
                ))
            }
        }
        #[cfg(all(not(feature = "std"), target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                vget_lane_f32::<0>(vfma_f32(
                    vdup_n_f32(addend),
                    vdup_n_f32(self),
                    vdup_n_f32(multiplier),
                ))
            }
        }
        #[cfg(hw_fma_fmadd_s)]
        {
            let out: Self;
            // SAFETY: `target_feature = "f"` guarantees IEEE 754 `fmadd.s`.
            unsafe {
                asm!(
                    "fmadd.s {out}, {a}, {b}, {c}",
                    a = in(freg) self,
                    b = in(freg) multiplier,
                    c = in(freg) addend,
                    out = lateout(freg) out,
                    options(pure, nomem, nostack),
                );
            }
            out
        }
        #[cfg(all(not(feature = "std"), target_arch = "arm", target_feature = "vfp4"))]
        {
            let mut acc = addend;
            // SAFETY: `target_feature = "vfp4"` guarantees IEEE 754 `vfma.f32`.
            unsafe {
                asm!(
                    "vfma.f32 {c}, {a}, {b}",
                    a = in(sreg) self,
                    b = in(sreg) multiplier,
                    c = inout(sreg) acc,
                    options(pure, nomem, nostack),
                );
            }
            acc
        }
        #[cfg(all(not(feature = "std"), target_arch = "powerpc64"))]
        {
            let out: Self;
            // SAFETY: PowerISA 64-bit guarantees IEEE 754 `fmadds`.
            unsafe {
                asm!(
                    "fmadds {out}, {a}, {b}, {c}",
                    a = in(freg) self,
                    b = in(freg) multiplier,
                    c = in(freg) addend,
                    out = lateout(freg) out,
                    options(pure, nomem, nostack),
                );
            }
            out
        }
        #[cfg(all(
            not(feature = "std"),
            target_arch = "s390x",
            not(target_feature = "soft-float")
        ))]
        {
            let mut acc = addend;
            // SAFETY: z/Architecture hard-float guarantees IEEE 754 `maebr`.
            unsafe {
                asm!(
                    "maebr {c}, {a}, {b}",
                    a = in(freg) self,
                    b = in(freg) multiplier,
                    c = inout(freg) acc,
                    options(pure, nomem, nostack),
                );
            }
            acc
        }
    }
}

#[cfg(all(hw_fma, any(feature = "std", not(test))))]
impl Fused for f64 {
    #[expect(
        clippy::inline_always,
        reason = "Hardware fused multiply-add lowers to a single instruction"
    )]
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        #[cfg(feature = "std")]
        {
            Self::mul_add(self, multiplier, addend)
        }
        #[cfg(all(
            not(feature = "std"),
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "fma"
        ))]
        {
            // SAFETY: `target_feature = "fma"` implies SSE2 and FMA are enabled at compile time.
            unsafe {
                _mm_cvtsd_f64(_mm_fmadd_sd(
                    _mm_set_sd(self),
                    _mm_set_sd(multiplier),
                    _mm_set_sd(addend),
                ))
            }
        }
        #[cfg(all(not(feature = "std"), target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: `target_feature = "neon"` is enabled at compile time.
            unsafe {
                vget_lane_f64::<0>(vfma_f64(
                    vdup_n_f64(addend),
                    vdup_n_f64(self),
                    vdup_n_f64(multiplier),
                ))
            }
        }
        #[cfg(hw_fma_fmadd_d)]
        {
            let out: Self;
            // SAFETY: `target_feature = "d"` guarantees IEEE 754 `fmadd.d`.
            unsafe {
                asm!(
                    "fmadd.d {out}, {a}, {b}, {c}",
                    a = in(freg) self,
                    b = in(freg) multiplier,
                    c = in(freg) addend,
                    out = lateout(freg) out,
                    options(pure, nomem, nostack),
                );
            }
            out
        }
        #[cfg(all(
            not(feature = "std"),
            target_arch = "arm",
            target_feature = "vfp4",
            target_feature = "fp64"
        ))]
        {
            let mut acc = addend;
            // SAFETY: `vfp4` + `fp64` guarantees IEEE 754 `vfma.f64`.
            unsafe {
                asm!(
                    "vfma.f64 {c}, {a}, {b}",
                    a = in(dreg) self,
                    b = in(dreg) multiplier,
                    c = inout(dreg) acc,
                    options(pure, nomem, nostack),
                );
            }
            acc
        }
        #[cfg(all(not(feature = "std"), target_arch = "powerpc64"))]
        {
            let out: Self;
            // SAFETY: PowerISA 64-bit guarantees IEEE 754 `fmadd`.
            unsafe {
                asm!(
                    "fmadd {out}, {a}, {b}, {c}",
                    a = in(freg) self,
                    b = in(freg) multiplier,
                    c = in(freg) addend,
                    out = lateout(freg) out,
                    options(pure, nomem, nostack),
                );
            }
            out
        }
        #[cfg(all(
            not(feature = "std"),
            target_arch = "s390x",
            not(target_feature = "soft-float")
        ))]
        {
            let mut acc = addend;
            // SAFETY: z/Architecture hard-float guarantees IEEE 754 `madbr`.
            unsafe {
                asm!(
                    "madbr {c}, {a}, {b}",
                    a = in(freg) self,
                    b = in(freg) multiplier,
                    c = inout(freg) acc,
                    options(pure, nomem, nostack),
                );
            }
            acc
        }
    }
}

/// Runtime-dispatched hardware FMA on baseline x86 `std` builds; otherwise
/// the exact binary64 product of two binary32 values summed with round-to-odd.
#[cfg(not(all(hw_fma32, any(feature = "std", not(test)))))]
impl Fused for f32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the odd-rounded binary64 sum to nearest binary32"
    )]
    #[inline]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        #[cfg(hw_fma_runtime)]
        if is_x86_feature_detected!("fma") {
            // SAFETY: `mul_add_fma_f32` requires only `fma`, verified by the check above.
            return unsafe { mul_add_fma_f32(self, multiplier, addend) };
        }
        let product = f64::from(self) * f64::from(multiplier);
        // Knuth's TwoSum: `sum + error` is exactly `product + addend`.
        let (sum, error) = product.two_sum(f64::from(addend));
        let bits = sum.to_bits();
        let odd = if sum.is_finite() && error != 0.0 && bits & 1 == 0 {
            // The exact sum lies strictly between `sum` and its neighbour in
            // the direction of `error`; that neighbour has an odd significand.
            if (bits ^ error.to_bits()) >> 63 == 0 {
                f64::from_bits(bits + 1)
            } else {
                f64::from_bits(bits - 1)
            }
        } else {
            sum
        };
        odd as Self
    }
}

/// Runtime-dispatched hardware FMA on baseline x86 `std` builds; normal-range
/// fast path via Dekker's `two_product` and Boldo–Melquiond round-to-odd with
/// cold `Scaled` fallback elsewhere.
#[cfg(not(all(hw_fma, any(feature = "std", not(test)))))]
impl Fused for f64 {
    #[inline]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        #[cfg(hw_fma_runtime)]
        if is_x86_feature_detected!("fma") {
            // SAFETY: `mul_add_fma` requires only `fma`, verified by the check above.
            return unsafe { mul_add_fma(self, multiplier, addend) };
        }
        let mask = 0x7fff_ffff_ffff_ffff_u64;
        // |x|, |y| in [2^-450, 2^450) and |z| in [2^-900, 2^900):
        // Dekker's splitting and every intermediate TwoSum stay finite and normal.
        if (self.to_bits() & mask).wrapping_sub(0x23d0_0000_0000_0000) < 0x3840_0000_0000_0000
            && (multiplier.to_bits() & mask).wrapping_sub(0x23d0_0000_0000_0000)
                < 0x3840_0000_0000_0000
            && (addend.to_bits() & mask).wrapping_sub(0x07b0_0000_0000_0000) < 0x7080_0000_0000_0000
        {
            let (product, product_error) = Dekker::two_product(self, multiplier);
            let (sum, sum_error) = product.two_sum(addend);
            let (tail, tail_error) = sum_error.two_sum(product_error);
            let bits = tail.to_bits();
            let odd = if tail_error != 0.0 && bits & 1 == 0 {
                if (bits ^ tail_error.to_bits()) >> 63 == 0 {
                    Self::from_bits(bits + 1)
                } else {
                    Self::from_bits(bits - 1)
                }
            } else {
                tail
            };
            return sum + odd;
        }
        mul_add_extreme(self, multiplier, addend)
    }
}

/// Single `#[target_feature(enable = "fma")]` binary32 FMA leaf for x86 `std`
/// builds without compile-time `+fma`.
#[cfg(hw_fma_runtime)]
#[target_feature(enable = "fma")]
#[inline]
fn mul_add_fma_f32(x: f32, y: f32, z: f32) -> f32 {
    x.mul_add(y, z)
}

/// Single `#[target_feature(enable = "fma")]` binary64 FMA leaf for x86 `std`
/// builds without compile-time `+fma`: inlines on FMA callers and avoids
/// platform `fma` calls from standalone callers.
#[cfg(hw_fma_runtime)]
#[target_feature(enable = "fma")]
#[inline]
fn mul_add_fma(x: f64, y: f64, z: f64) -> f64 {
    x.mul_add(y, z)
}

/// Special values, zeros, and extreme exponents of portable binary64 `mul_add`.
#[cfg(not(all(hw_fma, any(feature = "std", not(test)))))]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Special-value and zero-factor paths preserve exact IEEE arithmetic"
    )
)]
#[cold]
#[inline(never)]
fn mul_add_extreme(x: f64, y: f64, z: f64) -> f64 {
    if !(x.is_finite() && y.is_finite()) || z.is_nan() {
        return x * y + z;
    }
    if z.is_infinite() {
        return z;
    }
    if x == 0.0 || y == 0.0 {
        return x * y + z;
    }
    if z == 0.0 {
        return x * y;
    }
    Scaled::product(x, y).add(Scaled::float(z)).round()
}
