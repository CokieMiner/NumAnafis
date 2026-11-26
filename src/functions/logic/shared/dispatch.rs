//! Kernels instantiated once per `Multiplier`, run with fused products where
//! the CPU executes them.
//!
//! `AArch64` always has FMA, and x86 builds with the `fma` target feature
//! compile it in: these call the `Fma` instantiation directly. Other x86 builds
//! with `std` test the CPU once (`is_x86_feature_detected!` caches the CPUID
//! result) and enter the `Fma` instantiation through a function compiled with
//! the `fma` feature, like glibc's ifunc selection, or the `Dekker` one through
//! a function kept out of line. Every other build uses `Dekker`. Kernel bodies
//! are `#[inline(always)]`, so the whole fast path is compiled inside that
//! function and its `mul_add` calls become instructions.

#![cfg_attr(
    all(
        feature = "std",
        any(target_arch = "x86", target_arch = "x86_64"),
        not(target_feature = "fma")
    ),
    expect(
        unsafe_code,
        reason = "Entering the FMA-enabled instantiation requires the runtime CPU check"
    )
)]

#[cfg(all(
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
use std::arch::is_x86_feature_detected;

#[cfg(not(any(
    all(
        feature = "std",
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "fma"
    ),
    all(feature = "std", target_arch = "aarch64")
)))]
use super::Dekker;
#[cfg(all(
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
use super::Fma;
use super::Multiplier;

/// A kernel with one instantiation per `Multiplier`.
///
/// The operands are separate arguments rather than one tuple: a pair of
/// floats travels in two registers, while a larger tuple is passed through
/// memory, where the FMA-enabled callee's wide load of it cannot be forwarded
/// from the caller's narrower stores.
pub trait Kernel: Sized {
    /// First operand.
    type First;
    /// Second operand, `()` for unary kernels.
    type Second;
    /// Third operand, `()` for unary and binary kernels.
    type Third;
    /// Result.
    type Output;

    /// The kernel for one way of forming products. Implementations are
    /// `#[inline(always)]`.
    fn run<M: Multiplier>(
        first: Self::First,
        second: Self::Second,
        third: Self::Third,
    ) -> Self::Output;

    /// Runs the `Fma` instantiation where the CPU executes fused
    /// multiply-adds, and the `Dekker` one otherwise.
    #[inline]
    fn evaluate(first: Self::First, second: Self::Second, third: Self::Third) -> Self::Output {
        #[cfg(any(
            all(
                feature = "std",
                any(target_arch = "x86", target_arch = "x86_64"),
                target_feature = "fma"
            ),
            all(feature = "std", target_arch = "aarch64")
        ))]
        {
            Self::run::<Fma>(first, second, third)
        }
        #[cfg(all(
            feature = "std",
            any(target_arch = "x86", target_arch = "x86_64"),
            not(target_feature = "fma")
        ))]
        {
            if is_x86_feature_detected!("fma") {
                // SAFETY: `fused` requires only the `fma` target feature, and
                // the CPU check above established that this CPU executes it.
                unsafe { fused::<Self>(first, second, third) }
            } else {
                portable::<Self>(first, second, third)
            }
        }
        #[cfg(not(any(
            all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")),
            all(feature = "std", target_arch = "aarch64")
        )))]
        {
            Self::run::<Dekker>(first, second, third)
        }
    }
}

/// The `Fma` instantiation of `K`, compiled with the `fma` target feature.
#[cfg(all(
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[target_feature(enable = "fma")]
fn fused<K: Kernel>(first: K::First, second: K::Second, third: K::Third) -> K::Output {
    K::run::<Fma>(first, second, third)
}

/// The `Dekker` instantiation of `K` on the same builds, out of line: the
/// selection in `Kernel::evaluate` is then a test and a call, small enough to
/// inline at the call site with the operands in registers.
#[cfg(all(
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64"),
    not(target_feature = "fma")
))]
#[inline(never)]
fn portable<K: Kernel>(first: K::First, second: K::Second, third: K::Third) -> K::Output {
    K::run::<Dekker>(first, second, third)
}
