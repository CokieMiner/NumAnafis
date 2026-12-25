//! Kernels instantiated once per `Multiplier`, run with fused products where
//! the CPU executes them.
//!
//! Compile-time FMA targets (`AArch64`, x86/x86-64 `+fma`, RISC-V `+d`,
//! `LoongArch` `+d`, ARM `+vfp4 +fp64`, `PowerPC64`, and s390x hard-float — both
//! `std` and non-test `no_std`) call the `Fma` instantiation with no runtime
//! check. Baseline x86/x86-64 builds with `std` test the CPU once
//! (`is_x86_feature_detected!` caches the CPUID result) and enter the `Fma`
//! instantiation through a function compiled with the `fma` feature, like
//! glibc's ifunc selection, or the `Dekker` one through a function kept out of
//! line. Every other build (including `no_std` unit tests) uses `Dekker`.
//! Kernel bodies are `#[inline(always)]`, so the whole path is compiled inside
//! that function and its `mul_add` calls become hardware instructions.

#![cfg_attr(
    hw_fma_runtime,
    expect(
        unsafe_code,
        reason = "Entering the FMA-enabled instantiation requires the runtime CPU check"
    )
)]

#[cfg(hw_fma_runtime)]
use std::arch::is_x86_feature_detected;

#[cfg(not(all(hw_fma, any(feature = "std", not(test)))))]
use super::Dekker;
#[cfg(any(hw_fma_runtime, all(hw_fma, any(feature = "std", not(test)))))]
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
        #[cfg(all(hw_fma, any(feature = "std", not(test))))]
        {
            Self::run::<Fma>(first, second, third)
        }
        #[cfg(hw_fma_runtime)]
        {
            if is_x86_feature_detected!("fma") {
                // SAFETY: `fused` requires only the `fma` target feature, and
                // the CPU check above established that this CPU executes it.
                unsafe { fused::<Self>(first, second, third) }
            } else {
                portable::<Self>(first, second, third)
            }
        }
        #[cfg(not(any(hw_fma_runtime, all(hw_fma, any(feature = "std", not(test))))))]
        {
            Self::run::<Dekker>(first, second, third)
        }
    }

    /// Out-of-line hot/medium dispatch: keeps the sub-kernel's stack frame and
    /// instruction footprint out of its caller while still executing with FMA.
    #[inline(never)]
    fn evaluate_outlined(
        first: Self::First,
        second: Self::Second,
        third: Self::Third,
    ) -> Self::Output {
        Self::evaluate(first, second, third)
    }

    /// Cold FMA-dispatched entry point: single cold call at the hot call site,
    /// full hardware FMA inside when available.
    #[cold]
    #[inline(never)]
    fn evaluate_cold(first: Self::First, second: Self::Second, third: Self::Third) -> Self::Output {
        Self::evaluate(first, second, third)
    }
}

/// The `Fma` instantiation of `K`, compiled with the `fma` target feature.
#[cfg(hw_fma_runtime)]
#[target_feature(enable = "fma")]
fn fused<K: Kernel>(first: K::First, second: K::Second, third: K::Third) -> K::Output {
    K::run::<Fma>(first, second, third)
}

/// The `Dekker` instantiation of `K` on the same builds, out of line: the
/// selection in `Kernel::evaluate` is then a test and a call, small enough to
/// inline at the call site with the operands in registers.
#[cfg(hw_fma_runtime)]
#[inline(never)]
fn portable<K: Kernel>(first: K::First, second: K::Second, third: K::Third) -> K::Output {
    K::run::<Dekker>(first, second, third)
}
