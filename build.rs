//! Emit FMA capability `cfg` flags for `src/functions/logic/shared/`.
//!
//! Centralizes the architecture and target-feature predicates that select
//! compile-time hardware FMA (`hw_fma`, `hw_fma32`), runtime x86 FMA dispatch
//! (`hw_fma_runtime`), and `no_std` inline-assembly FMA (`hw_fma_asm`).

use std::env::{var, var_os};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!(
        "cargo::rustc-check-cfg=cfg(hw_fma, hw_fma32, hw_fma_runtime, hw_fma_asm, hw_fma_fmadd_s, hw_fma_fmadd_d)"
    );

    let arch = var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_std = var_os("CARGO_FEATURE_STD").is_some();
    let has = |name: &str| features.split(',').any(|feature| feature == name);

    let (hw_fma, hw_fma32, hw_fma_asm) = match arch.as_str() {
        "x86" | "x86_64" => {
            let fma = has("fma");
            if has_std && !fma {
                println!("cargo::rustc-cfg=hw_fma_runtime");
            }
            (fma, fma, false)
        }
        "aarch64" => {
            let ok = has_std || has("neon");
            (ok, ok, false)
        }
        "riscv32" | "riscv64" | "loongarch32" | "loongarch64" => {
            let d = has("d");
            let f = has("f");
            if !has_std && f {
                println!("cargo::rustc-cfg=hw_fma_fmadd_s");
            }
            if !has_std && d {
                println!("cargo::rustc-cfg=hw_fma_fmadd_d");
            }
            (d, f, !has_std && f)
        }
        "arm" => {
            let vfp4 = has("vfp4");
            let fp64 = vfp4 && has("fp64");
            (fp64, vfp4, !has_std && vfp4)
        }
        "powerpc64" => (true, true, !has_std),
        "s390x" => {
            let hard = !has("soft-float");
            (hard, hard, !has_std && hard)
        }
        _ => (false, false, false),
    };

    if hw_fma {
        println!("cargo::rustc-cfg=hw_fma");
    }
    if hw_fma32 {
        println!("cargo::rustc-cfg=hw_fma32");
    }
    if hw_fma_asm {
        println!("cargo::rustc-cfg=hw_fma_asm");
    }
}
