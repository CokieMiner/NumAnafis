//! The measured functions: each native kernel with its reference, its proved
//! bounds (`docs/BOUNDS.md`), and its hard operands, grouped into family files
//! matching the sections of `docs/BOUNDS.md` (`algebraic`, `circular` including
//! inverse circular, `exponential` including hyperbolic and inverse hyperbolic,
//! `logarithm`, `error`, `eulerian`, and `zeta`). A new kernel adds its entry
//! and bounds to the file of its family.

use super::{
    AlgebraicHard, AlgebraicReference, CircularHard, CircularReference, ComplexError,
    ComplexEulerian, Components, Draw, EllipticHard, EllipticReference, ErrorHard, EulerianHard,
    ExponentialHard, ExponentialReference, Hard, HermiteHard, HermiteReference, LambertHard,
    LambertReference, LogarithmHard,
    LogarithmReference, Operands, PowerBase, RealError, RealEulerian, Reciprocal, Rng, ZetaHard,
    ZetaReference,
};

#[macro_use]
mod case;
mod algebraic;
mod circular;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hermite;
mod lambert;
mod logarithm;
mod zeta;

pub use case::{Bound, Case, Function, Reference};
