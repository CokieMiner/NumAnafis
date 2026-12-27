//! One measured function: its kernels in both formats, its reference, its
//! proved bounds, and its hard operands; and the table of every function.
//!
//! References are evaluated at the reference precision of the format, so a
//! composite reference (such as $1/\sqrt{x}$) carries a relative error near
//! $2^{-250}$ for binary64, far below the resolution of the report.

use core::fmt::{Display, Formatter, Result as FmtResult};

use num_anafis::Complex;
use rug::{Complex as Mpc, Float};

use super::{Components, Hard, Operands};

/// A real case: operands are the first components, the result is the first.
macro_rules! real {
    ([$($x:ident),+] => $ours:expr, |$precision:ident| $reference:expr) => {
        crate::case::Case {
            arguments: [$(stringify!($x)),+].len(),
            binary32: |operands: &[f32; 6]| {
                let [$($x,)+ ..] = *operands;
                [$ours, 0.0, 0.0, 0.0]
            },
            binary64: |operands: &[f64; 6]| {
                let [$($x,)+ ..] = *operands;
                [$ours, 0.0, 0.0, 0.0]
            },
            reference: crate::case::Reference::Real(|operands: &[::rug::Float; 3], $precision: u32| {
                let [$($x,)+ ..] = operands;
                $reference
            }),
            magnitude: None,
            regional: None,
            nan_on_overflow: None,
            nan_on_gate: None,
            hard: None,
            bounds: [None; 2],
            subnormal: [None; 2],
        }
    };
}

/// A real two-output case: operands are the first components, the result pair is `(first, second)`.
macro_rules! real_pair {
    ([$($x:ident),+] => $ours:expr, |$precision:ident| $reference:expr) => {
        crate::case::Case {
            arguments: [$(stringify!($x)),+].len(),
            binary32: |operands: &[f32; 6]| {
                let [$($x,)+ ..] = *operands;
                let (first, second) = $ours;
                [first, second, 0.0, 0.0]
            },
            binary64: |operands: &[f64; 6]| {
                let [$($x,)+ ..] = *operands;
                let (first, second) = $ours;
                [first, second, 0.0, 0.0]
            },
            reference: crate::case::Reference::RealPair(
                |operands: &[::rug::Float; 3], $precision: u32| {
                    let [$($x,)+ ..] = operands;
                    $reference
                },
            ),
            magnitude: None,
            regional: None,
            nan_on_overflow: None,
            nan_on_gate: None,
            hard: None,
            bounds: [None; 2],
            subnormal: [None; 2],
        }
    };
}

/// A complex case: operand $k$ has components $2k$ and $2k + 1$.
macro_rules! complex {
    ([$($z:ident),+] => $ours:expr, |$precision:ident| $reference:expr) => {
        crate::case::Case {
            arguments: [$(stringify!($z)),+].len(),
            binary32: |operands: &[f32; 6]| {
                let [$($z,)+ ..] = crate::case::Case::complex_operands(operands);
                let result = $ours;
                [result.re, result.im, 0.0, 0.0]
            },
            binary64: |operands: &[f64; 6]| {
                let [$($z,)+ ..] = crate::case::Case::complex_operands(operands);
                let result = $ours;
                [result.re, result.im, 0.0, 0.0]
            },
            reference: crate::case::Reference::Complex(|operands: &[::rug::Complex; 3], $precision: u32| {
                let [$($z,)+ ..] = operands;
                $reference
            }),
            magnitude: None,
            regional: None,
            nan_on_overflow: None,
            nan_on_gate: None,
            hard: None,
            bounds: [None; 2],
            subnormal: [None; 2],
        }
    };
}

/// A complex two-output case: operand $k$ has components $2k$ and $2k + 1$,
/// and the result pair is `(first, second)`.
macro_rules! complex_pair {
    ([$($z:ident),+] => $ours:expr, |$precision:ident| $reference:expr) => {
        crate::case::Case {
            arguments: [$(stringify!($z)),+].len(),
            binary32: |operands: &[f32; 6]| {
                let [$($z,)+ ..] = crate::case::Case::complex_operands(operands);
                let (first, second) = $ours;
                [first.re, first.im, second.re, second.im]
            },
            binary64: |operands: &[f64; 6]| {
                let [$($z,)+ ..] = crate::case::Case::complex_operands(operands);
                let (first, second) = $ours;
                [first.re, first.im, second.re, second.im]
            },
            reference: crate::case::Reference::ComplexPair(
                |operands: &[::rug::Complex; 3], $precision: u32| {
                    let [$($z,)+ ..] = operands;
                    $reference
                },
            ),
            magnitude: None,
            regional: None,
            nan_on_overflow: None,
            nan_on_gate: None,
            hard: None,
            bounds: [None; 2],
            subnormal: [None; 2],
        }
    };
}

/// A reciprocal-argument inverse circular or hyperbolic function: $f(1/x)$ for
/// real operands, and $f(\text{reciprocal limit}(z))$ for complex operands,
/// with `angle` the component index (`0` for Re, `1` for Im) carrying the
/// tighter angle bound.
macro_rules! reciprocal_inverse {
    ($name:ident, $base:ident, $real32:expr, $real64:expr, $angle:expr, $real_hard:expr, $complex_hard:expr) => {
        Function {
            name: stringify!($name),
            real: Some(
                real!([x] => Numeric::$name(&x), |precision| {
                    Float::with_val(precision, Float::with_val(precision, x.recip_ref()).$base())
                })
                .bounded($real32, $real64)
                .hard($real_hard),
            ),
            complex: Some(
                complex!([z] => Numeric::$name(&z), |precision| {
                    Mpc::with_val(precision, AlgebraicReference::reciprocal_limit(z, precision).$base())
                })
                .bounded(Bound::half_plus(18), Bound::half_plus(7))
                .regional(|_, component| {
                    (component == $angle).then_some([Bound::half_plus(20), Bound::half_plus(8)])
                })
                .hard($complex_hard),
            ),
        }
    };
}

/// A proved error bound in ULP: `base`, plus $2^{-k}$ when `excess` is $k$.
/// A mixed bound (`mixed` is $j$) admits, for the components with a
/// magnitude $S$ (`Case::magnitude`), `base` ULP plus $2^{-j}$ ULP of $S$.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    base: f64,
    excess: f64,
    strict: bool,
    mixed: Option<i32>,
    mixed_base: f64,
    keep_excess: bool,
}

impl Bound {
    pub const EXACT: Self = Self::at_most(0.0);
    pub const HALF: Self = Self::at_most(0.5);

    pub const fn at_most(base: f64) -> Self {
        Self {
            base,
            excess: f64::NAN,
            strict: false,
            mixed: None,
            mixed_base: base,
            keep_excess: false,
        }
    }

    pub const fn below(base: f64) -> Self {
        Self {
            base,
            excess: f64::NAN,
            strict: true,
            mixed: None,
            mixed_base: base,
            keep_excess: false,
        }
    }

    pub const fn plus(base: f64, excess: f64) -> Self {
        Self {
            base,
            excess,
            strict: false,
            mixed: None,
            mixed_base: base,
            keep_excess: false,
        }
    }

    /// The same bound, with `base` ULP plus $2^{-j}$ ULP of the magnitude
    /// for the components that have one.
    pub const fn mixed(self, j: i32) -> Self {
        Self {
            mixed: Some(j),
            mixed_base: self.base,
            keep_excess: false,
            ..self
        }
    }

    /// A mixed bound whose net ULP limit is `mixed_base` (differing from the
    /// relative `base`, e.g. `0.5` outside a disk vs `0.75` inside).
    pub const fn mixed_at(self, mixed_base: f64, j: i32) -> Self {
        Self {
            mixed: Some(j),
            mixed_base,
            keep_excess: false,
            ..self
        }
    }

    /// A mixed bound that keeps both its relative `excess` and the $2^{-j}$
    /// ULP($S$) allowance (`base + 2^-excess + 2^-j ULP(S)`).
    pub const fn mixed_plus(self, j: i32) -> Self {
        Self {
            mixed: Some(j),
            mixed_base: self.base,
            keep_excess: true,
            ..self
        }
    }

    /// $j$ of a mixed bound.
    pub const fn allowance(self) -> Option<i32> {
        self.mixed
    }

    /// The bound of the components with a magnitude: `mixed_base` (plus
    /// `excess` when `keep_excess` is set), after subtracting the allowance of
    /// $2^{-j}$ ULP of the magnitude.
    pub const fn net(self) -> Self {
        Self {
            base: self.mixed_base,
            excess: if self.keep_excess {
                self.excess
            } else {
                f64::NAN
            },
            mixed: None,
            mixed_base: self.mixed_base,
            keep_excess: false,
            ..self
        }
    }

    #[expect(
        clippy::as_conversions,
        reason = "small integer exponents convert exactly to f64 in const fn"
    )]
    pub const fn half_plus(excess: i32) -> Self {
        Self::plus(0.5, excess as f64)
    }

    /// Whether an error of `ulp` lies within the bound.
    pub fn admits(&self, ulp: &Float) -> bool {
        let mut limit = Float::with_val(128, self.base);
        if self.excess.is_finite() {
            limit += Float::with_val(128, -self.excess).exp2();
        }
        if self.strict {
            *ulp < limit
        } else {
            *ulp <= limit
        }
    }
}

impl Display for Bound {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        if self.strict {
            write!(formatter, "< {}", self.base)?;
        } else if self.excess.is_finite() {
            write!(formatter, "{} + 2^-{}", self.base, self.excess)?;
        } else {
            write!(formatter, "{}", self.base)?;
        }
        self.mixed.map_or(Ok(()), |mixed| {
            if self.keep_excess {
                write!(formatter, " + 2^-{mixed} ULP(S)")
            } else {
                write!(formatter, "; mixed {} + 2^-{mixed} ULP(S)", self.mixed_base)
            }
        })
    }
}

/// The exact value of a function at reference precision.
#[derive(Clone, Copy, Debug)]
pub enum Reference {
    Real(fn(&[Float; 3], u32) -> Float),
    RealPair(fn(&[Float; 3], u32) -> [Float; 2]),
    Complex(fn(&[Mpc; 3], u32) -> Mpc),
    ComplexPair(fn(&[Mpc; 3], u32) -> [Mpc; 2]),
}

/// The magnitude $S$ of each component that has a mixed bound, at reference
/// precision; `None` for the components bounded in ULP alone.
pub type Magnitude = fn(&[Mpc; 3], u32) -> [Option<Float>; 2];

/// Final-result bounds for a component in a region, in binary32 and binary64 order.
type Regional = fn(&Operands<f64>, usize) -> Option<[Bound; 2]>;

/// Whether the sign of an overflowing component may be unresolved.
type OverflowSign = fn(&Operands<f64>, usize) -> bool;

/// Whether a component may return NaN due to a documented kernel gate
/// rejection or unresolved overflow sign, per format (`0` binary32, `1`
/// binary64) and component.
type GateNan = fn(&Operands<f64>, usize, usize) -> bool;

/// One function over real or complex operands.
#[derive(Clone, Copy, Debug)]
pub struct Case {
    pub arguments: usize,
    pub binary32: fn(&Operands<f32>) -> Components<f32>,
    pub binary64: fn(&Operands<f64>) -> Components<f64>,
    pub reference: Reference,
    pub magnitude: Option<Magnitude>,
    pub regional: Option<Regional>,
    /// Region where an overflowing coordinate may return NaN for an unresolved sign.
    pub nan_on_overflow: Option<OverflowSign>,
    /// Region where a coordinate may return NaN for a documented gate failure
    /// or unresolved overflow sign, decided per format and component.
    pub nan_on_gate: Option<GateNan>,
    pub hard: Option<Hard>,
    /// Bounds for binary32 and binary64 results.
    pub bounds: [Option<Bound>; 2],
    /// Bounds for results in the subnormal range, including any mixed allowance.
    pub subnormal: [Option<Bound>; 2],
}

impl Case {
    /// The bounds of both formats, for normal and subnormal results.
    pub const fn bounded(mut self, binary32: Bound, binary64: Bound) -> Self {
        self.bounds = [Some(binary32), Some(binary64)];
        self.subnormal = self.bounds;
        self
    }

    /// The binary64 bound for subnormal results.
    pub const fn subnormal(mut self, binary64: Bound) -> Self {
        self.subnormal[1] = Some(binary64);
        self
    }

    /// The magnitudes of the components with a mixed bound.
    pub const fn magnitude(mut self, magnitude: Magnitude) -> Self {
        self.magnitude = Some(magnitude);
        self
    }

    /// A regional bound replaces both the normal and subnormal default bounds.
    pub const fn regional(mut self, regional: Regional) -> Self {
        self.regional = Some(regional);
        self
    }

    pub const fn nan_on_overflow(mut self, allows_nan: OverflowSign) -> Self {
        self.nan_on_overflow = Some(allows_nan);
        self
    }

    pub const fn nan_on_gate(mut self, allows_nan: GateNan) -> Self {
        self.nan_on_gate = Some(allows_nan);
        self
    }

    /// The generator of hard operands.
    pub const fn hard(mut self, hard: Hard) -> Self {
        self.hard = Some(hard);
        self
    }

    pub const fn is_complex(&self) -> bool {
        matches!(
            self.reference,
            Reference::Complex(_) | Reference::ComplexPair(_)
        )
    }

    pub const fn output_count(&self) -> usize {
        match self.reference {
            Reference::Real(_) => 1,
            Reference::RealPair(_) | Reference::Complex(_) => 2,
            Reference::ComplexPair(_) => 4,
        }
    }

    /// The complex operands of `components`: operand $k$ has components $2k$
    /// and $2k + 1$.
    pub const fn complex_operands<T: Copy>(components: &Operands<T>) -> [Complex<T>; 3] {
        let [re0, im0, re1, im1, re2, im2] = *components;
        [
            Complex { re: re0, im: im0 },
            Complex { re: re1, im: im1 },
            Complex { re: re2, im: im2 },
        ]
    }
}

/// A function name with its real and complex cases.
#[derive(Clone, Copy, Debug)]
pub struct Function {
    pub name: &'static str,
    pub real: Option<Case>,
    pub complex: Option<Case>,
}

impl Function {
    /// Every function with a reference, by family; those with bounds are
    /// checked by default.
    pub fn table() -> Vec<Self> {
        let mut table = Self::algebraic();
        table.extend(Self::circular());
        table.extend(Self::exponential());
        table.extend(Self::logarithm());
        table.extend(Self::error());
        table.extend(Self::eulerian());
        table.extend(Self::zeta());
        table.extend(Self::elliptic());
        table.extend(Self::lambert());
        table.extend(Self::hermite());
        table.extend(Self::legendre());
        table.extend(Self::bessel());
        table
    }

    /// Whether a case has a proved bound; such functions are measured by
    /// default.
    pub fn proved(&self) -> bool {
        [self.real, self.complex]
            .iter()
            .flatten()
            .any(|case| case.bounds.iter().any(Option::is_some))
    }

    /// Print every function of `table` with its bounds.
    pub fn list(table: &[Self]) {
        println!(
            "{:<10} {:<34} complex (c32 | c64)",
            "function", "real (f32 | f64)"
        );
        for function in table {
            let bounds = |case: Option<Case>| {
                case.map_or_else(
                    || "-".to_owned(),
                    |present| match present.bounds {
                        [Some(narrow), Some(wide)] => format!("{narrow} | {wide}"),
                        _ => "reference only".to_owned(),
                    },
                )
            };
            println!(
                "{:<10} {:<34} {}",
                function.name,
                bounds(function.real),
                bounds(function.complex)
            );
        }
    }
}
