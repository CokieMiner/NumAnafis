//! The error functions, Dawson's integral, and the Faddeeva function.

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float};

use super::{Bound, Case, ComplexError, ErrorHard, Function, RealError};

impl Function {
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn error() -> Vec<Self> {
        vec![
            Self {
                name: "erf",
                real: Some(
                    real!([x] => Numeric::erf(&x), |precision| Float::with_val(precision, x.erf_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(7))
                        .hard(ErrorHard::error_functions),
                ),
                complex: Some(
                    bounded_complex(
                        complex!([z] => Numeric::erf(&z), |precision| ComplexError::Error.reference(z, precision)),
                        Bound::half_plus(13).mixed(13),
                        Bound::half_plus(4).mixed(4),
                        |operands, precision| ComplexError::Error.magnitude(operands, precision),
                    )
                    .regional(|&[x, y, ..], c| {
                        if y == 0.0 && c == 0 {
                            Some([Bound::half_plus(21), Bound::half_plus(7)])
                        } else if x == 0.0 && c == 1 {
                            Some([Bound::half_plus(16), Bound::half_plus(4)])
                        } else {
                            None
                        }
                    }),
                ),
            },
            Self {
                name: "erfc",
                real: Some(
                    real!([x] => Numeric::erfc(&x), |precision| Float::with_val(precision, x.erfc_ref()))
                        .bounded(Bound::half_plus(17), Bound::half_plus(5))
                        .hard(ErrorHard::error_functions),
                ),
                complex: Some(
                    bounded_complex(
                        complex!([z] => Numeric::erfc(&z), |precision| {
                            ComplexError::Complement.reference(z, precision)
                        }),
                        Bound::half_plus(13).mixed(13),
                        Bound::half_plus(4).mixed(4),
                        |operands, precision| ComplexError::Complement.magnitude(operands, precision),
                    )
                    .regional(|&[x, y, ..], c| {
                        if y == 0.0 && c == 0 {
                            Some([Bound::half_plus(17), Bound::half_plus(5)])
                        } else if x == 0.0 && c == 1 {
                            Some([Bound::half_plus(16), Bound::half_plus(4)])
                        } else {
                            None
                        }
                    }),
                ),
            },
            Self {
                name: "erfcx",
                real: Some(
                    real!([x] => Numeric::erfcx(&x), |precision| {
                        RealError::ScaledComplement.reference(x.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(17), Bound::plus(0.5, 5.75))
                    .hard(ErrorHard::error_functions),
                ),
                complex: Some(
                    bounded_complex(
                        complex!([z] => Numeric::erfcx(&z), |precision| {
                            ComplexError::ScaledComplement.reference(z, precision)
                        }),
                        Bound::half_plus(13).mixed(13),
                        Bound::half_plus(4).mixed(4),
                        |operands, precision| {
                            ComplexError::ScaledComplement.magnitude(operands, precision)
                        },
                    )
                    .regional(|&[x, y, ..], c| {
                        if y == 0.0 && c == 0 {
                            Some([Bound::half_plus(17), Bound::plus(0.5, 5.75)])
                        } else if x >= 0.0 {
                            Some([Bound::half_plus(13), Bound::plus(0.5, 4.76)])
                        } else {
                            None
                        }
                    }),
                ),
            },
            Self {
                name: "erfi",
                real: Some(
                    real!([x] => Numeric::erfi(&x), |precision| {
                        RealError::Imaginary.reference(x.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(16), Bound::half_plus(4))
                    .hard(ErrorHard::error_functions),
                ),
                complex: Some(
                    bounded_complex(
                        complex!([z] => Numeric::erfi(&z), |precision| {
                            ComplexError::Imaginary.reference(z, precision)
                        }),
                        Bound::half_plus(13).mixed(13),
                        Bound::half_plus(4).mixed(4),
                        |operands, precision| ComplexError::Imaginary.magnitude(operands, precision),
                    )
                    .regional(|&[x, y, ..], c| {
                        if y == 0.0 && c == 0 {
                            Some([Bound::half_plus(16), Bound::half_plus(4)])
                        } else if x == 0.0 && c == 1 {
                            Some([Bound::half_plus(21), Bound::half_plus(7)])
                        } else {
                            None
                        }
                    }),
                ),
            },
            Self {
                name: "dawson",
                real: Some(
                    real!([x] => Numeric::dawson(&x), |precision| {
                        RealError::Dawson.reference(x.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(14), Bound::half_plus(6))
                    .hard(ErrorHard::error_functions),
                ),
                complex: Some(
                    bounded_complex(
                        complex!([z] => Numeric::dawson(&z), |precision| {
                            ComplexError::Dawson.reference(z, precision)
                        }),
                        Bound::half_plus(14).mixed(13),
                        Bound::half_plus(5).mixed(4),
                        |operands, precision| ComplexError::Dawson.magnitude(operands, precision),
                    )
                    .regional(|&[_, y, ..], c| {
                        (y == 0.0 && c == 0).then_some([Bound::half_plus(14), Bound::half_plus(6)])
                    }),
                ),
            },
            Self {
                name: "faddeeva",
                real: Some(
                    real!([x] => Numeric::faddeeva(&x), |precision| {
                        Float::with_val(precision, if x.is_zero() { 1.0 } else { f64::NAN })
                    })
                    .bounded(Bound::EXACT, Bound::EXACT),
                ),
                complex: Some(
                    bounded_complex(
                        complex!([z] => Numeric::faddeeva(&z), |precision| {
                            ComplexError::Faddeeva.reference(z, precision)
                        }),
                        Bound::half_plus(13).mixed(13),
                        Bound::half_plus(4).mixed(4),
                        |operands, precision| ComplexError::Faddeeva.magnitude(operands, precision),
                    )
                    .regional(|&[x, y, ..], c| {
                        if x == 0.0 && c == 0 {
                            Some([Bound::half_plus(17), Bound::plus(0.5, 5.75)])
                        } else if y >= 0.0 {
                            Some([Bound::half_plus(13), Bound::plus(0.5, 4.76)])
                        } else {
                            None
                        }
                    }),
                ),
            },
        ]
    }
}

/// Apply the proved complex error bounds and hard operands (`complex_error.md`).
const fn bounded_complex(
    case: Case,
    narrow: Bound,
    wide: Bound,
    magnitude: fn(&[Mpc; 3], u32) -> [Option<Float>; 2],
) -> Case {
    case.bounded(narrow, wide)
        .magnitude(magnitude)
        .hard(ErrorHard::complex_error_functions)
}
