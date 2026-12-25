//! Time per call of every function with a native kernel, in each format that
//! has one, and of the `std` function of `f32` and `f64` where one exists:
//! the measurements of `docs/PERF.md`.
//!
//! Each function is a module: `num` times the kernel of `num_anafis` and
//! `std` the `std` function, on the same operands of one `Domain`.

use num_anafis::Complex;

use num_anafis_bench::{Domain, Format, Measure};

fn main() {
    divan::main();
}

/// Binary32 complex values.
type C32 = Complex<f32>;

/// Binary64 complex values.
type C64 = Complex<f64>;

/// The `std` functions of `f32` and `f64` under the names of `Numeric`.
macro_rules! reference {
    ($($name:ident => $method:ident($($argument:ident),*);)+) => {
        /// The `std` functions of a real format under the names of `Numeric`;
        /// `std` has no `exp10`, so its reference is `powf` with base 10.
        trait Reference: Format {
            $(
                /// The `std` function of the same name.
                fn $name(self $(, $argument: Self)*) -> Self;
            )+
            /// $10^x$ through `powf`.
            fn exp10(self) -> Self;
            /// `sin` and `cos` together.
            fn sin_cos(self) -> (Self, Self);
        }
        reference!(@impl f32: $($name => $method($($argument),*);)+);
        reference!(@impl f64: $($name => $method($($argument),*);)+);
    };
    (@impl $format:ty: $($name:ident => $method:ident($($argument:ident),*);)+) => {
        impl Reference for $format {
            $(
                fn $name(self $(, $argument: Self)*) -> Self {
                    <$format>::$method(self $(, $argument)*)
                }
            )+
            fn exp10(self) -> Self {
                <$format>::powf(10.0, self)
            }
            fn sin_cos(self) -> (Self, Self) {
                <$format>::sin_cos(self)
            }
        }
    };
}

reference! {
    sqrt => sqrt();
    abs => abs();
    signum => signum();
    cbrt => cbrt();
    sin => sin();
    cos => cos();
    tan => tan();
    atan => atan();
    asin => asin();
    acos => acos();
    exp => exp();
    exp2 => exp2();
    exp_m1 => exp_m1();
    sinh => sinh();
    cosh => cosh();
    tanh => tanh();
    asinh => asinh();
    acosh => acosh();
    atanh => atanh();
    ln => ln();
    log2 => log2();
    log10 => log10();
    ln_1p => ln_1p();
    floor => floor();
    ceil => ceil();
    round => round();
    trunc => trunc();
    fract => fract();
    hypot => hypot(other);
    atan2 => atan2(other);
    log => log(base);
    pow => powf(exponent);
    mul_add => mul_add(multiplier, addend);
}

/// Functions of one operand: the domain, the formats with a native kernel,
/// and `std` where `std` has the function.
macro_rules! unary {
    ($($name:ident($domain:ident) [$($format:ty),+] $($reference:ident)?;)+) => {$(
        mod $name {
            #[divan::bench(types = [$($format),+])]
            fn num<T: crate::Format>(bencher: divan::Bencher<'_, '_>) {
                crate::Measure::unary(
                    bencher,
                    &T::operands(crate::Domain::$domain),
                    |x: T| num_anafis::Numeric::$name(&x),
                );
            }
            $(
                #[divan::bench(types = [f32, f64])]
                fn $reference<T: crate::Reference>(bencher: divan::Bencher<'_, '_>) {
                    crate::Measure::unary(
                        bencher,
                        &T::operands(crate::Domain::$domain),
                        <T as crate::Reference>::$name,
                    );
                }
            )?
        }
    )+};
}

/// Functions of two operands: the domains of each operand, the formats with a
/// native kernel, and `std` where `std` has the function.
macro_rules! binary {
    ($($name:ident($left:ident, $right:ident) [$($format:ty),+] $($reference:ident)?;)+) => {$(
        mod $name {
            #[divan::bench(types = [$($format),+])]
            fn num<T: crate::Format>(bencher: divan::Bencher<'_, '_>) {
                crate::Measure::binary(
                    bencher,
                    &T::pairs(crate::Domain::$left, crate::Domain::$right),
                    |x: T, y: T| num_anafis::Numeric::$name(&x, &y),
                );
            }
            $(
                #[divan::bench(types = [f32, f64])]
                fn $reference<T: crate::Reference>(bencher: divan::Bencher<'_, '_>) {
                    crate::Measure::binary(
                        bencher,
                        &T::pairs(crate::Domain::$left, crate::Domain::$right),
                        <T as crate::Reference>::$name,
                    );
                }
            )?
        }
    )+};
}

/// Functions of three operands: the domains of each operand, the formats with
/// a native kernel, and `std` where `std` has the function.
macro_rules! ternary {
    ($($name:ident($first:ident, $second:ident, $third:ident) [$($format:ty),+] $($reference:ident)?;)+) => {$(
        mod $name {
            #[divan::bench(types = [$($format),+])]
            fn num<T: crate::Format>(bencher: divan::Bencher<'_, '_>) {
                crate::Measure::ternary(
                    bencher,
                    &T::triples(
                        crate::Domain::$first,
                        crate::Domain::$second,
                        crate::Domain::$third,
                    ),
                    |a: T, b: T, c: T| num_anafis::Numeric::$name(&a, &b, &c),
                );
            }
            $(
                #[divan::bench(types = [f32, f64])]
                fn $reference<T: crate::Reference>(bencher: divan::Bencher<'_, '_>) {
                    crate::Measure::ternary(
                        bencher,
                        &T::triples(
                            crate::Domain::$first,
                            crate::Domain::$second,
                            crate::Domain::$third,
                        ),
                        <T as crate::Reference>::$name,
                    );
                }
            )?
        }
    )+};
}

unary! {
    sqrt(Positive) [f32, f64, crate::C32, crate::C64] std;
    rsqrt(Positive) [f32, f64, crate::C32, crate::C64];
    recip(Moderate) [f32, f64, crate::C32, crate::C64];
    abs(Moderate) [f32, f64, crate::C32, crate::C64] std;
    signum(Moderate) [f32, f64, crate::C32, crate::C64] std;
    cbrt(Moderate) [f32, f64, crate::C32, crate::C64] std;
    sin(Moderate) [f32, f64, crate::C32, crate::C64] std;
    cos(Moderate) [f32, f64, crate::C32, crate::C64] std;
    sin_cos(Moderate) [f32, f64] std;
    tan(Moderate) [f32, f64, crate::C32, crate::C64] std;
    cot(Moderate) [f32, f64, crate::C32, crate::C64];
    sec(Moderate) [f32, f64, crate::C32, crate::C64];
    csc(Moderate) [f32, f64, crate::C32, crate::C64];
    sinc(Moderate) [f32, f64, crate::C32, crate::C64];
    sin_pi(Moderate) [f32, f64, crate::C32, crate::C64];
    cos_pi(Moderate) [f32, f64, crate::C32, crate::C64];
    atan(Moderate) [f32, f64, crate::C32, crate::C64] std;
    acot(Moderate) [f32, f64, crate::C32, crate::C64];
    asin(Unit) [f32, f64, crate::C32, crate::C64] std;
    acos(Unit) [f32, f64, crate::C32, crate::C64] std;
    acsc(Outside) [f32, f64, crate::C32, crate::C64];
    asec(Outside) [f32, f64, crate::C32, crate::C64];
    exp(Moderate) [f32, f64, crate::C32, crate::C64] std;
    exp2(Moderate) [f32, f64, crate::C32, crate::C64] std;
    exp10(Quarter) [f32, f64, crate::C32, crate::C64] std;
    exp_m1(Moderate) [f32, f64, crate::C32, crate::C64] std;
    sinh(Moderate) [f32, f64, crate::C32, crate::C64] std;
    cosh(Moderate) [f32, f64, crate::C32, crate::C64] std;
    sinh_cosh(Moderate) [f32, f64];
    tanh(Moderate) [f32, f64, crate::C32, crate::C64] std;
    coth(Moderate) [f32, f64, crate::C32, crate::C64];
    sech(Moderate) [f32, f64, crate::C32, crate::C64];
    csch(Moderate) [f32, f64, crate::C32, crate::C64];
    asinh(Moderate) [f32, f64, crate::C32, crate::C64] std;
    acosh(Above) [f32, f64, crate::C32, crate::C64] std;
    acsch(Moderate) [f32, f64, crate::C32, crate::C64];
    asech(Inside) [f32, f64, crate::C32, crate::C64];
    atanh(Unit) [f32, f64, crate::C32, crate::C64] std;
    acoth(Outside) [f32, f64, crate::C32, crate::C64];
    ln(Positive) [f32, f64, crate::C32, crate::C64] std;
    log2(Positive) [f32, f64, crate::C32, crate::C64] std;
    log10(Positive) [f32, f64, crate::C32, crate::C64] std;
    ln_1p(Shifted) [f32, f64, crate::C32, crate::C64] std;
    floor(Moderate) [f32, f64, crate::C32, crate::C64] std;
    ceil(Moderate) [f32, f64, crate::C32, crate::C64] std;
    round(Moderate) [f32, f64, crate::C32, crate::C64] std;
    trunc(Moderate) [f32, f64, crate::C32, crate::C64] std;
    fract(Moderate) [f32, f64, crate::C32, crate::C64] std;
    erf(Moderate) [f32, f64, crate::C32, crate::C64];
    erfc(Moderate) [f32, f64, crate::C32, crate::C64];
    erfcx(Moderate) [f32, f64, crate::C32, crate::C64];
    erfi(Moderate) [f32, f64, crate::C32, crate::C64];
    dawson(Moderate) [f32, f64, crate::C32, crate::C64];
    faddeeva(Moderate) [crate::C32, crate::C64];
    gamma(Moderate) [f32, f64, crate::C32, crate::C64];
    lgamma(Moderate) [f32, f64, crate::C32, crate::C64];
    digamma(Moderate) [f32, f64, crate::C32, crate::C64];
    trigamma(Moderate) [f32, f64, crate::C32, crate::C64];
    tetragamma(Moderate) [f32, f64, crate::C32, crate::C64];
    zeta(Moderate) [f32, f64, crate::C32, crate::C64];
    elliptic_k(Unit) [f32, f64];
    elliptic_e(Unit) [f32, f64];
}

binary! {
    hypot(Moderate, Moderate) [f32, f64, crate::C32, crate::C64] std;
    atan2(Moderate, Moderate) [f32, f64, crate::C32, crate::C64] std;
    log(Positive, Positive) [f32, f64, crate::C32, crate::C64] std;
    pow(Positive, Quarter) [f32, f64, crate::C32, crate::C64] std;
    polygamma(Moderate, Order) [f32, f64, crate::C32, crate::C64];
    zeta_deriv(Moderate, Order) [f32, f64, crate::C32, crate::C64];
    beta(Moderate, Moderate) [f32, f64, crate::C32, crate::C64];
    lambert_w(Positive, Zero) [f32, f64];
    hermite(Moderate, Order) [f32, f64];
    bessel_j(Positive, SmallOrder) [f32, f64];
    bessel_y(Positive, SmallOrder) [f32, f64];
    bessel_i(Positive, SmallOrder) [f32, f64];
    bessel_k(Positive, SmallOrder) [f32, f64];
}

ternary! {
    mul_add(Moderate, Moderate, Moderate) [f32, f64, crate::C32, crate::C64] std;
    assoc_legendre(Unit, Order, SmallOrder) [f32, f64];
}

/// Complex products.
mod mul {
    #[divan::bench(types = [crate::C32, crate::C64])]
    fn num<T: crate::Format>(bencher: divan::Bencher<'_, '_>) {
        crate::Measure::binary(
            bencher,
            &T::pairs(crate::Domain::Moderate, crate::Domain::Moderate),
            |z: T, w: T| z * w,
        );
    }
}

/// Complex quotients.
mod div {
    #[divan::bench(types = [crate::C32, crate::C64])]
    fn num<T: crate::Format>(bencher: divan::Bencher<'_, '_>) {
        crate::Measure::binary(
            bencher,
            &T::pairs(crate::Domain::Moderate, crate::Domain::Moderate),
            |z: T, w: T| z / w,
        );
    }
}
