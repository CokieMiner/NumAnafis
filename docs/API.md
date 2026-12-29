# Public Rust API

All implementation modules are private. Import public items directly from the crate root:

| Item | Purpose | Feature |
|---|---|---|
| `Number` | Unified real and complex numeric value | always |
| `Real` | Integer, rational, or approximate real component | always |
| `Complex<T = Real>` | Two components (`re`, `im`); `Complex` is exact, `Complex<f64>` and `Complex<f32>` are native | always |
| `RationalType`, `IntType`, `FloatType` | Active backend scalar aliases (public reduced-fraction rational, `i64`, `f64` by default) | always |
| `Numeric` | The function contract of every value type | always |
| `NonZeroU64Ext` | `gcd`, `cofactors`, `lcm`, `reduce`, and exact roots for `NonZeroU64` | always |
| `n`, `r`, `c`, `i` | Constructor shortcuts | always |

`std` is enabled by default. The Rust library builds in `no_std` without an allocator.

## Constructors and representations

```rust
use num_anafis::{Number, c, i, n, r};

let exact: Number = r(2, 3);
let value = &exact + &n(1);
assert_eq!(value, r(5, 3));
assert_eq!(r(-4, 9).sqrt(), c(0, r(2, 3)));
assert_eq!(i() * i(), n(-1));
```

- `n(value)`: Constructs a `Number` from integer, rational, or float values.
- `r(numer, denom)`: Constructs a reduced exact rational; a zero denominator returns NaN, and a reduced value outside native capacity returns its float approximation.
- `c(real, imaginary)`: Constructs a complex `Number` and flattens scalar arguments.
- `i()`: Constructs the exact imaginary unit.
- `Number::try_from(u64)` and `Number::try_from(usize)`: Reject values outside the signed `i64` range.
- `Number::from_float`: Preserves the approximate float tier, including integral represented values.
- `Number::from_decimal(spelling, negative)`: Parses a decimal literal through the active backend. Digits alone give an exact integer; a decimal point or an exponent gives the nearest approximate value. Signs, separators, and `inf`/`nan` are rejected. Negation precedes the range check, so `("9223372036854775808", true)` gives `i64::MIN`. Returns `None` for malformed spellings, integers outside the backend, and nonfinite values.
- Domain promotion: `Number` promotes real inputs to principal complex branches when leaving the real domain; `Real` returns NaN.

## Inspection, conversion, and equality

- Predicates: `is_exact`, `is_int`, `is_rational`, `is_float`, `is_zero`, `is_finite`, `is_infinite`, `is_nan`, `is_real`, and `is_complex`.
- `is_int()` tests mathematical integrality (true for `2.0`, while keeping its float tier); `is_int_ring()` checks all components.
- Components: `re()`, `im()`, `components()`, `conj()`, `norm_sq()`, and `arg()`. `is_exact()` tests whether every component is an integer or rational.
- Projections: `to_f64()`, `to_f32()`, and `to_int()` project the real component (`to_f64()` and `to_f32()` each round exact integers and rationals once to nearest, ties to even); `to_float()` converts all components to float; `to_complex()` returns typed `Complex`.
- Rational capacity: `RationalType` (an `i64` numerator over a `NonZeroU64` denominator) keeps reduced fractions with positive denominators. An exact result outside the backend, integer or rational, is the float operation on the projected operands, so no public API panics and no operator wraps. Projection of a rational to `f64` rounds once to nearest, ties to even. `RationalType::new` and `RationalType::from_parts` return `None` for a zero denominator (and `new` also for a reduced value outside the backend).
- Equality and ordering: Types implement `PartialEq` and `PartialOrd` (NaN is unordered); equal finite values share identical hashes across all tiers (`1`, `1/1`, `1.0`).
- Representation identity: `representation_cmp` and `representation_hash` on `Real` and `Number` give a total order by tier (integer, rational, float) and then value, with floats compared by `total_cmp`. `2` and `2.0` differ, and so do `0.0` and `-0.0`.

## Checked arithmetic

`checked_add`, `checked_sub`, `checked_mul`, `checked_div`, and `checked_neg` on `Real`, `Complex`, and `Number`, and `checked_pow` on `Number`, return `None` when an exact result exceeds the backend or an exact divisor is zero. A float operand follows IEEE 754, as the unchecked operators do, and always succeeds. `checked_pow` with an exact base and integer exponent uses repeated squaring with checked products.

```rust
use num_anafis::{n, r};

assert_eq!(r(1, 2).checked_add(&r(1, 3)), Some(r(5, 6)));
assert_eq!(n(i64::MAX).checked_add(&n(1)), None);
assert_eq!(n(2).checked_pow(&n(63)), None);
assert_eq!(n(1).checked_div(&n(0)), None);
```

`NonZeroU64Ext` provides native divisor kernels whose results keep the nonzero invariant: `gcd` (Euclid), `cofactors` (both operands divided by their gcd), `lcm` (`None` past `u64::MAX`), and `reduce` (a wide `i128` numerator over a `NonZeroU64` denominator in lowest terms). `perfect_square` and `perfect_cube` return exact roots, or `None` for values that are not perfect powers.

## `Numeric`

`Numeric` is the single function contract. It is implemented by `f32`, `f64`,
`Complex<f32>`, `Complex<f64>`, `Real`, `Complex`, and `Number`, so generic code
(`T: Numeric`) accepts any of them. `Real`, `Number`, and every `Complex<T>` also
expose each method directly, without importing the trait. On `f32` and `f64`, call
the trait form `Numeric::sin(&x)`: with `std`, the inherent `f64` methods of the
same names take precedence. [BOUNDS.md](BOUNDS.md) lists the functions with a
native kernel and the proved error bound of each; the others return NaN.

| Group | Methods |
|---|---|
| Conversion | `from_number` |
| Arithmetic | `mul_add`, `recip` |
| Algebraic | `sqrt`, `rsqrt`, `cbrt`, `hypot`, `pow` |
| Magnitude and rounding | `abs`, `signum`, `heaviside`, `max`, `min`, `clamp`, `modulo`, `rem`, `floor`, `ceil`, `round`, `trunc`, `fract` |
| Complex parts | `re`, `im`, `conj` |
| Exponential/logarithmic | `exp`, `exp2`, `exp10`, `exp_m1`, `ln`, `log2`, `log10`, `ln_1p`, `log` |
| Trigonometric | `sin`, `cos`, `sin_cos`, `tan`, `cot`, `sec`, `csc`, `sin_pi`, `cos_pi`, `sinc` |
| Inverse trigonometric | `asin`, `acos`, `atan`, `atan2`, `acot`, `asec`, `acsc` |
| Hyperbolic | `sinh`, `cosh`, `sinh_cosh`, `tanh`, `coth`, `sech`, `csch` |
| Inverse hyperbolic | `asinh`, `acosh`, `atanh`, `acoth`, `asech`, `acsch` |
| Error functions | `erf`, `erfc`, `erfcx`, `erfi`, `dawson`, `faddeeva` |
| Gamma and beta | `gamma`, `lgamma`, `digamma`, `trigamma`, `tetragamma`, `polygamma`, `beta` |
| Zeta | `zeta`, `zeta_deriv` |
| Elliptic and Lambert | `elliptic_k`, `elliptic_e`, `lambert_w` |
| Bessel | `bessel_j`, `bessel_y`, `bessel_i`, `bessel_k` |
| Polynomials | `hermite`, `assoc_legendre` |

- Arguments and results: methods borrow their arguments and return the implementing type. `sin_cos()` returns `(sine, cosine)` and `sinh_cosh()` returns `(sinh, cosh)`. Complex `abs()` returns the modulus as a real-valued complex; `Complex::modulus()` returns it as `Real`.
- `from_number(&Number)`: the literal in the implementing type, or `None` when the type cannot represent it (a nonreal value in a real type).
- `mul_add(multiplier, addend)`: native real formats round once; native complex formats return each component of `(ac - bd + e) + (ad + bc + f)i` within `0.5 + 2^-33` ULP (`Complex<f64>`) or `0.5 + 2^-28` ULP (`Complex<f32>`). Exact types stay exact while intermediates fit.
- Domains: real types return NaN where the result is not real. Complex types use principal branches (except `cbrt`, which returns the real root on the real axis), with the sign of a zero component selecting the side of a cut. `Number` keeps a real result and evaluates the complex embedding where the real result is NaN. Currently `elliptic_k`, `elliptic_e`, `lambert_w`, `hermite`, `assoc_legendre`, `bessel_j`, `bessel_y`, `bessel_i`, and `bessel_k` have proved real native kernels only (`Complex<f32>`, `Complex<f64>`, and off-axis `Complex` / `Number` return NaN).
- Discrete arguments: polygamma and zeta-derivative orders and the Lambert branch use `round(Re(argument))` (ties away from zero, fits `i64`).
- Continuous parameters: Bessel orders, Hermite degrees, and Legendre degrees and orders keep their real and imaginary values.
- Exact cells: `Real` and `Complex` return exact values where an identity gives them (integer powers that fit, perfect roots and norms, factorials through 20!, integer logarithms of exact powers, the rational values of `sin_pi` and `cos_pi`, exact `zeta` cells, `bessel_j`/`bessel_i` at zero, exact integer-degree `hermite` and `assoc_legendre` cells, and exact zeros on the axes); other values evaluate the binary64 kernel.

```rust
use num_anafis::{Complex, Numeric, n};

let factorial = n(5).gamma();
let logarithm = n(-1).ln();
let native = Numeric::exp(&1.0_f64);
let root = Complex { re: -1.0_f64, im: 0.0 }.sqrt();
assert_eq!(factorial, n(24));
assert!(logarithm.is_complex() && native > 2.0 && root.im == 1.0);
```
