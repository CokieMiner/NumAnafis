# Numeric types

[`api/`](api/mod.rs) defines the public types, constructors, inherent forwarders,
operators, and checked arithmetic. [`logic/`](logic/mod.rs) contains backend
arithmetic facades, internal representation contracts, exact comparison kernels,
and the [`Numeric`](../traits/numeric.rs) evaluator implementations. [`mod.rs`](mod.rs)
exports the public types through explicit reexports.

| Module | Responsibility |
|---|---|
| [`api/constructors.rs`](api/constructors.rs) | `n`, `r`, `c`, `i`, and primitive conversions |
| [`api/methods.rs`](api/methods.rs) | Inherent forms of every `Numeric` method for `Real`, `Number`, and `Complex<T>` |
| [`api/native.rs`](api/native.rs) | Active integer and floating-point scalar aliases (`IntType`, `FloatType`) |
| [`api/rational.rs`](api/rational.rs) | Reduced rational representation, construction, and projections |
| [`api/real/`](api/real/mod.rs) | Real tiers, operators, checked arithmetic, and comparison |
| [`api/complex/`](api/complex/mod.rs) | `Complex<T>`, exact operators, checked arithmetic, predicates, and the real modulus |
| [`api/number/`](api/number/mod.rs) | Inline evaluator storage, normalization, operators, checked arithmetic, and inspection |
| [`logic/backend/`](logic/backend/mod.rs) | Integer, rational, and floating-point facades; [`native/`](logic/backend/native/mod.rs) implements them (plus `NonZeroU64Ext`) |
| [`logic/interfaces.rs`](logic/interfaces.rs) | Internal representation access (`NumberRepr`, `NumberStorage`, `RealProjection`, `ComplexStorage`, `RationalConstruction`) |
| [`logic/real/`](logic/real/mod.rs) | `Numeric` for `Real` (exact cells, then the binary64 kernel), multiply-add, exact powers, projection, comparison keys, and distances |
| [`logic/complex/`](logic/complex/mod.rs) | `Numeric` for `Complex<Real>` (real axis, exact identities, then the `Complex<f64>` kernel), multiply-add, and exact powers |
| [`logic/number.rs`](logic/number.rs) | `Numeric` for `Number` with real evaluation, discrete order coercion, and principal complex promotion |

## Representations and encapsulation

- `Real`: Stack-resident enum with exact integer (`i64`), reduced rational (`RationalType`), and approximate float (`f64`) tiers. Rational storage carries a `NonZeroU64` denominator; its public accessor is a const `&u64`.
- `Complex<T = Real>`: Struct of two components (`re`, `im`). `Complex` keeps exact components; `Complex<f64>` and `Complex<f32>` are native values whose operators and functions live in `functions/`. `abs()` returns the modulus as a real-valued complex; `Complex::modulus()` returns it as `Real`.
- `Number`: Unified evaluator value wrapping `Real` or `Complex` inline; keeps `NumberRepr` private to its type owner.
- Normalization: Denominator-one rationals reduce to `Real::Int`; positive imaginary zero collapses to `Real`; negative float zero (`-0.0`) is preserved in `Complex`.
- Approximate tiers: Integral floats remain in the float tier; exact integers and rationals stay exact while capacity allows.

## Arithmetic and capacity

- Integer addition, subtraction, and multiplication wrap. Exact division and rational results outside native capacity fall back to the float operation on the projected operands, so operators and evaluator methods do not panic. Complex `*`, `/`, and `mul_add` delegate float-component cases to the proved native scaled Annex G kernels.
- `checked_*` methods return `None` instead of wrapping or projecting.
- Integer and rational projections to `f64` (`to_f64`) and `f32` (`to_f32`) each round once to nearest, ties to even.
- `RationalType::new` and `RationalType::from_parts` return `None` for a zero denominator, and `new` also for a reduced value outside native capacity; `r` returns NaN and a float instead. No public API panics.

## Evaluator dispatch and parameters

- Inherent methods: `Real`, `Number`, and every `Complex<T>` expose each `Numeric` function directly without requiring trait imports.
- Layering: these types add exactness only. Each function applies its exact identities, projects to binary64, and calls the native kernel; domains and special values come from the kernel. Unproved functions return NaN across all tiers.
- Real axis: `Complex` with an exact zero imaginary part evaluates the `Real` function unless its result is NaN for a non-NaN argument; on the imaginary axis odd functions keep an exact zero real part and even functions an exact zero imaginary part.
- Domain promotion: `Number` keeps the real result and evaluates the complex embedding where the real result is NaN for non-NaN arguments; a `(NaN, NaN)` complex result collapses back to a real NaN.
- Discrete parameters: Derivative orders and Lambert branches use `round(Re(argument))` (nearest integer with halfway ties away from zero, fitting `i64`), ignoring `Im(argument)` and keeping the receiver's domain.
- Exact discrete rounding: Rational rounding compares remainders with `ceil(denom / 2)` without float projection; saturated float conversions are rejected.
- Continuous parameters: Beta, power, logarithm, Bessel, Hermite, and Legendre parameters retain continuous real and complex values.
- Exact cells: Integer powers that fit, perfect roots and norms, integer exponentials of 2 and 10, integer logarithms of exact powers, factorials through 20!, the rational values of `sin_pi` and `cos_pi` (Niven), exact `zeta` cells (0, pole 1, negative even integers, small negative odd Bernoulli rationals), `bessel_j`/`bessel_i` at exact zero, exact integer-degree `hermite` (up to degree 32) and `assoc_legendre` (`m > n`, `m = 0` up to degree 24, `x = ±1`) cells, and the values at 0 or 1 of the elementary functions preserve exact tiers; other values project to binary64.

## Testing

[`tests/`](tests/mod.rs) registers dedicated representation, backend, arithmetic, checked, rational, multiply-add, parameter, evaluator-function, and exact-function regression suites.
