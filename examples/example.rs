//! Standalone walkthrough of `num_anafis`: proved-bound real and complex
//! kernels, generic `Numeric` programming, exact multi-tier values, and
//! checked exact arithmetic.
//!
//! Run with: `cargo run --example example`

#![expect(
    clippy::print_stdout,
    reason = "the example prints labeled numeric results"
)]

use core::{any::type_name, f64::consts::PI, num::NonZeroU64};

use num_anafis::{
    Complex, FloatType, IntType, NonZeroU64Ext, Number, Numeric, RationalType, c, i, n, r,
};

fn main() {
    println!("============================================================");
    println!("  num_anafis: Exact Types & Proved-Bound Math Kernels");
    println!("============================================================");

    // 1. Native proved-bound real and complex kernels.
    println!("\n--- 1. Native Real & Complex Kernels ---");
    let x: FloatType = PI / 3.0;
    println!("  FloatType ({})          = {x}", type_name::<FloatType>());
    println!("  Numeric::sin_pi(&0.5)   = {}", Numeric::sin_pi(&0.5_f64));
    println!("  Numeric::erf(&1.0)      = {}", Numeric::erf(&1.0_f64));
    println!("  Numeric::erfcx(&10.0)   = {}", Numeric::erfcx(&10.0_f64));
    println!("  Numeric::dawson(&1.0)   = {}", Numeric::dawson(&1.0_f64));
    println!("  Numeric::lgamma(&pi/3)  = {}", Numeric::lgamma(&x));
    println!("  Numeric::digamma(&1.0)  = {}", Numeric::digamma(&1.0_f64));

    let z = Complex {
        re: 1.0_f64,
        im: 0.5,
    };
    let z_exp = z.exp();
    let z_faddeeva = z.faddeeva();
    let z_gamma = z.gamma();
    println!("  exp(1 + 0.5i)           = {} + {}i", z_exp.re, z_exp.im);
    println!(
        "  faddeeva(1 + 0.5i)      = {} + {}i",
        z_faddeeva.re, z_faddeeva.im
    );
    println!(
        "  gamma(1 + 0.5i)         = {} + {}i",
        z_gamma.re, z_gamma.im
    );

    // 2. Generic programming over `Numeric`.
    println!("\n--- 2. Generic Functions over Numeric ---");
    let real_norm = trig_identity(&0.75_f64);
    let complex_norm = trig_identity(&Complex {
        re: 0.75_f64,
        im: 0.25,
    });
    let number_norm = trig_identity(&r(1, 2));
    println!("  hypot(sin, cos) [f64]     = {real_norm}");
    println!(
        "  hypot(sin, cos) [Complex] = {} + {}i",
        complex_norm.re, complex_norm.im
    );
    println!("  hypot(sin, cos) [Number]  = {number_norm}");

    // 3. Exact multi-tier numbers (Int -> Rational -> Float -> Complex).
    println!("\n--- 3. Exact Multi-Tier Numbers ---");
    let int_val: IntType = 42;
    println!(
        "  IntType ({})              = {int_val}",
        type_name::<IntType>()
    );
    println!("  RationalType ({})", type_name::<RationalType>());
    println!("  n(2) / n(3)             = {}", n(2) / n(3));
    println!("  r(4, 9).sqrt()          = {}", r(4, 9).sqrt());
    println!("  r(-4, 9).sqrt()         = {}", r(-4, 9).sqrt());
    println!("  c(3, 4)                 = {}", c(3, 4));
    println!("  i() * i()               = {}", i() * i());
    println!("  n(5).gamma()            = {}", n(5).gamma());
    println!("  n(-1).ln()              = {}", n(-1).ln());
    println!(
        "  n(2.0).is_float/is_int  = {}/{}",
        n(2.0).is_float(),
        n(2.0).is_int()
    );

    // 4. Checked exact arithmetic and NonZeroU64 helpers.
    println!("\n--- 4. Checked Exact Arithmetic ---");
    println!(
        "  1/3 + 1/6               = {}",
        format_checked(r(1, 3).checked_add(&r(1, 6)))
    );
    println!(
        "  i64::MAX + 1            = {}",
        format_checked(n(i64::MAX).checked_add(&n(1)))
    );
    println!(
        "  3^40                    = {}",
        format_checked(n(3).checked_pow(&n(40)))
    );
    println!(
        "  1 / 0                   = {}",
        format_checked(n(1).checked_div(&n(0)))
    );
    if let (Some(a), Some(b)) = (NonZeroU64::new(48), NonZeroU64::new(18)) {
        println!("  gcd(48, 18)             = {}", a.gcd(b.get()));
        if let Some(lcm) = a.lcm(b) {
            println!("  lcm(48, 18)             = {lcm}");
        }
    }
}

/// Evaluate $\sqrt{\sin^2 x + \cos^2 x}$ generically over any `Numeric` type.
fn trig_identity<T: Numeric>(value: &T) -> T {
    let (sine, cosine) = value.sin_cos();
    sine.hypot(&cosine)
}

/// Render a checked `Number` result, naming a native-capacity failure.
fn format_checked(value: Option<Number>) -> String {
    value.map_or_else(
        || String::from("exceeds native capacity"),
        |number| number.to_string(),
    )
}
