//! The real Lambert $W$ function ($W_{0}$ and $W_{-1}$): table entry, Arb
//! reference (`lambert.md`), and hard operands.

use num_anafis::Numeric;
use rug::{Float, float::Special};

use super::{Ball, Bound, Draw, Function, Operands, Rng};

/// $-\operatorname{RN_{64}}(1/e)$ (strictly below $-1/e$) and nearest
/// in-domain binary64 / binary32 values above $-1/e$.
const BELOW64: f64 = f64::from_bits(0xbfd7_8b56_362c_ef38);
const ABOVE64: f64 = f64::from_bits(0xbfd7_8b56_362c_ef37);
const ABOVE32: f64 = f64::from_bits(0xbfd7_8b56_2000_0000);

/// Regime boundaries of `lambert.rs`.
const EDGES: [f64; 10] = [
    BELOW64,
    ABOVE64,
    ABOVE32,
    -0.25,
    -1.0 / 128.0,
    -1.0 / 512.0,
    0.0,
    1.0 / 512.0,
    1.0 / 128.0,
    4.0,
];

/// Branch-parameter edge values exercising rounding ties and invalid branches.
const BRANCH_EDGES: [f64; 8] = [0.0, -0.49, 0.49, -0.5, -1.0, -1.49, 0.5, -1.5];

impl Function {
    /// Real Lambert $W$ ($W_{0}$ and $W_{-1}$).
    pub fn lambert() -> Vec<Self> {
        vec![Self {
            name: "lambert_w",
            real: Some(
                real!([x, branch] => Numeric::lambert_w(&x, &branch), |precision| {
                    real_lambert(x.to_f64(), branch.to_f64(), precision)
                })
                .bounded(Bound::half_plus(18), Bound::half_plus(7))
                .hard(hard_lambert),
            ),
            complex: None,
        }]
    }
}

/// Real $W_{k}(x)$ via Arb (`arb_lambertw`), with $k = \operatorname{round}(b)$,
/// ties away from zero.
fn real_lambert(x: f64, branch: f64, precision: u32) -> Float {
    let flags = if branch > -0.5 && branch < 0.5 {
        0
    } else if branch > -1.5 && branch <= -0.5 {
        1
    } else {
        return Float::with_val(precision, Special::Nan);
    };
    if x <= BELOW64 || x.is_nan() {
        return Float::with_val(precision, Special::Nan);
    }
    if flags == 0 {
        if x.is_infinite() {
            return Float::with_val(precision, Special::Infinity);
        }
        if x == 0.0 {
            return Float::with_val(precision, x);
        }
    } else {
        if x > 0.0 {
            return Float::with_val(precision, Special::Nan);
        }
        if x == 0.0 {
            return Float::with_val(precision, Special::NegInfinity);
        }
    }
    Ball::converge(precision, precision, |working| {
        Ball::of(x).lambertw(flags, working)
    })
}

/// Hard operands of real $W_{k}(x)$: near $-1/e$ in binary64 and binary32,
/// every region boundary, near zero and subnormals, large $W_{0}$ inputs, and
/// tiny negative $W_{-1}$ inputs.
fn hard_lambert(rng: &mut Rng, draw: Draw) -> Operands<f64> {
    let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
    let branch = match rng.next() % 10 {
        0..=4 => 0.0,
        5..=8 => -1.0,
        _ => rng.pick(&BRANCH_EDGES),
    };
    let x = if branch <= -0.5 && branch > -1.5 {
        match rng.next() % 8 {
            0 => rng.neighbour(ABOVE64, reach),
            1 => rng.neighbour(ABOVE32, reach),
            2 => 0.117_879_441_17_f64.mul_add(-rng.unit(), -0.25),
            3 => rng.neighbour(-0.25, reach),
            4 => -rng.power_in(-20, -2).abs(),
            5 => -rng.power_in(-1074, -20).abs(),
            6 => -rng.power_in(-149, -126).abs(),
            _ => draw(rng),
        }
    } else {
        match rng.next() % 10 {
            0 => rng.neighbour(ABOVE64, reach),
            1 => rng.neighbour(ABOVE32, reach),
            2 => {
                let edge = rng.pick(&EDGES);
                rng.neighbour(edge, reach)
            }
            3 => 0.117_879_441_17_f64.mul_add(-rng.unit(), -0.25),
            4 => -rng.power_in(-9, -2).abs(),
            5 => rng.power_in(-1074, -9),
            6 => rng.power_in(-9, 2).abs(),
            7 => rng.power_in(2, 1023).abs(),
            8 => rng.power_in(-149, 127).abs(),
            _ => draw(rng),
        }
    };
    [x, branch, 0.0, 0.0, 0.0, 0.0]
}
