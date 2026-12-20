//! Hard operands of the real Lambert $W$ function ($W_{0}$ and $W_{-1}$).

use super::{Draw, Operands, Rng};

/// $-\operatorname{RN_{64}}(1/e)$ and $-\operatorname{RN_{32}}(1/e)$.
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

/// Hard operand generators of the Lambert family.
#[derive(Clone, Copy, Debug)]
pub struct LambertHard;

impl LambertHard {
    /// Hard operands of real $W_{k}(x)$: near the branch point $-1/e$ (both
    /// binary64 and binary32 neighbours), every region boundary, near zero and
    /// subnormals, large $W_{0}$ inputs, and tiny negative $W_{-1}$ inputs.
    pub fn lambert(rng: &mut Rng, draw: Draw) -> Operands<f64> {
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
}
