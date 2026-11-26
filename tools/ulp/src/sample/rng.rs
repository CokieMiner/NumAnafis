//! The operand generator.

/// `SplitMix64` (Steele, Lea, and Flood, OOPSLA 2014) started from the seed and
/// the sample index.
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    pub const fn new(seed: u64, index: u64) -> Self {
        Self(seed ^ index.wrapping_mul(0xd1b5_4a32_d192_ed03))
    }

    /// `(first, second)` in a random order, each component with a random sign.
    pub const fn arranged(&mut self, first: f64, second: f64) -> (f64, f64) {
        let ordered = if self.next() & 1 == 0 {
            (first, second)
        } else {
            (second, first)
        };
        self.signed_pair(ordered)
    }

    /// `(first, second)` with independent random signs.
    pub const fn signed_pair(&mut self, (first, second): (f64, f64)) -> (f64, f64) {
        let signs = self.next();
        (
            if signs & 1 == 0 { first } else { -first },
            if signs & 2 == 0 { second } else { -second },
        )
    }

    /// `power` with an exponent uniform in `[low, high)`.
    pub fn power_in(&mut self, low: i32, high: i32) -> f64 {
        let exponent = self.between(low, high);
        self.power(exponent)
    }

    /// A binary64 value $\pm(1 + f)2^e$ with a random sign and fraction, for
    /// the exponent $e$ clamped to $[-1074, 1023]$; below $-1022$ the
    /// subnormal grid truncates $f$.
    pub fn power(&mut self, exponent: i32) -> f64 {
        let word = self.next();
        let (sign, fraction) = (word & 0x8000_0000_0000_0000, word & 0x000f_ffff_ffff_ffff);
        let binade = exponent.clamp(-1074, 1023);
        if binade >= -1022 {
            f64::from_bits(sign | fraction | (u64::from((binade + 1023).cast_unsigned()) << 52))
        } else {
            let significand = fraction | 0x0010_0000_0000_0000;
            f64::from_bits(sign | (significand >> (-1022 - binade).cast_unsigned()))
        }
    }

    /// `value` moved by a number of encodings uniform in `[-reach, reach]`.
    pub fn neighbour(&mut self, value: f64, reach: i64) -> f64 {
        let span = reach.unsigned_abs().saturating_mul(2).saturating_add(1);
        let steps = i64::try_from(self.next() % span)
            .unwrap_or(0)
            .wrapping_sub(reach);
        f64::from_bits(value.to_bits().wrapping_add_signed(steps))
    }

    /// A uniformly chosen element of `items`, or `T::default()` if empty.
    pub fn pick<T: Copy + Default>(&mut self, items: &[T]) -> T {
        u64::try_from(items.len())
            .ok()
            .filter(|&len| len > 0)
            .and_then(|len| usize::try_from(self.next() % len).ok())
            .and_then(|index| items.get(index).copied())
            .unwrap_or_default()
    }

    /// Uniform integer in `[low, high)`.
    pub fn between(&mut self, low: i32, high: i32) -> i32 {
        let span = u64::try_from(i64::from(high) - i64::from(low))
            .unwrap_or(1)
            .max(1);
        low.saturating_add(i32::try_from(self.next() % span).unwrap_or(0))
    }

    /// Uniform in $[0, 1)$, on the grid $2^{-53}$.
    pub fn unit(&mut self) -> f64 {
        f64::from_bits(0x3ff0_0000_0000_0000 | (self.next() >> 12)) - 1.0
    }

    /// Common power-of-two scale for two-argument complex kernels (`hypot`,
    /// `atan2`), including the fast-path edges near $\pm 190$.
    pub fn two_arg_scale(&mut self) -> f64 {
        match self.next() % 4 {
            0 => 2.0_f64.powi(self.between(-1000, 1000)),
            1 => 2.0_f64.powi(self.between(186, 195) * if self.next() & 1 == 0 { 1 } else { -1 }),
            _ => 1.0,
        }
    }

    pub const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^ (word >> 31)
    }
}
