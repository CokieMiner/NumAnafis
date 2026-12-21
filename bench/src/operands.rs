//! Operand sets: binary64 values of each domain, narrowed for binary32 and
//! paired for the complex formats.

use num_anafis::{Complex, Numeric};

/// Operands per benchmark.
pub const COUNT: usize = 1024;

/// A set of real operands; the complex formats take moderate components in
/// every domain except `Quarter`, `Order`, `SmallOrder`, and `Zero`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Domain {
    /// $[2^{-10}, 2^6)$ with full fractions and both signs.
    Moderate,
    /// The magnitudes of `Moderate`.
    Positive,
    /// `Moderate` divided by 4: exponents that keep $10^x$ and $x^y$ finite in
    /// binary32.
    Quarter,
    /// $(-1, 1)$, uniform.
    Unit,
    /// $[0, 1)$, uniform.
    Inside,
    /// $1 + |x|$ in $(1, 65)$.
    Above,
    /// $\pm(1 + |x|)$, outside $[-1, 1]$.
    Outside,
    /// `Moderate` divided by 64: small operands of $\ln(1 + x)$.
    Shifted,
    /// Integer orders $\lbrace 3, \dots, 34\rbrace$ for higher-order `polygamma`,
    /// `zeta_deriv`, `hermite`, and `assoc_legendre`.
    Order,
    /// Small nonnegative integer orders $\lbrace 0, 1, 2, 3\rbrace$.
    SmallOrder,
    /// Zero branch parameter $k = 0$.
    Zero,
}

impl Domain {
    /// `COUNT` binary64 operands of the domain from one xorshift sequence.
    #[must_use]
    pub fn reals(self) -> Vec<f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        (0..COUNT)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let word = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
                let moderate = f64::from_bits(
                    (word & 0x800f_ffff_ffff_ffff) | ((1013 + ((word >> 59) & 15)) << 52),
                );
                let fraction =
                    f64::from_bits((word & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000) - 1.0;
                match self {
                    Self::Moderate => moderate,
                    Self::Positive => moderate.abs(),
                    Self::Quarter => moderate / 4.0,
                    Self::Unit => fraction.copysign(moderate),
                    Self::Inside => fraction,
                    Self::Above => 1.0 + moderate.abs(),
                    Self::Outside => (1.0 + moderate.abs()).copysign(moderate),
                    Self::Shifted => moderate / 64.0,
                    Self::Order => u8::try_from(3 + (word >> 59)).map_or(3.0, f64::from),
                    Self::SmallOrder => u8::try_from(word >> 62).map_or(0.0, f64::from),
                    Self::Zero => 0.0,
                }
            })
            .collect()
    }
}

/// A native format with operands for every domain.
pub trait Format: Numeric + Copy {
    /// `COUNT` operands of `domain`.
    #[must_use]
    fn operands(domain: Domain) -> Vec<Self>;

    /// Each operand of `left` with the next operand of `right`.
    #[must_use]
    fn pairs(left: Domain, right: Domain) -> Vec<(Self, Self)> {
        let second = Self::operands(right);
        Self::operands(left)
            .into_iter()
            .zip(second.iter().copied().cycle().skip(1))
            .collect()
    }

    /// Each operand of `first` with the next of `second` and the one after of `third`.
    #[must_use]
    fn triples(first: Domain, second: Domain, third: Domain) -> Vec<(Self, Self, Self)> {
        let one = Self::operands(first);
        let two = Self::operands(second);
        let three = Self::operands(third);
        one.iter()
            .zip(two.iter().cycle().skip(1))
            .zip(three.iter().cycle().skip(2))
            .map(|((&a, &b), &c)| (a, b, c))
            .collect()
    }
}

impl Format for f64 {
    fn operands(domain: Domain) -> Vec<Self> {
        domain.reals()
    }
}

impl Format for f32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 operand to the nearest binary32 value"
    )]
    fn operands(domain: Domain) -> Vec<Self> {
        domain
            .reals()
            .into_iter()
            .map(|value| value as Self)
            .collect()
    }
}

/// Moderate components, divided by 4 for `Quarter` and real integer orders for
/// `Order`; the imaginary part is the operand 509 places later.
impl Format for Complex<f64> {
    fn operands(domain: Domain) -> Vec<Self> {
        if matches!(domain, Domain::Order | Domain::SmallOrder | Domain::Zero) {
            return domain
                .reals()
                .into_iter()
                .map(|re| Self { re, im: 0.0 })
                .collect();
        }
        let values = if matches!(domain, Domain::Quarter) {
            Domain::Quarter.reals()
        } else {
            Domain::Moderate.reals()
        };
        values
            .iter()
            .zip(values.iter().cycle().skip(509))
            .map(|(&re, &im)| Self { re, im })
            .collect()
    }
}

impl Format for Complex<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to the nearest binary32 value"
    )]
    fn operands(domain: Domain) -> Vec<Self> {
        Complex::<f64>::operands(domain)
            .into_iter()
            .map(|value| Self {
                re: value.re as f32,
                im: value.im as f32,
            })
            .collect()
    }
}
