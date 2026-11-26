//! Divisor arithmetic and exact roots of nonzero native unsigned integers.

/// Greatest common divisors, cofactors, least common multiples, fraction
/// reduction, and exact roots for [`NonZeroU64`](core::num::NonZeroU64).
///
/// The kernels use native integers and are independent of the numeric backend.
/// A divisor of a nonzero value is nonzero, and so is the exact quotient by it;
/// the result types carry both facts.
pub trait NonZeroU64Ext: Sized {
    /// $\gcd(a, b)$ for $a =$ `self` and $b =$ `other`, by Euclid's algorithm,
    /// with $\gcd(a, 0) = a$.
    #[must_use]
    fn gcd(self, other: u64) -> Self;

    /// The cofactors $(a/g, b/g)$ of $g = \gcd(a, b)$ for $a =$ `self` and
    /// $b =$ `other`. They are coprime, and
    /// $\operatorname{lcm}(a, b) = a\thinspace(b/g) = b\thinspace(a/g)$.
    #[must_use]
    fn cofactors(self, other: Self) -> (Self, Self);

    /// $\operatorname{lcm}(a, b)$, or `None` when it exceeds `u64::MAX`.
    #[must_use]
    fn lcm(self, other: Self) -> Option<Self>;

    /// The lowest terms $(n/g, d/g)$ of $n/d$ for $d =$ `self`,
    /// $n =$ `numerator`, and $g = \gcd(|n|, d)$.
    #[must_use]
    fn reduce(self, numerator: i128) -> (i128, Self);

    /// $\sqrt{a}$ for $a =$ `self`, or `None` when $a$ is not a perfect square.
    #[must_use]
    fn perfect_square(self) -> Option<Self>;

    /// $a^{1/3}$ for $a =$ `self`, or `None` when $a$ is not a perfect cube.
    #[must_use]
    fn perfect_cube(self) -> Option<Self>;
}
