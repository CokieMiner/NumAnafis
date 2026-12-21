//! Error of one result component in ULP of the exact value, and the summary
//! of a run.
//!
//! For an exact value $x$ with $2^e \le |x| < 2^{e+1}$, the unit is
//! $2^{\max(e, e_{\min}) - p + 1}$, so a value at a power of two takes the
//! spacing of the binade above it and subnormal values take the subnormal
//! spacing. Results that are not finite numbers are compared by class:
//! NaN with NaN, an infinity with the same infinity, or with a finite exact
//! value that rounds to it, and a zero with a zero of the same sign. A case
//! may allow NaN for a component whose sign is unresolved on overflow, or
//! inside a documented kernel gate region for that format (the case
//! predicate owns the region definition). With a
//! NaN operand the sign of a zero is not compared: IEEE 754 does not interpret
//! the sign of a NaN, which may decide it. A component with a mixed bound is
//! measured after subtracting its allowance, $2^{-j}$ ULP of its magnitude.

use rug::Float;

use super::{Bound, Components, Native, Operands};

/// Comparison of one component with its exact value.
#[derive(Debug)]
pub enum Outcome {
    /// Finite error in ULP; `subnormal` when $|x| < 2^{e_{\min}}$, `mixed`
    /// when an allowance was subtracted first.
    Error {
        ulp: Float,
        subnormal: bool,
        mixed: bool,
        above_half: bool,
    },
    /// Matching special values.
    Match,
    /// NaN for an overflowing component in a region without a sign guarantee.
    UnresolvedOverflow,
    /// NaN for a finite component rejected by a documented kernel gate.
    GatedNan,
    /// A difference of class or of the sign of a zero.
    Mismatch(&'static str),
}

impl Outcome {
    /// Measure `ours` against the exact value `exact`, less `allowance`;
    /// `nan_operand` when an operand component is NaN, `nan_on_overflow` when
    /// an overflowing component may have an unresolved sign, and `nan_on_gate`
    /// when a documented kernel gate may return NaN for this component.
    pub fn of<T: Native>(
        ours: T,
        exact: &Float,
        nan_operand: bool,
        nan_on_overflow: bool,
        nan_on_gate: bool,
        allowance: Option<&Float>,
    ) -> Self {
        let value = ours.exact();
        if exact.is_nan() || value.is_nan() {
            return if value.is_nan() && exact.is_nan() {
                Self::Match
            } else if value.is_nan() && nan_on_overflow && T::round(exact).to_f64().is_infinite() {
                Self::UnresolvedOverflow
            } else if value.is_nan() && nan_on_gate {
                if T::round(exact).to_f64().is_infinite() {
                    Self::UnresolvedOverflow
                } else {
                    Self::GatedNan
                }
            } else if value.is_nan() {
                Self::Mismatch("NaN for a number")
            } else {
                Self::Mismatch("a number for NaN")
            };
        }
        if exact.is_infinite() || value.is_infinite() {
            let rounded = T::round(exact).exact();
            return if rounded.is_infinite() && value.is_infinite() {
                if rounded == value {
                    Self::Match
                } else {
                    Self::Mismatch("infinity of the other sign")
                }
            } else if value.is_infinite() {
                Self::Mismatch("infinity for a finite value")
            } else {
                Self::Mismatch("a finite value for an infinity")
            };
        }
        if exact.is_zero() && value.is_zero() {
            return if nan_operand || exact.is_sign_negative() == value.is_sign_negative() {
                Self::Match
            } else {
                Self::Mismatch("zero of the other sign")
            };
        }
        let mut ulp = Float::with_val(T::REFERENCE + T::PRECISION, &value - exact);
        ulp.abs_mut();
        let unit = T::unit(exact);
        let above_half = ulp > Float::with_val(2, Float::i_exp(1, unit - 1));
        if let Some(margin) = allowance {
            ulp -= margin;
            if ulp.is_sign_negative() {
                ulp = Float::new(64);
            }
        }
        ulp >>= unit;
        Self::Error {
            ulp: Float::with_val(64, &ulp),
            subnormal: T::is_subnormal_exact(exact),
            mixed: allowance.is_some(),
            above_half,
        }
    }
}

/// Where a component came from: the encodings of the operands and the result,
/// the component, and its exact value.
#[derive(Clone, Debug)]
pub struct Site {
    pub operands: Operands<u64>,
    pub result: Components<u64>,
    pub component: usize,
    pub exact: Float,
}

/// Statistics of the components measured in one run.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub samples: u64,
    pub components: u64,
    /// Components with an error above 0.5 ULP: not correctly rounded.
    pub above_half: u64,
    /// The largest error in ULP among components with a normal exact value,
    /// with its site.
    pub normal: Option<(Float, Site)>,
    /// The same among components with a subnormal or zero exact value.
    pub subnormal: Option<(Float, Site)>,
    /// The same among components with a mixed bound, net of the allowance.
    pub mixed: Option<(Float, Site)>,
    /// The same among those with a subnormal or zero exact value.
    pub mixed_subnormal: Option<(Float, Site)>,
    pub mismatches: u64,
    pub unresolved_overflows: u64,
    pub gated_nans: u64,
    /// The first difference of class, with its reason.
    pub first_mismatch: Option<(&'static str, Site)>,
    /// The largest error observed under a regional bound, with its limit and site.
    pub regional_max: Option<(Bound, Float, Site)>,
    /// The first error above a regional bound, with its operands and limit.
    pub regional_violation: Option<(Bound, Float, Site)>,
    pub regional_components: u64,
}

impl Summary {
    pub fn record(&mut self, outcome: Outcome, site: Site, regional: Option<Bound>) {
        self.components += 1;
        self.regional_components += u64::from(regional.is_some());
        match outcome {
            Outcome::Match => {}
            Outcome::UnresolvedOverflow => self.unresolved_overflows += 1,
            Outcome::GatedNan => self.gated_nans += 1,
            Outcome::Mismatch(reason) => {
                self.mismatches += 1;
                if self.first_mismatch.is_none() {
                    self.first_mismatch = Some((reason, site));
                }
            }
            Outcome::Error {
                ulp,
                subnormal,
                mixed,
                above_half,
            } => {
                self.above_half += u64::from(above_half);
                if let Some(bound) = regional {
                    if self.regional_violation.is_none() && !bound.admits(&ulp) {
                        self.regional_violation = Some((bound, ulp.clone(), site.clone()));
                    }
                    if self
                        .regional_max
                        .as_ref()
                        .is_none_or(|(_, current, _)| ulp > *current)
                    {
                        self.regional_max = Some((bound, ulp, site));
                    }
                    return;
                }
                let worst = if mixed && subnormal {
                    &mut self.mixed_subnormal
                } else if mixed {
                    &mut self.mixed
                } else if subnormal {
                    &mut self.subnormal
                } else {
                    &mut self.normal
                };
                if worst.as_ref().is_none_or(|(current, _)| ulp > *current) {
                    *worst = Some((ulp, site));
                }
            }
        }
    }

    pub fn merge(&mut self, other: Self) {
        self.samples += other.samples;
        self.components += other.components;
        self.above_half += other.above_half;
        self.mismatches += other.mismatches;
        self.unresolved_overflows += other.unresolved_overflows;
        self.gated_nans += other.gated_nans;
        self.regional_components += other.regional_components;
        if self.first_mismatch.is_none() {
            self.first_mismatch = other.first_mismatch;
        }
        if self.regional_violation.is_none() {
            self.regional_violation = other.regional_violation;
        }
        if let Some(candidate) = other.regional_max
            && self
                .regional_max
                .as_ref()
                .is_none_or(|(_, current, _)| candidate.1 > *current)
        {
            self.regional_max = Some(candidate);
        }
        for (mine, theirs) in [
            (&mut self.normal, other.normal),
            (&mut self.subnormal, other.subnormal),
            (&mut self.mixed, other.mixed),
            (&mut self.mixed_subnormal, other.mixed_subnormal),
        ] {
            if let Some(candidate) = theirs
                && mine.as_ref().is_none_or(|current| candidate.0 > current.0)
            {
                *mine = Some(candidate);
            }
        }
    }
}
