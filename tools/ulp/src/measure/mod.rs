//! Measuring: the error of each result component against its exact value,
//! the parallel run over the operands of one case and format, and the report
//! against the proved bounds.

use super::{Bound, Case, Components, Native, Operands, Options, Reference, Rng};

mod outcome;
mod report;
mod run;

pub use outcome::{Outcome, Site, Summary};
