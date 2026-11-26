//! Operands and time per call for the benchmarks of `num_anafis`.
//!
//! Every call takes its operands through `black_box`, so each result is one
//! scalar call, not a vectorized loop. Each benchmark runs
//! over the same `COUNT` operands and counts them as items, so divan reports
//! the throughput from which the time per call follows.

mod measure;
mod operands;

pub use measure::Measure;
pub use operands::{COUNT, Domain, Format};
