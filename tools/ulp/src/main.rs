//! ULP errors of the `num_anafis` kernels against MPFR, MPC, and Arb.
//!
//! Each function runs on sampled operands in `f32`, `f64`, `Complex<f32>`, and
//! `Complex<f64>`. The reference is the exact value rounded to 128 bits for
//! binary32 and 256 bits for binary64 (Fousse et al., *MPFR*, ACM TOMS 33(2),
//! 2007; Enge, Gastineau, Théveny, and Zimmermann, *MPC*; Johansson, *Arb*,
//! IEEE Trans. Comput. 66(8), 2017). Errors are per component, in ULP of the
//! exact value, and are checked against the proved bounds of `docs/BOUNDS.md`;
//! a component with a mixed bound is measured beyond its allowance, a fraction
//! of an ULP of a stated magnitude. Sampling only finds counterexamples; the
//! bounds are proved beside each kernel.
//!
//! ```text
//! cargo run --release -p num_anafis_ulp -- [FUNCTION...] [OPTIONS]
//! ```
//!
//! | Module | Contents |
//! |---|---|
//! | `arb` | Safe FLINT 3 / Arb FFI wrapper (`Ball` and `Disc`) |
//! | `case` | `Function`, `Case`, `Bound`, `Reference`, and the table registry |
//! | `cli` | The options and the selection of functions |
//! | `families` | Measured families: bounds, references, and hard operands |
//! | `measure` | The error of each component, the parallel run, and the report |
//! | `native` | The native formats and their exact MPFR values |
//! | `sample` | Counter-based RNG and input modes |

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the tool reports on the standard streams"
)]

mod arb;
#[macro_use]
mod case;
mod cli;
mod families;
mod measure;
mod native;
mod sample;

use std::{env::args, process::ExitCode};

use arb::{Ball, Disc};
use case::{Bound, Case, Function, Reference};
use cli::{Action, Options, USAGE};
use measure::Summary;
use native::{Components, Format, Native, Operands};
use sample::{Draw, Hard, Inputs, Rng};

fn main() -> ExitCode {
    let options = match Options::parse(args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    if options.action == Action::Help {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let table = Function::table();
    if options.action == Action::List {
        Function::list(&table);
        return ExitCode::SUCCESS;
    }
    let selected = match options.select(&table) {
        Ok(selected) => selected,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::FAILURE;
        }
    };
    let mut failed = false;
    'outer: for function in selected {
        for case in [function.real, function.complex].iter().flatten() {
            if options.exhaustive && (case.is_complex() || case.arguments != 1) {
                continue;
            }
            if options.formats.contains(&f32::format(case.is_complex())) {
                failed |=
                    !Summary::measure::<f32>(case, &options).report::<f32>(function.name, case);
                if failed && options.fail_fast {
                    break 'outer;
                }
            }
            if !options.exhaustive && options.formats.contains(&f64::format(case.is_complex())) {
                failed |=
                    !Summary::measure::<f64>(case, &options).report::<f64>(function.name, case);
                if failed && options.fail_fast {
                    break 'outer;
                }
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
