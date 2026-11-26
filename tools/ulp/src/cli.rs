//! Command-line options and the selection of functions.

use core::{fmt::Display, str::FromStr};
use std::thread::available_parallelism;

use super::{Format, Function, Inputs};

/// The help text.
pub const USAGE: &str = "\
usage: num_anafis_ulp [FUNCTION...] [OPTIONS]

Measures the named functions (default: every function with a proved bound).

options:
  --formats LIST     comma-separated subset of f32,f64,c32,c64 (default: all)
  --samples N        samples per function and format (default: 1000000)
  --seed N           seed of the operand generator (default: 0)
  --inputs MODE      mixed, bits, special, hard, range:LOW:HIGH, or
                     exponents:LOW:HIGH (default: mixed)
  --exhaustive       every binary32 operand of a one-argument real function
  --threads N        worker threads (default: available parallelism)
  --list             list the functions and their bounds
  --help             print this text";

/// Command-line options.
#[derive(Debug)]
pub struct Options {
    pub names: Vec<String>,
    pub formats: Vec<Format>,
    pub samples: u64,
    pub seed: u64,
    pub inputs: Inputs,
    pub exhaustive: bool,
    pub threads: u64,
    pub list: bool,
    pub help: bool,
}

impl Options {
    /// The options of `arguments`, or an error message.
    pub fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            names: Vec::new(),
            formats: Format::ALL.to_vec(),
            samples: 1_000_000,
            seed: 0,
            inputs: Inputs::Mixed,
            exhaustive: false,
            threads: available_parallelism()
                .map_or(1, |count| u64::try_from(count.get()).unwrap_or(1)),
            list: false,
            help: false,
        };
        while let Some(argument) = arguments.next() {
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| format!("{argument} needs a value"))
            };
            match argument.as_str() {
                "--formats" => {
                    options.formats = value()?
                        .split(',')
                        .map(Format::parse)
                        .collect::<Result<_, _>>()?;
                }
                "--samples" => options.samples = number(&value()?)?,
                "--seed" => options.seed = number(&value()?)?,
                "--threads" => options.threads = number::<u64>(&value()?)?.max(1),
                "--inputs" => options.inputs = inputs(&value()?)?,
                "--exhaustive" => options.exhaustive = true,
                "--list" => options.list = true,
                "--help" | "-h" => options.help = true,
                name if name.starts_with('-') => {
                    return Err(format!("unknown option {name}\n\n{USAGE}"));
                }
                name => options.names.push(name.to_owned()),
            }
        }
        Ok(options)
    }

    /// The named functions of `table`, or every function with a proved bound.
    pub fn select<'table>(
        &self,
        table: &'table [Function],
    ) -> Result<Vec<&'table Function>, String> {
        if self.names.is_empty() {
            return Ok(table.iter().filter(|function| function.proved()).collect());
        }
        self.names
            .iter()
            .map(|name| {
                table
                    .iter()
                    .find(|function| function.name == name)
                    .ok_or_else(|| format!("unknown function {name}; --list shows the functions"))
            })
            .collect()
    }
}

fn inputs(text: &str) -> Result<Inputs, String> {
    let parts: Vec<&str> = text.split(':').collect();
    match parts.as_slice() {
        ["mixed"] => Ok(Inputs::Mixed),
        ["bits"] => Ok(Inputs::Bits),
        ["special"] => Ok(Inputs::Special),
        ["hard"] => Ok(Inputs::Hard),
        ["range", first, last] => {
            let (low, high): (f64, f64) = (number(first)?, number(last)?);
            if low < high && (high - low).is_finite() {
                Ok(Inputs::Range(low, high))
            } else {
                Err(format!("empty or unbounded range {text}"))
            }
        }
        ["exponents", first, last] => {
            let (low, high) = (number(first)?, number(last)?);
            if low < high {
                Ok(Inputs::Exponents(low, high))
            } else {
                Err(format!("empty exponent range {text}"))
            }
        }
        _ => Err(format!("unknown input mode {text}")),
    }
}

fn number<T: FromStr<Err: Display>>(text: &str) -> Result<T, String> {
    text.replace('_', "")
        .parse()
        .map_err(|error| format!("not a number: {text} ({error})"))
}
