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
  --exclude LIST     comma-separated function names to skip
  --samples N        samples per function and format (default: 1000000)
  --seed N           seed of the operand generator (default: 0)
  --inputs MODE      mixed, bits, special, hard, range:LOW:HIGH, or
                     exponents:LOW:HIGH (default: mixed)
  --exhaustive       every binary32 operand of a one-argument real function
  --shard K/N        run 1-indexed shard K of N over the operand range
  --fail-fast        stop after the first failing function or format
  --threads N        worker threads (default: available parallelism)
  --list             list the functions and their bounds
  --help             print this text";

/// What the CLI invocation should do.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Run,
    List,
    Help,
}

/// Command-line options.
#[derive(Debug)]
pub struct Options {
    pub names: Vec<String>,
    pub exclude: Vec<String>,
    pub formats: Vec<Format>,
    pub samples: u64,
    pub seed: u64,
    pub inputs: Inputs,
    pub exhaustive: bool,
    pub shard: Option<(u64, u64)>,
    pub fail_fast: bool,
    pub threads: u64,
    pub action: Action,
}

impl Options {
    /// The options of `arguments`, or an error message.
    pub fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            names: Vec::new(),
            exclude: Vec::new(),
            formats: Format::ALL.to_vec(),
            samples: 1_000_000,
            seed: 0,
            inputs: Inputs::Mixed,
            exhaustive: false,
            shard: None,
            fail_fast: false,
            threads: available_parallelism()
                .map_or(1, |count| u64::try_from(count.get()).unwrap_or(1)),
            action: Action::Run,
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
                "--exclude" => {
                    options.exclude.extend(
                        value()?
                            .split(',')
                            .filter(|name| !name.is_empty())
                            .map(str::to_owned),
                    );
                }
                "--samples" => options.samples = number(&value()?)?,
                "--seed" => options.seed = number(&value()?)?,
                "--threads" => options.threads = number::<u64>(&value()?)?.max(1),
                "--inputs" => options.inputs = inputs(&value()?)?,
                "--exhaustive" => options.exhaustive = true,
                "--shard" => options.shard = Some(shard(&value()?)?),
                "--fail-fast" => options.fail_fast = true,
                "--list" => options.action = Action::List,
                "--help" | "-h" => options.action = Action::Help,
                name if name.starts_with('-') => {
                    return Err(format!("unknown option {name}\n\n{USAGE}"));
                }
                name => options.names.push(name.to_owned()),
            }
        }
        Ok(options)
    }

    /// The named functions of `table`, or every function with a proved bound,
    /// minus any `--exclude` entries.
    pub fn select<'table>(
        &self,
        table: &'table [Function],
    ) -> Result<Vec<&'table Function>, String> {
        for name in &self.exclude {
            if !table.iter().any(|function| function.name == name) {
                return Err(format!(
                    "unknown excluded function {name}; --list shows the functions"
                ));
            }
        }
        let chosen: Vec<&'table Function> = if self.names.is_empty() {
            table.iter().filter(|function| function.proved()).collect()
        } else {
            self.names
                .iter()
                .map(|name| {
                    table
                        .iter()
                        .find(|function| function.name == name)
                        .ok_or_else(|| {
                            format!("unknown function {name}; --list shows the functions")
                        })
                })
                .collect::<Result<_, _>>()?
        };
        Ok(chosen
            .into_iter()
            .filter(|function| !self.exclude.iter().any(|name| name == function.name))
            .collect())
    }
}

fn shard(text: &str) -> Result<(u64, u64), String> {
    let Some((index_text, total_text)) = text.split_once('/') else {
        return Err(format!("invalid shard {text}; expected K/N (1 <= K <= N)"));
    };
    let index: u64 = number(index_text)?;
    let total: u64 = number(total_text)?;
    if index == 0 || index > total {
        return Err(format!("invalid shard {text}; expected 1 <= K <= N"));
    }
    Ok((index, total))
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
