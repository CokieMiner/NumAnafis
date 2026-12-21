//! The run of one case in one format: operands split across worker threads,
//! each sample evaluated by the kernel and the reference.

use core::array;
use std::thread::scope;

use rug::{Complex as Mpc, Float};

use super::{Bound, Case, Native, Operands, Options, Outcome, Reference, Rng, Site, Summary};

impl Summary {
    /// Measure `case` in format `T` over the requested operands, in parallel.
    pub fn measure<T: Native>(case: &Case, options: &Options) -> Self {
        let total = if options.exhaustive {
            1_u64 << 32
        } else {
            options.samples
        };
        let (range_start, range_end) = match options.shard {
            Some((index, count)) => (
                (total * (index - 1)).div_euclid(count),
                (total * index).div_euclid(count),
            ),
            None => (0, total),
        };
        let span = range_end - range_start;
        let threads = options.threads.min(span.max(1));
        scope(|pool| {
            #[expect(
                clippy::needless_collect,
                reason = "every worker starts before the first join"
            )]
            let workers: Vec<_> = (0..threads)
                .map(|worker| {
                    pool.spawn(move || {
                        let mut summary = Self::default();
                        for index in range_start + (span * worker).div_euclid(threads)
                            ..range_start + (span * (worker + 1)).div_euclid(threads)
                        {
                            let components = if options.exhaustive {
                                array::from_fn(|component| {
                                    T::from_word(if component == 0 { index } else { 0 })
                                })
                            } else {
                                options
                                    .inputs
                                    .operands::<T>(case, &mut Rng::new(options.seed, index))
                            };
                            evaluate(case, &components, &mut summary);
                        }
                        summary
                    })
                })
                .collect();
            workers
                .into_iter()
                .fold(Self::default(), |mut all, worker| {
                    all.merge(worker.join().expect("a measuring thread panicked"));
                    all
                })
        })
    }
}

/// Evaluate one sample and record each result component.
fn evaluate<T: Native>(case: &Case, components: &Operands<T>, summary: &mut Summary) {
    let ours = T::evaluate(case, components);
    let values = components.map(Native::exact);
    let regional = case
        .regional
        .map(|select| (select, values.each_ref().map(Float::to_f64)));
    let nan_operand = values.iter().any(Float::is_nan);
    let [first, second, third, fourth, fifth, sixth] = values;
    let (references, magnitudes): ([Float; 2], [Option<Float>; 2]) = match case.reference {
        Reference::Real(reference) => {
            let magnitudes = case.magnitude.map_or([None, None], |magnitude| {
                let arguments =
                    [&first, &second, &third].map(|part| Mpc::with_val(T::PRECISION, (part, 0)));
                magnitude(&arguments, T::REFERENCE)
            });
            (
                [
                    reference(&[first, second, third], T::REFERENCE),
                    Float::new(T::REFERENCE),
                ],
                magnitudes,
            )
        }
        Reference::Complex(reference) => {
            let arguments = [(first, second), (third, fourth), (fifth, sixth)]
                .map(|parts| Mpc::with_val(T::PRECISION, parts));
            (
                reference(&arguments, T::REFERENCE).into_real_imag().into(),
                case.magnitude.map_or([None, None], |magnitude| {
                    magnitude(&arguments, T::REFERENCE)
                }),
            )
        }
    };
    summary.samples += 1;
    let count = if case.is_complex() { 2 } else { 1 };
    for (component, ((&value, exact), magnitude)) in ours
        .iter()
        .zip(references)
        .zip(magnitudes)
        .enumerate()
        .take(count)
    {
        // The mixed allowance is part of the bound selected by the exact component.
        let bounds = if T::is_subnormal_exact(&exact) {
            case.subnormal
        } else {
            case.bounds
        };
        let mixed = bounds
            .get(T::INDEX)
            .copied()
            .flatten()
            .and_then(Bound::allowance);
        let local = regional
            .and_then(|(select, ref operands)| select(operands, component)?.get(T::INDEX).copied());
        let allowance = magnitude
            .filter(|_| local.is_none())
            .zip(mixed)
            .map(|(size, j)| {
                let binade = size.get_exp().map_or(T::MIN_EXPONENT, |exponent| {
                    (exponent - 1).max(T::MIN_EXPONENT)
                });
                let scale_unit = binade - T::PRECISION.cast_signed() + 1;
                Float::with_val(64, Float::i_exp(1, scale_unit - j))
            });
        let nan_on_overflow = case.nan_on_overflow.is_some_and(|allows_nan| {
            value.to_f64().is_nan() && allows_nan(&components.map(Native::to_f64), component)
        });
        let nan_on_gate = case.nan_on_gate.is_some_and(|allows_nan| {
            value.to_f64().is_nan()
                && allows_nan(&components.map(Native::to_f64), component, T::INDEX)
        });
        summary.record(
            Outcome::of(
                value,
                &exact,
                nan_operand,
                nan_on_overflow,
                nan_on_gate,
                allowance.as_ref(),
            ),
            Site {
                operands: components.map(Native::word),
                result: ours.map(Native::word),
                component,
                exact,
            },
            local,
        );
    }
}
