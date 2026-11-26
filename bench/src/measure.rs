//! Time per call: each operand taken through `black_box`, the outputs kept
//! alive, and the operands counted as items.

use divan::{Bencher, black_box, black_box_drop, counter::ItemsCount};

/// Time per call of functions of one, two, and three operands.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Measure;

impl Measure {
    /// Calls of `function` on each operand.
    pub fn unary<T: Copy, O>(bencher: Bencher<'_, '_>, inputs: &[T], function: impl Fn(T) -> O) {
        let mut outputs: Vec<O> = inputs.iter().map(|&input| function(input)).collect();
        bencher
            .counter(ItemsCount::new(inputs.len()))
            .bench_local(|| {
                for (output, &input) in outputs.iter_mut().zip(inputs) {
                    *output = function(black_box(input));
                }
                black_box_drop(&outputs);
            });
    }

    /// Calls of `function` on each pair.
    pub fn binary<T: Copy, O>(
        bencher: Bencher<'_, '_>,
        inputs: &[(T, T)],
        function: impl Fn(T, T) -> O,
    ) {
        let mut outputs: Vec<O> = inputs
            .iter()
            .map(|&(left, right)| function(left, right))
            .collect();
        bencher
            .counter(ItemsCount::new(inputs.len()))
            .bench_local(|| {
                for (output, &(left, right)) in outputs.iter_mut().zip(inputs) {
                    *output = function(black_box(left), black_box(right));
                }
                black_box_drop(&outputs);
            });
    }

    /// Calls of `function` on each triple.
    pub fn ternary<T: Copy, O>(
        bencher: Bencher<'_, '_>,
        inputs: &[(T, T, T)],
        function: impl Fn(T, T, T) -> O,
    ) {
        let mut outputs: Vec<O> = inputs
            .iter()
            .map(|&(first, second, third)| function(first, second, third))
            .collect();
        bencher
            .counter(ItemsCount::new(inputs.len()))
            .bench_local(|| {
                for (output, &(first, second, third)) in outputs.iter_mut().zip(inputs) {
                    *output = function(black_box(first), black_box(second), black_box(third));
                }
                black_box_drop(&outputs);
            });
    }
}
