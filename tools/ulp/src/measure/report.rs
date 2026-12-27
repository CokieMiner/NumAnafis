//! The report of one run: the largest errors with their operands, the share
//! of components above half an ULP, special-value differences, unresolved
//! overflow signs, and the verdict against the proved bounds. Components with a mixed bound report
//! their error beyond the allowance, against the base of the bound, or of the
//! subnormal bound where the exact value is subnormal.

use rug::Float;

use super::{Bound, Case, Native, Site, Summary};

impl Summary {
    /// Print the summary of `case` in format `T`; return whether every bound
    /// holds.
    pub fn report<T: Native>(&self, name: &str, case: &Case) -> bool {
        let format_name = T::format(case.is_complex()).name();
        let bound = case.bounds.get(T::INDEX).copied().flatten();
        let subnormal_bound = case.subnormal.get(T::INDEX).copied().flatten();
        println!(
            "{name} {format_name}: {} samples, {} components",
            self.samples, self.components
        );
        let mut holds = true;
        let allowance_label = |limit: Option<Bound>| {
            limit
                .and_then(Bound::allowance)
                .map_or_else(String::new, |j| format!("error beyond 2^-{j} ULP(S)"))
        };
        let mixed_label = allowance_label(bound);
        let subnormal_label = format!("subnormal {}", allowance_label(subnormal_bound));
        for (label, worst, limit) in [
            ("error", &self.normal, bound),
            ("subnormal error", &self.subnormal, subnormal_bound),
            (mixed_label.as_str(), &self.mixed, bound.map(Bound::net)),
            (
                subnormal_label.as_str(),
                &self.mixed_subnormal,
                subnormal_bound.map(Bound::net),
            ),
        ] {
            let Some((ulp, site)) = worst else { continue };
            let verdict = limit.map_or_else(String::new, |proved: Bound| {
                let admitted = proved.admits(ulp);
                holds &= admitted;
                format!(
                    " (bound {proved}: {})",
                    if admitted { "holds" } else { "VIOLATED" }
                )
            });
            println!("  max {label} {} ULP{verdict}", ulp_text(ulp));
            println!("    at {}", site_text::<T>(name, case, site));
        }
        let percentage = 100.0 * ratio(self.above_half, self.components);
        println!(
            "  above 0.5 ULP before allowances: {} components ({percentage:.4}%)",
            self.above_half
        );
        if let Some((reason, site)) = &self.first_mismatch {
            holds &= bound.is_none();
            println!(
                "  special-value differences: {} ({reason})",
                self.mismatches
            );
            println!("    at {}", site_text::<T>(name, case, site));
        }
        if self.unresolved_overflows != 0 {
            let pct = 100.0 * ratio(self.unresolved_overflows, self.components);
            println!(
                "  unresolved overflow signs: {} components ({pct:.2}%) outside the bounds",
                self.unresolved_overflows
            );
        }
        if self.gated_nans != 0 {
            let pct = 100.0 * ratio(self.gated_nans, self.components);
            println!(
                "  gate-rejected NaNs: {} components ({pct:.2}%) outside the bounds",
                self.gated_nans
            );
        }
        if bound.is_some()
            && self.components > 0
            && self.gated_nans + self.unresolved_overflows == self.components
        {
            holds = false;
            println!(
                "  all components were gate-rejected or unresolved overflows (nothing checked)"
            );
        }
        if self.regional_components != 0 {
            println!(
                "  regional final-result bounds checked on {} components",
                self.regional_components
            );
            if let Some((limit, ulp, site)) = &self.regional_max {
                println!(
                    "    max regional error {} ULP (bound {limit})",
                    ulp_text(ulp)
                );
                println!("      at {}", site_text::<T>(name, case, site));
            }
        }
        if let Some((limit, ulp, site)) = &self.regional_violation {
            holds = false;
            println!(
                "  regional error {} ULP (bound {limit}: VIOLATED)",
                ulp_text(ulp)
            );
            println!("    at {}", site_text::<T>(name, case, site));
        }
        if bound.is_some() {
            println!("  {}", if holds { "ok" } else { "FAILED" });
        }
        holds
    }
}

/// `0.5 + 2^-k` near one half, otherwise six significant digits.
fn ulp_text(ulp: &Float) -> String {
    let excess = Float::with_val(64, ulp - 0.5_f64);
    if excess.is_zero() {
        return "0.5".to_owned();
    }
    if ulp.is_zero() {
        return "0".to_owned();
    }
    let magnitude = Float::with_val(64, excess.abs_ref());
    if magnitude < Float::with_val(64, Float::i_exp(1, -10)) {
        let exponent = -Float::with_val(64, magnitude.log2_ref()).to_f64();
        let sign = if excess.is_sign_negative() { '-' } else { '+' };
        return format!("0.5 {sign} 2^-{exponent:.2}");
    }
    format!("{:.6}", ulp.to_f64())
}

/// `name(operands) = result`, with the exact component value.
fn site_text<T: Native>(name: &str, case: &Case, site: &Site) -> String {
    let value = |word: u64| format!("{:e}", T::from_word(word));
    let operands: Vec<String> = if case.is_complex() {
        site.operands
            .as_chunks::<2>()
            .0
            .iter()
            .take(case.arguments)
            .map(|&[re, im]| format!("({}, {})", value(re), value(im)))
            .collect()
    } else {
        site.operands
            .iter()
            .take(case.arguments)
            .map(|&word| value(word))
            .collect()
    };
    let [c0, c1, c2, c3] = site.result;
    let (result, component) = match case.output_count() {
        4 => (
            format!(
                "(({}, {}), ({}, {}))",
                value(c0),
                value(c1),
                value(c2),
                value(c3)
            ),
            ["first.re ", "first.im ", "second.re ", "second.im "]
                .get(site.component)
                .copied()
                .unwrap_or(""),
        ),
        2 => (
            format!("({}, {})", value(c0), value(c1)),
            if case.is_complex() {
                ["re ", "im "].get(site.component).copied().unwrap_or("")
            } else {
                ["first ", "second "]
                    .get(site.component)
                    .copied()
                    .unwrap_or("")
            },
        ),
        _ => (value(c0), ""),
    };
    format!(
        "{name}({}) = {result}; exact {component}{:.25e}",
        operands.join(", "),
        site.exact
    )
}

#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "a percentage for display"
)]
fn ratio(part: u64, whole: u64) -> f64 {
    part as f64 / whole.max(1) as f64
}
