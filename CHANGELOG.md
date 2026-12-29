# Changelog

All notable changes to `num_anafis` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version 0.1.0 predates this file; its features are those of the first published
release: exact integers and reduced rationals over an i64 backend, proved-bound
elementary and special kernels, real and complex components, and `Numeric`.

---

## Index
- [0.2.0](#020---2026-12-29)

---

## [0.2.0] - 2026-12-29

Exact integer arithmetic no longer wraps. When the exact result does not fit,
the operation promotes to the float tier instead of returning a wrong integer.

This is a minor bump, not a patch, because the values returned by `Add`, `Sub`
and `Mul` change for overflowing inputs:

```text
4 * 2^62      0.1.0 -> 0
4 * 2^62      0.2.0 -> 2^64, in the float tier
```

### Changed
- **One policy everywhere.** `Add`, `Sub`, `Mul`, `Neg` and the compound
  assignments compute exactly while the tier can hold the result, and promote to
  the float tier otherwise. That is the rule `Div`, the rational kernels and
  `pow` already followed, so the tier a value ends up in no longer depends on
  which operator produced it. The `checked_*` variants return `None`, so a
  caller can decline instead of taking the promotion.
- **`mul_add` and `product_sum`** follow the same rule: exact while it fits,
  promoted when it does not.
- **`Number::is_exact` and `Real::is_exact`** report a promotion: they say
  whether every component is still an exact integer or reduced rational.

### Removed
- The integer fast paths in `Add`, `Sub` and `Mul`, the `AddAssign` and
  `SubAssign` arms that wrapped on overflow, the `Neg` shortcut for `i64::MIN`,
  and the six native kernels that existed only to serve them (`add`, `sub`,
  `mul`, `wrapping_neg`, `add_assign`, `sub_assign`).

### Fixed
- `Add`, `Sub` and `Mul` on exact integers returned a wrapped `i64` when the
  exact result left the tier, and `-i64::MIN` returned `i64::MIN`. Tests cover
  the operators, the compound assignments, `mul_add`, `product_sum` and the
  `i64::MIN` negation.
- **The binary32 elliptic property test demanded correct rounding.**
  `elliptic.py` certifies the binary32 kernels to `0.5 + 2^-18.7` ULP of the
  exact value, so a value closer than that to a binary32 rounding boundary may
  take the neighbouring binary32 value; comparing against the binary64 result
  narrowed is not a valid reference below one ULP. `m = -1.1265885e18` is such a
  value (`2.2e-7` ULP below the boundary) and the kernel lands `3.8e-7` ULP
  above it, far inside the certified budget. The test now allows the budget and
  documents why, and the kernels are unchanged.
