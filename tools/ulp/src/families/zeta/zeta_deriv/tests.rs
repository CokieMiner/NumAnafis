//! Regression tests for `zeta_deriv` Arb references and NaN-gate predicates.

use rug::Complex as Mpc;

use super::ZetaReference;

#[test]
fn high_window_and_gate_regressions() {
    // Supported complex Dirichlet window with 8x < n <= 8.8x at n = 1500.
    let z_win = Mpc::with_val(128, (180.0, 1.0));
    let ord_win = Mpc::with_val(128, (1500.0, 0.0));
    let exact_win = ZetaReference::complex_deriv(&z_win, &ord_win, 128);
    assert!(!exact_win.real().is_nan() && exact_win.real().is_sign_negative());
    assert!(!exact_win.imag().is_nan() && exact_win.imag().is_sign_negative());
    assert!(exact_win.real().to_f64().is_infinite());
    assert!(exact_win.imag().to_f64().is_infinite());

    // Real zeta_deriv(550, 1500) is finite (~383.9) and must never excuse NaN.
    let exact_real = ZetaReference::real_deriv(550.0, 1500.0, 128);
    assert!((exact_real.to_f64() - 383.916_189_475_253_54).abs() < 1.0e-11);
    assert!(!ZetaReference::real_deriv_allows_nan(
        &[550.0, 1500.0, 0.0, 0.0, 0.0, 0.0],
        0,
        1
    ));
    assert!(!ZetaReference::real_deriv_allows_nan(
        &[550.0, 1500.0, 0.0, 0.0, 0.0, 0.0],
        0,
        0
    ));

    // High-height LHP z = -30 + 2^29 i, n = 1 has finite components and must not excuse NaN.
    let high_y = f64::from(1_u32 << 29);
    let z_lhp = Mpc::with_val(128, (-30.0, high_y));
    let ord_lhp = Mpc::with_val(128, (1.0, 0.0));
    let exact_lhp = ZetaReference::complex_deriv(&z_lhp, &ord_lhp, 128);
    assert!(exact_lhp.real().to_f64().is_finite() && exact_lhp.imag().to_f64().is_finite());
    for format in [0, 1] {
        for component in [0, 1] {
            assert!(!ZetaReference::complex_deriv_allows_nan(
                &[-30.0, high_y, 1.0, 0.0, 0.0, 0.0],
                component,
                format
            ));
        }
    }
}
