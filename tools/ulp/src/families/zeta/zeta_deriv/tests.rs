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

#[test]
fn negative_pole_disk_reference_converges() {
    // Points inside the pole disk with Re(z) < -0.5 where Arb's deflated jet
    // loses precision; the reflection path must match the dominant pole term.
    let v35 = ZetaReference::real_deriv(-1.0, 35.0, 128);
    assert!(
        (v35.to_f64() - (-1.503_670_932_490_225e29)).abs() < 1.0e15,
        "zeta_deriv(-1, 35) = {v35}"
    );

    let v257 = ZetaReference::real_deriv(-6.497_276_880_931_484, 257.0, 256);
    assert!(
        (v257.to_f64() - (-4.151_569_006_154_791e283)).abs() < 1.0e270,
        "zeta_deriv(-6.497..., 257) = {v257}"
    );

    let v402 = ZetaReference::real_deriv(-9.090_545_349_847_737, 402.0, 256);
    assert!(
        v402.is_sign_negative() && v402.to_f64().is_infinite(),
        "zeta_deriv(-9.09..., 402) must overflow negatively, got {v402}"
    );

    // Tiny negative Re(z) with moderate y: FLINT's direct zeta_jet loses
    // precision here, so complex_general must route through reflection.
    let z_tiny = Mpc::with_val(256, (-f64::MIN_POSITIVE, 3.0));
    let ord3 = Mpc::with_val(256, (3.0, 0.0));
    let v_tiny = ZetaReference::complex_deriv(&z_tiny, &ord3, 256);
    assert!(
        (v_tiny.real().to_f64() - (-1.732_746_236_771_832e-2)).abs() < 1.0e-15
            && (v_tiny.imag().to_f64() - 6.980_122_858_889_486e-2).abs() < 1.0e-15,
        "zeta_deriv((-MIN_POSITIVE, 3), 3) = {v_tiny}"
    );

    // Reflected zeta_jet_rs with y > 4096 and n = 1: w = 1 - z has Im(w) < 0
    // and must be conjugated into the upper half-plane before calling zeta_jet_rs.
    let z_rs = Mpc::with_val(256, (-7.470_458_555_671_022e-2, 4_096.000_000_000_004));
    let ord1 = Mpc::with_val(256, (1.0, 0.0));
    let v_rs = ZetaReference::complex_deriv(&z_rs, &ord1, 256);
    assert!(
        (v_rs.real().to_f64() - (-1.037_051_870_475_195_6e2)).abs() < 1.0e-12
            && (v_rs.imag().to_f64() - 3.775_463_694_467_140_4e2).abs() < 1.0e-12,
        "zeta_deriv((-0.0747..., 4096.000000000004), 1) = {v_rs}"
    );
}
