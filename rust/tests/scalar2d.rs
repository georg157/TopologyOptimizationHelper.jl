use uriel::{c64, Grid, ScalarHelmholtz};

const OMEGA: f64 = std::f64::consts::TAU;

fn problem() -> (ScalarHelmholtz, Vec<c64>, Vec<c64>, Vec<c64>) {
    let grid = Grid::new([1.5, 1.0], 12.0, 0.5, 1e-8);
    let eps = grid.sample(|x, y| {
        if (x - 0.75).abs() < 0.45 && (y - 0.5).abs() < 0.25 {
            c64::new(1.0 + 2.5 * (1.0 + (7.0 * x).sin() * (5.0 * y).cos()), 0.01)
        } else {
            c64::new(1.0, 0.0)
        }
    });
    let (first, second) = (grid.point_source([0.6, 0.4]), grid.point_source([0.9, 0.7]));
    let real = first.iter().map(|&a| c64::new(a, 0.0)).collect();
    let complex = first.iter().zip(&second).map(|(&a, &b)| c64::new(a, 0.5 * b)).collect();
    (ScalarHelmholtz::new(grid, OMEGA), eps, real, complex)
}

fn close(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= 1e-10 * scale
}

/// The LDOS, its gradient and its frequency derivatives agree with Uriel.jl to 10 digits.
#[test]
fn agrees_with_julia() {
    let (physics, eps, real, complex) = problem();
    let mut lines = include_str!("reference.txt")
        .lines()
        .map(|line| line.split(' ').filter_map(|w| w.parse().ok()).collect::<Vec<f64>>());
    for (omega, b) in [(c64::new(OMEGA, 0.0), real), (c64::new(OMEGA, 0.025 * OMEGA), complex)] {
        let r = physics.ldos_gradient(&eps, omega, &b).unwrap();
        let head = lines.next().unwrap();
        for (ours, julia) in [r.ldos, r.omega_re, r.omega_im].into_iter().zip(head) {
            assert!(close(ours, julia, julia.abs()), "{ours} is not {julia}");
        }
        assert!(close(physics.ldos(&eps, omega, &b).unwrap(), r.ldos, r.ldos));
        let julia: Vec<Vec<f64>> = lines.by_ref().take(eps.len()).collect();
        assert_eq!(julia.len(), eps.len());
        let largest = r.eps.iter().map(|g| g.norm()).fold(0.0, f64::max);
        for (g, j) in r.eps.iter().zip(&julia) {
            assert!(close(g.re, j[0], largest) && close(g.im, j[1], largest), "{g} is not {j:?}");
        }
    }
}

/// Central differences along a complex direction in ε, and along ω.
#[test]
fn gradient_matches_finite_differences() {
    let (physics, eps, real, complex) = problem();
    let direction: Vec<c64> = (0..eps.len()).map(|k| c64::new((k as f64).sin(), (1.7 * k as f64).cos())).collect();
    let t = 1e-5;
    for (omega, b) in [(c64::new(OMEGA, 0.0), real), (c64::new(OMEGA, 0.025 * OMEGA), complex)] {
        let r = physics.ldos_gradient(&eps, omega, &b).unwrap();
        let along = |s: f64| {
            let moved: Vec<c64> = eps.iter().zip(&direction).map(|(e, d)| e + d * s).collect();
            physics.ldos(&moved, omega, &b).unwrap()
        };
        let at = |omega| physics.ldos(&eps, omega, &b).unwrap();
        let expected = r.eps.iter().zip(&direction).map(|(g, d)| (g * d).re).sum::<f64>();
        for (exact, difference) in [
            (expected, along(t) - along(-t)),
            (r.omega_re, at(omega + c64::new(t, 0.0)) - at(omega - c64::new(t, 0.0))),
            (r.omega_im, at(omega + c64::new(0.0, t)) - at(omega - c64::new(0.0, t))),
        ] {
            let numerical = difference / (2.0 * t);
            assert!((numerical - exact).abs() < 1e-6 * exact.abs(), "{numerical} is not {exact}");
        }
    }
}
