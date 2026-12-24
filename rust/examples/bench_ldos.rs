//! Time of one LDOS and gradient evaluation on the problem of bench/ldos.jl:
//!     cargo run --release --example bench_ldos -- THREADS RESOLUTION...
use std::time::Instant;

use uriel::{c64, Grid, ScalarHelmholtz};

fn main() {
    let args: Vec<f64> = std::env::args().skip(1).map(|a| a.parse().expect("arguments are numbers")).collect();
    let (&threads, resolutions) = args.split_first().expect("usage: bench_ldos THREADS RESOLUTION...");
    faer::set_global_parallelism(if threads == 1.0 { faer::Par::Seq } else { faer::Par::rayon(threads as usize) });
    let omega = std::f64::consts::TAU;
    for &resolution in resolutions {
        let grid = Grid::new([4.0, 4.0], resolution, 0.5, 1e-8);
        let b: Vec<c64> = grid.point_source([2.0, 0.3]).iter().map(|&b| c64::new(b, 0.0)).collect();
        let physics = ScalarHelmholtz::new(grid, omega);
        let (mut times, mut ldos) = (Vec::new(), 0.0);
        for k in 0..=10 {
            let eps = physics.grid.sample(|x, y| {
                if (x - 2.0).abs() < 1.5 && (y - 2.0).abs() < 1.5 {
                    c64::new(1.0 + 2.5 * (1.0 + (7.0 * x + 0.1 * k as f64).sin() * (5.0 * y).cos()), 1e-4)
                } else {
                    c64::new(1.0, 0.0)
                }
            });
            let start = Instant::now();
            ldos = physics.ldos_gradient(&eps, c64::new(omega, 0.0), &b).expect("the matrix is regular").ldos;
            if k > 0 {
                times.push(start.elapsed().as_secs_f64() * 1e3); // the first one includes the symbolic analysis
            }
        }
        times.sort_by(f64::total_cmp);
        println!("Rust faer, {threads} threads, {} nodes: {:.0} ms, LDOS {ldos:.12e}", physics.grid.len(), times[5]);
    }
}
