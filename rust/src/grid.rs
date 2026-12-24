use std::array::from_fn;

/// Uniform 2D grid with a perfectly matched layer (PML) of thickness `dpml` on every side.
///
/// The box `[0, L + 2 dpml]` has Dirichlet walls and `n` interior nodes per axis. Coordinates are shifted by `-dpml`,
/// so the domain without the PML is `[0, L]`.
#[derive(Clone, Debug)]
pub struct Grid {
    pub size: [f64; 2],
    pub dpml: f64,
    pub rpml: f64,
    pub n: [usize; 2],
    pub h: [f64; 2],
}

impl Grid {
    /// `resolution` is the number of nodes per unit length, and `rpml` the round-trip power reflection of the PML.
    pub fn new(size: [f64; 2], resolution: f64, dpml: f64, rpml: f64) -> Self {
        assert!(size.iter().all(|&l| l > 0.0), "lengths must be positive");
        assert!(resolution > 0.0, "resolution must be positive");
        assert!(dpml > 0.0, "dpml must be positive");
        assert!(rpml > 0.0 && rpml < 1.0, "rpml must lie in (0, 1)");
        let n = size.map(|l| ((l + 2.0 * dpml) * resolution).round_ties_even() as usize);
        assert!(n.iter().all(|&n| n >= 2), "the grid needs at least two nodes per axis");
        let h = from_fn(|a| (size[a] + 2.0 * dpml) / (n[a] + 1) as f64);
        Self { size, dpml, rpml, n, h }
    }

    /// Number of nodes.
    #[allow(clippy::len_without_is_empty)] // a grid is never empty
    pub fn len(&self) -> usize {
        self.n[0] * self.n[1]
    }

    pub fn index(&self, i: usize, j: usize) -> usize {
        i + j * self.n[0]
    }

    pub fn coordinates(&self, i: usize, j: usize) -> [f64; 2] {
        [(i + 1) as f64 * self.h[0] - self.dpml, (j + 1) as f64 * self.h[1] - self.dpml]
    }

    /// The function `f(x, y)` at every node.
    pub fn sample<T>(&self, f: impl Fn(f64, f64) -> T) -> Vec<T> {
        let mut values = Vec::with_capacity(self.len());
        for j in 0..self.n[1] {
            for i in 0..self.n[0] {
                let [x, y] = self.coordinates(i, j);
                values.push(f(x, y));
            }
        }
        values
    }

    /// Unit point source, shared among the four surrounding nodes by bilinear interpolation.
    pub fn point_source(&self, point: [f64; 2]) -> Vec<f64> {
        // the node below (from 0) and the fraction toward the next, snapped to 0, ½ or 1 within round-off
        let axes: [(usize, f64); 2] = from_fn(|a| {
            let t = ((point[a] + self.dpml) / self.h[a]).clamp(1.0, self.n[a] as f64);
            let below = (t.floor() as usize).min(self.n[a] - 1);
            let f = t - below as f64;
            let snapped = [0.0, 0.5, 1.0].into_iter().find(|s| (f - s).abs() < 1e-9);
            (below - 1, snapped.unwrap_or(f))
        });
        let [(i, fx), (j, fy)] = axes;
        let mut b = vec![0.0; self.len()];
        b[self.index(i, j)] = (1.0 - fx) * (1.0 - fy);
        b[self.index(i + 1, j)] = fx * (1.0 - fy);
        b[self.index(i, j + 1)] = (1.0 - fx) * fy;
        b[self.index(i + 1, j + 1)] = fx * fy;
        b
    }

    /// PML conductivity at the distance `xi` from the wall, along axis `a`.
    pub(crate) fn sigma(&self, a: usize, xi: f64) -> f64 {
        let (d, total) = (self.dpml, self.size[a] + 2.0 * self.dpml);
        let strength = -3.0 * self.rpml.ln() / (4.0 * d.powi(3));
        let depth = (d - xi).max(xi - (total - d)).max(0.0);
        strength * depth * depth
    }
}
