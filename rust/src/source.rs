// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

use rand::RngExt;

use crate::geom::V2;

const N_CDF: usize = 8192; // ~1 keV step
const EMAX_MEV: f64 = 8.0; // truncation, tail beyond ~1e-11

fn chi(e_mev: f64) -> f64 {
    13.287 * e_mev.powf(1.05) * (-e_mev / 0.28).exp()
}

pub struct Source {
    e_grid: Vec<f64>,
    cdf: Vec<f64>,
}

impl Source {
    pub fn am_li() -> Self {
        let de = EMAX_MEV / (N_CDF - 1) as f64;
        let mut e_grid = Vec::with_capacity(N_CDF);
        let mut cdf = Vec::with_capacity(N_CDF);

        let mut acc = 0.0;
        let mut prev = chi(0.0);
        e_grid.push(0.0);
        cdf.push(0.0);
        for k in 1..N_CDF {
            let e = k as f64 * de;
            let cur = chi(e);
            acc += 0.5 * (prev + cur) * de; // trapezoidal CDF
            prev = cur;
            e_grid.push(e * 1.0e6); // MeV -> eV
            cdf.push(acc);
        }

        let total = acc;
        for c in cdf.iter_mut() {
            *c /= total;
        }
        Source { e_grid, cdf }
    }

    pub fn sample_energy<R: RngExt>(&self, rng: &mut R) -> f64 {
        let xi: f64 = rng.random();
        let i = self
            .cdf
            .partition_point(|&c| c < xi)
            .clamp(1, self.cdf.len() - 1);
        let (c0, c1) = (self.cdf[i - 1], self.cdf[i]);
        let (e0, e1) = (self.e_grid[i - 1], self.e_grid[i]);
        if c1 > c0 {
            e0 + (xi - c0) / (c1 - c0) * (e1 - e0) // inverse CDF, linear in between
        } else {
            e0
        }
    }
}

pub fn isotropic<R: RngExt>(rng: &mut R) -> V2 {
    let phi: f64 = std::f64::consts::TAU * rng.random::<f64>();
    V2 {
        x: phi.cos(),
        y: phi.sin(),
    }
}
