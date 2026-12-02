// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

use std::fs;
use std::path::Path;

const NA: f64 = 6.022_140_76e23;

fn dens(rho: f64, m: f64, k: f64) -> f64 {
    rho * NA / m * k * 1e-24
}

pub struct XsGrid {
    log_emin: f64,
    ppd: f64,
    n: usize,
    n_col: usize,
    names: Vec<String>,
    rows: Vec<f64>,
}

impl XsGrid {
    pub fn load(path: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut lines = txt.lines();
        let names: Vec<String> = lines
            .next()
            .ok_or("empty file")?
            .split(',')
            .map(|s| s.trim().to_string())
            .collect();
        let n_col = names.len();

        let mut rows = Vec::new();
        for (k, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            for f in line.split(',') {
                rows.push(
                    f.trim()
                        .parse::<f64>()
                        .map_err(|e| format!("line {}: {e}", k + 2))?,
                );
            }
        }
        let n = rows.len() / n_col;

        let log_emin = rows[0].log10();
        let log_emax = rows[(n - 1) * n_col].log10();
        let ppd = (n - 1) as f64 / (log_emax - log_emin);

        Ok(XsGrid {
            log_emin,
            ppd,
            n,
            n_col,
            names,
            rows,
        })
    }

    pub fn col(&self, name: &str) -> Result<usize, String> {
        self.names
            .iter()
            .position(|s| s == name)
            .ok_or_else(|| format!("column '{name}' not found"))
    }

    #[inline(always)]
    pub fn locate(&self, e: f64) -> (usize, f64) {
        let t = (e.log10() - self.log_emin) * self.ppd;
        if t <= 0.0 {
            return (0, 0.0); // clamped outside the grid
        }
        let i = t as usize;
        if i >= self.n - 1 {
            return (self.n - 2, 1.0);
        }
        (i, t - i as f64)
    }

    #[inline(always)]
    pub fn at(&self, i: usize, f: f64, c: usize) -> f64 {
        let a = self.rows[i * self.n_col + c];
        let b = self.rows[(i + 1) * self.n_col + c];
        a + f * (b - a)
    }

    pub fn len(&self) -> usize {
        self.n
    }
    pub fn n_col(&self) -> usize {
        self.n_col
    }
    pub fn emin(&self) -> f64 {
        self.rows[0]
    }
    pub fn emax(&self) -> f64 {
        self.rows[(self.n - 1) * self.n_col]
    }
}

pub struct Nuclide {
    pub col_scat: usize,
    pub col_abs: Option<usize>, // None = capture neglected
    pub n_dens: f64,
    pub alpha: f64, // ((A-1)/(A+1))^2, min E'/E in elastic scattering
}

pub struct Material {
    pub nuclides: Vec<Nuclide>,
}

impl Material {
    #[inline(always)]
    pub fn sigma_s(&self, xs: &XsGrid, i: usize, f: f64) -> f64 {
        self.nuclides
            .iter()
            .map(|k| k.n_dens * xs.at(i, f, k.col_scat))
            .sum()
    }

    #[inline(always)]
    pub fn sigma_a(&self, xs: &XsGrid, i: usize, f: f64) -> f64 {
        self.nuclides
            .iter()
            .map(|k| k.col_abs.map_or(0.0, |c| k.n_dens * xs.at(i, f, c)))
            .sum()
    }
}

const M_H: f64 = 1.008;
const M_C: f64 = 12.011;
const M_B: f64 = 10.811;
const M_CD: f64 = 112.414;
const M_FE: f64 = 55.845;
const M_AU: f64 = 196.967;
const M_PE: f64 = 2.0 * M_C + 4.0 * M_H;

const RHO_PE: f64 = 0.94;
const RHO_PE_BORE: f64 = 1.04;
const W_BORE: f64 = 0.05; // mass fraction of natural boron
const AB_B10: f64 = 0.199; // atomic abundances
const AB_CD113: f64 = 0.1222;

pub struct MatLib {
    pub pe: Material,
    pub pe_bore: Material,
    pub cd: Material,
    pub fe: Material,
    pub au: Material,
}

impl MatLib {
    pub fn build(xs: &XsGrid) -> Result<Self, String> {
        let nuc = |scat: &str, abs: Option<&str>, n_dens: f64, a: f64| -> Result<Nuclide, String> {
            Ok(Nuclide {
                col_scat: xs.col(scat)?,
                col_abs: match abs {
                    Some(c) => Some(xs.col(c)?),
                    None => None,
                },
                n_dens,
                alpha: ((a - 1.0) / (a + 1.0)).powi(2),
            })
        };

        let n_pe = dens(RHO_PE, M_PE, 1.0); // C2H4 units, H free gas (no S(a,b))
        let pe = Material {
            nuclides: vec![
                nuc("H_1_MT2_scat", Some("H_1_MT102_abs"), 4.0 * n_pe, 1.0)?,
                nuc("C_6_MT2_scat", None, 2.0 * n_pe, 12.0)?, // C capture neglected (~3 mb)
            ],
        };

        let n_peb = dens(RHO_PE_BORE * (1.0 - W_BORE), M_PE, 1.0);
        let n_b10 = dens(RHO_PE_BORE * W_BORE, M_B, 1.0) * AB_B10;
        let pe_bore = Material {
            nuclides: vec![
                nuc("H_1_MT2_scat", Some("H_1_MT102_abs"), 4.0 * n_peb, 1.0)?,
                nuc("C_6_MT2_scat", None, 2.0 * n_peb, 12.0)?,
                nuc("B_5_MT2_scat", Some("B_5_MT107_abs"), n_b10, 10.0)?, // B-10 (n,alpha) only, B-11 neglected
            ],
        };

        let cd = Material {
            nuclides: vec![nuc(
                "Cd_113_MT2_scat", // Cd-113 only: ~99 % of thermal absorption
                Some("Cd_113_MT102_abs"),
                dens(8.65, M_CD, 1.0) * AB_CD113,
                113.0,
            )?],
        };

        let fe = Material {
            nuclides: vec![nuc(
                "Fe_26_MT2_scat", // data is Fe-56, taken as 100 %; no inelastic
                Some("Fe_26_MT102_abs"),
                dens(7.87, M_FE, 1.0),
                56.0,
            )?],
        };

        let au = Material {
            nuclides: vec![nuc(
                "Au_79_MT2_scat", // Au-197, mono-isotopic
                Some("Au_79_MT102_abs"),
                dens(19.3, M_AU, 1.0),
                197.0,
            )?],
        };

        Ok(MatLib {
            pe,
            pe_bore,
            cd,
            fe,
            au,
        })
    }
}
