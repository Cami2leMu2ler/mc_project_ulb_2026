// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::geom::{HATCH_FE_OUT, HATCH_PE_OUT, R_TARGET_IN, R_TARGET_OUT};
use crate::transport::{fe_bin_depth, spec_bin_edges, Results, Vr, SPEC_PER_DECADE};

pub struct Run {
    pub vr: Vr,
    pub sphere: Option<f64>,
    pub n_hist: u64,
    pub seed: u64,
    pub secs: f64,
    pub res: Results,
}

impl Run {
    fn label(&self) -> String {
        self.sphere.map_or("none".to_string(), |r| format!("{r}"))
    }

    fn key(&self) -> String {
        format!("{},{}", self.vr.name(), self.label())
    }
}

fn create(dir: &Path, name: &str) -> Result<BufWriter<File>, String> {
    let path = dir.join(name);
    File::create(&path)
        .map(BufWriter::new)
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn write_all(dir: &Path, runs: &[Run]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    write_summary(dir, runs).map_err(|e| format!("mc_summary.csv: {e}"))?;
    write_fe(dir, runs).map_err(|e| format!("fe_profile.csv: {e}"))?;
    write_spectrum(dir, runs).map_err(|e| format!("spectrum_au.csv: {e}"))?;
    Ok(())
}

fn write_summary(dir: &Path, runs: &[Run]) -> Result<(), String> {
    let mut w = create(dir, "mc_summary.csv")?;
    let io = |e: std::io::Error| e.to_string();
    writeln!(
        w,
        "technique,sphere_R_cm,n_hist,seed,abs_au,abs_au_rel_err,abs_au_nnz,abs_au_max_share,abs_au_fom,\
         counts_d,counts_d_rel_err,counts_d_nnz,counts_d_max_share,counts_d_fom,time_s,truncated"
    )
    .map_err(io)?;
    for r in runs {
        let (a, d) = (&r.res.abs_au, &r.res.counts_d);
        writeln!(
            w,
            "{},{},{},{:.6e},{:.4e},{},{:.4e},{:.4e},{:.6e},{:.4e},{},{:.4e},{:.4e},{:.3},{}",
            r.key(),
            r.n_hist,
            r.seed,
            a.mean(),
            a.rel_err(),
            a.nonzero(),
            a.max_share(),
            a.fom(r.secs),
            d.mean(),
            d.rel_err(),
            d.nonzero(),
            d.max_share(),
            d.fom(r.secs),
            r.secs,
            r.res.truncated
        )
        .map_err(io)?;
    }
    Ok(())
}

fn write_fe(dir: &Path, runs: &[Run]) -> Result<(), String> {
    let mut w = create(dir, "fe_profile.csv")?;
    let io = |e: std::io::Error| e.to_string();
    writeln!(
        w,
        "technique,sphere_R_cm,bin,x_lo_cm,x_hi_cm,depth_mid_cm,captures,rel_err,nnz"
    )
    .map_err(io)?;
    for r in runs {
        let n_bins = r.res.fe.bins.len();
        for (k, b) in r.res.fe.bins.iter().enumerate() {
            let mid = fe_bin_depth(k);
            let half = 0.5 * (HATCH_FE_OUT - HATCH_PE_OUT) / n_bins as f64;
            writeln!(
                w,
                "{},{},{},{},{},{:.6e},{:.4e},{}",
                r.key(),
                k,
                HATCH_PE_OUT + mid - half,
                HATCH_PE_OUT + mid + half,
                mid,
                b.mean(),
                b.rel_err(),
                b.nonzero()
            )
            .map_err(io)?;
        }
    }
    Ok(())
}

fn write_spectrum(dir: &Path, runs: &[Run]) -> Result<(), String> {
    let mut w = create(dir, "spectrum_au.csv")?;
    let io = |e: std::io::Error| e.to_string();
    let area = std::f64::consts::PI * (R_TARGET_OUT.powi(2) - R_TARGET_IN.powi(2));
    let du = std::f64::consts::LN_10 / SPEC_PER_DECADE as f64;
    writeln!(
        w,
        "technique,sphere_R_cm,bin,e_lo_eV,e_hi_eV,e_mid_eV,track_cm,flux_cm2,flux_per_lethargy,rel_err,nnz"
    )
    .map_err(io)?;
    for r in runs {
        for (k, b) in r.res.spec_au.bins.iter().enumerate() {
            let (lo, hi) = spec_bin_edges(k);
            let track = b.mean();
            let flux = track / area;
            writeln!(
                w,
                "{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.4e},{}",
                r.key(),
                k,
                lo,
                hi,
                (lo * hi).sqrt(),
                track,
                flux,
                flux / du,
                b.rel_err(),
                b.nonzero()
            )
            .map_err(io)?;
        }
    }
    Ok(())
}
