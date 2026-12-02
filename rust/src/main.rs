// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

mod geom;
mod output;
mod source;
mod tally;
mod transport;
mod xs;

use std::path::PathBuf;
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::SeedableRng;

use geom::{Geom, SPHERE_RADII};
use output::Run;
use source::Source;
use transport::{fe_bin_depth, run_history, Results, Vr};
use xs::{MatLib, XsGrid};

// Defaults, overridden on the command line
const N_HIST: u64 = 20_000_000;
const SEED: u64 = 20261111;
const TARGET: bool = true; // false = gold removed (spectrum "without the sample", infinitely dilute Au capture)

const USAGE: &str =
    "usage: cargo run --release -- [--n-hist N] [--seed S] [--no-target] [--out DIR]
  --n-hist N    histories per configuration (default 20000000, 2e7 accepted)
  --seed S      base seed (default 20261111)
  --no-target   remove the Au target (spectrum without the sample)
  --out DIR     output folder, relative to results/ (default mc, or mc_notarget)";

struct Opts {
    n_hist: u64,
    seed: u64,
    target: bool,
    out: Option<String>,
}

fn parse_count(s: &str) -> Result<u64, String> {
    let t = s.replace('_', "");
    t.parse::<u64>()
        .or_else(|_| match t.parse::<f64>() {
            Ok(x) if x >= 1.0 && x.fract() == 0.0 => Ok(x as u64),
            _ => Err(()),
        })
        .map_err(|_| format!("invalid count: {s}\n{USAGE}"))
}

fn parse_args() -> Result<Opts, String> {
    let mut o = Opts {
        n_hist: N_HIST,
        seed: SEED,
        target: TARGET,
        out: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} expects a value\n{USAGE}"));
        match a.as_str() {
            "--n-hist" => o.n_hist = parse_count(&value()?)?,
            "--seed" => o.seed = parse_count(&value()?)?,
            "--no-target" => o.target = false,
            "--out" => o.out = Some(value()?),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument: {a}\n{USAGE}")),
        }
    }
    Ok(o)
}

fn simulate(
    o: &Opts,
    vr: Vr,
    sphere: Option<f64>,
    xs: &XsGrid,
    mats: &MatLib,
    src: &Source,
) -> Run {
    let geom = Geom::new(sphere, o.target);
    let mut res = Results::new();
    let t0 = Instant::now();
    for i in 0..o.n_hist {
        let mut rng = SmallRng::seed_from_u64(o.seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        run_history(&mut rng, &geom, xs, mats, src, vr, &mut res);
    }
    Run {
        vr,
        sphere,
        n_hist: o.n_hist,
        seed: o.seed,
        secs: t0.elapsed().as_secs_f64(),
        res,
    }
}

fn print_header(vr: Vr) {
    println!("\n=== technique: {} ===", vr.name());
    println!(
        "{:>8} {:>12} {:>7} {:>6} {:>6} {:>9} {:>12} {:>7} {:>6} {:>6} {:>9} {:>7}",
        "sphere",
        "abs. Au",
        "err",
        "nnz",
        "max",
        "FOM",
        "counts D",
        "err",
        "nnz",
        "max",
        "FOM",
        "time"
    );
}

fn print_row(r: &Run) {
    let (a, d) = (&r.res.abs_au, &r.res.counts_d);
    println!(
        "{:>8} {:>12.5e} {:>6.2}% {:>6} {:>5.1}% {:>9.3e} {:>12.5e} {:>6.2}% {:>6} {:>5.1}% {:>9.3e} {:>6.2}s",
        r.sphere.map_or("none".to_string(), |x| format!("R={x}")),
        a.mean(),
        100.0 * a.rel_err(),
        a.nonzero(),
        100.0 * a.max_share(),
        a.fom(r.secs),
        d.mean(),
        100.0 * d.rel_err(),
        d.nonzero(),
        100.0 * d.max_share(),
        d.fom(r.secs),
        r.secs
    );
    let l = &r.res.leak;
    println!(
        "{:>8} leak = {:.5e} ± {:.2}% (FOM {:.3e})",
        "",
        l.mean(),
        100.0 * l.rel_err(),
        l.fom(r.secs)
    );
    if r.res.truncated > 0 {
        eprintln!(
            "  WARNING: {} history(ies) truncated by MAX_STEPS",
            r.res.truncated
        );
    }
}

fn print_fe_profile(r: &Run) {
    println!("  iron profile (no sphere):");
    for (k, b) in r.res.fe.bins.iter().enumerate() {
        println!(
            "    {:4.1} cm  {:12.5e}  {:6.2}%  nnz {:>6}",
            fe_bin_depth(k),
            b.mean(),
            100.0 * b.rel_err(),
            b.nonzero()
        );
    }
}

fn main() -> Result<(), String> {
    let o = parse_args().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("cannot reach the project root")?
        .to_path_buf();

    let xs = XsGrid::load(&root.join("DATA").join("xs_grid.csv"))?;
    let mats = MatLib::build(&xs)?;
    let src = Source::am_li();

    println!(
        "grid: {} points x {} columns, E from {:.3e} to {:.3e} eV",
        xs.len(),
        xs.n_col(),
        xs.emin(),
        xs.emax()
    );
    println!(
        "{} histories per configuration, seed {}, {}",
        o.n_hist,
        o.seed,
        if o.target {
            "with the Au target"
        } else {
            "WITHOUT the Au target"
        }
    );

    let mut configs: Vec<Option<f64>> = vec![None];
    configs.extend(SPHERE_RADII.iter().map(|&r| Some(r)));

    let mut runs: Vec<Run> = Vec::new();
    for vr in Vr::ALL {
        print_header(vr);
        for &cfg in &configs {
            let run = simulate(&o, vr, cfg, &xs, &mats, &src);
            print_row(&run);
            runs.push(run);
        }
        print_fe_profile(&runs[runs.len() - configs.len()]); // first config = no sphere
    }

    let default_out = if o.target { "mc" } else { "mc_notarget" };
    let out = root
        .join("results")
        .join(o.out.as_deref().unwrap_or(default_out));
    output::write_all(&out, &runs)?;
    println!("\nCSV written to {}", out.display());

    Ok(())
}
