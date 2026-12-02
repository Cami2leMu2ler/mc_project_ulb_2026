// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

use rand::RngExt;

use crate::geom::{
    Geom, Mat, CAVITY, EPS, HATCH_FE_OUT, HATCH_HALF_H, HATCH_PE_OUT, N_FE_BINS, SOURCE, V2,
};
use crate::source::{isotropic, Source};
use crate::tally::{Profile, Tally};
use crate::xs::{MatLib, Material, Nuclide, XsGrid};

pub const E_THERMAL: f64 = 0.0253; // eV, thermal floor: no up-scattering

const MAX_STEPS: usize = 100_000; // safety guard, truncated histories are counted

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vr {
    Analog,
    ImplicitCapture,
    Splitting,
    Combined,
}

impl Vr {
    pub const ALL: [Vr; 4] = [Vr::Analog, Vr::ImplicitCapture, Vr::Splitting, Vr::Combined];

    pub fn name(self) -> &'static str {
        match self {
            Vr::Analog => "analog",
            Vr::ImplicitCapture => "implicit",
            Vr::Splitting => "splitting",
            Vr::Combined => "combined",
        }
    }

    fn implicit(self) -> bool {
        matches!(self, Vr::ImplicitCapture | Vr::Combined)
    }

    fn splitting(self) -> bool {
        matches!(self, Vr::Splitting | Vr::Combined)
    }
}

const W_CUT: f64 = 0.25;
const W_SURVIVE: f64 = 0.5;

fn importance(p: V2) -> f64 {
    if p.y.abs() > HATCH_HALF_H || p.x <= CAVITY {
        return 1.0;
    }
    if p.x <= HATCH_PE_OUT {
        return 2.0; // ratio 2 between neighbours, boundaries on existing surfaces
    }
    if p.x <= HATCH_FE_OUT {
        let k = (((p.x - HATCH_PE_OUT) / 2.0) as i32).min(4); // x2 every 2 cm of Fe
        return 4.0 * 2f64.powi(k);
    }
    64.0
}

pub const SPEC_EMIN: f64 = 1.0e-2;
pub const SPEC_PER_DECADE: usize = 10;
pub const N_SPEC_BINS: usize = 9 * SPEC_PER_DECADE; // 1e-2 eV -> 1e7 eV

#[inline]
fn spec_bin(e: f64) -> usize {
    let t = (e / SPEC_EMIN).log10() * SPEC_PER_DECADE as f64;
    if t <= 0.0 {
        0
    } else {
        (t as usize).min(N_SPEC_BINS - 1)
    }
}

pub fn spec_bin_edges(k: usize) -> (f64, f64) {
    let lo = SPEC_EMIN * 10f64.powf(k as f64 / SPEC_PER_DECADE as f64);
    let hi = SPEC_EMIN * 10f64.powf((k + 1) as f64 / SPEC_PER_DECADE as f64);
    (lo, hi)
}

#[derive(Clone, Copy)]
pub struct Neutron {
    pub r: V2,
    pub om: V2,
    pub e: f64,
    pub w: f64,
}

pub struct Results {
    pub abs_au: Tally,
    pub counts_d: Tally,
    pub leak: Tally, // weight leaving through the red lines, per source neutron
    pub fe: Profile,
    pub spec_au: Profile,
    pub truncated: u64, // histories cut by MAX_STEPS, should stay 0
}

impl Results {
    pub fn new() -> Self {
        Results {
            abs_au: Tally::default(),
            counts_d: Tally::default(),
            leak: Tally::default(),
            fe: Profile::new(N_FE_BINS),
            spec_au: Profile::new(N_SPEC_BINS),
            truncated: 0,
        }
    }
}

impl Default for Results {
    fn default() -> Self {
        Self::new()
    }
}

fn efficiency(e: f64) -> f64 {
    if e < 0.125 {
        0.9 // per incident neutron, from the consignes
    } else if e < 10.0 {
        0.1
    } else {
        0.001
    }
}

fn material(mats: &MatLib, m: Mat) -> Option<&Material> {
    match m {
        Mat::Pe => Some(&mats.pe),
        Mat::PeBore => Some(&mats.pe_bore),
        Mat::Cd => Some(&mats.cd),
        Mat::Fe => Some(&mats.fe),
        Mat::Au => Some(&mats.au),
        Mat::Vacuum | Mat::TargetVoid | Mat::Detector | Mat::Lost => None,
    }
}
#[inline]
fn sig_t_nuc(xs: &XsGrid, k: &Nuclide, i: usize, f: f64) -> f64 {
    k.n_dens * (xs.at(i, f, k.col_scat) + k.col_abs.map_or(0.0, |c| xs.at(i, f, c)))
}

#[inline]
fn sig_s_nuc(xs: &XsGrid, k: &Nuclide, i: usize, f: f64) -> f64 {
    k.n_dens * xs.at(i, f, k.col_scat)
}

fn pick<'a, R: RngExt>(
    rng: &mut R,
    mat: &'a Material,
    total: f64,
    weight: impl Fn(&Nuclide) -> f64,
) -> &'a Nuclide {
    let mut xi = rng.random::<f64>() * total;
    let mut hit = mat.nuclides.last().expect("material without nuclide");
    for k in &mat.nuclides {
        let s = weight(k);
        if xi < s {
            hit = k;
            break;
        }
        xi -= s;
    }
    hit
}

fn collide<R: RngExt>(
    rng: &mut R,
    xs: &XsGrid,
    mat: &Material,
    (i, f): (usize, f64),
    n: &mut Neutron,
    vr: Vr,
    imp: f64,
) -> bool {
    let sig_t: f64 = mat.nuclides.iter().map(|k| sig_t_nuc(xs, k, i, f)).sum();
    if sig_t <= 0.0 {
        return false;
    }

    let hit = if !vr.implicit() {
        let hit = pick(rng, mat, sig_t, |k| sig_t_nuc(xs, k, i, f));
        if rng.random::<f64>() * sig_t_nuc(xs, hit, i, f) >= sig_s_nuc(xs, hit, i, f) {
            return false;
        }
        hit
    } else {
        let sig_s = mat.sigma_s(xs, i, f);
        n.w *= sig_s / sig_t; // implicit capture: survival weight of the material

        let (w_cut, w_surv) = (W_CUT / imp, W_SURVIVE / imp); // else split particles (w ~ 1/I) die at first collision
        if n.w < w_cut {
            if rng.random::<f64>() * w_surv < n.w {
                n.w = w_surv;
            } else {
                return false;
            }
        }

        pick(rng, mat, sig_s, |k| sig_s_nuc(xs, k, i, f))
    };

    n.e = (n.e * (hit.alpha + (1.0 - hit.alpha) * rng.random::<f64>())).max(E_THERMAL);
    true
}

pub fn run_history<R: RngExt>(
    rng: &mut R,
    geom: &Geom,
    xs: &XsGrid,
    mats: &MatLib,
    src: &Source,
    vr: Vr,
    res: &mut Results,
) {
    let mut bank = vec![Neutron {
        r: SOURCE,
        om: isotropic(rng),
        e: src.sample_energy(rng),
        w: 1.0,
    }];

    let mut score_au = 0.0;
    let mut score_d = 0.0;
    let mut score_lost = 0.0;
    let mut truncated = false;

    while let Some(mut n) = bank.pop() {
        let finished = 'part: {
            for _ in 0..MAX_STEPS {
                let m = geom.mat_at(n.r);
                if m == Mat::Lost {
                    score_lost += n.w;
                    break 'part true;
                }

                let (i, f) = xs.locate(n.e);
                let mat = material(mats, m);
                let sig_t = mat.map_or(0.0, |mm| mm.sigma_s(xs, i, f) + mm.sigma_a(xs, i, f));

                let d_surf = geom.dist_to_surface(n.r, n.om);
                let d_coll = if sig_t > 0.0 {
                    -(1.0 - rng.random::<f64>()).ln() / sig_t
                } else {
                    f64::INFINITY
                };
                let d = d_coll.min(d_surf);
                if !d.is_finite() {
                    break 'part true;
                }

                match m {
                    Mat::Au | Mat::TargetVoid => {
                        score_au += n.w * d * mats.au.sigma_a(xs, i, f);
                        res.spec_au.score(spec_bin(n.e), n.w * d);
                    }
                    Mat::Fe => {
                        let bin = ((n.r.x - HATCH_PE_OUT) as usize).min(N_FE_BINS - 1);
                        res.fe.score(bin, n.w * d * mat.unwrap().sigma_a(xs, i, f));
                    }
                    Mat::Detector => score_d += n.w * efficiency(n.e),
                    _ => {}
                }

                let imp = if vr.splitting() { importance(n.r) } else { 1.0 };

                if d_coll < d_surf {
                    n.r.x += d * n.om.x;
                    n.r.y += d * n.om.y;
                    if !collide(rng, xs, mat.unwrap(), (i, f), &mut n, vr, imp) {
                        break 'part true;
                    }
                    n.om = isotropic(rng); // isotropic in lab
                } else {
                    let s = d + EPS; // land just past the surface
                    n.r.x += s * n.om.x;
                    n.r.y += s * n.om.y;

                    if vr.splitting() {
                        let ratio = importance(n.r) / imp;
                        if ratio > 1.0 {
                            let mut copies = ratio.floor() as usize;
                            if rng.random::<f64>() < ratio - ratio.floor() {
                                copies += 1;
                            }
                            n.w /= ratio;
                            for _ in 1..copies {
                                bank.push(n);
                            }
                        } else if ratio < 1.0 {
                            if rng.random::<f64>() < ratio {
                                n.w /= ratio;
                            } else {
                                break 'part true;
                            }
                        }
                    }
                }
            }
            false
        };
        if !finished {
            truncated = true;
        }
    }
    if truncated {
        res.truncated += 1;
    }

    res.abs_au.push(score_au);
    res.counts_d.push(score_d);
    res.leak.push(score_lost);
    res.fe.end_history();
    res.spec_au.end_history();
}

pub fn fe_bin_depth(k: usize) -> f64 {
    let w = (HATCH_FE_OUT - HATCH_PE_OUT) / N_FE_BINS as f64;
    (k as f64 + 0.5) * w
}
