// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

pub const EPS: f64 = 1e-7;

#[derive(Clone, Copy, Debug)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mat {
    Vacuum,
    Pe,
    PeBore, // 5 % borated PE
    Cd,
    Fe,
    Au,
    TargetVoid, // target shell when the gold is removed: transparent for transport, scoring only
    Detector,   // transparent for transport, scoring only
    Lost,       // outside the red lines: history killed
}

pub const R_TARGET_IN: f64 = 1.15;
pub const R_TARGET_OUT: f64 = 1.25;
pub const CAVITY: f64 = 40.0;
pub const CD_OUT: f64 = 40.1;
pub const WALL_OUT: f64 = 50.0;
pub const RECESS_HALF_W: f64 = 5.0;
pub const RECESS_CD_OUT: f64 = 5.1;
pub const SOURCE_Y: f64 = 45.0;
pub const HATCH_HALF_H: f64 = 20.0;
pub const HATCH_PE_OUT: f64 = 45.0;
pub const HATCH_FE_OUT: f64 = 55.0;
pub const CORRIDOR_OUT: f64 = 62.0;
pub const DET_X: f64 = 60.0;
pub const DET_R: f64 = 1.0; // 2 cm diameter

pub const SOURCE: V2 = V2 {
    x: 0.0,
    y: SOURCE_Y,
};

pub const SPHERE_RADII: [f64; 4] = [2.5, 5.0, 9.5, 15.5];

pub struct Geom {
    pub sphere: Option<f64>, // outer PE radius, None = bare target
    pub target: bool, // false = gold removed, the shell is kept as a scoring region only
}

impl Geom {
    pub fn new(sphere: Option<f64>, target: bool) -> Self {
        Geom { sphere, target }
    }

    pub fn mat_at(&self, p: V2) -> Mat {
        let r2 = p.x * p.x + p.y * p.y;

        if (R_TARGET_IN * R_TARGET_IN..=R_TARGET_OUT * R_TARGET_OUT).contains(&r2) {
            return if self.target {
                Mat::Au
            } else {
                Mat::TargetVoid
            };
        }
        if let Some(r_ext) = self.sphere {
            if (R_TARGET_OUT * R_TARGET_OUT..=r_ext * r_ext).contains(&r2) {
                return Mat::Pe;
            }
        }

        let dx = p.x - DET_X;
        if dx * dx + p.y * p.y <= DET_R * DET_R {
            return Mat::Detector;
        }

        if p.x.abs() <= CAVITY && p.y.abs() <= CAVITY {
            return Mat::Vacuum;
        }

        if p.y > CAVITY && p.y <= WALL_OUT {
            if p.x.abs() <= RECESS_HALF_W {
                return Mat::Vacuum;
            }
            if p.x.abs() <= RECESS_CD_OUT {
                return Mat::Cd;
            }
        }

        if p.y.abs() <= HATCH_HALF_H && p.x > CAVITY {
            if p.x <= CD_OUT {
                return Mat::Cd;
            }
            if p.x <= HATCH_PE_OUT {
                return Mat::PeBore;
            }
            if p.x <= HATCH_FE_OUT {
                return Mat::Fe;
            }
            if p.x <= CORRIDOR_OUT {
                return Mat::Vacuum;
            }
            return Mat::Lost;
        }

        if p.x.abs() <= CD_OUT && p.y.abs() <= CD_OUT {
            return Mat::Cd;
        }
        if p.x.abs() <= WALL_OUT && p.y.abs() <= WALL_OUT {
            return Mat::PeBore;
        }
        Mat::Lost
    }

    pub fn dist_to_surface(&self, p: V2, om: V2) -> f64 {
        let (u, v) = (om.x, om.y); // unit vector

        let mut d = f64::INFINITY;
        for a in X_PLANES {
            d = d.min(hit_plane(p.x, u, a));
        }
        for b in Y_PLANES {
            d = d.min(hit_plane(p.y, v, b));
        }
        for r in [R_TARGET_IN, R_TARGET_OUT] {
            d = d.min(hit_circle(p, u, v, 0.0, 0.0, r));
        }
        if let Some(r_ext) = self.sphere {
            d = d.min(hit_circle(p, u, v, 0.0, 0.0, r_ext));
        }
        d = d.min(hit_circle(p, u, v, DET_X, 0.0, DET_R));

        d
    }
}

pub const N_FE_BINS: usize = 10; // 1 cm bins over the 10 cm of Fe

const X_PLANES: [f64; 21] = [
    46.0,
    47.0,
    48.0,
    49.0,
    51.0,
    52.0,
    53.0,
    54.0,
    -RECESS_HALF_W,
    RECESS_HALF_W,
    -RECESS_CD_OUT,
    RECESS_CD_OUT,
    -CAVITY,
    CAVITY,
    -CD_OUT,
    CD_OUT,
    -WALL_OUT,
    WALL_OUT,
    HATCH_PE_OUT,
    HATCH_FE_OUT,
    CORRIDOR_OUT,
];

const Y_PLANES: [f64; 8] = [
    -HATCH_HALF_H,
    HATCH_HALF_H,
    -CAVITY,
    CAVITY,
    -CD_OUT,
    CD_OUT,
    -WALL_OUT,
    WALL_OUT,
];

#[inline]
fn hit_plane(x: f64, u: f64, a: f64) -> f64 {
    if u.abs() < 1e-12 {
        return f64::INFINITY;
    }
    let t = (a - x) / u;
    if t > EPS {
        t
    } else {
        f64::INFINITY
    }
}

#[inline]
fn hit_circle(p: V2, u: f64, v: f64, cx: f64, cy: f64, r: f64) -> f64 {
    let (dx, dy) = (p.x - cx, p.y - cy);
    let b = dx * u + dy * v;
    let c = dx * dx + dy * dy - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return f64::INFINITY;
    }
    let s = disc.sqrt();
    let t1 = -b - s;
    if t1 > EPS {
        return t1;
    }
    let t2 = -b + s;
    if t2 > EPS {
        return t2;
    }
    f64::INFINITY
}
