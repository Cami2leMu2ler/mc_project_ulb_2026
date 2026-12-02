// MATH-H410 Monte Carlo project (ULB, 2026)
// Author: C. Muller, December 2026

#[derive(Default, Clone)]
pub struct Tally {
    s1: f64,  // Sum of scores per history
    s2: f64,  // Sum of the SQUARES of the scores per history
    n: u64,   // Number of histories
    nz: u64,  // Non-zero score histories (low = unreliable estimate)
    max: f64, // Largest score for a single history
}

impl Tally {
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.s1 += x;
        self.s2 += x * x;
        self.n += 1;
        if x != 0.0 {
            self.nz += 1;
        }
        if x > self.max {
            self.max = x;
        }
    }

    pub fn max_share(&self) -> f64 {
        if self.s1 <= 0.0 {
            return 0.0;
        }
        self.max / self.s1
    }

    pub fn fom(&self, secs: f64) -> f64 {
        let r = self.rel_err();
        if !r.is_finite() || r == 0.0 || secs <= 0.0 {
            return 0.0;
        }
        1.0 / (r * r * secs) // FOM = 1 / (R^2 T)
    }

    pub fn nonzero(&self) -> u64 {
        self.nz
    }

    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        self.s1 / self.n as f64
    }

    /// Relative error of the MEAN: sigma(x_bar) / x_bar.
    pub fn rel_err(&self) -> f64 {
        let n = self.n as f64;
        let m = self.mean();
        if self.n < 2 || m == 0.0 {
            return f64::INFINITY;
        }
        ((self.s2 / n - m * m).max(0.0) / (n - 1.0)).sqrt() / m.abs()
    }
}

pub struct Profile {
    pub bins: Vec<Tally>,
    local: Vec<f64>, // current-history accumulators
}

impl Profile {
    pub fn new(n_bins: usize) -> Self {
        Profile {
            bins: vec![Tally::default(); n_bins],
            local: vec![0.0; n_bins],
        }
    }

    #[inline]
    pub fn score(&mut self, bin: usize, x: f64) {
        self.local[bin] += x;
    }

    pub fn end_history(&mut self) {
        for (b, l) in self.bins.iter_mut().zip(self.local.iter_mut()) {
            b.push(*l);
            *l = 0.0;
        }
    }
}
