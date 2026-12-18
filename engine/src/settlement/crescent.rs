//! A curved street frontage with two tapered wings. Keep plans in their
//! own rectangular working coordinates, then use one transform for the
//! footprint, cut meshes, occupants and physics. The door sits on a flat.
use super::{geom2::ensure_ccw, solids::SolidBox, town::TownBuilding};

mod mesh;

const BANDS: usize = 5;

/// Piecewise linear in width, affine in depth. Invertible even at the tips.
#[derive(Clone, Copy, Debug, Default)]
pub struct Crescent {
    flat: f64,
    step: f64,
    bow: f64,
    taper: f64,
}

impl TownBuilding {
    /// Set the sweep (metres toward the street) before siting foundations.
    /// A zero sweep restores the original rectangular footprint.
    pub fn bend(&mut self, metres: f64) {
        self.style.bow_m = metres.clamp(0., self.hv * 0.8);
        let curve = self.crescent();
        let mut poly = Vec::new();
        let (s, c) = self.angle.sin_cos();
        for sign in [-1., 1.] {
            for i in 0..=2 * BANDS + 1 {
                if curve.bow == 0. && i != 0 && i != 2 * BANDS + 1 {
                    continue;
                }
                let a = -sign * curve.knot(i);
                let v = curve.map(a, sign * self.hv);
                poly.extend([self.cx + c * a + self.vx * v, self.cz + s * a + self.vz * v]);
            }
        }
        self.poly = ensure_ccw(poly);
    }

    /// The same curve for attached geometry, lights and occupancy queries.
    pub fn crescent(&self) -> Crescent {
        let flat = 1.45f64.min(self.hu * 0.4);
        Crescent {
            flat,
            step: (self.hu - flat) / BANDS as f64,
            bow: self.style.bow_m,
            taper: 0.43 / self.hv.max(0.01),
        }
    }
}

impl Crescent {
    fn knot(self, i: usize) -> f64 {
        if i <= BANDS {
            -self.flat - self.step * (BANDS - i) as f64
        } else {
            self.flat + self.step * (i - BANDS - 1) as f64
        }
    }

    fn offset(self, a: f64) -> (f64, f64) {
        if self.bow == 0. || a.abs() <= self.flat {
            return (0., 0.);
        }
        let x = ((a.abs() - self.flat) / self.step).min(BANDS as f64);
        let i = x.floor().min((BANDS - 1) as f64);
        let h = self.bow / (BANDS * BANDS) as f64;
        let delta = h * (2. * i + 1.);
        (
            h * i * i + (x - i) * delta,
            if x < BANDS as f64 {
                a.signum() * delta / self.step
            } else {
                0.
            },
        )
    }

    /// Depth from the plot centre for a point in the working plan.
    pub fn map(self, a: f64, v: f64) -> f64 {
        v - self.offset(a).0 * (1. + self.taper * v)
    }

    /// Depth in the working plan for a point in the bent building.
    pub fn inverse(self, a: f64, v: f64) -> f64 {
        let shift = self.offset(a).0;
        (v + shift) / (1. - self.taper * shift)
    }

    // Orient narrow wall strips along their chords. For wide slabs, split
    // by error normal to the edge. A steep wing mostly runs lengthwise:
    // cutting for every 18 cm in depth there made dozens of tiny slivers.
    pub(super) fn boxes(
        self,
        b: &TownBuilding,
        out: &mut Vec<SolidBox>,
        a: [f64; 2],
        y: [f64; 2],
        v: [f64; 2],
    ) {
        let (s, c) = b.angle.sin_cos();
        let depth = v[1] - v[0];
        let mid = (v[0] + v[1]) * 0.5;
        let mut left = a[0];
        for right in (0..=2 * BANDS + 1)
            .map(|i| self.knot(i))
            .filter(|&x| x > a[0] && x < a[1])
            .chain([a[1]])
        {
            let slope = (self.map(right, mid) - self.map(left, mid)) / (right - left);
            let thin = depth <= 0.6;
            let cuts = if thin {
                1
            } else {
                let run = right - left;
                let rise = v
                    .into_iter()
                    .map(|z| (self.map(right, z) - self.map(left, z)).abs())
                    .fold(0., f64::max);
                // The rectangle samples the midpoint. The furthest corner
                // is at most 9 cm from the chord, even on a steep segment.
                let deviation = rise * run / run.hypot(rise);
                (deviation / 0.18).ceil().max(1.) as usize
            };
            let width = (right - left) / cuts as f64;
            let tilt = if thin { slope } else { 0. };
            let length = tilt.hypot(1.);
            let yaw = (-(s + tilt * b.vz)).atan2(c + tilt * b.vx).to_degrees();
            for j in 0..cuts {
                let x = left + (j as f64 + 0.5) * width;
                let z = self.map(x, mid);
                let thick = self.map(x, v[1]) - self.map(x, v[0]);
                out.push(SolidBox {
                    center: [
                        b.cx + c * x + b.vx * z,
                        b.floor_y + (y[0] + y[1]) * 0.5,
                        b.cz + s * x + b.vz * z,
                    ],
                    half: [
                        width * length * 0.5 + 0.003,
                        (y[1] - y[0]) * 0.5,
                        thick * 0.5 / length,
                    ],
                    yaw_deg: yaw,
                    pitch_deg: 0.,
                });
            }
            left = right;
        }
    }
}
