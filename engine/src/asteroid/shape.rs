//! Where an asteroid's ground is: one rule for the whole of it, asked at any
//! fineness.

use super::Asteroid;
use crate::craters::{Crater, Dent, Strewn, REACH};
use crate::ease::smoothstep;
use crate::globe::noise::{fbm, noise};
use crate::rng::SplitMix64;
use glam::{Quat, Vec3};

/// One rounded part of the body.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lobe {
    pub middle: Vec3,
    pub turn: Quat,
    pub half: Vec3,
}

/// A flat side, where a piece was knocked off.
#[derive(Clone, Copy, Debug)]
pub(super) struct Facet {
    pub out: Vec3,
    pub at: f32,
}

/// One of the great craters, placed one by one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hit {
    pub middle: Vec3,
    pub crater: Crater,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Shape {
    pub lobes: Vec<Lobe>,
    pub facets: Vec<Facet>,
    pub hits: Vec<Hit>,
    /// No ground is farther from the middle.
    pub reach: f32,
}

/// What the ground is like at a place.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ground {
    /// Metres above the ground; below 0 inside.
    pub over: f32,
    pub fresh: f32,
}

/// The lesser of two with the edge between them rounded over `r`.
fn smooth_min(a: f32, b: f32, r: f32) -> f32 {
    let h = (r - (a - b).abs()).max(0.0) / r.max(1e-6);
    a.min(b) - h * h * r * 0.25
}

impl Lobe {
    fn over(&self, p: Vec3) -> f32 {
        let q = self.turn.conjugate() * (p - self.middle);
        let k0 = (q / self.half).length();
        let k1 = (q / (self.half * self.half)).length();
        if k1 < 1e-9 {
            return -self.half.min_element();
        }
        k0 * (k0 - 1.0) / k1
    }
}

/// A direction, all of them alike.
pub(crate) fn any_way(rng: &mut SplitMix64) -> Vec3 {
    let y = rng.range(-1.0, 1.0);
    let (s, c) = rng.range(0.0, std::f32::consts::TAU).sin_cos();
    let r = (1.0 - y * y).sqrt();
    Vec3::new(r * c, y, r * s)
}

impl Shape {
    pub fn new(a: &Asteroid) -> Self {
        let mut rng = SplitMix64::new(a.seed ^ 0xA57E_201D);
        let half = a.half_m;
        let r = half.min_element();
        let mut lobes = Vec::new();
        match a.waist {
            // Two bodies that came to rest against each other.
            Some(waist) => {
                let big = half * Vec3::new(0.62, 1.0, 1.0);
                let small = half * Vec3::new(0.4, 0.72, 0.68);
                // The neck is as thick as `waist` says.
                let gap = (big.x + small.x) * (1.0 - 0.22 * waist);
                lobes.push(Lobe {
                    middle: Vec3::new(-gap * 0.38, 0.0, 0.0),
                    turn: Quat::from_rotation_z(rng.range(-0.3, 0.3)),
                    half: big,
                });
                lobes.push(Lobe {
                    middle: Vec3::new(gap * 0.62, half.y * 0.12, 0.0),
                    turn: Quat::from_rotation_z(rng.range(-0.5, 0.5)),
                    half: small,
                });
            }
            None => {
                lobes.push(Lobe {
                    middle: Vec3::ZERO,
                    turn: Quat::IDENTITY,
                    half,
                });
                for _ in 0..3 {
                    let way = any_way(&mut rng);
                    lobes.push(Lobe {
                        middle: way * half * rng.range(0.3, 0.55),
                        turn: Quat::from_axis_angle(any_way(&mut rng), rng.range(0.0, 1.5)),
                        half: half * rng.range(0.45, 0.7),
                    });
                }
            }
        }
        let facets = (0..a.facets)
            .map(|_| {
                let out = any_way(&mut rng);
                let far = lobes
                    .iter()
                    .map(|l| {
                        let q = l.turn.conjugate() * out;
                        l.middle.dot(out) + (q * l.half).length()
                    })
                    .fold(0.0, f32::max);
                Facet {
                    out,
                    at: far * rng.range(0.72, 0.93),
                }
            })
            .collect();
        let long = lobes
            .iter()
            .map(|l| l.middle.length() + l.half.max_element())
            .fold(0.0, f32::max);
        let mut shape = Self {
            lobes,
            facets,
            hits: Vec::new(),
            reach: long * 1.25,
        };
        // The great craters: few large ones, more and more of the small.
        for i in 0..a.great_craters {
            let out = any_way(&mut rng);
            let share = (i as f32 + 1.0).powf(-0.55);
            let radius = r * 0.62 * share * rng.range(0.7, 1.1);
            let from = out * shape.reach;
            let Some(middle) = shape.meet(a, from, -out, |p| shape.body(a, p, r * 0.02)) else {
                continue;
            };
            let age = 1.0 - (1.0 - rng.unit()).powi(2);
            shape.hits.push(Hit {
                middle,
                crater: Crater {
                    radius,
                    age: age.max(0.25 * (1.0 - share)),
                },
            });
        }
        shape
    }

    /// The first ground along a ray, by steps that cannot jump over it.
    pub fn meet(
        &self,
        _: &Asteroid,
        from: Vec3,
        way: Vec3,
        over: impl Fn(Vec3) -> f32,
    ) -> Option<Vec3> {
        let end = self.reach * 2.0 + from.length();
        let tiny = self.reach * 1e-6;
        let mut t = 0.0;
        for _ in 0..400 {
            let p = from + way * t;
            let d = over(p);
            if d.abs() < tiny {
                return Some(p);
            }
            t += d * 0.6;
            if t > end {
                return None;
            }
        }
        Some(from + way * t)
    }

    /// Its lobes, smooth: where "down" is taken from.
    pub fn smooth(&self, p: Vec3) -> f32 {
        let (first, rest) = self.lobes.split_first().expect("a lobe");
        let soft = first.half.min_element() * 0.35;
        let mut d = first.over(p);
        for l in rest {
            d = smooth_min(d, l.over(p), soft);
        }
        d
    }

    /// The body without its craters.
    fn body(&self, a: &Asteroid, p: Vec3, finest: f32) -> f32 {
        let r = a.half_m.min_element();
        let mut d = self.smooth(p);
        for f in &self.facets {
            // The greater of the two: a side cut flat, its edge a little worn.
            d = -smooth_min(-d, -(p.dot(f.out) - f.at), r * 0.07);
        }
        if d.abs() > r * 0.5 {
            return d * 0.8;
        }
        let q = p.as_dvec3();
        let seed = a.seed as u32;
        let wave = f64::from(r) * 0.9;
        d - fbm(q, seed, wave, 7, 0.47, finest) * r * a.lumps - self.terraces(a, p, finest)
    }

    /// Beds that stand out as steps, on bodies made of layers.
    fn terraces(&self, a: &Asteroid, p: Vec3, finest: f32) -> f32 {
        if a.terraces <= 0.0 {
            return 0.0;
        }
        let r = a.half_m.min_element();
        let mut sum = 0.0;
        for (k, share) in [(0.16, 1.0), (0.06, 0.45), (0.021, 0.2)] {
            let bed = r * k;
            if finest > bed * 0.35 {
                break;
            }
            let wander = noise(p.as_dvec3() / f64::from(r * 0.5), a.seed as u32 ^ 77) * r * 0.09;
            // Each lobe has layers of its own, like an onion cut askew.
            let l = self.lobes.iter().fold((f32::MAX, 0.0), |best, l| {
                let d = l.over(p);
                let lean = (p - l.middle).dot(l.turn * Vec3::new(0.3, 0.9, 0.25));
                if d < best.0 {
                    (d, lean)
                } else {
                    best
                }
            });
            let at = (l.1 + wander) / bed;
            let t = at - at.floor();
            // Flat for most of its depth, then a cliff.
            let step = t - smoothstep(0.78, 0.96, t);
            let here = smoothstep(
                -0.1,
                0.35,
                noise(p.as_dvec3() / f64::from(r * 0.37), a.seed as u32 ^ 91),
            );
            sum += step * bed * 0.5 * share * here;
        }
        sum * a.terraces
    }

    pub fn ground(&self, a: &Asteroid, p: Vec3, finest: f32) -> Ground {
        let over = self.body(a, p, finest);
        let r = a.half_m.min_element();
        if over.abs() > r * 0.35 {
            return Ground { over, fresh: 0.0 };
        }
        let mut all = Dent::default();
        for h in &self.hits {
            let d = p.distance_squared(h.middle);
            let reach = h.crater.radius * REACH;
            if d < reach * reach {
                let here = h.crater.at(d.sqrt() / h.crater.radius);
                all.height += here.height;
                all.fresh = all.fresh.max(here.fresh);
            }
        }
        if a.craters > 0.0 {
            let cell = f64::from(r) * 0.4;
            let strewn = Strewn {
                seed: a.seed as u32 ^ 0x5EED,
                cell,
                octaves: ((cell / 4.0).log2().ceil().max(0.0) as u32).min(14),
                share: a.craters,
                layers: 1,
            };
            let small = strewn.at(p.as_dvec3(), finest, None);
            all.height += small.height;
            all.fresh = all.fresh.max(small.fresh);
        }
        // Great heaps of dust lie smooth; elsewhere the ground is rough.
        let mut low = 0.0;
        if finest < 3.0 {
            let rough = fbm(p.as_dvec3(), a.seed as u32 ^ 0x77, 9.0, 5, 0.5, finest);
            low = rough * 0.28 * (1.0 - self.dust(a, p) * 0.8);
        }
        Ground {
            over: over - all.height - low,
            fresh: all.fresh,
        }
    }

    /// 0 to 1: how deep in dust a place is, with few blocks.
    pub fn dust(&self, a: &Asteroid, p: Vec3) -> f32 {
        let r = a.half_m.min_element();
        let n = fbm(
            p.as_dvec3(),
            a.seed as u32 ^ 0xD057,
            f64::from(r) * 0.55,
            3,
            0.5,
            0.0,
        );
        smoothstep(0.12, 0.45, n + a.dust - 0.35)
    }

    /// Out of the ground at `p`, from four places `step` apart.
    pub fn out(&self, a: &Asteroid, p: Vec3, step: f32, finest: f32) -> Vec3 {
        let mut n = Vec3::ZERO;
        for way in [
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::ONE,
        ] {
            n += way * self.ground(a, p + way * step, finest).over;
        }
        n.normalize_or(p.normalize_or(Vec3::Y))
    }
}
