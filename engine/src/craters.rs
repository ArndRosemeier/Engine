//! Impact craters: the shape of one, and endless fields of them in any size,
//! for land without air ([`crate::globe::AirlessGlobe`]) and for asteroids.

use crate::ease::smoothstep;
use crate::globe::noise::seen;
use crate::rng::lowbias32;
use glam::{DVec3, Vec3};

/// What one crater, or a field of them, does to a place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Dent {
    /// Metres the ground is raised (the rim) or sunk.
    pub height: f32,
    /// 0 to 1: how fresh the ground is, bright and full of blocks.
    pub fresh: f32,
}

/// One crater's form.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Crater {
    /// From its middle to the crest of its rim, metres.
    pub radius: f32,
    /// 0 new, with a sharp rim, to 1 old, a shallow bowl.
    pub age: f32,
}

/// As far as a crater's blanket of debris reaches, in its radii.
pub(crate) const REACH: f32 = 2.4;

impl Crater {
    /// `x`: from its middle, in its radii.
    pub fn at(&self, x: f32) -> Dent {
        if x >= REACH {
            return Dent::default();
        }
        let new = 1.0 - self.age;
        // A fifth as deep as it is wide when new, as they are on the Moon.
        // Wide ones fell in under their own weight: shallow, with flat floors.
        let wide = smoothstep(2_000.0, 30_000.0, self.radius);
        let depth = self.radius * (0.1 + 0.3 * new) / (1.0 + (self.radius / 7_000.0).powf(0.85));
        let rim = self.radius * (0.015 + 0.075 * new) * (1.0 - 0.72 * wide);
        // The wall is steepest under the crest; old ones are round all over.
        let steep = 2.0 + new * 0.9 + wide * 3.0;
        let soft = 0.05 + self.age * 0.22;
        let bowl = (rim + depth) * x.powf(steep) - depth;
        let apron = rim * (x.max(0.3).powi(-3) - REACH.powi(-3)) / (1.0 - REACH.powi(-3));
        let height = apron + (bowl - apron) * (1.0 - smoothstep(1.0 - soft, 1.0 + soft, x));
        let fresh = new * (1.0 - smoothstep(0.75, REACH * 0.8, x));
        Dent { height, fresh }
    }
}

/// How craters are strewn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Strewn {
    pub seed: u32,
    /// Sides of the cells of the largest ones, metres. A cell holds one
    /// crater at most, of up to a fifth of its side in radius.
    pub cell: f64,
    /// How many times the cells halve.
    pub octaves: u32,
    /// The share of the cells that have a crater.
    pub share: f32,
    /// How many such fields lie over each other.
    pub layers: u32,
}

impl Strewn {
    /// All the craters at `p`. Those smaller than a grid of `finest` metres
    /// shows fade out. `onto` brings the middle of a crater onto the ground
    /// and gives `None` for one too far from it.
    pub fn at(&self, p: DVec3, finest: f32, onto: impl Fn(DVec3, f64) -> Option<DVec3>) -> Dent {
        let mut all = Dent::default();
        let mut cell = self.cell;
        for octave in 0..self.octaves {
            let share = seen(cell * 0.2, finest);
            if share <= 0.0 {
                break;
            }
            for layer in 0..self.layers {
                let here = self.octave(p, cell, octave | layer << 8, &onto);
                all.height += here.height * share;
                all.fresh = all.fresh.max(here.fresh * share);
            }
            cell *= 0.5;
        }
        all
    }

    fn octave(
        &self,
        p: DVec3,
        cell: f64,
        octave: u32,
        onto: &impl Fn(DVec3, f64) -> Option<DVec3>,
    ) -> Dent {
        let q = p / cell - 0.5;
        let low = q.floor();
        let salt = self.seed ^ octave.wrapping_mul(0x9E37_79B1);
        let mut all = Dent::default();
        for i in 0..8 {
            let at = low + DVec3::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2));
            let [x, y, z] = at.to_array().map(|v| v as i64 as u32);
            let h = lowbias32(
                lowbias32(z ^ salt)
                    ^ y.wrapping_mul(0x9E37_79B1)
                    ^ x.wrapping_mul(0x85EB_CA77).rotate_left(13),
            );
            if (h & 1023) as f32 > self.share * 1024.0 {
                continue;
            }
            let h2 = lowbias32(h);
            let part = |s: u32| f64::from((h2 >> s) & 1023) / 1023.0;
            let middle = (at + 0.5 + (DVec3::new(part(0), part(10), part(20)) - 0.5) * 0.9) * cell;
            let reach = 0.2 * cell * f64::from(REACH);
            if middle.distance_squared(p) > (reach + cell * 0.55).powi(2) {
                continue;
            }
            let Some(middle) = onto(middle, cell * 0.5) else {
                continue;
            };
            let h3 = lowbias32(h2);
            let size = (h3 & 1023) as f32 / 1023.0;
            let age = (h3 >> 10 & 1023) as f32 / 1023.0;
            let crater = Crater {
                radius: (cell * 0.2) as f32 * (0.5 + 0.5 * size),
                // Most are old: new ones are few.
                age: 1.0 - (1.0 - age).powi(3),
            };
            let d: Vec3 = (p - middle).as_vec3();
            let here = crater.at(d.length() / crater.radius);
            all.height += here.height;
            all.fresh = all.fresh.max(here.fresh);
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crater_has_a_floor_a_rim_and_an_end() {
        for age in [0.0, 0.5, 1.0] {
            let c = Crater { radius: 100.0, age };
            let floor = c.at(0.0).height;
            let rim = c.at(1.1).height;
            assert!(floor < -5.0 && rim > 0.5, "{age}: {floor} {rim}");
            assert!(c.at(REACH - 0.01).height.abs() < 0.2);
            // No step anywhere.
            for i in 0..2400 {
                let x = i as f32 / 1000.0;
                let step = (c.at(x + 0.001).height - c.at(x).height).abs();
                assert!(step < 0.4, "{age} at {x}: {step}");
            }
        }
        let new = Crater { radius: 1.0, age: 0.0 };
        let old = Crater { radius: 1.0, age: 1.0 };
        assert!(new.at(0.0).height < old.at(0.0).height);
    }

    #[test]
    fn a_field_of_craters_has_no_seams() {
        let strewn = Strewn { seed: 3, cell: 100.0, octaves: 3, share: 0.5, layers: 1 };
        let on = |p: DVec3, _: f64| Some(DVec3::new(p.x, 0.0, p.z));
        let h = |x: f64| strewn.at(DVec3::new(x, 0.0, 40.0), 0.0, on).height;
        let mut deep = 0.0f32;
        for i in 0..8000 {
            let x = f64::from(i) * 0.1;
            deep = deep.min(h(x));
            assert!((h(x + 0.1) - h(x)).abs() < 0.35, "at {x}");
        }
        assert!(deep < -2.0);
    }
}
