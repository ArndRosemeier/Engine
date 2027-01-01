//! Impact craters: the shape of one, and endless fields of them in any size,
//! for land without air ([`crate::globe::AirlessGlobe`]) and for asteroids.

use crate::ease::smoothstep;
use crate::globe::noise::{noise, seen};
use crate::rng::lowbias32;
use glam::DVec3;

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
pub(crate) const REACH: f32 = 2.2;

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
        // Only the newest are still bright.
        let fresh = smoothstep(0.55, 1.0, new) * (1.0 - smoothstep(0.75, REACH * 0.8, x));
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
    /// shows fade out. `ball`: the ground is a ball of this radius round the
    /// zero, and the middles of all craters lie on it; without one they lie
    /// anywhere in space.
    pub fn at(&self, p: DVec3, finest: f32, ball: Option<f64>) -> Dent {
        let mut all = Dent::default();
        let mut cell = self.cell;
        for octave in 0..self.octaves {
            let share = seen(cell * 0.2, finest);
            if share <= 0.0 {
                break;
            }
            // No rim is a perfect circle.
            let bent = 1.0 + 0.10 * noise(p / (cell * 0.13), self.seed ^ octave);
            for layer in 0..self.layers {
                let here = self.octave(p, cell, octave | layer << 8, bent, ball);
                all.height += here.height * share;
                all.fresh = all.fresh.max(here.fresh * share);
            }
            cell *= 0.5;
        }
        all
    }

    fn octave(&self, p: DVec3, cell: f64, octave: u32, bent: f32, ball: Option<f64>) -> Dent {
        // Each field on a grid of its own, or its craters would stand in rows.
        let shift = 0.5 + 0.37 * f64::from(octave >> 8) + 0.23 * f64::from(octave & 255);
        let q = p / cell - shift;
        let low = q.floor();
        let salt = self.seed ^ octave.wrapping_mul(0x9E37_79B1);
        let most = (self.share * 1024.0) as u32;
        let mut all = Dent::default();
        for i in 0..8 {
            let at = low + DVec3::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2));
            let middle = (at + shift) * cell;
            // On a ball those whose middle is within half a cell of its ground:
            // one for each piece of ground a cell wide, whichever way it faces.
            if ball.is_some_and(|r| (middle.length_squared() - r * r).abs() > cell * r) {
                continue;
            }
            let [x, y, z] = at.to_array().map(|v| v as i64 as u32);
            let h = lowbias32(
                lowbias32(z ^ salt)
                    ^ y.wrapping_mul(0x9E37_79B1)
                    ^ x.wrapping_mul(0x85EB_CA77).rotate_left(13),
            );
            if (h & 1023) > most {
                continue;
            }
            let h2 = lowbias32(h);
            let part = |s: u32| f64::from((h2 >> s) & 1023) / 1023.0 - 0.5;
            // Near enough to its cell's middle that no crater reaches past
            // the cells that are asked.
            let mut middle = middle + DVec3::new(part(0), part(10), part(20)) * (0.42 * cell);
            if let Some(r) = ball {
                middle *= r / middle.length();
            }
            let off = (p - middle).length_squared();
            if off > (0.2 * cell * f64::from(REACH) * 1.12).powi(2) {
                continue;
            }
            let h3 = lowbias32(h2);
            let size = (h3 & 1023) as f32 / 1023.0;
            let age = (h3 >> 10 & 1023) as f32 / 1023.0;
            let crater = Crater {
                radius: (cell * 0.2) as f32 * (0.5 + 0.5 * size),
                // Most are old: new ones are few.
                age: 1.0 - (1.0 - age).powi(3),
            };
            let here = crater.at(off.sqrt() as f32 * bent / crater.radius);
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
        let new = Crater {
            radius: 1.0,
            age: 0.0,
        };
        let old = Crater {
            radius: 1.0,
            age: 1.0,
        };
        assert!(new.at(0.0).height < old.at(0.0).height);
    }

    #[test]
    fn a_field_of_craters_has_no_seams() {
        let strewn = Strewn {
            seed: 3,
            cell: 100.0,
            octaves: 3,
            share: 0.5,
            layers: 1,
        };
        let on = |x: f64, z: f64| DVec3::new(x, 1.0e5, z).normalize() * 1.0e5;
        let there = |x: f64, z: f64| strewn.at(on(x, z), 0.0, Some(1.0e5)).height;
        let h = |x: f64| there(x, 40.0);
        for i in 0..8000 {
            let x = f64::from(i) * 0.1;
            assert!((h(x + 0.1) - h(x)).abs() < 0.35, "at {x}");
        }
        // And there are craters: on a part of the land, and deep ones.
        let all = (0..6400).map(|i| there(f64::from(i % 80) * 10.0, f64::from(i / 80) * 10.0));
        let (sunk, deep) = all.fold((0, 0.0f32), |(n, d), h| (n + i32::from(h < -0.5), d.min(h)));
        assert!((200..4000).contains(&sunk) && deep < -3.0, "{sunk} {deep}");
    }
}
