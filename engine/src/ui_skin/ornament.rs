//! Engraved ornament on the skin's brass: filigree round rings (rivets,
//! scroll-work, an outer hairline, armillary bands on big portraits) and
//! the star chart under the target astrolabe's glass. How much of it shows
//! is the skin's `shape.filigree` and `shape.star_chart`.

use super::paint::{self, polar, Xf};
use super::ui::SkinUi;
use egui::{pos2, vec2, Pos2};

/// A small deterministic hash in 0..1 (star places, scroll phases).
pub(crate) fn hash01(i: u32, k: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B1) ^ k.wrapping_mul(0x85EB_CA77).rotate_left(13);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39);
    x ^= x >> 15;
    (x & 0x00FF_FFFF) as f32 / 16_777_216.0
}

/// A C-scroll: a curl that winds in from `start`, `turn` = +1 or -1 for its
/// hand, `size` its outer radius, `heading` (radians) the way it opens.
fn curl(start: Pos2, heading: f32, turn: f32, size: f32) -> Vec<Pos2> {
    let steps = 14;
    let centre = start + vec2(heading.cos(), heading.sin()) * size;
    let a0 = heading + std::f32::consts::PI;
    (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let a = a0 + turn * t * 5.0;
            let rr = size * (1.0 - 0.62 * t);
            centre + vec2(a.cos(), a.sin()) * rr
        })
        .collect()
}

/// Splits a closed curve into the runs of points outside radius `hide`
/// round `c` (an orbit band passes behind the portrait).
fn outside_runs(pts: &[Pos2], c: Pos2, hide: f32) -> Vec<Vec<Pos2>> {
    let mut runs = vec![];
    let mut cur: Vec<Pos2> = vec![];
    for p in pts {
        if p.distance(c) > hide {
            cur.push(*p);
        } else if cur.len() > 1 {
            runs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() > 1 {
        runs.push(cur);
    }
    runs
}

impl SkinUi<'_> {
    /// Filigree round a brass ring of radius `rim` at `c`: rivets on it,
    /// paired scrolls with a leaf between them on an outer hairline, and
    /// with `orbits` two armillary bands precessing slowly round the
    /// portrait and a small crown on top.
    pub(crate) fn filigree(&self, xf: Xf, c: Pos2, rim: f32, rivets: u32, orbits: bool) {
        let amount = self.skin.shape.filigree.clamp(0.0, 1.0);
        if amount <= 0.0 {
            return;
        }
        let px = self.px(xf);
        let hi = self.skin.rgba("brass_hi");
        let brass = self.skin.rgba("brass");
        let dark = [0.0, 0.0, 0.0, 1.0];
        let line = rim + 8.0;
        let n = rivets.max(2);
        // The hairline, with a dark line under it so it reads on sky.
        let ring: Vec<Pos2> = (0..=120).map(|i| polar(c, line, i as f32 * 3.0)).collect();
        self.line(xf, &ring, 3.0, dark, 0.3 * amount);
        self.line(xf, &ring, 1.5, brass, amount);
        let step = 360.0 / n as f32;
        for i in 0..n {
            let a = i as f32 * step;
            // A rivet on the rim.
            let rp = polar(c, rim + 3.0, a);
            self.fill_color(
                xf,
                &paint::disc(rp + vec2(0.5, 0.7), 2.8, px),
                dark,
                0.5 * amount,
            );
            self.fill_color(xf, &paint::disc(rp, 2.3, px), brass, amount);
            self.fill_color(xf, &paint::disc(rp - vec2(0.6, 0.6), 1.0, px), hi, amount);
            // Two scrolls facing each other halfway to the next rivet, a leaf between.
            let mid = a + step * 0.5;
            let leaf = polar(c, line, mid);
            let out = (mid - 90.0).to_radians();
            let dir = vec2(out.cos(), out.sin());
            let d = vec2(dir.y, -dir.x);
            let lr = 3.2;
            let diamond = [
                leaf + dir * lr * 1.6,
                leaf + d * lr,
                leaf - dir * lr * 1.2,
                leaf - d * lr,
            ];
            self.polygon(xf, &diamond, hi, 0.9 * amount);
            let span = (step * 0.18).min(9.0);
            for side in [-1.0f32, 1.0] {
                let p = polar(c, line, mid + side * span);
                let tangent =
                    (mid + side * span + 90.0 * side).to_radians() - std::f32::consts::FRAC_PI_2;
                let pts = curl(p, tangent, side, 4.4);
                self.line(xf, &pts, 2.8, dark, 0.3 * amount);
                self.line(xf, &pts, 1.5, hi, amount);
            }
        }
        if !orbits {
            return;
        }
        // Two armillary bands, tilted ellipses precessing in opposite ways;
        // they pass behind the portrait.
        let m = &self.skin.motion;
        let big_r = line + 9.0;
        for (k, base) in [(1.0f32, 32.0f32), (-1.0, -28.0)] {
            let rot = (base + k * self.spin(m.ring_spin * 3.0)).to_radians();
            let (cs, sn) = (rot.cos(), rot.sin());
            let pts: Vec<Pos2> = (0..=96)
                .map(|i| {
                    let t = i as f32 / 96.0 * std::f32::consts::TAU;
                    let (x, y) = (t.cos() * big_r, t.sin() * big_r * 0.26);
                    c + vec2(x * cs - y * sn, x * sn + y * cs)
                })
                .collect();
            for run in outside_runs(&pts, c, rim + 2.0) {
                self.line(xf, &run, 3.2, dark, 0.28 * amount);
                self.line(xf, &run, 1.6, brass, 0.95 * amount);
            }
        }
        // A small crown on top: a diamond on a stem between two spurs.
        let top = polar(c, line + 3.0, 0.0);
        let up = vec2(0.0, -1.0);
        self.line(xf, &[top, top + up * 7.0], 1.4, hi, 0.9 * amount);
        for side in [-1.0f32, 1.0] {
            let pts = curl(
                top + up * 2.0,
                if side < 0.0 {
                    std::f32::consts::PI
                } else {
                    0.0
                },
                -side,
                3.2,
            );
            self.line(xf, &pts, 1.1, hi, 0.8 * amount);
        }
        let tip = top + up * 11.0;
        self.glow(xf, tip, 1.0, 7.0, self.skin.rgba("frost"), 0.35 * amount);
        self.polygon(
            xf,
            &[
                tip + up * 4.5,
                tip + vec2(3.0, 0.0),
                tip - up * 4.0,
                tip - vec2(3.0, 0.0),
            ],
            self.skin.rgba("frost"),
            amount,
        );
    }

    /// Filigree on the ability arc (centre `cc`, radius `rr`, ±`band`
    /// degrees): a leaf and two scrolls over every socket on the outer rim,
    /// and capped ends with a moon-glass bead.
    pub(crate) fn hotbar_filigree(&self, xf: Xf, cc: Pos2, rr: f32, band: f32, sockets: &[f32]) {
        let amount = self.skin.shape.filigree.clamp(0.0, 1.0);
        if amount <= 0.0 {
            return;
        }
        let px = self.px(xf);
        let hi = self.skin.rgba("brass_hi");
        let brass = self.skin.rgba("brass");
        let dark = [0.0, 0.0, 0.0, 1.0];
        let rim = rr + 49.0;
        for &a in sockets {
            let out = (a - 90.0).to_radians();
            let dir = vec2(out.cos(), out.sin());
            let d = vec2(dir.y, -dir.x);
            let leaf = polar(cc, rim + 4.0, a);
            let diamond = [
                leaf + dir * 6.0,
                leaf + d * 3.2,
                leaf - dir * 2.5,
                leaf - d * 3.2,
            ];
            self.polygon(xf, &diamond, dark, 0.35 * amount);
            self.polygon(xf, &diamond, hi, amount);
            for side in [-1.0f32, 1.0] {
                let p = leaf + d * (side * 5.0) - dir * 1.5;
                let heading = (d * side).angle();
                let pts = curl(p, heading, -side, 4.0);
                self.line(xf, &pts, 2.6, dark, 0.3 * amount);
                self.line(xf, &pts, 1.4, hi, amount);
            }
        }
        for side in [-1.0f32, 1.0] {
            let a = side * band;
            let (p0, p1) = (polar(cc, rr - 52.0, a), polar(cc, rr + 52.0, a));
            self.line(xf, &[p0, p1], 5.0, dark, 0.3 * amount);
            self.line(xf, &[p0, p1], 3.0, brass, amount);
            let out = (a - 90.0).to_radians();
            let dir = vec2(out.cos(), out.sin());
            for (end, k) in [(p1, 1.0f32), (p0, -1.0)] {
                let pts = curl(end, (dir * k).angle(), side * k, 5.0);
                self.line(xf, &pts, 1.6, hi, amount);
            }
            // A moon-glass bead set in the cap.
            let bead = polar(cc, rr, a);
            self.fill_color(xf, &paint::disc(bead, 9.0, px), dark, 0.35 * amount);
            self.fill_color(xf, &paint::disc(bead, 7.5, px), brass, amount);
            self.glow(xf, bead, 2.0, 14.0, self.skin.rgba("frost"), 0.35 * amount);
            self.fill_color(
                xf,
                &paint::disc(bead, 5.0, px),
                self.skin.rgba("frost"),
                amount,
            );
            self.fill_color(
                xf,
                &paint::disc(bead - vec2(1.5, 1.5), 1.6, px),
                [1.0; 4],
                0.8 * amount,
            );
        }
    }

    /// The star chart engraved under the astrolabe's glass: tropics and
    /// hour lines, an ecliptic, and twinkling stars joined into a few
    /// constellations. The chart lies in the half disc of `radius` above the
    /// pivot, squashed by `tilt` like the astrolabe.
    pub(crate) fn star_chart(&self, xf: Xf, radius: f32, tilt: f32) {
        let n = self.skin.shape.star_chart;
        if n == 0 {
            return;
        }
        let px = self.px(xf);
        let brass = self.skin.rgba("brass");
        let lo = self.skin.rgba("brass_lo");
        let frost = self.skin.rgba("frost");
        let at = |a: f32, r: f32| {
            let a = a.to_radians();
            pos2(a.sin() * r, -a.cos() * r * tilt)
        };
        // Tropics and hour lines.
        for (rr, al) in [(radius * 0.72, 0.55), (radius * 0.45, 0.45)] {
            let arc: Vec<Pos2> = (-90..=90).step_by(3).map(|a| at(a as f32, rr)).collect();
            self.line(xf, &arc, 1.2, brass, al);
        }
        for i in 0..=6 {
            let a = -90.0 + i as f32 * 30.0;
            self.line(xf, &[at(a, 16.0), at(a, radius - 4.0)], 1.0, lo, 0.4);
        }
        // The ecliptic: an off-centre circle, the part inside the chart.
        let ec: Vec<Pos2> = (0..=90)
            .map(|i| {
                let t = i as f32 / 90.0 * std::f32::consts::TAU;
                pos2(
                    t.cos() * radius * 0.62 + radius * 0.12,
                    (t.sin() * radius * 0.62 - radius * 0.38) * tilt,
                )
            })
            .collect();
        let inside =
            |p: &Pos2| p.y < -2.0 && (p.x * p.x + (p.y / tilt).powi(2)).sqrt() < radius - 4.0;
        let mut run: Vec<Pos2> = vec![];
        for p in &ec {
            if inside(p) {
                run.push(*p);
            } else {
                if run.len() > 1 {
                    self.line(xf, &run, 1.2, brass, 0.55);
                }
                run.clear();
            }
        }
        if run.len() > 1 {
            self.line(xf, &run, 1.2, brass, 0.55);
        }
        // Stars, in constellations of four.
        let m = &self.skin.motion;
        let stars: Vec<(Pos2, f32)> = (0..n)
            .map(|i| {
                let a = -82.0 + 164.0 * hash01(i, 1);
                let r = radius * (0.18 + 0.78 * hash01(i, 2).sqrt());
                (at(a, r), 1.0 + 2.0 * hash01(i, 3).powi(2))
            })
            .collect();
        for i in 0..stars.len().saturating_sub(1) {
            if i % 4 == 3 {
                continue;
            }
            let (a, b) = (stars[i].0, stars[i + 1].0);
            if a.distance(b) < radius * 0.42 {
                self.line(xf, &[a, b], 1.0, frost, 0.35);
            }
        }
        for (i, (p, size)) in stars.iter().enumerate() {
            let tw = 0.6
                + 0.4
                    * self.wave(
                        m.twinkle * (1.0 + hash01(i as u32, 4)),
                        hash01(i as u32, 5) * 6.3,
                    );
            if *size > 1.8 {
                self.glow(xf, *p, 0.5, size * 4.5, frost, 0.4 * tw);
            }
            self.fill_color(xf, &paint::disc(*p, *size, px), frost, tw);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn the_hash_spreads_over_zero_to_one() {
        let v: Vec<f32> = (0..1000).map(|i| hash01(i, 7)).collect();
        assert!(v.iter().all(|x| (0.0..1.0).contains(x)));
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        assert!((mean - 0.5).abs() < 0.05, "mean {mean}");
        assert!(v.iter().filter(|x| **x < 0.1).count() > 50);
    }

    #[test]
    #[ignore = "full"]
    fn orbit_bands_hide_behind_the_portrait() {
        let pts: Vec<Pos2> = (0..=36)
            .map(|i| {
                let t = i as f32 / 36.0 * std::f32::consts::TAU;
                pos2(t.cos() * 50.0, t.sin() * 10.0)
            })
            .collect();
        let runs = outside_runs(&pts, Pos2::ZERO, 30.0);
        assert_eq!(
            runs.len(),
            3,
            "the right lobe is split at the closing point"
        );
        assert!(runs.iter().flatten().all(|p| p.to_vec2().length() > 30.0));
    }
}
