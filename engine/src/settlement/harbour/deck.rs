//! The feet of the harbour. The meshes, fixed boxes and saved positions
//! all get their deck heights and street landing from the harbour plan.

use super::super::{
    geom2::{closest_on_polyline, dist_point_poly_edge, dist_sq_point_seg, point_in_poly},
    solids::SolidBox,
};
use super::*;

const RUN: f64 = 8.;
const END: f64 = 14.;
const WIDTH: f64 = 5.;

/// Shore normals can cross on a tight bend. Work outward from the street,
/// checking the two triangles of each paving panel. At a reversal, carry
/// the preceding panel's offset on to the next post instead. Repair the
/// plan itself so both the visible back wall and its solid stay simple.
pub(super) fn unfold_back(edge: &[f64], back: &mut [f64]) {
    let n = edge.len() / 2;
    let mid = n / 2;
    let at = |p: &[f64], i: usize| DVec2::new(p[i * 2], p[i * 2 + 1]);
    for i in (0..mid).rev().chain(mid + 1..n) {
        let (j, sign) = if i < mid { (i + 1, -1.) } else { (i - 1, 1.) };
        let a = at(edge, j);
        let b = at(edge, i);
        let c = at(back, i);
        let d = at(back, j);
        if sign * (b - a).perp_dot(c - a) <= 0. || sign * (c - a).perp_dot(d - a) <= 0. {
            back[i * 2..i * 2 + 2].copy_from_slice(&(b + (d - a)).to_array());
        }
    }
}

impl HarbourPlan {
    fn mid(&self) -> (DVec2, DVec2) {
        let i = self.back.len() / 4 * 2;
        (
            DVec2::new(self.back[i], self.back[i + 1]),
            DVec2::new(self.out[i], self.out[i + 1]),
        )
    }

    /// Foot of the harbour street, ten metres behind the quay's midpoint.
    pub fn landing(&self) -> [f64; 2] {
        self.approach()[0]
    }

    /// Final straight of the harbour street, from dry land onto the flags.
    pub fn approach(&self) -> [[f64; 2]; 2] {
        let (back, dir) = self.mid();
        [(back - dir * 10.).to_array(), (back + dir * 4.).to_array()]
    }

    /// Keep a route clear of stalls and gear up the ramp, across the
    /// quay and onto each pier. Allow for the spread of a cargo stack.
    pub(crate) fn blocks_approach(&self, x: f64, z: f64) -> bool {
        let [[a, b], [c, d]] = self.approach();
        dist_sq_point_seg(x, z, a, b, c, d) < 4.5 * 4.5
            || self.piers.iter().any(|p| {
                let dx = p.x1 - p.x0;
                let dz = p.z1 - p.z0;
                let s = 12. / dx.hypot(dz);
                dist_sq_point_seg(x, z, p.x0, p.z0, p.x0 - s * dx, p.z0 - s * dz) < 4. * 4.
            })
    }

    fn on_mole(&self, x: f64, z: f64) -> bool {
        if self.mole.len() < 4 {
            return false;
        }
        // The breakwater begins with a square slab on the paving.
        // Clamping distance to the line alone adds a phantom semicircle
        // of raised stone behind the first slab.
        let hit = closest_on_polyline(&self.mole, x, z);
        let m = &self.mole;
        hit.d <= MOLE_HALF
            && (hit.s > 0. || (x - m[0]) * (m[2] - m[0]) + (z - m[1]) * (m[3] - m[1]) >= 0.)
    }

    /// Top of the walkable structure at a world point, for placing and
    /// restoring walkers. Keep a swimmer beneath an open pier below deck.
    pub fn floor(&self, x: f64, z: f64) -> Option<f64> {
        if self
            .light
            .is_some_and(|[a, b]| (x - a).hypot(z - b) <= LIGHT_BASE)
            || self.on_mole(x, z)
        {
            return Some(self.quay_y + MOLE_RISE);
        }
        if let Some(p) = self.piers.iter().find(|p| pier_dist(p, x, z) <= 0.) {
            return Some(p.deck_y + DECK_TOP);
        }
        if point_in_poly(&self.quay, x, z) || dist_point_poly_edge(&self.quay, x, z) < 1e-6 {
            return Some(self.quay_y);
        }
        let start = DVec2::from_array(self.landing());
        let delta = DVec2::new(x, z) - start;
        let dir = self.mid().1;
        let t = dir.dot(delta);
        ((0.0..=END).contains(&t) && dir.perp_dot(delta).abs() <= WIDTH / 2.)
            .then(|| self.landing_y + (self.quay_y - self.landing_y) * (t / RUN).min(1.))
    }

    pub(super) fn ramp_mesh(&self, o: &mut Out) {
        let dir = self.mid().1;
        let at = |s: f64, v: f64, y: f64| {
            let p = DVec2::from_array(self.landing()) + dir * s + dir.perp() * v;
            [p.x, y, p.y]
        };
        let w = WIDTH / 2.;
        let top = self.quay_y;
        let low = self.landing_y;
        let bed = low.min(top) - 0.65;
        for (a, b, ya, yb) in [(0., RUN, low, top), (RUN, END, top, top)] {
            let dy = ya - yb;
            // Keep the apron just below the flags wherever they overlap.
            o.quad(
                [
                    at(a, -w, ya - 0.007),
                    at(b, -w, yb - 0.007),
                    at(b, w, yb - 0.007),
                    at(a, w, ya - 0.007),
                ],
                [dir.x * dy, b - a, dir.y * dy],
                [[a, 0.], [b, 0.], [b, WIDTH], [a, WIDTH]],
                BuildingMat::Flags,
                PAVING,
            );
            for s in [-1., 1.] {
                o.quad(
                    [
                        at(a, w * s, ya),
                        at(b, w * s, yb),
                        at(b, w * s, bed),
                        at(a, w * s, bed),
                    ],
                    [-dir.y * s, 0., dir.x * s],
                    [[a, ya], [b, yb], [b, bed], [a, bed]],
                    BuildingMat::Ashlar,
                    QUAY_STONE,
                );
            }
        }
    }

    /// Called only by town_solids, for both movement and sight.
    pub(in crate::settlement) fn add_solids(&self, out: &mut Vec<SolidBox>) {
        paving(self, out);
        let dir = self.mid().1;
        let start = DVec2::from_array(self.landing());
        let rise = self.quay_y - self.landing_y;
        let length = RUN.hypot(rise);
        let thickness = 0.36;
        // A pitched slab's centre is half its thickness below the slope,
        // along its normal. Its high end meets the level apron.
        let mid = start + dir * (RUN + rise / length * thickness) * 0.5;
        out.push(SolidBox {
            center: [
                mid.x,
                (self.quay_y + self.landing_y - RUN / length * thickness) * 0.5,
                mid.y,
            ],
            half: [WIDTH / 2., thickness / 2., length / 2.],
            yaw_deg: dir.x.atan2(dir.y).to_degrees(),
            pitch_deg: rise.atan2(RUN).to_degrees(),
        });
        slab(
            out,
            start + dir * RUN,
            start + dir * END,
            WIDTH,
            LOWEST,
            self.quay_y,
        );
        for p in &self.piers {
            let a = DVec2::new(p.x0, p.z0);
            let b = DVec2::new(p.x1, p.z1);
            let axis = (b - a).normalize();
            slab(
                out,
                a - axis * DECK_LAP,
                b,
                p.half * 2.,
                p.deck_y - DECK_DEPTH,
                p.deck_y + DECK_TOP,
            );
        }
        self.mole_solids(out);
    }

    fn mole_solids(&self, out: &mut Vec<SolidBox>) {
        let n = self.mole.len() / 2;
        if n < 2 {
            return;
        }
        let p = |i: usize| DVec2::new(self.mole[i * 2], self.mole[i * 2 + 1]);
        let top = self.quay_y + MOLE_RISE;
        let inside = if (p(1) - p(0)).perp_dot(p(n - 1) - p(n - 2)) >= 0. {
            1.
        } else {
            -1.
        };
        let light = self.light.map(DVec2::from_array);
        for i in 1..n {
            let (a, b) = (p(i - 1), p(i));
            let dir = (b - a).normalize();
            // Extend the outer edge to the bisector at each bend.
            let lap = |i: usize| {
                if i == 0 || i == n - 1 {
                    return DVec2::ZERO;
                }
                let u = (p(i) - p(i - 1)).normalize();
                let v = (p(i + 1) - p(i)).normalize();
                dir * MOLE_HALF * u.perp_dot(v).abs() / (1. + u.dot(v)).max(1e-6)
            };
            let (a, end) = (a - lap(i - 1), b + lap(i));
            slab(out, a, end, MOLE_HALF * 2., LOWEST, top);
            if light.is_none_or(|l| b.distance(l) > LIGHT_BASE + 0.5) {
                let offset = dir.perp() * inside * (MOLE_HALF - PARAPET_WIDTH / 2.);
                slab(
                    out,
                    a - offset,
                    end - offset,
                    PARAPET_WIDTH,
                    top,
                    top + PARAPET_HEIGHT,
                );
            }
        }
        if let Some(l) = light {
            // Diametric strips inscribed in the round platform and tower.
            for (r, lo, hi) in [
                (LIGHT_BASE, LOWEST, top),
                (TOWER_RADIUS, top, top + TOWER_HEIGHT),
            ] {
                for i in 0..8 {
                    let d = DVec2::from_angle(std::f64::consts::PI * i as f64 / 8.) * r;
                    slab(out, l - d * 0.98, l + d * 0.98, r * 0.39, lo, hi);
                }
            }
        }
    }
}

fn slab(out: &mut Vec<SolidBox>, a: DVec2, b: DVec2, width: f64, lo: f64, hi: f64) {
    let centre = (a + b) * 0.5;
    let d = b - a;
    if d.length_squared() < 1e-10 {
        return;
    }
    out.push(SolidBox {
        center: [centre.x, (hi + lo) / 2., centre.y],
        half: [width / 2., (hi - lo) / 2., d.length() / 2.],
        yaw_deg: d.x.atan2(d.y).to_degrees(),
        pitch_deg: 0.,
    });
}

/// Follow the exact edges with retaining walls. Between walls, fill the
/// footprint with parallel boxes. Cut the sweep at every polygon vertex
/// so a strip cannot jump an inlet. The ends fit inside the outline, with
/// the retaining wall covering each wedge left by a slanted edge.
fn paving(h: &HarbourPlan, out: &mut Vec<SolidBox>) {
    const WALL: f64 = 0.85;
    let first = out.len();
    let end = h.edge.len() - 2;
    let x_axis =
        DVec2::new(h.edge[end] - h.edge[0], h.edge[end + 1] - h.edge[1]).normalize_or(DVec2::X);
    let z_axis = x_axis.perp();
    let pts: Vec<_> = h
        .quay
        .chunks_exact(2)
        .map(|p| DVec2::new(p[0], p[1]))
        .collect();
    let segments = || pts.iter().copied().zip(pts.iter().copied().cycle().skip(1));
    for (a, b) in segments() {
        let off = (b - a).normalize_or_zero().perp() * WALL * 0.5;
        slab(out, a + off, b + off, WALL, LOWEST, h.quay_y);
    }
    let mut cuts: Vec<_> = pts.iter().map(|p| x_axis.dot(*p)).collect();
    cuts.sort_by(f64::total_cmp);
    let mut spans = Vec::new();
    for pair in cuts.windows(2) {
        let (start, end) = (pair[0], pair[1]);
        if end - start < 1e-5 {
            continue;
        }
        let mid = (start + end) / 2.;
        spans.clear();
        // Intersection with each active edge at the middle of this interval.
        for (a, b) in segments() {
            let (x0, x1) = (x_axis.dot(a), x_axis.dot(b));
            if (x0 > mid) == (x1 > mid) {
                continue;
            }
            let slope = z_axis.dot(b - a) / (x1 - x0);
            spans.push((z_axis.dot(a) + slope * (mid - x0), slope));
        }
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        for span in spans.chunks_exact(2) {
            let ((lo, dl), (hi, dh)) = (span[0], span[1]);
            let k = dl.abs().max(dh.abs());
            // Perpendicular error across a slice is width*sin(angle).
            let count = (((end - start) / WALL * k / k.hypot(1.)).ceil() as usize).max(1);
            let width = (end - start) / count as f64;
            for j in 0..count {
                let x = start + width * (j as f64 + 0.5);
                let a = lo + dl * (x - mid) + dl.abs() * width * 0.5;
                let b = hi + dh * (x - mid) - dh.abs() * width * 0.5;
                if b > a {
                    slab(
                        out,
                        x_axis * x + z_axis * a,
                        x_axis * x + z_axis * b,
                        width,
                        LOWEST,
                        h.quay_y,
                    );
                }
            }
        }
    }
    // The controller and sight rays use f32. Kilometres from the
    // origin two adjacent boxes can round away from one another.
    // Lap each horizontal edge by 5 mm, without raising the floor.
    for b in &mut out[first..] {
        b.half[0] += 0.005;
        b.half[2] += 0.005;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains(boxes: &[SolidBox], x: f64, y: f64, z: f64) -> bool {
        boxes.iter().any(|b| {
            let (s, c) = b.yaw_deg.to_radians().sin_cos();
            let (t, d) = b.pitch_deg.to_radians().sin_cos();
            let dx = x - b.center[0];
            let dy = y - b.center[1];
            let dz = z - b.center[2];
            let along = dx * s + dz * c;
            (dx * c - dz * s).abs() <= b.half[0] + 1e-6
                && (dy * d - along * t).abs() <= b.half[1] + 1e-6
                && (dy * t + along * d).abs() <= b.half[2] + 1e-6
        })
    }

    #[test]
    fn harbour_decks_carry_walkers_and_block_the_quay_face() {
        let site = HarbourSite {
            x: 0.,
            z: 0.,
            dx: 0.,
            dz: 1.,
        };
        let h = plan_harbour(
            &site,
            0.,
            0.,
            40.,
            &|_, z| -0.06 * z,
            &|_, z| (0.18 * z).max(0.),
            1.15,
            30.,
        )
        .unwrap();
        if let [x, z, bx, bz, ..] = h.mole[..] {
            let at = DVec2::new(x, z);
            let dir = (DVec2::new(bx, bz) - at).normalize();
            let below = at - dir * 0.5;
            let above = at + dir * 0.5;
            assert!(!h.on_mole(below.x, below.y));
            assert!(h.on_mole(above.x, above.y));
        }
        let mut boxes = Vec::new();
        h.add_solids(&mut boxes);
        let p = &h.piers[0];
        let [x, z] = h.landing();
        // One unbroken lane, including the change of pitch and pier joint.
        for i in 0..((p.z1 - z) * 4.).floor() as usize {
            let at = z + (i as f64 + 0.5) * 0.25;
            for x in [x - 1., x, x + 1.] {
                let y = h.floor(x, at).unwrap();
                assert!(
                    contains(&boxes, x, y - 0.01, at),
                    "missing support at {x},{y},{at}"
                );
                assert!(!contains(&boxes, x, y + 0.05, at));
            }
        }
        assert!(contains(&boxes, p.x0, 0., p.z0 - 0.1));
        assert!(!contains(&boxes, p.x0, 0., p.z0 + 1.));
        assert!(h.floor(p.x1, p.z1 + 0.1).is_none());
        assert!(!contains(&boxes, p.x1, p.deck_y, p.z1 + 0.1));
        assert!(include_str!("../solids.rs").contains("h.add_solids(&mut out)"));
        for sibling in [include_str!("../solids.rs"), include_str!("../draw.rs")] {
            assert!(!sibling.contains(".piers"));
        }
    }

    #[test]
    fn folding_shore_normals_do_not_cross_the_quay_end() {
        let edge = [0., 0., 2., -1., 5., -1., 10., 0., 16., 1.];
        let mut back = [11., 26., 5., 26., 3., 25., 7., 23., 11., 22.];
        unfold_back(&edge, &mut back);
        assert_eq!(back, [-2., 26., 0., 25., 3., 25., 7., 23., 11., 22.]);
    }

    #[test]
    fn pier_avoids_a_sandbar_or_stays_ashore() {
        let bar = |x: f64, z: f64| {
            if (10.0..18.0).contains(&z) && x.abs() <= 3. {
                0.
            } else {
                4.
            }
        };
        let (dx, _, _) = pier_course([0., 0.], [0., 1.], &[], &bar).unwrap();
        assert!(dx.abs() > 0.3);
        assert!(pier_course([0., 0.], [0., 1.], &[], &|_, z| if z > 10. {
            0.
        } else {
            3.
        })
        .is_none());
    }
}
