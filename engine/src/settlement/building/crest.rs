//! Ornament in the roof's own frame. Keep the existing pitched shell, wall
//! openings and town batches. Only the small overlays vanish at distance.
use super::*;

pub(super) const GLAZE: Rgb = [194, 85, 82];
const GOLD: Rgb = [255, 174, 66];
const DARK: Rgb = [65, 53, 56];
const CERAMIC: BuildingMat = BuildingMat::Plaster;

/// Supplied by roof so even a short attached verge ends at the actual eave.
pub(super) struct Ridge {
    pub along_u: bool,
    pub ca: f64,
    pub cb: f64,
    pub half: f64,
    pub run: f64,
    pub high: f64,
    pub pitch: f64,
}

impl Ridge {
    // p runs along the ridge and q across it. h is relative to the peak.
    fn at(&self, p: f64, h: f64, q: f64) -> V3 {
        let (a, b) = if self.along_u { (p, q) } else { (q, p) };
        [self.ca + a, self.high + h, self.cb + b]
    }

    pub(super) fn draw(
        &self,
        o: &mut Out,
        b: &TownBuilding,
        chimney: Option<ChimneyStack>,
        detail: bool,
    ) {
        let great = matches!(b.kind, BuildingKind::Hall | BuildingKind::Inn);
        let sign = if self.along_u && b.seed & 1 == 0 {
            -1.
        } else {
            1.
        };
        // Reserve the chimney cap at the correct end of the ridge.
        let (mut lo, mut hi) = (-self.half + 0.12, self.half - 0.12);
        // Half the ridge cap's width: a little more or less where a side of
        // it would lie in one plane with a side of the chimney.
        let mut cap = 0.104;
        if let Some(k) = chimney {
            let (mut p, mut q) = (k.a - self.ca, k.b - self.cb);
            if !self.along_u {
                std::mem::swap(&mut p, &mut q);
            }
            let meets = |t: f64| {
                let near = |face: f64| (face.abs() - t).abs() < 0.012;
                near(q - k.half) || near(q + k.half)
            };
            cap = [cap, 0.08, 0.13]
                .into_iter()
                .find(|&t| !meets(t))
                .unwrap_or(cap);
            let clearance = k.half.max(0.4) + 0.22;
            if q.abs() < clearance + 0.35 {
                if p < 0. {
                    lo = lo.max(p + clearance);
                } else {
                    hi = hi.min(p - clearance);
                }
            }
        }
        let start = if sign > 0. { lo } else { hi };
        let length = hi - lo;
        let size = (self.run * 0.22).clamp(0.63, 1.12);
        let crowned = great && length > 2.4 && self.run > 1.3;
        let crown = (size * 1.32).min(length * 0.48);
        let skip = if crowned { 1.38 * crown } else { 0. };
        if crowned {
            for side in [-1., 1.] {
                self.horn(o, start + sign * crown * 0.52, sign, side * crown, detail);
            }
        }
        if length > skip + 0.7 {
            let spacing = (1.86 + 0.35 * wobble(62, b.seed)) * size;
            let count = (((length - skip) / spacing).round() as usize).clamp(1, 7);
            for i in 0..count {
                let t = i as f64 / count as f64;
                let width = ((length - skip) / count as f64).min(1.65 * size);
                let base = start + sign * (skip + t * (length - skip));
                let height = size * (1. - 0.52 * t) * (1.05 + 0.18 * wobble(31, b.seed));
                self.fin(o, base, sign * width, height);
            }
        }
        if detail {
            beam(
                o,
                self.at(-self.half, 0.045, 0.),
                self.at(self.half, 0.045, 0.),
                cap,
                GLAZE,
                CERAMIC,
            );
            for side in [-1., 1.] {
                self.scales(o, side, b.seed);
                self.trim(o, side, b);
            }
        }
    }

    // Bronze edging at the eaves and gable. The two swept wings sit on the
    // wall behind the projecting verge, clear of the upper window heads.
    fn trim(&self, o: &mut Out, side: f64, b: &TownBuilding) {
        let q = side * self.run;
        let y = -self.pitch * self.run;
        let bronze = [211, 127, 45];
        beam(
            o,
            self.at(-self.half, y - 0.09, q),
            self.at(self.half, y - 0.09, q),
            0.076,
            bronze,
            CERAMIC,
        );
        if self.along_u && b.attached {
            return;
        }
        for end in [-1., 1.] {
            let at = |q: f64| self.at(end * self.half, -q * self.pitch - 0.09, side * q);
            beam(o, at(0.), at(self.run), 0.106, DARK, CERAMIC);
            let edge = |q: f64| self.at(end * (self.half + 0.1), -q * self.pitch - 0.09, side * q);
            beam(o, edge(0.), edge(self.run), 0.036, GOLD, CERAMIC);
        }
        if self.along_u || b.style.hoist {
            return;
        }
        let drop = ((self.run - eave_of(b)) * self.pitch).min(1.85);
        if drop < 1.05 {
            return;
        }
        let mark = |x: f64, y: f64| self.at(-self.half + 0.23, -y * drop, side * x * drop);
        for (u, v) in [
            ((0., 0.92), (0.28, 0.59)),
            ((0.28, 0.59), (0.85, 0.63)),
            ((0., 0.92), (0.11, 0.59)),
            ((0.11, 0.59), (0., 0.25)),
        ] {
            beam(o, mark(u.0, u.1), mark(v.0, v.1), 0.045, GOLD, CERAMIC);
        }
    }

    // A hollow-backed sail, with a bright leading rib and a narrow, solid edge.
    fn fin(&self, o: &mut Out, p: f64, width: f64, height: f64) {
        let at = |x: f64, h: f64, q: f64| self.at(p + x * width, h * height, q * height);
        let rows = [
            (0., 0.81, -0.13, 0.15),
            (0.27, 0.68, 0.58, 0.081),
            (0.89, 0.89, 1., 0.),
        ];
        for pair in rows.windows(2) {
            let [(a, b, y, r), (c, d, z, s)] = [pair[0], pair[1]];
            for side in [-1., 1.] {
                let v = [
                    at(a, y, r * side),
                    at(b, y, r * side),
                    at(d, z, s * side),
                    at(c, z, s * side),
                ];
                let n = sub(at(0., 0., side), at(0., 0., 0.));
                face(o, v, n, [184, 60, 37]);
            }
            for (l, h, col) in [(a, c, [248, 145, 67]), (b, d, [128, 40, 31])] {
                let dir = if l == a { -1. } else { 1. };
                face(
                    o,
                    [at(l, y, -r), at(l, y, r), at(h, z, s), at(h, z, -s)],
                    sub(at(dir, 0., 0.), at(0., 0., 0.)),
                    col,
                );
            }
        }
    }

    // Swept, tapered bronze horns. Flared foot collars sink through the tiles.
    fn horn(&self, o: &mut Out, p: f64, sign: f64, scale: f64, detail: bool) {
        let k = scale.abs();
        let path = [
            (-0.31, 0.35, 0., 0.31),
            (0.10, 0.42, 0., 0.32),
            (0.18, 0.44, 0., 0.26),
            (0.66, 0.79, 0.03, 0.19),
            (1.05, 0.94, 0.21, 0.125),
            (1.37, 0.96, 0.46, 0.064),
            (1.57, 0.91, 0.72, 0.006),
        ];
        let sides = if detail { 8 } else { 4 };
        let point = |i: usize, j: usize| {
            let (h, q, x, r) = path[i];
            let (sn, cs) = (std::f64::consts::TAU * j as f64 / sides as f64).sin_cos();
            self.at(p + k * (x * sign + cs * r), h * k, q * scale + sn * r * k)
        };
        for i in 1..path.len() {
            for j in 0..sides {
                let v = [
                    point(i - 1, j),
                    point(i - 1, j + 1),
                    point(i, j + 1),
                    point(i, j),
                ];
                let axis = point(i - 1, (j + sides / 2) % sides);
                let col = match i {
                    1 => [164, 83, 27],
                    2 => [255, 207, 96],
                    _ => GOLD,
                };
                face(o, v, sub(v[0], axis), col);
            }
        }
    }

    // Two raised facets across each scalloped plate. The lip sits over
    // the row below, with the cuts staggered by half a plate.
    fn scales(&self, o: &mut Out, side: f64, seed: u32) {
        let cols = ((self.half * 2. / 1.14).round() as usize).clamp(3, 18);
        let rows = ((self.run / 0.61).round() as usize).clamp(2, 12);
        let step = self.run / rows as f64;
        let span = 2. * self.half / cols as f64;
        for i in 0..rows {
            let offset = if i % 2 == 0 { 0. } else { 0.5 };
            let q0 = i as f64 * step;
            let q1 = q0 + step;
            let point = |p, q: f64, lift| self.at(p, lift - q * self.pitch, q * side);
            for j in 0..=cols {
                let a = -self.half + (j as f64 - offset) * span;
                let l = a.max(-self.half);
                let r = (a + span).min(self.half);
                if r - l < 0.01 {
                    continue;
                }
                let mid = (l + r) * 0.5;
                let col = shade_rgb([157, 53, 48], 1. + 0.24 * wobble((i * 37 + j) as u32, seed));
                for edge in [l, r] {
                    let top = point(edge, q0, 0.012);
                    let heel = point(edge, q1 - 0.09 * step, 0.057);
                    let toe = point(mid, q1 + 0.17 * step, 0.105);
                    face(
                        o,
                        [top, point(mid, q0, 0.027), toe, heel],
                        [0., 1., 0.],
                        col,
                    );
                    face(
                        o,
                        [
                            heel,
                            toe,
                            point(mid, q1 + 0.17 * step, 0.00),
                            point(edge, q1 - 0.09 * step, 0.00),
                        ],
                        sub(self.at(0., 0., side), self.at(0., 0., 0.)),
                        shade_rgb(col, 0.65),
                    );
                }
            }
        }
    }
}

fn face(o: &mut Out, v: [V3; 4], outside: V3, c: Rgb) {
    let n = normalise(cross(sub(v[2], v[0]), sub(v[3], v[1])));
    let n = if dot(n, outside) < 0. { neg(n) } else { n };
    // The top ring of each fin converges at one point.
    if v[2] == v[3] {
        let t = [v[0], v[1], v[2]];
        o.tri(t, n, t.map(|p| plane_uv(p, n)), CERAMIC, c);
    } else {
        o.quad(v, n, v.map(|p| plane_uv(p, n)), CERAMIC, c);
    }
}

impl Crest {
    pub(super) fn masonry(self) -> BuildingMat {
        match self {
            Self::Basalt => BuildingMat::Blockwork,
            Self::Sunstone => BuildingMat::Ashlar,
        }
    }

    // Corner stones and a frieze, measured against this storey's openings.
    fn course(self, o: &mut Out, w: &HouseWall, f: &HouseStorey, eaves: bool) {
        let z = w.b0;
        let (y, h) = (f.y0, f.y1);
        let width = w.a1 - w.a0;
        let gap = w
            .opens
            .iter()
            .map(|q| q.s0.min(width - q.s1))
            .fold(0.52, f64::min);
        let span = (gap - 0.18).min(0.40);
        let stone = if self == Self::Basalt {
            [150, 138, 130]
        } else {
            [170, 80, 54]
        };
        if span > 0.16 {
            // Past the side walls' planes.
            for x in [w.a0 - 0.014, w.a1 + 0.014 - span] {
                o.cube(
                    x,
                    x + span,
                    y,
                    h,
                    z - 0.105,
                    z + 0.014,
                    BuildingMat::Rubble,
                    stone,
                    true,
                );
                for v in [y + 0.1, h - 0.22] {
                    o.cube(
                        x - 0.025,
                        x + span + 0.025,
                        v,
                        v + 0.12,
                        z - 0.14,
                        // Deeper than the stones, also where a wing bends away.
                        z + 0.035,
                        BuildingMat::Ashlar,
                        stone,
                        true,
                    );
                }
            }
        }
        let head = w.opens.iter().map(|q| y + q.t1).fold(y, f64::max);
        if !eaves || h - head < 0.73 {
            return;
        }
        let count = (width / 1.12).round().clamp(2., 16.);
        let pitch = width / count;
        for i in 0..count as usize {
            let x = w.a0 + (i as f64 + 0.5) * pitch;
            for side in [-1., 1.] {
                beam(
                    o,
                    [x + side * pitch * 0.34, h - 0.52, z - 0.05],
                    [x, h - 0.28, z - 0.05],
                    0.046,
                    GOLD,
                    CERAMIC,
                );
            }
        }
    }

    pub(super) fn front(self, o: &mut Out, b: &TownBuilding, s: &HouseShape, detail: bool) {
        if !detail || s.hoist.is_some() {
            return;
        }
        for (i, floor) in s.storeys.iter().enumerate() {
            if i == 0 && b.style.arcade {
                continue;
            }
            let w = &floor.walls[0];
            let z = w.b0 - 0.075;
            self.course(o, w, floor, i + 1 == s.storeys.len() && b.ridge_along_u);
            for hole in &w.opens {
                let (l, r) = (w.a0 + hole.s0, w.a0 + hole.s1);
                let (y, h) = (floor.y0 + hole.t0, floor.y0 + hole.t1);
                let mid = (l + r) * 0.5;
                if hole.door || self == Self::Basalt {
                    // Deep jambs with inward-cut shoulders and a bronze cap.
                    // All the stone stands outside the clear opening.
                    let lift = ((floor.y1 - h) * 0.65).clamp(0.10, 0.38);
                    for (edge, sign) in [(l, -1.), (r, 1.)] {
                        let x = edge + sign * 0.085;
                        o.cube(
                            x - 0.08,
                            x + 0.08,
                            y,
                            h,
                            z - 0.066,
                            z + 0.08,
                            self.masonry(),
                            DARK,
                            true,
                        );
                        let corner = [x + sign * 0.08, h + 0.08, z];
                        let apex = [mid, h + lift, z];
                        beam(o, corner, apex, 0.075, DARK, CERAMIC);
                        beam(
                            o,
                            [corner[0], corner[1], z - 0.08],
                            [mid, apex[1], z - 0.08],
                            0.025,
                            GOLD,
                            CERAMIC,
                        );
                    }
                } else {
                    // Two by two diamonds. Keep the centre open to light.
                    let dx = (r - l) * 0.25;
                    let dy = (h - y) * 0.25;
                    for x in [l + dx, r - dx] {
                        for v in [y + dy, h - dy] {
                            for a in [-dx, dx] {
                                for d in [-dy, dy] {
                                    beam(o, [x + a, v, z], [x, v + d, z], 0.022, GOLD, CERAMIC);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, Culture, TownSite};

    #[test]
    #[ignore = "full"]
    fn crested_houses_keep_openings_and_silhouettes() {
        let height = |_: f64, _: f64| 0.;
        let mut site = TownSite::new(3, 0., 0., 3., &height);
        site.culture = Culture::coastal();
        let plain = plan_town(&site);
        site.culture.crested = true;
        let new = plan_town(&site);
        assert_eq!(plain.buildings.len(), new.buildings.len());
        let mut stones = [false; 2];
        for (a, b) in plain.buildings.iter().zip(&new.buildings) {
            assert!(a.style.crest.is_none());
            assert_eq!(a.door, b.door);
            assert_eq!((a.cx, a.cz, a.hu, a.hv), (b.cx, b.cz, b.hu, b.hv));
            let Some(crest) = b.style.crest else {
                continue;
            };
            stones[usize::from(crest == Crest::Sunstone)] = true;
            let old = house_shape(a);
            let shape = house_shape(b);
            assert_eq!(old.storeys.len(), shape.storeys.len());
            for (prev, next) in old.storeys.iter().zip(&shape.storeys) {
                assert_eq!(prev.walls, next.walls);
                assert_eq!(next.mat, crest.masonry());
            }
            let origin = [b.cx, b.floor_y, b.cz];
            let near = open_building_mesh(b, origin, true, false);
            let far = building_mesh(b, origin, false);
            let tips = |m: &BuildingMesh| {
                assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
                assert!(m.position.iter().flatten().all(|p| p.is_finite()));
                m.tint
                    .iter()
                    .zip(&m.position)
                    .filter_map(|(&c, &p)| (c == [248, 145, 67]).then_some(p))
                    .collect::<Vec<_>>()
            };
            let fins = tips(&near);
            assert!(!fins.is_empty(), "no fins on {}", b.id);
            assert_eq!(fins, tips(&far));
        }
        assert_eq!(stones, [true, true]);
    }
}
