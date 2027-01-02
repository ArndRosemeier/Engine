//! One patch of a planet's ground: its mesh, and its maps of colour,
//! roughness, slope and height. Made on a background thread.

use super::cube::{ground_axes, PatchKey, BORDER, CELLS, MAP, TEXELS};
use super::{Cover, GlobeGenerator, GroundAt};
use crate::render::f32_to_f16;
use glam::{DVec3, Vec3};
use std::sync::OnceLock;

/// Vertices along a side.
const SIDE: usize = CELLS + 1;
/// The grid, then the skirt that hangs from its rim.
pub(crate) const VERTICES: usize = SIDE * SIDE + 4 * SIDE;
/// The maps' smaller copies.
pub(crate) const MIPS: usize = 3;

/// As the shader reads it. Metres from the patch's middle; the second row
/// is the way to where the next coarser patch has this place.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex {
    pub at: [f32; 4],
    pub to_parent: [f32; 4],
}

pub(crate) struct Patch {
    /// Its middle at the planet's radius, from the planet's middle.
    pub middle: DVec3,
    /// How high its ground lies, metres above the radius.
    pub low: f32,
    pub high: f32,
    pub vertices: Vec<Vertex>,
    /// Per mip: colour (sRGB) and roughness.
    pub cover: [Vec<[u8; 4]>; MIPS],
    /// Per mip: slope along the ground's two axes, metres above the sea,
    /// light that reaches the ground past its own hollows.
    pub shape: [Vec<[u16; 4]>; MIPS],
    /// Per mip: its own light by night, packed by [`packed_light`].
    pub lights: Option<[Vec<u32>; MIPS]>,
}

/// The triangles of every patch.
pub(crate) fn indices() -> &'static [u16] {
    static LIST: OnceLock<Vec<u16>> = OnceLock::new();
    LIST.get_or_init(|| {
        let at = |x: usize, y: usize| (y * SIDE + x) as u16;
        let mut list = Vec::with_capacity(CELLS * (CELLS + 4) * 6);
        for y in 0..CELLS {
            for x in 0..CELLS {
                let (a, b, c, d) = (at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1));
                // Diagonals alternate, so the parent's cells fold along them.
                if (x + y) % 2 == 0 {
                    list.extend([a, b, d, a, d, c]);
                } else {
                    list.extend([a, b, c, b, d, c]);
                }
            }
        }
        for edge in 0..4 {
            for i in 0..CELLS {
                let (a, b) = (rim(edge, i), rim(edge, i + 1));
                let (a, b) = (at(a.0, a.1), at(b.0, b.1));
                let under = |i: usize| (SIDE * SIDE + edge * SIDE + i) as u16;
                list.extend([a, under(i), b, b, under(i), under(i + 1)]);
            }
        }
        list
    })
}

/// The grid's place at step `i` along its rim, going round one way.
fn rim(edge: usize, i: usize) -> (usize, usize) {
    match edge {
        0 => (i, 0),
        1 => (CELLS, i),
        2 => (CELLS - i, CELLS),
        _ => (0, CELLS - i),
    }
}

impl Patch {
    pub fn build(land: &dyn GlobeGenerator, key: PatchKey) -> Self {
        let radius = land.radius_m();
        let size = key.size(radius);
        let middle = key.direction(0.5, 0.5) * radius;
        let sea = land.has_sea();
        let (vertices, low, high) = mesh(land, key, middle, size);
        let (cover, shape, lights) = maps(land, key, radius, size, sea);
        Self {
            middle,
            low,
            high,
            vertices,
            cover,
            shape,
            lights,
        }
    }
}

fn mesh(
    land: &dyn GlobeGenerator,
    key: PatchKey,
    middle: DVec3,
    size: f64,
) -> (Vec<Vertex>, f32, f32) {
    let radius = land.radius_m();
    let cell = (size / CELLS as f64) as f32;
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    let mut place = |x: usize, y: usize, finest: f32| {
        let d = key.direction(x as f64 / CELLS as f64, y as f64 / CELLS as f64);
        let h = surface(land, d, finest);
        let h = if land.has_sea() { h.max(0.0) } else { h };
        low = low.min(h as f32);
        high = high.max(h as f32);
        (d * (radius + h) - middle).as_vec3()
    };
    let mut fine = Vec::with_capacity(VERTICES);
    for y in 0..SIDE {
        for x in 0..SIDE {
            fine.push(place(x, y, cell));
        }
    }
    // The parent's vertices are every second one of these, seen coarser.
    let wide = CELLS / 2 + 1;
    let mut coarse = Vec::with_capacity(wide * wide);
    for y in 0..wide {
        for x in 0..wide {
            coarse.push(place(x * 2, y * 2, cell * 2.0));
        }
    }
    // Which way the parent folds its cells: its own count goes on from where
    // this quarter begins in it.
    let odd = [key.x, key.y].map(|i| (i as usize & 1) * (CELLS / 2));
    let in_parent = |x: usize, y: usize| {
        let at = |x: usize, y: usize| coarse[y * wide + x];
        let (cx, cy) = (x / 2, y / 2);
        match (x % 2, y % 2) {
            (0, 0) => at(cx, cy),
            (1, 0) => (at(cx, cy) + at(cx + 1, cy)) * 0.5,
            (0, _) => (at(cx, cy) + at(cx, cy + 1)) * 0.5,
            _ if (cx + odd[0] + cy + odd[1]) % 2 == 0 => (at(cx, cy) + at(cx + 1, cy + 1)) * 0.5,
            _ => (at(cx + 1, cy) + at(cx, cy + 1)) * 0.5,
        }
    };
    let mut vertices = Vec::with_capacity(VERTICES);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let at = fine[y * SIDE + x];
            let to = if key.level == 0 {
                Vec3::ZERO
            } else {
                in_parent(x, y) - at
            };
            vertices.push(Vertex {
                at: at.extend(x as f32 / CELLS as f32).to_array(),
                to_parent: to.extend(y as f32 / CELLS as f32).to_array(),
            });
        }
    }
    // Deep enough to close a gap to any neighbour: its cells' own bulge and
    // the roughness between two levels.
    let bulge = size * size / (8.0 * radius * (CELLS * CELLS) as f64) * 16.0;
    let deep = f64::from(cell) * 0.6 + bulge;
    for edge in 0..4 {
        for i in 0..SIDE {
            let (x, y) = rim(edge, i);
            let d = key.direction(x as f64 / CELLS as f64, y as f64 / CELLS as f64);
            let mut v = vertices[y * SIDE + x];
            for (to, by) in v.at.iter_mut().zip((d * -deep).as_vec3().to_array()) {
                *to += by;
            }
            vertices.push(v);
        }
    }
    (vertices, low, high)
}

/// The ground, or the river or lake over it. Where the ground, seen this
/// coarsely, lies farther under the water than one such spot is wide, a river
/// falls off a cliff that leans here: the water would stand up as a spike
/// through the land laid near the eye.
fn surface(land: &dyn GlobeGenerator, d: DVec3, finest: f32) -> f64 {
    let h = land.height(d, finest);
    match land.water(d, 0.0) {
        Some(w) if f64::from(w.level) - h <= f64::from(finest.max(30.0)) => h.max(w.level.into()),
        _ => h,
    }
}

/// Mixes inland water into a texel: the shader knows it by a roughness under
/// any that ground has.
fn wetted(land: &dyn GlobeGenerator, way: DVec3, finest: f32, dry: Cover) -> Cover {
    let Some(w) = land.water(way, finest) else {
        return dry;
    };
    let share = w.share.clamp(0.0, 1.0);
    Cover {
        color: dry.color.lerp(land.inland_color(way), share),
        roughness: dry.roughness * (1.0 - share),
    }
}

type Maps = (
    [Vec<[u8; 4]>; MIPS],
    [Vec<[u16; 4]>; MIPS],
    Option<[Vec<u32>; MIPS]>,
);

/// As the card's `Rg11b10Ufloat` has it: a half's top bits, without a sign.
pub(crate) fn packed_light(c: Vec3) -> u32 {
    let part = |v: f32, bits: u32| u32::from(f32_to_f16(v.clamp(0.0, 60_000.0))) >> (10 - bits);
    part(c.x, 6) | part(c.y, 6) << 11 | part(c.z, 5) << 22
}

fn maps(land: &dyn GlobeGenerator, key: PatchKey, radius: f64, size: f64, sea: bool) -> Maps {
    // One more all round, for the slopes at the border.
    const WIDE: usize = MAP + 2;
    let texel = (size / TEXELS as f64) as f32;
    let rivers = land.has_inland_water();
    let share = |i: usize| (i as f64 - (BORDER + 1) as f64 + 0.5) / TEXELS as f64;
    let mut ways = Vec::with_capacity(WIDE * WIDE);
    let mut heights = Vec::with_capacity(WIDE * WIDE);
    for y in 0..WIDE {
        for x in 0..WIDE {
            let d = key.direction(share(x), share(y));
            ways.push(d);
            heights.push(surface(land, d, texel));
        }
    }
    let mut cover = Vec::with_capacity(MAP * MAP);
    let mut shape = Vec::with_capacity(MAP * MAP);
    let mut lights = Vec::new();
    for y in 1..=MAP {
        for x in 1..=MAP {
            let i = y * WIDE + x;
            let way = ways[i];
            let h = heights[i];
            let [along, across] = ground_axes(key.face, way);
            let (l, r, d, u) = (i - 1, i + 1, i - WIDE, i + WIDE);
            let step_u = (ways[r] - ways[l]) * (radius + h);
            let step_v = (ways[u] - ways[d]) * (radius + h);
            // The ground's rise per metre along both axes: two steps, solved
            // for axes that are not quite the grid's own.
            let (a, b) = (step_u.dot(along), step_u.dot(across));
            let (c, e) = (step_v.dot(along), step_v.dot(across));
            let (hu, hv) = (heights[r] - heights[l], heights[u] - heights[d]);
            let det = a * e - b * c;
            let rise = Vec3::new(
                ((hu * e - b * hv) / det) as f32,
                ((a * hv - c * hu) / det) as f32,
                0.0,
            );
            let normal = Vec3::new(-rise.x, -rise.y, 1.0).normalize();
            let round = (heights[l] + heights[r] + heights[d] + heights[u]) * 0.25 - h;
            let hollow = (round as f32 / texel).clamp(-0.35, 0.5);
            let wet = sea && h < 0.0;
            let here = GroundAt {
                direction: way,
                height: h as f32,
                slope: 1.0 - normal.z,
                finest_m: texel,
            };
            let dry = land.cover(&here);
            if land.has_lights() {
                lights.push(if wet { Vec3::ZERO } else { land.lights(&here) });
            }
            let Cover { color, roughness } = match wet || !rivers {
                true => dry,
                false => wetted(land, way, texel, dry),
            };
            let light = if wet {
                1.0
            } else {
                (1.0 - hollow * 0.9).min(1.15)
            };
            let c = crate::color::Color {
                r: color.x,
                g: color.y,
                b: color.z,
                a: 1.0,
            };
            cover.push((c.r, c.g, c.b, roughness));
            shape.push([normal.x, normal.y, h as f32, light]);
        }
    }
    let to_bytes = |list: &[(f32, f32, f32, f32)]| {
        let s = |v: f32| (crate::srgb::from_linear(v.clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
        list.iter()
            .map(|&(r, g, b, a)| [s(r), s(g), s(b), (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8])
            .collect::<Vec<_>>()
    };
    let to_half = |list: &[[f32; 4]]| list.iter().map(|t| t.map(f32_to_f16)).collect::<Vec<_>>();
    let mut covers = [to_bytes(&cover), Vec::new(), Vec::new()];
    let mut shapes = [to_half(&shape), Vec::new(), Vec::new()];
    let mut wide = MAP;
    for m in 1..MIPS {
        cover = halved(&cover, wide, |t| {
            let add = |f: fn(&(f32, f32, f32, f32)) -> f32| t.iter().map(f).sum::<f32>() * 0.25;
            (add(|t| t.0), add(|t| t.1), add(|t| t.2), add(|t| t.3))
        });
        shape = halved(&shape, wide, |t| {
            std::array::from_fn(|i| t.iter().map(|t| t[i]).sum::<f32>() * 0.25)
        });
        wide /= 2;
        covers[m] = to_bytes(&cover);
        shapes[m] = to_half(&shape);
    }
    let lights = land.has_lights().then(|| {
        let mut wide = MAP;
        std::array::from_fn(|m| {
            if m > 0 {
                lights = halved(&lights, wide, |t| t.iter().sum::<Vec3>() * 0.25);
                wide /= 2;
            }
            lights.iter().map(|l| packed_light(*l)).collect()
        })
    });
    (covers, shapes, lights)
}

fn halved<T: Copy>(list: &[T], wide: usize, mean: impl Fn([T; 4]) -> T) -> Vec<T> {
    let half = wide / 2;
    (0..half * half)
        .map(|i| {
            let at = (i / half) * 2 * wide + (i % half) * 2;
            mean([list[at], list[at + 1], list[at + wide], list[at + wide + 1]])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::globe::LivingGlobe;

    /// A river 800 m up by a cliff that leans far back at this distance.
    #[test]
    fn a_river_by_a_cliff_raises_no_spike_from_the_ground_below() {
        struct Brink(f64);
        impl GlobeGenerator for Brink {
            fn radius_m(&self) -> f64 {
                6.0e6
            }
            fn highest_m(&self) -> f32 {
                900.0
            }
            fn height(&self, _: DVec3, _: f32) -> f64 {
                self.0
            }
            fn cover(&self, _: &GroundAt) -> Cover {
                Cover {
                    color: Vec3::ZERO,
                    roughness: 1.0,
                }
            }
            fn water(&self, _: DVec3, _: f32) -> Option<crate::globe::InlandWater> {
                Some(crate::globe::InlandWater {
                    level: 798.0,
                    width_m: 60.0,
                    share: 1.0,
                })
            }
        }
        // On its bed the water stands over the ground, far down the wall not.
        assert_eq!(surface(&Brink(790.0), DVec3::Y, 60.0), 798.0);
        assert_eq!(surface(&Brink(300.0), DVec3::Y, 60.0), 300.0);
    }

    /// The children, folded all the way to their parent's shape, lie on the
    /// parent's own triangles: no gap and no jump where two levels meet.
    #[test]
    fn a_child_folds_onto_its_parents_ground() {
        let land = LivingGlobe::new(3);
        let parent = PatchKey {
            face: 4,
            level: 9,
            x: 130,
            y: 77,
        };
        let middle = |k: PatchKey| k.direction(0.5, 0.5) * land.radius_m();
        let (big, ..) = mesh(&land, parent, middle(parent), parent.size(land.radius_m()));
        for child in parent.children() {
            let (small, ..) = mesh(&land, child, middle(child), child.size(land.radius_m()));
            let apart = (middle(child) - middle(parent)).as_vec3();
            let corner = [child.x, child.y].map(|i| (i as usize & 1) * (CELLS / 2));
            for y in (0..SIDE).step_by(2) {
                for x in (0..SIDE).step_by(2) {
                    let v = small[y * SIDE + x];
                    let folded = Vec3::from_slice(&v.at) + Vec3::from_slice(&v.to_parent) + apart;
                    let at = (corner[1] + y / 2) * SIDE + corner[0] + x / 2;
                    let there = Vec3::from_slice(&big[at].at);
                    assert!((folded - there).length() < 0.01, "{folded} {there}");
                }
            }
        }
        assert_eq!(indices().len(), (CELLS * CELLS * 2 + 4 * CELLS * 2) * 3);
    }
}
