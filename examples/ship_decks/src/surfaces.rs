//! What the ship is made of: enamel, metal and tread plate, drawn from seeds.
use engine::prelude::*;
use engine::rng::{hash2i, smoothstep, SplitMix64};
use engine::texgen::TextureLayer;

const SIZE: usize = 512;

/// Smooth noise that repeats after `n` cells across the tile, 0 to 1.
fn noise(u: f32, v: f32, n: i32, seed: u32) -> f32 {
    let (x, y) = (u * n as f32, v * n as f32);
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (
        smoothstep(0.0, 1.0, x.fract()),
        smoothstep(0.0, 1.0, y.fract()),
    );
    let at = |i: i32, j: i32| {
        let h = hash2i(seed, i.rem_euclid(n), j.rem_euclid(n));
        (h & 0xffff) as f32 / 65535.0
    };
    let top = at(i, j) + (at(i + 1, j) - at(i, j)) * fx;
    let low = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * fx;
    top + (low - top) * fy
}

fn clouds(u: f32, v: f32, n: i32, seed: u32) -> f32 {
    let octave = |k: i32| noise(u, v, n << k, seed + k as u32) * 0.5f32.powi(k + 1);
    (0..5).map(octave).sum::<f32>() / 0.97
}

/// One texel: brightness, tint of wear (0 none), roughness, height in metres.
struct Texel {
    color: [f32; 3],
    rough: f32,
    height: f32,
}

/// Thin scratches, 0 to 1 each, laid over the whole tile.
fn scratches(seed: u64, many: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = vec![0.0f32; SIZE * SIZE];
    for _ in 0..many {
        let (mut x, mut y) = (rng.unit() * SIZE as f32, rng.unit() * SIZE as f32);
        let turn = rng.unit() * std::f32::consts::TAU;
        let bend = (rng.unit() - 0.5) * 0.01;
        let deep = 0.25 + 0.75 * rng.unit();
        let long = 12.0 + 130.0 * rng.unit() * rng.unit();
        for i in 0..long as usize {
            let a = turn + bend * i as f32;
            x += a.cos();
            y += a.sin();
            let wrap = |v: f32| (v as i32).rem_euclid(SIZE as i32) as usize;
            let t = &mut out[wrap(y) * SIZE + wrap(x)];
            *t = t.max(deep * (1.0 - i as f32 / long));
        }
    }
    out
}

fn bake(tile_metres: f32, texel: impl Fn(f32, f32, usize) -> Texel) -> TextureLayer {
    let all: Vec<Texel> = (0..SIZE * SIZE)
        .map(|i| {
            let (u, v) = ((i % SIZE) as f32, (i / SIZE) as f32);
            texel(u / SIZE as f32, v / SIZE as f32, i)
        })
        .collect();
    let height = |x: usize, y: usize| all[(y % SIZE) * SIZE + x % SIZE].height;
    let (mut albedo, mut normal, mut orm) = (Vec::new(), Vec::new(), Vec::new());
    let per_metre = SIZE as f32 / tile_metres;
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u8;
    for (i, t) in all.iter().enumerate() {
        let (x, y) = (i % SIZE, i / SIZE);
        let dx = height(x + 1, y) - height(x + SIZE - 1, y);
        let dy = height(x, y + 1) - height(x, y + SIZE - 1);
        let n = Vec3::new(-dx * 0.5 * per_metre, dy * 0.5 * per_metre, 1.0).normalize();
        albedo.extend([byte(t.color[0]), byte(t.color[1]), byte(t.color[2]), 255]);
        let n = n * 0.5 + 0.5;
        normal.extend([byte(n.x), byte(n.y), byte(n.z), 255]);
        orm.extend([255, byte(t.rough), 0, 255]);
    }
    TextureLayer {
        size: SIZE as u32,
        tile_metres,
        albedo: albedo.into(),
        normal: normal.into(),
        orm: orm.into(),
        normal_scale: 1.0,
    }
}

/// Near white, to be tinted: thick paint with orange peel, grime in clouds,
/// scratches, and chips where the primer shows.
fn enamel() -> TextureLayer {
    let lines = scratches(3, 260);
    bake(1.6, |u, v, i| {
        let grime = smoothstep(0.5, 0.85, clouds(u, v, 3, 7));
        let chip = smoothstep(0.72, 0.74, clouds(u, v, 34, 40))
            * smoothstep(0.58, 0.66, clouds(u, v, 4, 61));
        let s = lines[i];
        let c = 0.95 - 0.17 * grime - 0.22 * s + 0.05 * (clouds(u, v, 24, 5) - 0.5);
        let under = [0.36, 0.29, 0.24];
        let mix = |k: usize, tone: f32| c * tone * (1.0 - chip) + under[k] * chip;
        Texel {
            color: [mix(0, 1.0), mix(1, 0.985), mix(2, 0.955)],
            rough: 0.34 + 0.3 * grime + 0.25 * s + 0.3 * chip,
            height: -0.0007 * chip - 0.0002 * s + 0.00025 * noise(u, v, 90, 9),
        }
    })
}

/// Near white, to be tinted: metal rubbed bright in places and dull in others.
fn metal() -> TextureLayer {
    let lines = scratches(11, 700);
    bake(1.2, |u, v, i| {
        let dull = smoothstep(0.35, 0.75, clouds(u, v, 4, 21));
        let s = lines[i];
        let c = 0.84 - 0.17 * dull + 0.16 * s + 0.1 * (clouds(u, v, 30, 3) - 0.5);
        Texel {
            color: [c, c * (1.0 - 0.03 * dull), c * (1.0 - 0.07 * dull)],
            rough: 0.26 + 0.34 * dull + 0.1 * s,
            height: -0.00018 * s + 0.0003 * dull * noise(u, v, 60, 2),
        }
    })
}

/// Dark plates with raised lozenges, rubbed bare on top.
fn tread() -> TextureLayer {
    bake(0.6, |u, v, _| {
        let cells = 12.0;
        let (x, y) = (u * cells, v * cells);
        let odd = (x.floor() as i32 + y.floor() as i32) % 2 == 0;
        let (p, q) = (x.fract() - 0.5, y.fract() - 0.5);
        let (a, b) = if odd { (p + q, p - q) } else { (p - q, p + q) };
        let up = 1.0 - smoothstep(0.75, 1.0, ((a / 0.62).powi(2) + (b / 0.17).powi(2)).sqrt());
        let worn = smoothstep(0.35, 0.7, clouds(u, v, 3, 17));
        let c = 0.2 + 0.1 * clouds(u, v, 20, 8) + up * 0.34 * worn;
        Texel {
            color: [c, c * 1.01, c * 1.04],
            rough: 0.62 - 0.26 * up * worn,
            height: 0.0016 * up,
        }
    })
}

/// The four looks every part of the ship is made in.
pub struct Looks {
    layers: [TextureLayer; 3],
}

pub const ENAMEL: usize = 0;
pub const METAL: usize = 1;
pub const TREAD: usize = 2;
pub const GLOW: usize = 3;
pub const LOOKS: usize = 4;

impl Looks {
    pub fn new() -> EngineResult<Self> {
        let made = build_all(&[ENAMEL, METAL, TREAD], |k| {
            Ok(match *k {
                ENAMEL => enamel(),
                METAL => metal(),
                _ => tread(),
            })
        })?;
        let mut made = made.into_iter();
        let mut next = || {
            made.next()
                .ok_or(EngineError::InvalidValue("a layer".into()))
        };
        Ok(Self {
            layers: [next()?, next()?, next()?],
        })
    }

    /// `lit`: light the surface carries of itself, for what is too far off
    /// to have lamps of its own.
    pub fn dress(&self, look: usize, mesh: &mut Mesh, lit: f32) -> EngineResult<()> {
        let (roughness, metallic, emission) = match look {
            ENAMEL => (1.0, 0.0, lit),
            METAL => (1.0, 0.55, lit * 0.4),
            TREAD => (1.0, 0.25, lit * 0.3),
            _ => (0.5, 0.0, 2.6),
        };
        mesh.set_surface_material(SurfaceMaterial {
            roughness,
            metallic,
            emission,
            ..SurfaceMaterial::default()
        });
        match self.layers.get(look) {
            Some(layer) => layer.apply_triplanar(mesh),
            None => Ok(()),
        }
    }
}
