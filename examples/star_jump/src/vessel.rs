//! The ship: the hull of zero_g with the stern of ship_drives, a nose of its
//! own, and its inside. Its hull can turn to glass and fray away.
use crate::inside::{self, Inside};
use crate::{hull, stern};
use engine::prelude::*;
use engine::rng::SplitMix64;

const BAYS: usize = 3;
/// Half the hull's width and height, and its cut corners (see hull.rs).
const HALF: Vec2 = Vec2::new(9.0, 6.0);
const CUT: f32 = 3.2;

/// A hull as seen from where nothing hides anything: clear, with its edges
/// drawn in light, and its stern coming apart.
const GLASS: &str = r#"
fn n3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (3.0 - 2.0 * f);
    var r = 0.0;
    for (var k = 0; k < 8; k++) {
        let o = vec3<f32>(f32(k & 1), f32((k >> 1) & 1), f32((k >> 2) & 1));
        let q = i + o;
        let h = fract(sin(dot(q, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
        let s = mix(vec3<f32>(1.0) - w, w, o);
        r += h * s.x * s.y * s.z;
    }
    return r;
}
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let fray = m.params[0].x;
    let back = clamp((6.0 - m.object_pos.z) / 27.0, 0.0, 1.0);
    let lean = 1.0 - abs(dot(m.normal, m.view_dir));
    let rim = pow(lean, 4.0);
    // Creases: where the way it faces changes within a pixel. Far off, every
    // pixel holds one, so there they give way to the rim.
    let near = clamp(0.035 / max(length(fwidth(m.seen_pos)), 1e-4), 0.0, 1.0);
    let crease = clamp(length(fwidth(m.normal)) * 0.5, 0.0, 1.0) * near;
    // Lines of light along the frames of the hull.
    let z = m.object_pos.z / 5.5;
    let wide = fwidth(z);
    let frame = 1.0 - smoothstep(0.006, 0.006 + wide * 1.5, abs(fract(z + 0.5) - 0.5));
    let grain = n3(m.object_pos * vec3<f32>(1.6, 1.6, 0.35) + vec3<f32>(0.0, 0.0, m.time * 0.8));
    let edge = back * back * fray * 1.3;
    let gone = smoothstep(grain - 0.10, grain + 0.10, edge);
    let burn = gone * (1.0 - gone) * 4.0 * fray;
    let warm = vec3<f32>(1.0, 0.84, 0.66);
    let tint = mix(warm, vec3<f32>(0.66, 0.82, 1.0), back);
    let solid = 1.0 - gone;
    o.color = vec4<f32>(base.color.rgb * 0.10, (0.05 + 0.34 * rim + 0.12 * crease) * solid + 0.05 * burn);
    o.emission = tint * ((0.15 * rim + 0.14 * crease + 0.55 * frame * (0.25 + rim) + 0.006) * solid + 0.10 * burn) * m.params[0].y;
    o.roughness = 0.3;
    o.metallic = 0.0;
    return o;
}
"#;

/// Lines that the stern frays into, carried off behind it.
const STRANDS: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let along = m.uv.x;
    let run = fract(along * 1.6 - m.time * (0.10 + 0.10 * m.uv.y) + m.uv.y * 7.0);
    let bead = pow(1.0 - abs(run * 2.0 - 1.0), 3.0);
    let ends = smoothstep(0.0, 0.10, along) * pow(1.0 - along, 1.6);
    // Bright along its middle, soft to both sides, so it never breaks up.
    let across = 1.0 - abs(base.color.r * 2.0 - 1.0);
    let a = m.params[0].x * across * across * 0.75 * ends * (0.16 + 0.84 * bead) * (0.35 + 0.65 * fract(m.uv.y * 13.7));
    o.color = vec4<f32>(0.0, 0.0, 0.0, a);
    o.emission = mix(vec3<f32>(0.95, 0.86, 0.72), vec3<f32>(0.55, 0.76, 1.0), smoothstep(0.0, 0.35, along)) * a * 0.9;
    return o;
}
"#;

/// A hull of one ship: its plates keep their shades, but not every colour of
/// a yard, and the places between them are worn to the metal.
const PAINT: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let c = base.color.rgb;
    let grey = dot(c, vec3<f32>(0.3, 0.6, 0.1));
    let calm = mix(0.30, pow(max(grey, 0.001), 0.55), 0.55);
    let hue = clamp(c / max(grey, 0.01), vec3<f32>(0.6), vec3<f32>(1.5));
    o.color = vec4<f32>(vec3<f32>(0.94, 0.97, 1.0) * mix(vec3<f32>(1.0), hue, 0.16) * calm, base.color.a);
    o.roughness = clamp(base.roughness * 0.75, 0.3, 0.9);
    o.metallic = 0.35;
    return o;
}
"#;

const SCREENS: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let p = vec2<f32>(m.object_pos.x + m.object_pos.z, m.object_pos.y);
    let row = floor(p.y * 42.0);
    let h = fract(sin(row * 12.99 + floor(p.x * 1.16) * 78.2) * 43758.5);
    let text = step(0.45, fract(sin(floor(p.x * 70.0) * 3.1 + row * 17.0) * 917.0)) * step(fract(p.x * 1.16), h);
    let lit = text * step(0.35, fract(p.y * 42.0));
    o.color = vec4<f32>(0.01, 0.014, 0.018, 1.0);
    o.emission = mix(vec3<f32>(0.30, 0.62, 0.80), vec3<f32>(1.0, 0.62, 0.25), step(0.8, h)) * (0.05 + 1.3 * lit);
    o.roughness = 0.15;
    return o;
}
"#;

pub struct Vessel {
    pub body: EntityId,
    hull: Vec<EntityId>,
    /// What is drawn whether the hull is glass or not.
    within: Vec<EntityId>,
    strands: EntityId,
    /// What covers the decks from above: away while the hull is glass.
    roof: EntityId,
    paint: CustomMaterialId,
    glass: CustomMaterialId,
    frayed: CustomMaterialId,
    clear: bool,
    lamps: Vec<(LampId, Vec3)>,
    drives: Vec<PlumeId>,
}

/// The eight corners of the hull, clockwise seen from +z, drawn in by `k`.
fn ring(k: Vec2, z: f32, sink: f32) -> [Vec3; 8] {
    let (w, h) = (HALF.x, HALF.y);
    [
        (w - CUT, h),
        (w, h - CUT),
        (w, CUT - h),
        (w - CUT, -h),
        (CUT - w, -h),
        (-w, CUT - h),
        (-w, h - CUT),
        (CUT - w, h),
    ]
    .map(|(x, y)| Vec3::new(x * k.x, y * k.y - sink, z))
}

/// The nose: three steps of plates that narrow to the window.
fn nose() -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut rng = SplitMix64::new(5);
    let steps = [
        (Vec2::new(1.0, 1.0), 16.4, 0.0),
        (Vec2::new(0.93, 0.90), 17.6, 0.0),
        (Vec2::new(0.86, 0.76), 18.9, 0.1),
        (Vec2::new(0.74, 0.58), 20.0, 0.15),
        (Vec2::new(0.60, 0.42), 20.7, 0.2),
    ];
    for (n, pair) in steps.windows(2).enumerate() {
        let (a, b) = (
            ring(pair[0].0, pair[0].1, pair[0].2),
            ring(pair[1].0, pair[1].1, pair[1].2),
        );
        for i in 0..8 {
            let j = (i + 1) % 8;
            // Each side is laid in plates with gaps, over a dark ground.
            let cuts = if (a[i] - a[j]).length() > 5.0 { 5 } else { 3 };
            let at = |s: f32, t: f32, up: f32| {
                let p = a[i].lerp(a[j], s).lerp(b[i].lerp(b[j], s), t);
                let n = (a[j] - a[i]).cross(b[i] - a[i]).normalize();
                p - n * up
            };
            let mut quad = |s0: f32, s1: f32, t0: f32, t1: f32, up: f32, c: Color| {
                let ids = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)].map(|(s, t)| {
                    let id = mesh.add_point(at(s, t, up))?;
                    mesh.set_point_color(id, c)?;
                    EngineResult::Ok(id)
                });
                let [p, q, r, s] = ids;
                mesh.add_quad(s?, r?, q?, p?)
            };
            quad(0.0, 1.0, 0.0, 1.0, 0.0, rgb(34, 32, 32))?;
            for k in 0..cuts {
                let (s0, s1) = (k as f32 / cuts as f32, (k + 1) as f32 / cuts as f32);
                let tone = rng.range(0.75, 1.1);
                let c = [
                    [176.0, 164.0, 142.0],
                    [122.0, 118.0, 112.0],
                    [74.0, 70.0, 68.0],
                ][(rng.int(0, 5) / 2) as usize]
                    .map(|v: f32| (v * tone) as u8);
                let g = 0.012;
                quad(
                    s0 + g,
                    s1 - g,
                    0.03,
                    0.97,
                    0.06 + 0.02 * (n % 2) as f32,
                    rgb(c[0], c[1], c[2]),
                )?;
            }
        }
    }
    Ok(mesh)
}

/// Thin lines from the hull's skin that stream away behind it.
fn strands() -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let noise = Noise::new(4);
    let mut rng = SplitMix64::new(77);
    for n in 0..420 {
        let corners = ring(Vec2::ONE, 0.0, 0.0);
        let side = rng.int(0, 7) as usize;
        let skin = corners[side].lerp(corners[(side + 1) % 8], rng.unit());
        let from = -5.0 - 13.0 * rng.unit().powf(0.5);
        let long = rng.range(25.0, 120.0);
        let own = rng.unit();
        let count = 26;
        let at = |s: f32| {
            let z = from - long * s;
            // Together behind the ship, then apart in slow curls.
            let draw = 1.0 - 0.55 * (s * 3.0).min(1.0) * (1.0 - s * 0.4);
            let p = Vec3::new(skin.x * draw, skin.y * draw, z);
            let curl = Vec3::new(
                noise.fbm3(p * 0.035, 3, 2.0, 0.5),
                noise.fbm3(p * 0.035 + 40.0, 3, 2.0, 0.5),
                0.0,
            );
            p + curl * 26.0 * s + Vec3::new(4.0, 9.0, 0.0) * s * s
        };
        let wide = if n % 7 == 0 { 0.16 } else { 0.09 };
        for turn in 0..2 {
            let mut last = None;
            for i in 0..=count {
                let s = i as f32 / count as f32;
                let way = (at(s + 0.01) - at(s)).normalize();
                let x = if turn == 0 {
                    way.cross(Vec3::Y)
                } else {
                    way.cross(Vec3::X)
                };
                let x = x.normalize() * wide;
                let ids = [(at(s) - x, 0), (at(s) + x, 255)].map(|(p, side)| {
                    let id = mesh.add_point(p)?;
                    mesh.set_point_color(id, rgb(side, side, side))?;
                    mesh.set_point_uv(id, [s, own])?;
                    EngineResult::Ok(id)
                });
                let [a, b] = ids;
                let (a, b) = (a?, b?);
                if let Some((c, d)) = last {
                    mesh.add_quad(c, d, b, a)?;
                    mesh.add_quad(a, b, d, c)?;
                }
                last = Some((a, b));
            }
        }
    }
    Ok(mesh)
}

impl Vessel {
    pub fn build(world: &mut World) -> EngineResult<Self> {
        let body = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
        let here = Place::new(0.0, 0.0, 0.0);
        let made = stern::build(BAYS)?;
        let mut hull = Vec::new();
        for mesh in made.meshes.into_iter().chain([hull::metal(nose()?, 0.8)?]) {
            let id = world.spawn(mesh);
            world.attach(id, body, here)?;
            hull.push(id);
        }
        let Inside {
            metal,
            soft,
            roof,
            mut glow,
            screens,
        } = inside::inside(3)?;
        glow.set_surface_material(SurfaceMaterial {
            emission: 5.0,
            ..SurfaceMaterial::DEFAULT
        });
        let lit = world.add_material(CustomMaterial::new("screens", SCREENS))?;
        let screens = world.spawn(screens);
        world.set_custom_material(screens, lit)?;
        world.attach(screens, body, here)?;
        let mut within = vec![screens];
        for mesh in [hull::metal(metal, 0.55)?, hull::metal(soft, 0.9)?, glow] {
            let id = world.spawn(mesh);
            world.attach(id, body, here)?;
            within.push(id);
        }
        let roof = world.spawn(hull::metal(roof, 0.7)?);
        world.attach(roof, body, here)?;
        within.push(roof);
        let paint = world.add_material(CustomMaterial::new("hull paint", PAINT))?;
        for id in &hull {
            world.set_custom_material(*id, paint)?;
        }
        let glass = world.add_material(CustomMaterial::new("glass hull", GLASS).see_through())?;
        let frayed = world.add_material(CustomMaterial::new("strands", STRANDS).see_through())?;
        let lines = world.spawn(strands()?);
        world.set_custom_material(lines, frayed)?;
        world.attach(lines, body, here)?;
        world.set_unseen(lines, true)?;
        let mut lamps = Vec::new();
        for (at, color, power, range) in [
            (Vec3::new(0.0, 1.2, 16.0), rgb(255, 226, 196), 9.0, 10.0),
            (Vec3::new(0.0, 2.6, 9.5), rgb(255, 206, 150), 9.0, 11.0),
            (Vec3::new(0.0, 2.6, 2.0), rgb(255, 206, 150), 9.0, 11.0),
            (Vec3::new(0.0, -0.8, 6.0), rgb(255, 196, 140), 9.0, 11.0),
            (Vec3::new(0.0, -0.8, -1.5), rgb(255, 196, 140), 9.0, 11.0),
            (Vec3::new(2.6, 2.2, -8.0), rgb(150, 200, 255), 14.0, 12.0),
            (Vec3::new(-2.6, -2.2, -11.5), rgb(150, 200, 255), 14.0, 12.0),
        ] {
            let lamp = Lamp::point(at, color, power, range);
            lamps.push((world.add_lamp(lamp)?, at));
        }
        let mut drives = Vec::new();
        for (i, mouth) in made.mouths.iter().enumerate() {
            let jet = Plume::drive(*mouth, Vec3::NEG_Z, stern::MOUTH)
                .seed(i as u32)
                .throttle(0.0);
            drives.push(world.plumes_mut().spawn_on(body, jet)?);
        }
        Ok(Self {
            body,
            hull,
            within,
            strands: lines,
            roof,
            paint,
            glass,
            frayed,
            clear: false,
            lamps,
            drives,
        })
    }

    /// Where it is, and how it is turned.
    pub fn put(&self, world: &mut World, turn: Quat) -> EngineResult<()> {
        world.set_place(self.body, Place::new(0.0, 0.0, 0.0).with_rotation(turn))?;
        for (lamp, at) in &self.lamps {
            world.set_lamp_position(*lamp, turn * *at)?;
        }
        Ok(())
    }

    /// How hard its drives push.
    pub fn burn(&self, world: &mut World, throttle: f32) {
        for id in &self.drives {
            if let Some(p) = world.plumes_mut().get_mut(*id) {
                p.throttle = throttle;
            }
        }
    }

    /// Whether any of it is there to be seen.
    pub fn show(&self, world: &mut World, there: bool) -> EngineResult<()> {
        for id in self.hull.iter().chain(&self.within) {
            world.set_unseen(*id, !there)?;
        }
        Ok(())
    }

    /// A hull of glass, `light` how brightly its edges shine and `fray` how
    /// far its stern has come apart; `None`: of metal.
    pub fn glass(&mut self, world: &mut World, look: Option<(f32, f32)>) -> EngineResult<()> {
        if look.is_some() != self.clear {
            self.clear = look.is_some();
            for id in &self.hull {
                if self.clear {
                    world.set_custom_material(*id, self.glass)?;
                } else {
                    world.set_custom_material(*id, self.paint)?;
                }
            }
            world.set_unseen(self.strands, !self.clear)?;
            world.set_unseen(self.roof, self.clear)?;
        }
        if let Some((light, fray)) = look {
            world.set_material_param(self.glass, 0, [fray, light, 0.0, 0.0])?;
            world.set_material_param(self.frayed, 0, [fray * light, 0.0, 0.0, 0.0])?;
        }
        Ok(())
    }
}
