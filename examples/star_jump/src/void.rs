//! The place between the stars that a jump crosses: almost nothing, a few
//! huge sheets of faint light far off, the sun one left and the sun one goes
//! to, and the line between them.
use engine::prelude::*;

const VOID: &str = r#"
fn h1(q: vec3<f32>) -> f32 {
    return fract(sin(dot(q, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}
fn n3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = mix(mix(h1(i), h1(i + vec3(1.0, 0.0, 0.0)), w.x), mix(h1(i + vec3(0.0, 1.0, 0.0)), h1(i + vec3(1.0, 1.0, 0.0)), w.x), w.y);
    let b = mix(mix(h1(i + vec3(0.0, 0.0, 1.0)), h1(i + vec3(1.0, 0.0, 1.0)), w.x), mix(h1(i + vec3(0.0, 1.0, 1.0)), h1(i + vec3(1.0, 1.0, 1.0)), w.x), w.y);
    return mix(a, b, w.z) * 2.0 - 1.0;
}
// Where a sheet of light folds: one bright hair, finer ones beside it, and a
// veil that fades off to one side, as on the floor of a pool.
fn fold(v: f32, soft: f32) -> f32 {
    let veil = select(0.0, exp(-v * 7.0), v > 0.0) * (1.0 - exp(-max(v, 0.0) * 60.0));
    var hairs = exp(-abs(v) * 130.0 / soft);
    hairs += 0.50 * exp(-abs(v - 0.030) * 190.0 / soft);
    hairs += 0.28 * exp(-abs(v - 0.066) * 190.0 / soft);
    hairs += 0.16 * exp(-abs(v - 0.112) * 160.0 / soft);
    return 0.13 * veil + 0.42 * hairs / soft;
}
fn sheet(d: vec3<f32>, t: f32, seed: f32) -> f32 {
    let s = vec3<f32>(seed * 7.3, seed * 3.1, seed * 5.7);
    let bend = vec3<f32>(n3(d * 0.9 + s + t), n3(d * 0.9 + s * 2.0 - t), n3(d * 0.9 + s * 3.0 + t * 0.7));
    let q = d * 0.62 + bend * 0.55 + s;
    let big = n3(q) + 0.22 * n3(q * 2.3 + 9.0);
    // It comes and goes along its run, here sharp and there out of focus.
    let here = smoothstep(-0.35, 0.40, n3(d * 1.2 + s * 4.0 - t * 0.5));
    let soft = 1.0 + 3.5 * smoothstep(-0.1, 0.5, n3(d * 1.7 + s * 5.0));
    return fold(big, soft) * here;
}
fn sun(d: vec3<f32>, to: vec3<f32>, size: f32) -> f32 {
    let off = length(cross(d, to));
    let a = off / size;
    if dot(d, to) < 0.0 {
        return 0.0;
    }
    return 14.0 * smoothstep(1.0, 0.7, a) + 0.5 / (1.0 + a * a * 0.5) + 0.018 / (1.0 + a * 0.15);
}
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let d = normalize(m.object_pos);
    let t = m.time * 0.035;
    var c = vec3<f32>(0.0052, 0.0072, 0.0098) * (1.0 + 0.7 * n3(d * 0.8 + 3.0));
    c += vec3<f32>(0.17, 0.20, 0.24) * sheet(d, t, 1.0);
    c += vec3<f32>(0.24, 0.18, 0.13) * sheet(d, -t * 0.8, 2.0);
    c += vec3<f32>(0.10, 0.14, 0.18) * sheet(d, t * 0.6, 3.0);
    c += m.params[2].rgb * sun(d, m.params[0].xyz, m.params[0].w);
    c += m.params[3].rgb * sun(d, m.params[1].xyz, m.params[1].w);
    o.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.roughness = 1.0;
    o.metallic = 0.0;
    o.emission = c * m.params[2].w;
    return o;
}
"#;

const THREAD: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let far = exp(-abs(m.object_pos.z) * 0.0012);
    let run = 0.7 + 0.3 * sin(m.object_pos.z * 0.05 - m.time * 9.0);
    // A hair of light, soft to its sides; not there right before the eye.
    let soft = pow(abs(dot(m.normal, m.view_dir)), 5.0) * smoothstep(12.0, 50.0, length(m.seen_pos));
    o.color = vec4<f32>(0.0, 0.0, 0.0, far * soft);
    o.emission = mix(m.params[0].rgb, m.params[1].rgb, smoothstep(-300.0, 300.0, m.object_pos.z)) * far * run * soft * m.params[0].w;
    return o;
}
"#;

pub struct Void {
    dome: EntityId,
    line: EntityId,
    look: CustomMaterialId,
    thread: CustomMaterialId,
}

/// A ball seen from its inside.
fn dome(radius: f32) -> EngineResult<Mesh> {
    let (rows, turns) = (24, 48);
    let mut mesh = Mesh::new();
    let mut ids = Vec::new();
    for r in 0..=rows {
        let up = (r as f32 / rows as f32 - 0.5) * std::f32::consts::PI;
        for k in 0..=turns {
            let a = k as f32 / turns as f32 * std::f32::consts::TAU;
            let p = Vec3::new(a.cos() * up.cos(), up.sin(), a.sin() * up.cos());
            ids.push(mesh.add_point(p * radius)?);
        }
    }
    let at = |r: usize, k: usize| ids[r * (turns + 1) + k];
    for r in 0..rows {
        for k in 0..turns {
            mesh.add_quad(at(r, k), at(r, k + 1), at(r + 1, k + 1), at(r + 1, k))?;
        }
    }
    Ok(mesh)
}

impl Void {
    pub fn build(world: &mut World) -> EngineResult<Self> {
        let look = world.add_material(CustomMaterial::new("void", VOID))?;
        let thread = world.add_material(CustomMaterial::new("thread", THREAD).see_through())?;
        let dome = world.spawn(dome(6000.0)?);
        world.set_custom_material(dome, look)?;
        let line = world.spawn(Shape::cylinder(
            Vec3::ZERO,
            Vec3::Z,
            0.13,
            5000.0,
            16,
            rgb(0, 0, 0),
        )?);
        world.set_custom_material(line, thread)?;
        for id in [dome, line] {
            world.set_unseen(id, true)?;
        }
        Ok(Self {
            dome,
            line,
            look,
            thread,
        })
    }

    pub fn show(&self, world: &mut World, there: bool) -> EngineResult<()> {
        world.set_unseen(self.dome, !there)?;
        world.set_unseen(self.line, !there)
    }

    /// The suns at both ends of the way, which runs along +Z: their colours,
    /// and how far the way has come, 0 to 1. `light` dims all of it.
    pub fn set(
        &self,
        world: &mut World,
        suns: [Vec3; 2],
        come: f32,
        light: f32,
    ) -> EngineResult<()> {
        let small = 0.0016;
        let ahead = small + 0.012 * come.powi(4);
        let behind = small * (1.0 - 0.6 * come);
        world.set_material_param(self.look, 0, [0.0, 0.0, -1.0, behind])?;
        world.set_material_param(self.look, 1, [0.0, 0.0, 1.0, ahead])?;
        world.set_material_param(self.look, 2, suns[0].extend(light).into())?;
        world.set_material_param(self.look, 3, suns[1].extend(0.0).into())?;
        world.set_material_param(self.thread, 0, suns[0].extend(2.2 * light).into())?;
        world.set_material_param(self.thread, 1, suns[1].extend(0.0).into())
    }
}
