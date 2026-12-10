//! A spell rift: a torn opening beside a caster shows a small pocket world of
//! another plane, alive while the spell is cast.
//!
//! Each plane is its own named space ([`World::space`]) with no sky and no
//! ground: a few floating pieces, a dome for a backdrop, surfaces animated by
//! custom materials, and particles that live in that space
//! ([`ParticleEmitter::in_space`]). A view-only portal joins a
//! [`Mesh::rift_opening`] at the caster to an opening in the pocket; both ends
//! scale together to open and close it, and the rift turns to face the
//! camera, so the pocket is always seen from its best side.
//!
//! The opening shows 60 % of the pocket (`Mesh::opening_opacity`): the
//! meadow and a target behind the rift stay in sight.
//!
//! Every 4 seconds the caster casts again, alternating the Veil of Flame and
//! the Astral Shard. `RIFT_PLANE=flame|astral` holds one plane open.
use engine::prelude::*;

/// A dome seen from inside: smoke-dark with a glow rising from below,
/// slowly churning. `params[0].rgb` low glow, `params[1].rgb` high tint,
/// `params[2].x` star amount.
const DOME: &str = r#"
fn hash3(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let d = normalize(m.object_pos);
    let churn = sin(d.x * 6.0 + m.time * 0.21) * sin(d.z * 5.0 - m.time * 0.17) * sin(d.y * 7.0 + m.time * 0.13);
    let low = smoothstep(0.35, -0.6, d.y);
    var c = mix(m.params[1].rgb, m.params[0].rgb, low) * (0.75 + 0.25 * churn);
    let cell = floor(d * 260.0);
    let star = step(0.997, hash3(cell)) * m.params[2].x * (0.6 + 0.4 * sin(m.time * 2.0 + hash3(cell) * 40.0));
    c += vec3<f32>(star);
    o.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.roughness = 1.0;
    o.metallic = 0.0;
    o.emission = c;
    return o;
}
"#;

/// Dark stone with glowing cracks that crawl. `params[0].rgb` crack colour,
/// `params[0].w` strength, `params[1].rgb` stone colour.
const VEINED_STONE: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let p = m.object_pos * 0.9;
    // Warped bands, three directions mixed: a web of cracks, not a lattice.
    let q = p + vec3<f32>(sin(p.y * 1.7 + p.z * 0.9), sin(p.z * 1.3 + p.x * 1.1), sin(p.x * 1.9 - p.y * 0.7)) * 0.9;
    let w = sin(q.x * 2.3 + q.z * 0.7) * sin(q.z * 1.9 - q.y * 1.3 + 0.7) + 0.6 * sin(q.y * 3.1 + q.x * 1.7 + m.time * 0.25);
    let crack = 1.0 - smoothstep(0.0, 0.09, abs(w));
    let pulse = 0.65 + 0.35 * sin(m.time * 1.7 + p.x + p.z);
    o.color = vec4<f32>(m.params[1].rgb * (1.0 - crack * 0.8), 1.0);
    o.roughness = 0.85;
    o.metallic = 0.0;
    o.emission = m.params[0].rgb * crack * pulse * m.params[0].w;
    return o;
}
"#;

/// A molten river that flows along +Z. `params[0].x` heat.
const MAGMA: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let p = m.world_pos.xz * 0.12;
    let flow = sin(p.x * 3.0 + sin(p.y * 1.3) ) * sin(p.y * 2.1 - m.time * 0.9)
        + 0.5 * sin((p.x - p.y) * 5.0 + m.time * 1.6);
    let hot = smoothstep(-0.4, 1.1, flow);
    o.color = vec4<f32>(mix(vec3<f32>(0.04, 0.015, 0.01), vec3<f32>(0.25, 0.06, 0.0), hot), 1.0);
    o.roughness = mix(0.95, 0.5, hot);
    o.metallic = 0.0;
    o.emission = mix(vec3<f32>(1.0, 0.18, 0.0), vec3<f32>(1.0, 0.7, 0.18), hot) * (0.6 + hot * 1.4) * m.params[0].x;
    return o;
}
"#;

/// A ley bridge: a bright band with pulses running along local x.
/// `params[0].rgb` colour, `params[0].w` strength.
const LEY: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let x = m.object_pos.x;
    let run = pow(0.5 + 0.5 * sin(x * 1.3 - m.time * 5.0), 6.0);
    let flicker = 0.8 + 0.2 * sin(m.time * 31.0 + x * 7.0);
    o.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.roughness = 1.0;
    o.emission = m.params[0].rgb * (0.6 + run * 2.5) * flicker * m.params[0].w;
    return o;
}
"#;

/// A ring of rift light round the opening at the caster (in the meadow).
const RIM: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let a = atan2(m.object_pos.y, m.object_pos.x);
    let crawl = 0.6 + 0.4 * sin(a * 9.0 + m.time * 7.0) * sin(a * 4.0 - m.time * 3.0);
    o.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.roughness = 1.0;
    o.emission = m.params[0].rgb * crawl * m.params[0].w;
    return o;
}
"#;

const POCKET_ORIGIN: Vec3 = Vec3::new(0.0, 0.0, 0.0);

/// One pocket world: its space, the opening inside it, and the pieces that
/// drift.
struct Pocket {
    name: &'static str,
    door: EntityId,
    rim_color: [f32; 4],
    drifters: Vec<(EntityId, Vec3, f32, f32)>,
    emitters: Vec<ParticleEmitter>,
}

fn hash(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    (x & 0xffff) as f32 / 65535.0
}

/// An inside-out ball: seen from within, as a backdrop.
fn dome(radius: f32) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let (rings, segs) = (16u32, 32u32);
    let mut ids = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32 * std::f32::consts::PI;
        for s in 0..=segs {
            let u = s as f32 / segs as f32 * std::f32::consts::TAU;
            ids.push(mesh.add_point((
                radius * v.sin() * u.cos(),
                radius * v.cos(),
                radius * v.sin() * u.sin(),
            ))?);
        }
    }
    let at = |r: u32, s: u32| ids[(r * (segs + 1) + s) as usize];
    for r in 0..rings {
        for s in 0..segs {
            // Wound to face inwards.
            mesh.add_triangle(at(r, s), at(r + 1, s), at(r, s + 1))?;
            mesh.add_triangle(at(r, s + 1), at(r + 1, s), at(r + 1, s + 1))?;
        }
    }
    Ok(mesh)
}

/// Where a pocket's pieces float: (centre, size). The rift shows a cone of
/// about 20 degrees down the opening's +Z, so everything sits in it: a big
/// focal piece at 26 m, framing pieces near the edges, small ones far off.
fn set_pieces(o: Vec3, salt: u32) -> Vec<(Vec3, Vec3)> {
    let mut out = vec![(o + Vec3::new(0.5, -3.5, 26.0), Vec3::new(13.0, 2.6, 6.0))];
    for i in 0..13u32 {
        let k = i + salt * 100;
        let z = 13.0 + hash(k + 21) * 70.0;
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let reach = z * 0.16;
        let x = side * reach * (0.45 + 0.6 * hash(k + 7));
        let y = (hash(k + 13) - 0.55) * reach * 1.6 - 1.0;
        let scale = 0.35 + z * 0.03;
        let size = Vec3::new(
            2.5 + hash(k) * 4.0,
            1.0 + hash(k + 50) * 1.2,
            2.0 + hash(k + 90) * 3.0,
        ) * scale;
        out.push((o + Vec3::new(x, y, z), size));
    }
    out
}

/// A rough floating slab, made around its centre.
fn slab(size: Vec3, seed: u32) -> EngineResult<Mesh> {
    let mut m = Shape::box_at((0.0, 0.0, 0.0), (size.x, size.y, size.z), rgb(40, 36, 34))?;
    let top = Shape::box_at(
        (
            size.x * 0.1 * (hash(seed) - 0.5),
            size.y * 0.5,
            size.z * 0.1,
        ),
        (size.x * 0.7, size.y * 0.35, size.z * 0.6),
        rgb(40, 36, 34),
    )?;
    let under = Shape::box_at(
        (0.0, -size.y * 0.55, 0.0),
        (size.x * 0.5, size.y * 0.6, size.z * 0.45),
        rgb(40, 36, 34),
    )?;
    m.append_translated(&top, Vec3::ZERO)?;
    m.append_translated(&under, Vec3::ZERO)?;
    Ok(m)
}

fn build_flame(world: &mut World) -> EngineResult<Pocket> {
    let space = world.space("veil_of_flame")?;
    let o = POCKET_ORIGIN;
    let dome_mat = world.add_material(
        CustomMaterial::new("flame_dome", DOME)
            .param(0, [0.9, 0.22, 0.04, 0.0])
            .param(1, [0.05, 0.02, 0.02, 0.0])
            .param(2, [0.0, 0.0, 0.0, 0.0]),
    )?;
    let stone = world.add_material(
        CustomMaterial::new("flame_stone", VEINED_STONE)
            .param(0, [1.0, 0.42, 0.06, 3.0])
            .param(1, [0.05, 0.045, 0.045, 0.0]),
    )?;
    let magma =
        world.add_material(CustomMaterial::new("magma", MAGMA).param(0, [2.5, 0.0, 0.0, 0.0]))?;
    let d = world.place_in(space, dome(140.0)?, Place::new(o.x, o.y, o.z))?;
    world.set_custom_material(d, dome_mat)?;
    // The river of magma far below.
    let river = world.place_in(
        space,
        Shape::box_at((0.0, 0.0, 0.0), (260.0, 0.5, 260.0), rgb(60, 20, 10))?,
        Place::new(o.x, o.y - 14.0, o.z + 60.0),
    )?;
    world.set_custom_material(river, magma)?;
    let mut drifters = Vec::new();
    // A set seen down one line (the rift shows a cone of about 20 degrees):
    // a big basalt bridge as the focus, slabs framing the sides, more far off.
    for (i, (at, size)) in set_pieces(o, 0).into_iter().enumerate() {
        let e = world.place_in(space, slab(size, i as u32)?, Place::new(at.x, at.y, at.z))?;
        world.set_custom_material(e, stone)?;
        drifters.push((
            e,
            at,
            hash(i as u32 + 3) * std::f32::consts::TAU,
            0.4 + hash(i as u32 + 5) * 0.6,
        ));
    }
    let door = world.place_in(
        space,
        Mesh::rift_opening(1.6, 2.6, 0.22, 7)?,
        Place::new(o.x, o.y + 3.0, o.z),
    )?;
    let emitters = vec![
        // Embers drifting up out of the magma, across the whole view.
        ParticleEmitter::embers(o + Vec3::new(0.0, -10.0, 30.0), 1.0)
            .with_spread(Vec3::new(9.0, 4.0, 22.0))
            .with_shape(ParticleShape::Sphere)
            .with_rate(160.0)
            .with_lifetime(6.0)
            .with_size(0.16)
            .with_velocity(Vec3::new(0.0, 3.2, 0.0))
            .with_emissive_intensity(6.0)
            .in_space(space),
        // Heavier sparks near the opening, for depth.
        ParticleEmitter::embers(o + Vec3::new(0.0, 0.0, 10.0), 1.0)
            .with_spread(Vec3::new(10.0, 4.0, 6.0))
            .with_shape(ParticleShape::Sphere)
            .with_rate(60.0)
            .with_lifetime(3.0)
            .with_size(0.08)
            .with_velocity(Vec3::new(0.0, 1.6, 0.0))
            .with_emissive_intensity(8.0)
            .in_space(space),
    ];
    Ok(Pocket {
        name: "flame",
        door,
        rim_color: [1.0, 0.45, 0.08, 4.0],
        drifters,
        emitters,
    })
}

fn build_astral(world: &mut World) -> EngineResult<Pocket> {
    let space = world.space("astral_shard")?;
    let o = POCKET_ORIGIN;
    let dome_mat = world.add_material(
        CustomMaterial::new("astral_dome", DOME)
            .param(0, [0.10, 0.06, 0.22, 0.0])
            .param(1, [0.02, 0.02, 0.06, 0.0])
            .param(2, [6.0, 0.0, 0.0, 0.0]),
    )?;
    let stone = world.add_material(
        CustomMaterial::new("astral_stone", VEINED_STONE)
            .param(0, [0.6, 0.3, 1.0, 1.2])
            .param(1, [0.75, 0.75, 0.8, 0.0]),
    )?;
    let ley =
        world.add_material(CustomMaterial::new("ley", LEY).param(0, [0.7, 0.35, 1.0, 3.0]))?;
    let d = world.place_in(space, dome(140.0)?, Place::new(o.x, o.y, o.z))?;
    world.set_custom_material(d, dome_mat)?;
    let mut drifters = Vec::new();
    let mut anchors = Vec::new();
    for (i, (at, size)) in set_pieces(o, 1).into_iter().enumerate() {
        let i = i as u32;
        let e = world.place_in(
            space,
            slab(size * Vec3::new(1.0, 0.7, 1.0), i + 200)?,
            Place::new(at.x, at.y, at.z),
        )?;
        world.set_custom_material(e, stone)?;
        drifters.push((
            e,
            at,
            hash(i + 203) * std::f32::consts::TAU,
            0.25 + hash(i + 205) * 0.4,
        ));
        anchors.push(at);
    }
    // Ley bridges between neighbouring shards: thin bright beams.
    for i in 0..anchors.len() - 1 {
        let (a, b) = (anchors[i], anchors[i + 1]);
        if a.distance(b) > 30.0 {
            continue;
        }
        let mid = (a + b) * 0.5;
        let dir = b - a;
        let yaw = dir.x.atan2(dir.z).to_degrees() - 90.0;
        let pitch = (dir.y / dir.length()).asin().to_degrees();
        let beam = world.place_in(
            space,
            Shape::box_at((0.0, 0.0, 0.0), (dir.length(), 0.12, 0.12), rgb(0, 0, 0))?,
            Place::new(mid.x, mid.y, mid.z)
                .with_yaw_deg(yaw)
                .with_roll_deg(pitch),
        )?;
        world.set_custom_material(beam, ley)?;
    }
    let door = world.place_in(
        space,
        Mesh::rift_opening(1.6, 2.6, 0.22, 7)?,
        Place::new(o.x, o.y + 3.0, o.z),
    )?;
    let emitters = vec![
        // Star-ash falling softly through the whole pocket.
        ParticleEmitter::new(o + Vec3::new(0.0, 10.0, 26.0))
            .with_spread(Vec3::new(8.0, 3.0, 18.0))
            .with_shape(ParticleShape::Sphere)
            .with_rate(90.0)
            .with_lifetime(9.0)
            .with_size(0.07)
            .with_velocity(Vec3::new(0.3, -2.2, 0.0))
            .with_color(rgb(220, 225, 255))
            .with_secondary_color(rgb(170, 130, 255))
            .with_emissive_intensity(4.0)
            .with_turbulence(0.8)
            .in_space(space),
    ];
    Ok(Pocket {
        name: "astral",
        door,
        rim_color: [0.65, 0.35, 1.0, 4.0],
        drifters,
        emitters,
    })
}

struct Rift {
    /// The opening at the caster, and the pocket it shows.
    here: EntityId,
    rim: EntityId,
    rim_mat: CustomMaterialId,
    portal: Option<PortalId>,
    pocket: usize,
    emitters: Vec<EmitterId>,
}

#[derive(Default)]
struct Game {
    pockets: Vec<Pocket>,
    rift: Option<Rift>,
    hold: Option<usize>,
    target: Option<EntityId>,
    cast: u32,
    opened_seen: u32,
    particles_seen: u32,
}

/// How open the rift is (0..1) at `t` seconds into a 4 s cast cycle.
fn openness(t: f32) -> f32 {
    let open = (t / 0.7).clamp(0.0, 1.0);
    let close = ((3.3 - t) / 0.5).clamp(0.0, 1.0);
    let x = open.min(close);
    x * x * (3.0 - 2.0 * x)
}

fn main() -> EngineResult<()> {
    let mut game = Game {
        hold: match std::env::var("RIFT_PLANE").as_deref() {
            Ok("flame") => Some(0),
            Ok("astral") => Some(1),
            _ => None,
        },
        ..Default::default()
    };
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("rift_planes", settings, move |world, frame| {
        let caster_at = Vec3::new(0.0, 0.0, 0.0);
        let rift_at = caster_at + Vec3::new(0.0, 1.6, 1.7);
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
            let ground = world.spawn(Shape::box_at(
                (0.0, 0.0, 0.0),
                (80.0, 0.2, 80.0),
                rgb(86, 118, 60),
            )?);
            world.set_place(ground, Place::new(0.0, -0.1, 0.0))?;
            // The caster: a robed stand-in.
            let robe = world.spawn(Shape::cylinder(
                (0.0, 0.85, 0.0),
                Vec3::Y,
                0.32,
                1.7,
                12,
                rgb(46, 52, 64),
            )?);
            world.set_place(robe, Place::new(caster_at.x, caster_at.y, caster_at.z))?;
            let head = world.spawn(Shape::ball((0.0, 1.85, 0.0), 0.16, rgb(200, 160, 130))?);
            world.set_place(head, Place::new(caster_at.x, caster_at.y, caster_at.z))?;
            for (i, x) in [(-7.0f32, -9.0f32), (6.0, -13.0), (-2.0, -18.0)]
                .iter()
                .enumerate()
            {
                let tree = world.spawn(Shape::cylinder(
                    (0.0, 2.0, 0.0),
                    Vec3::Y,
                    0.25,
                    4.0,
                    8,
                    rgb(80, 60, 40),
                )?);
                world.set_place(tree, Place::new(x.0, 0.0, x.1 + i as f32))?;
                let crown = world.spawn(Shape::ball((0.0, 4.6, 0.0), 1.8, rgb(50, 90, 40))?);
                world.set_place(crown, Place::new(x.0, 0.0, x.1 + i as f32))?;
            }
            // The target, behind the rift as the camera sees it.
            let target = world.spawn(Shape::cylinder(
                (0.0, 0.9, 0.0),
                Vec3::Y,
                0.35,
                1.8,
                12,
                rgb(150, 40, 40),
            )?);
            game.target = Some(target);
            game.pockets.push(build_flame(world)?);
            game.pockets.push(build_astral(world)?);

            // See-through: the caster still sees what stands behind the rift.
            let here = world.place(
                Mesh::rift_opening(1.6, 2.6, 0.22, 7)?.opening_opacity(0.6)?,
                Place::new(rift_at.x, -50.0, rift_at.z),
            )?;
            let rim_mat = world.add_material(
                CustomMaterial::new("rift_rim", RIM).param(0, [1.0, 0.5, 0.1, 4.0]),
            )?;
            let rim = world.place(rim_ring()?, Place::new(rift_at.x, -50.0, rift_at.z))?;
            world.set_custom_material(rim, rim_mat)?;
            world.set_casts_shadow(rim, false)?;
            game.rift = Some(Rift {
                here,
                rim,
                rim_mat,
                portal: None,
                pocket: usize::MAX,
                emitters: Vec::new(),
            });
        }

        // Cast cycle: which pocket, how open.
        let cycle = 4.0;
        let n = (frame.time / cycle).floor() as u32;
        let t = frame.time - n as f32 * cycle;
        let pocket_index = game.hold.unwrap_or((n % 2) as usize);
        let open = if game.hold.is_some() {
            openness(t.min(1.0))
        } else {
            openness(t)
        };

        // The camera: behind and beside the caster, drifting a little.
        let yaw = 200.0 + 12.0 * (frame.time * 0.3).sin();
        world.look_orbit(caster_at + Vec3::new(0.0, 1.6, 1.0), 5.5, yaw, 12.0);
        let eye = world.camera().eye();

        // The target stands 6 m beyond the rift, as the camera sees it.
        if let Some(target) = game.target {
            let beyond = rift_at + (rift_at - eye).with_y(0.0).normalize() * 6.0;
            world.set_place(target, Place::new(beyond.x, 0.0, beyond.z))?;
        }
        let Some(rift) = game.rift.as_mut() else {
            return Ok(());
        };
        // Join the opening to this cast's pocket (a new portal per plane).
        if rift.pocket != pocket_index {
            if let Some(p) = rift.portal.take() {
                world.destroy_portal(p)?;
            }
            for id in rift.emitters.drain(..) {
                world.particles_mut().stop(id)?;
            }
            let pocket = &game.pockets[pocket_index];
            rift.portal =
                Some(world.create_portal(rift.here, pocket.door, PortalSettings::VIEW_ONLY)?);
            for e in &pocket.emitters {
                rift.emitters.push(world.particles_mut().start(*e)?);
            }
            world.set_material_param(rift.rim_mat, 0, pocket.rim_color)?;
            rift.pocket = pocket_index;
            game.cast += 1;
        }
        let pocket = &game.pockets[pocket_index];
        // The rift turns to face the camera (yaw only); its far end stays put,
        // so the pocket is always seen from the front.
        let to_eye = eye - rift_at;
        let face = to_eye.x.atan2(to_eye.z).to_degrees();
        let s = open.max(0.001);
        let y = if open > 0.0 { rift_at.y } else { -50.0 };
        world.set_place(
            rift.here,
            Place::new(rift_at.x, y, rift_at.z)
                .with_yaw_deg(face)
                .with_scale(s),
        )?;
        world.set_place(
            rift.rim,
            Place::new(rift_at.x, y, rift_at.z)
                .with_yaw_deg(face)
                .with_scale(s),
        )?;
        let door_at = POCKET_ORIGIN + Vec3::Y * 3.0;
        world.set_place(
            pocket.door,
            Place::new(door_at.x, door_at.y, door_at.z).with_scale(s),
        )?;
        if let Some(p) = rift.portal {
            world.set_portal_enabled(p, open > 0.0)?;
        }

        // The pocket lives: its pieces drift and turn slowly.
        for &(id, at, phase, speed) in &pocket.drifters {
            let bob = (frame.time * speed + phase).sin() * 0.8;
            let turn = (frame.time * speed * 6.0 + phase * 57.0) % 360.0;
            world.set_place(id, Place::new(at.x, at.y + bob, at.z).with_yaw_deg(turn))?;
        }

        let sight = world.occlusion_stats();
        if open > 0.9 && sight.doorways > 0 {
            game.opened_seen += 1;
        }
        if open > 0.9 && sight.doorway_particle_views > 0 {
            game.particles_seen += 1;
        }
        world.report("plane", pocket.name);
        world.report("open", open);
        world.report("casts", game.cast);
        world.report("rift_views", game.opened_seen);
        world.report("rift_particle_views", game.particles_seen);
        if frame.time > 2.5 {
            world.check(
                "the rift shows its pocket while open",
                game.opened_seen > 10,
            );
            world.check(
                "the pocket's particles draw through the rift",
                game.particles_seen > 10,
            );
        }
        Ok(())
    })
}

/// A thin ring round the rift's edge, in the opening's own shape.
fn rim_ring() -> EngineResult<Mesh> {
    // A band just outside the opening: the same tear, grown a little.
    let mut m = Mesh::new();
    let pa = Mesh::rift_outline(1.6 * 1.04, 2.6 * 1.03, 0.22, 7)?;
    let pb = Mesh::rift_outline(1.6 * 1.16, 2.6 * 1.1, 0.22, 7)?;
    let n = pa.len();
    let mut ids_a = Vec::new();
    let mut ids_b = Vec::new();
    for i in 0..n {
        ids_a.push(m.add_point(pa[i] + Vec3::Z * 0.01)?);
        ids_b.push(m.add_point(pb[i] + Vec3::Z * 0.01)?);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        m.add_triangle(ids_a[i], ids_a[j], ids_b[i])?;
        m.add_triangle(ids_b[i], ids_a[j], ids_b[j])?;
        // The back too, so it shows from either side.
        m.add_triangle(ids_a[i], ids_b[i], ids_a[j])?;
        m.add_triangle(ids_b[i], ids_b[j], ids_a[j])?;
    }
    Ok(m)
}
