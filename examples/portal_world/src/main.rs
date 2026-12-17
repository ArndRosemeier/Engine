//! A portal in a streamed world: look through to land kilometres away, walk
//! through onto it.
//!
//! The near end stands on an open meadow; the far end, 2.6 km away, in a
//! pine wood on dry ground. Nothing special is needed for the far side: an
//! open portal near the camera lends the world a second eye
//! (`World::far_views`), so the stream loads the land, the solid ground and
//! the trees around the far end, and models keep their detail there.
//! `World::set_far_views` loads a destination before its portal exists (a
//! spell's cast); this example uses it for the first frame.
//!
//! The doorway works from both sides: a portal has one face (an opening
//! shows the other place to who stands in front of it and nothing from
//! behind), so a free-standing doorway is two portals back to back.
//!
//! `PORTAL_WORLD_VIEW_M=10` draws the far side only within 10 m.
//! Controls: W/S walk, A/D turn, Esc quits. `PORTAL_WORLD_VIEW=look` stands
//! still in front of the portal, `behind` behind it; the default walks
//! through it after 3 s.
use engine::prelude::*;
use engine::stream::{StreamSettings, Tile, WorldGenerator, WorldStream};

/// The near opening (on the meadow) and the far one (in the wood).
const NEAR: (f32, f32) = (0.0, 0.0);
const FAR: (f32, f32) = (2600.0, -900.0);
/// Opening size, metres.
const OPEN_W: f32 = 2.6;
const OPEN_H: f32 = 3.4;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Land {
    hills: Noise,
    pines: Vec<LodId>,
    rocks: Vec<LodId>,
}

impl Land {
    /// 0 on the meadow, 1 in the wood (east).
    fn wood(&self, x: f32) -> f32 {
        smoothstep(1200.0, 2200.0, x)
    }
}

impl WorldGenerator for Land {
    fn height(&self, x: f32, z: f32) -> f32 {
        let hills = self.hills.fbm2(x * 0.004, z * 0.004, 5, 2.0, 0.5) * 18.0;
        // Flat pads where the openings stand.
        let pad = |(px, pz): (f32, f32)| {
            1.0 - smoothstep(14.0, 40.0, engine::glam::Vec2::new(x - px, z - pz).length())
        };
        let flat = pad(NEAR).max(pad(FAR));
        hills * (1.0 - flat) + 6.0
    }

    fn ground_cover(&self, x: f32, _z: f32) -> Option<GroundCover> {
        Some(GroundCover {
            green: 1.0 - 0.75 * self.wood(x),
            snow_line: 1.0e4,
            soil: 0.0,
        })
    }

    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let (min, max) = (tile.min(), tile.max());
        let seed = tile.seed();
        let clear = |x: f32, z: f32| {
            [NEAR, FAR]
                .iter()
                .all(|(px, pz)| engine::glam::Vec2::new(x - px, z - pz).length() > 9.0)
        };
        let pines = Scatter::new(seed)
            .rect(min.x, min.y, max.x, max.y)
            .spacing(6.0)
            .density(0.8)
            .scale_range(0.8, 1.3)
            .on_ground(|x, z| self.height(x, z) - 0.2)
            .only_where(|x, z| {
                self.wood(x) > 0.3 + 0.4 * self.hills.fbm2(x * 0.02, z * 0.02, 2, 2.0, 0.5).abs()
                    && clear(x, z)
            })
            .places()?;
        for (i, p) in pines.into_iter().enumerate() {
            tile.place(self.pines[i % self.pines.len()], p);
        }
        let rocks = Scatter::new(seed ^ 0xA7)
            .rect(min.x, min.y, max.x, max.y)
            .spacing(22.0)
            .density(0.3)
            .scale_range(0.5, 1.8)
            .on_ground(|x, z| self.height(x, z) - 0.3)
            .only_where(clear)
            .places()?;
        for (i, p) in rocks.into_iter().enumerate() {
            tile.place(self.rocks[i % self.rocks.len()], p);
        }
        Ok(())
    }
}

/// A stone ring around an opening `OPEN_W` x `OPEN_H`: posts, lintel, sill.
fn stone_frame(world: &mut World, at: Vec3, yaw: f32) -> EngineResult<()> {
    let stone = rgb(150, 146, 138);
    let mut m = Mesh::new();
    let (w, h, t) = (OPEN_W, OPEN_H, 0.45);
    m.add_box((-(w + t) * 0.5, h * 0.5, 0.0), (t, h + t, 0.6), stone)?;
    m.add_box(((w + t) * 0.5, h * 0.5, 0.0), (t, h + t, 0.6), stone)?;
    m.add_box((0.0, h + t * 0.5, 0.0), (w + 2.0 * t, t, 0.7), stone)?;
    m.add_box((0.0, -0.1, 0.0), (w + 2.0 * t, 0.2, 0.7), stone)?;
    let id = world.spawn(m);
    world.set_place(id, Place::new(at.x, at.y, at.z).with_yaw_deg(yaw))?;
    Ok(())
}

fn main() -> EngineResult<()> {
    let view = std::env::var("PORTAL_WORLD_VIEW").unwrap_or_default();
    // `there` stands where the view through the portal looks from, at the
    // far end, for comparing the two pictures.
    let there = view == "there";
    // `behind` looks through the doorway's back face.
    let behind = view == "behind";
    let look_only = view == "look" || there || behind;
    let dist: f32 = std::env::var("PORTAL_WORLD_DIST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(14.0);
    // `PORTAL_WORLD_VIEW_M=10` draws the far side only within 10 m of the
    // opening; farther away the doorway shows its own colour.
    let view_m: Option<f32> = std::env::var("PORTAL_WORLD_VIEW_M")
        .ok()
        .and_then(|v| v.parse().ok());
    let mut ground: Option<std::sync::Arc<Land>> = None;
    let mut pos = Vec3::ZERO;
    let mut yaw = 180.0_f32;
    let mut crossed_at: Option<f32> = None;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("portal_world", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
            world.set_portal_view_distance(view_m)?;
            let pines = build_all(&[0u32, 1, 2], |&k| tree_model(TreeSpecies::Pine, k))?;
            let rocks = build_all(&[0usize, 1], |&k| rock_model(RockShape::ALL[k], k as u32))?;
            let land = std::sync::Arc::new(Land {
                hills: Noise::new(11),
                pines: pines
                    .iter()
                    .map(|t| world.spawn_lod(t.lod_levels()))
                    .collect::<EngineResult<_>>()?,
                rocks: rocks
                    .iter()
                    .map(|r| world.spawn_lod(r.lod_levels()))
                    .collect::<EngineResult<_>>()?,
            });
            ground = Some(land.clone());
            world.set_stream(Some(
                WorldStream::from_arc(land.clone(), StreamSettings::default()).with_terrain(|t| {
                    // Grass here and, through the portal, at the far end.
                    t.with_grass(Some(Grass {
                        height: 0.4,
                        density: 1.5,
                        distance: 50.0,
                    }))
                }),
            ))?;

            // The openings face +Z; walking through the near one (towards
            // -Z) comes out of the far one walking along its +Z.
            let near = Vec3::new(NEAR.0, land.height(NEAR.0, NEAR.1), NEAR.1);
            let far = Vec3::new(FAR.0, land.height(FAR.0, FAR.1), FAR.1);
            stone_frame(world, near, 0.0)?;
            stone_frame(world, far, 180.0)?;
            // Beyond the portal view distance the doorway glows dusky blue.
            let opening = || {
                Mesh::opening(OPEN_W, OPEN_H)?.opening_colour(
                    rgb(120, 150, 210),
                    rgb(60, 80, 140),
                    1.5,
                )
            };
            let a = world.place(
                opening()?,
                Place::new(near.x, near.y + OPEN_H * 0.5, near.z),
            )?;
            let b = world.place(
                opening()?,
                Place::new(far.x, far.y + OPEN_H * 0.5, far.z).with_yaw_deg(180.0),
            )?;
            world.create_portal(a, b, PortalSettings::TELEPORTING)?;
            // The back faces: the same openings turned round, linked to
            // each other. Walking in from behind comes out behind the far end.
            let a_back = world.place(
                opening()?,
                Place::new(near.x, near.y + OPEN_H * 0.5, near.z).with_yaw_deg(180.0),
            )?;
            let b_back = world.place(opening()?, Place::new(far.x, far.y + OPEN_H * 0.5, far.z))?;
            world.create_portal(a_back, b_back, PortalSettings::TELEPORTING)?;

            pos = Vec3::new(near.x + 0.6, near.y + 1.7, near.z + dist);
            if behind {
                pos = Vec3::new(near.x + 0.6, near.y + 1.7, near.z - dist);
                yaw = 0.0;
            }
            if there {
                pos = Vec3::new(far.x + 0.6, far.y + 1.7, far.z + dist);
            }
            world.look_first_person(pos, yaw, -2.0);
            // Load the far side before the first frame, as a spell would
            // during its cast; the open portal keeps it loaded from then on.
            world.set_far_views(&[far + Vec3::Y * 1.7])?;
            world.prepare_stream(60.0);
            world.set_far_views(&[])?;
        }
        let Some(land) = ground.clone() else {
            return Ok(());
        };

        // Walk: by hand, or on its own towards and through the portal.
        yaw += frame.input.axis(Key::A, Key::D) * 90.0 * frame.dt;
        let mut along = frame.input.axis(Key::W, Key::S);
        if !look_only && frame.time > 3.0 && crossed_at.is_none_or(|t| frame.time < t + 3.0) {
            along = 1.0;
        }
        let facing = Vec3::new(yaw.to_radians().sin(), 0.0, yaw.to_radians().cos());
        pos += facing * along * 3.0 * frame.dt;
        // Through a portal the world moves the walker (and turns it).
        if !there && world.travel(&mut pos, &mut yaw).is_some() {
            crossed_at = Some(frame.time);
        }
        pos.y = land.height(pos.x, pos.z) + 1.7;
        world.look_first_person(pos, yaw, -2.0);

        let views = world.far_views().len();
        world.report("far_views", views);
        // The grass seen through the portal grows on a map round its far end.
        world.report("far_grass_map", world.ground_map_view().is_some());
        if look_only && frame.time > 2.0 {
            world.check(
                "the far end has a grass map",
                world.ground_map_view().is_some(),
            );
        }
        world.report("walker_x", pos.x);
        if let Some(stats) = world.stream().map(|s| s.stats()) {
            world.report("stream_tiles", stats.tiles);
            world.report("voxel_blocks", stats.voxel_blocks);
        }
        if look_only && !there {
            world.check("the open portal lends a far view", views == 1);
        } else if let Some(t) = crossed_at {
            world.check("the walker comes out in the wood", pos.x > 2000.0);
            if frame.time > t + 0.5 {
                // Solid ground under the walker: the far side's voxels were loaded.
                let hit = world.cast_ray(pos, Vec3::NEG_Y, 6.0);
                world.check(
                    "solid ground under the walker after crossing",
                    hit.is_some(),
                );
            }
        }
        if frame.time > 9.0 && !look_only {
            world.check("the walker crossed by second 9", crossed_at.is_some());
        }
        Ok(())
    })
}
