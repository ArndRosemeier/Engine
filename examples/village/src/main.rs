//! A village planned from a seed: streets, plots, timber houses, temple, inn,
//! smithy and yard fixtures.
//!
//! `engine::settlement::plan_town` lays out the market, the roads out (they
//! follow the land), the lanes, plots, houses and trades on a rolling
//! meadow; `spawn_town` draws its buildings and fixtures, cut into cells with
//! a near and a far mesh each. The ground here is a plain grid with the
//! streets laid on it as ribbons.
//!
//! `VILLAGE_VIEW=street` (default) stands in a street looking at the
//! market; `aerial` looks over the whole village. `VILLAGE_SEED` and
//! `VILLAGE_SIZE` (0 waystation .. 4 capital) plan another; `VILLAGE_HOUR`
//! sets the time of day (15.5 by default).

use engine::prelude::*;
use engine::settlement::town::{plan_town, BuildingKind, StreetKind, TownPlan, TownSite};
use engine::settlement::{draw::spawn_town, geom2::point_in_poly};

/// The rolling ground the village stands on (m).
fn height(x: f64, z: f64) -> f64 {
    2.5 * (x / 45.0).sin() + 1.8 * (z / 60.0).cos() + 0.6 * ((x + z) / 17.0).sin()
}

/// A grid of ground round the village: meadow, and cobbles on the market.
fn ground(plan: &TownPlan, half: f64, step: f64) -> EngineResult<(Mesh, Mesh)> {
    let [cx, cz] = plan.centre;
    let n = (2.0 * half / step).ceil() as usize;
    let mut meadow = Mesh::new();
    let mut market = Mesh::new();
    let at = |i: usize, j: usize| (cx - half + i as f64 * step, cz - half + j as f64 * step);
    for i in 0..n {
        for j in 0..n {
            let (x0, z0) = at(i, j);
            let (x1, z1) = at(i + 1, j + 1);
            let (mx, mz) = ((x0 + x1) / 2.0, (z0 + z1) / 2.0);
            let m = if point_in_poly(&plan.market, mx, mz) {
                &mut market
            } else {
                &mut meadow
            };
            let mut p =
                |x: f64, z: f64| m.add_point(Vec3::new(x as f32, height(x, z) as f32, z as f32));
            let (a, b, c, d) = (p(x0, z0)?, p(x0, z1)?, p(x1, z1)?, p(x1, z0)?);
            m.add_quad(a, b, c, d)?;
        }
    }
    Ok((meadow, market))
}

/// A street as a ribbon laid on the ground, uv across and along it (m).
fn ribbon(pts: &[f64], width: f64, closed: bool, mesh: &mut Mesh) -> EngineResult<()> {
    let mut p: Vec<[f64; 2]> = pts.chunks_exact(2).map(|q| [q[0], q[1]]).collect();
    if closed {
        p.push(p[0]);
    }
    // Resample about every 1.5 m so the ribbon follows the ground.
    let mut q: Vec<[f64; 2]> = Vec::new();
    for w in p.windows(2) {
        let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        let k = (l / 1.5).ceil().max(1.0) as usize;
        for t in 0..k {
            let f = t as f64 / k as f64;
            q.push([
                w[0][0] + (w[1][0] - w[0][0]) * f,
                w[0][1] + (w[1][1] - w[0][1]) * f,
            ]);
        }
    }
    q.push(*p.last().unwrap());
    let mut along = 0.0;
    let mut prev: Option<(PointId, PointId)> = None;
    for i in 0..q.len() {
        let (a, b) = (q[i.saturating_sub(1)], q[(i + 1).min(q.len() - 1)]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dz).max(1e-6);
        let (nx, nz) = (-dz / l * width / 2.0, dx / l * width / 2.0);
        if i > 0 {
            along += (q[i][0] - q[i - 1][0]).hypot(q[i][1] - q[i - 1][1]);
        }
        let mut side = |s: f64| -> EngineResult<PointId> {
            let (x, z) = (q[i][0] + nx * s, q[i][1] + nz * s);
            let id = mesh.add_point(Vec3::new(x as f32, height(x, z) as f32 + 0.04, z as f32))?;
            mesh.set_point_uv(id, [(s * width / 2.0 / 3.0) as f32, (along / 3.0) as f32])?;
            Ok(id)
        };
        let (l_id, r_id) = (side(-1.0)?, side(1.0)?);
        if let Some((pl, pr)) = prev {
            mesh.add_quad(pl, pr, r_id, l_id)?;
        }
        prev = Some((l_id, r_id));
    }
    Ok(())
}

#[derive(Default)]
struct Scene {
    eye: Vec3,
    at: Vec3,
}

fn main() -> EngineResult<()> {
    let view = std::env::var("VILLAGE_VIEW").unwrap_or_else(|_| "street".into());
    let seed: u32 = std::env::var("VILLAGE_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let size: f64 = std::env::var("VILLAGE_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let hour: f32 = std::env::var("VILLAGE_HOUR")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(15.5);
    let mut scene = Scene::default();
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("village", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
            let site = TownSite::new(seed, 0.0, 0.0, size, &height);
            let plan = plan_town(&site);

            let (mut meadow, mut market) = ground(&plan, plan.radius * 1.7, 1.5)?;
            meadow.paint_all(rgb(255, 255, 255));
            texture_layer(NaturalLayer::WildGrass).apply_triplanar(&mut meadow)?;
            texture_layer(MedievalLayer::Cobbles).apply_triplanar(&mut market)?;
            let g = world.spawn(meadow);
            world.add_body(g, Body::fixed().shape(BodyShape::Mesh))?;
            world.spawn(market);
            let mut streets = Mesh::new();
            for st in &plan.streets {
                if st.kind != StreetKind::Path {
                    ribbon(&st.pts, st.width * 0.8, st.closed, &mut streets)?;
                }
            }
            texture_layer(GroundLayer::Dirt).apply_uv(&mut streets)?;
            world.spawn(streets);

            spawn_town(world, &plan, &height)?;

            // The street view: on the road out that the inn stands by, looking back at the market.
            let [mx, mz] = plan.centre;
            let inn = plan
                .buildings
                .iter()
                .find(|b| b.kind == BuildingKind::Inn)
                .or(plan.buildings.first());
            let road = &plan.streets[0].pts;
            let k = road.len().min(16) & !1;
            let (rx, rz) = (road[k.saturating_sub(2)], road[k.saturating_sub(1)]);
            if view == "aerial" {
                let r = plan.radius as f32;
                scene.eye = Vec3::new(
                    mx as f32 - r * 0.9,
                    height(mx, mz) as f32 + r * 0.55,
                    mz as f32 - r * 1.1,
                );
                scene.at = Vec3::new(mx as f32, height(mx, mz) as f32, mz as f32);
            } else {
                scene.eye = Vec3::new(rx as f32, height(rx, rz) as f32 + 1.7, rz as f32);
                let (ax, az) = inn.map_or((mx, mz), |b| ((b.cx + mx) / 2.0, (b.cz + mz) / 2.0));
                scene.at = Vec3::new(ax as f32, height(ax, az) as f32 + 3.0, az as f32);
            }
            world.report("buildings", plan.buildings.len());
            world.report("fixtures", plan.fixtures.len());
            world.report("lots", plan.lots.len());
            world.check("the village has houses", plan.buildings.len() > 10);
        }
        let d = (scene.at - scene.eye).normalize();
        world.look_first_person(
            scene.eye,
            d.x.atan2(d.z).to_degrees(),
            d.y.asin().to_degrees(),
        );
        Ok(())
    })
}
