//! Finds meshes the world has and the picture lacks.
//!
//! A single mesh takes several steps to the screen: its geometry goes to the
//! card, it joins a draw list and it gets a row in the GPU scene. Each step
//! is kept up to date one mesh at a time, and one slip leaves a hole in the
//! scene that says nothing: a rock is gone and what stood on it hangs in the
//! water. This looks at a few meshes a frame, round and round, and names the
//! first one that got lost, with the step it got lost at.

use super::Renderer;
use crate::world::{EntityId, World};

/// Meshes looked at in a frame.
const A_FRAME: usize = 64;
/// Losses named in a session: the first ones tell what happened.
const NAMED: usize = 8;

/// Where the round is.
#[derive(Default)]
pub(super) struct LostWatch {
    round: Vec<EntityId>,
    /// Missing when last looked at. One that still is a round later is lost.
    missing: Vec<EntityId>,
    named: Vec<EntityId>,
}

impl Renderer {
    /// Looks at the next few meshes. Call it after a sync, when every list
    /// is up to date.
    pub(super) fn watch_for_lost(&mut self, world: &mut World) {
        if self.lost.named.len() >= NAMED {
            return;
        }
        let mut watch = std::mem::take(&mut self.lost);
        if watch.round.is_empty() {
            watch.round.extend(world.entities().map(|(id, _)| id));
        }
        let rest = watch.round.len().saturating_sub(A_FRAME);
        for id in watch.round.split_off(rest) {
            let Some(step) = self.lost_at(world, id) else {
                watch.missing.retain(|&m| m != id);
                continue;
            };
            if !watch.missing.contains(&id) {
                watch.missing.push(id);
            } else if !watch.named.contains(&id) && watch.named.len() < NAMED {
                watch.named.push(id);
                let at = world.world_transform(id).map(|m| m.w_axis.truncate());
                let line = format!("mesh {id} at {at:?} is in the world and not drawn: {step}");
                eprintln!("engine: {line}");
                world.lost_meshes.push(line);
            }
        }
        self.lost = watch;
    }

    /// The step at which mesh `id` got lost on its way to the screen.
    fn lost_at(&self, world: &World, id: EntityId) -> Option<&'static str> {
        let entity = world.entity(id).ok()?;
        if entity.instanced || entity.material.is_some() || entity.index_count() == 0 {
            return None;
        }
        // A doorway's opening is a hole in the picture, never drawn as a mesh.
        if world.is_portal_surface(id) {
            return None;
        }
        let Some(gpu) = self.gpu_meshes.get(&id) else {
            return Some("its geometry is not on the card");
        };
        if gpu.index_count != entity.index_count() || gpu.vertex_count != entity.vertex_count() {
            return Some("the card has another geometry for it");
        }
        if gpu.instance_count == 0 {
            return Some("the card has no place for it");
        }
        if gpu.opaque_index_count == 0 {
            return None;
        }
        let listed = self.source_opaque.binary_search(&id).is_ok();
        if !listed && !self.source_opaque.contains(&id) {
            return Some("no draw list has it");
        }
        let scene = self.gpu_scene.as_ref()?;
        let direct = self.source_opaque_direct.contains(&id);
        let drawn = self.draw_records.get(&id).map(|r| r.space);
        // (The scene holds the space the camera is in.)
        if drawn == scene.stamp.map(|s| s.space) && !direct && !scene.slots.contains_key(&id) {
            return Some("the GPU scene has no row for it");
        }
        None
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::prelude::*;

    /// A mesh that falls out at any step is named with that step, once, and
    /// a scene in order names none, a doorway in it included.
    #[test]
    #[ignore = "full"]
    #[allow(deprecated)]
    fn a_mesh_the_picture_lost_is_named() {
        use winit::platform::x11::EventLoopBuilderExtX11;
        if !crate::gpu_field::verify::gpu_tests_enabled() || !crate::env::is_set("DISPLAY") {
            return;
        }
        let _one = crate::render::mipgen::TEST_DEVICE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let events = winit::event_loop::EventLoop::builder()
            .with_any_thread(true)
            .build()
            .unwrap();
        let size = winit::dpi::PhysicalSize::new(240, 160);
        let window = events
            .create_window(winit::window::Window::default_attributes().with_inner_size(size))
            .unwrap();
        let mut gpu =
            pollster::block_on(Renderer::new(std::sync::Arc::new(window), Some(1))).unwrap();
        let mut world = World::default();
        let rock = || Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(90, 90, 90)).unwrap();
        let ids: Vec<_> = (0..4).map(|_| world.spawn(rock())).collect();
        let room = world.space("room").unwrap();
        let door = || Mesh::opening(1.0, 2.0).unwrap();
        let here = world.place(door(), Place::new(3.0, 0.0, 0.0)).unwrap();
        let there = world.place_in(room, door(), Place::default()).unwrap();
        world
            .create_portal(here, there, PortalSettings::VIEW_ONLY)
            .unwrap();
        world.look_at_up(Vec3::new(0.0, 1.0, 6.0), Vec3::ZERO, Vec3::Y);
        let frame = |gpu: &mut Renderer, world: &mut World| {
            let vw = world.view();
            gpu.sync_world(world, &vw);
            let mut lists = crate::scene::FrameLists::default();
            lists.fill(world, &vw);
            gpu.sync_land_and_water(world, &vw);
            let scene = crate::scene::Scene::new(world, &vw, &lists);
            gpu.render_with(scene, |_, _, _, _| {}).unwrap();
        };
        for _ in 0..4 {
            frame(&mut gpu, &mut world);
        }
        assert_eq!(world.lost_meshes, Vec::<String>::new());
        gpu.source_opaque.retain(|&id| id != ids[1]);
        for _ in 0..4 {
            frame(&mut gpu, &mut world);
        }
        assert_eq!(world.lost_meshes.len(), 1, "{:?}", world.lost_meshes);
        assert!(world.lost_meshes[0].contains("no draw list has it"));
        gpu.gpu_meshes.get_mut(&ids[2]).unwrap().index_count = 0;
        for _ in 0..4 {
            gpu.watch_for_lost(&mut world);
        }
        assert_eq!(world.lost_meshes.len(), 2, "{:?}", world.lost_meshes);
        assert!(world.lost_meshes[1].contains("another geometry"));
    }
}
