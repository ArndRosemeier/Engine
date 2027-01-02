//! The lands set down in the world ([`crate::lands`]) on the card: each has
//! its own ground, paint and grass, drawn after the land that is the world.

use super::clipmap::{ClipmapRenderer, GrassFrame, GrassMap};
use super::ground_paint::{GroundPaintGpu, Sward};
use super::voxel_terrain::VoxelTerrainGpu;
use super::*;
use crate::lands::{LandGround, LandId, PlacedLand, Pose};
use crate::proc_terrain::{Grass, ProcTerrain};
use crate::stream::far_relief::Relief;
use crate::voxel_terrain::VoxelTerrain;

/// A piece of ground to draw: its indices, first vertex and instance.
type Piece = (std::ops::Range<u32>, i32, u32);

/// What a view sees of the land that is the world and of each set down.
#[derive(Default)]
pub(super) struct LandDraws {
    pub own: Vec<Piece>,
    pub placed: Vec<Vec<Piece>>,
}

impl LandDraws {
    pub fn is_empty(&self) -> bool {
        self.own.is_empty() && self.placed.iter().all(|p| p.is_empty())
    }
}

pub(super) struct LandGpu {
    id: LandId,
    pose: Pose,
    voxel: VoxelTerrainGpu,
    paint: GroundPaintGpu,
    /// Only while the eye is near enough to see blades.
    pub grass: Option<ClipmapRenderer>,
}

impl LandGpu {
    fn of<'w>(&self, world: &'w World) -> Option<&'w PlacedLand> {
        world.placed_lands().iter().find(|l| l.id == self.id)
    }

    fn eyes(&self, eyes: &[glam::Vec3]) -> Vec<glam::Vec3> {
        eyes.iter().map(|e| self.pose.to_local(*e)).collect()
    }

    pub fn mesh(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        world: &World,
        eyes: &[glam::Vec3],
    ) {
        let terrain = self.of(world).and_then(|l| l.ground.voxel_terrain.as_ref());
        let eyes = self.eyes(eyes);
        self.voxel.update(device, queue, encoder, terrain, &eyes);
    }

    pub fn is_behind(&self, world: &World, eyes: &[glam::Vec3]) -> bool {
        let terrain = self.of(world).and_then(|l| l.ground.voxel_terrain.as_ref());
        self.voxel.is_behind(terrain, &self.eyes(eyes))
    }
}

/// The colour the ground beyond the blades wears.
pub(super) fn sward<'g>(
    terrain: Option<&VoxelTerrain>,
    near: Option<&'g Arc<crate::ground_map::GroundMap>>,
    far: Option<&'g Arc<crate::ground_map::GroundMap>>,
    vw: &View,
) -> Option<Sward<'g>> {
    let terrain = terrain?;
    let d = terrain.dry_ground().to_vec4();
    let sward = Sward {
        near: near?,
        far,
        dry: [d.x, d.y, d.z],
        outer: grass::GrassUniform::reach(&terrain.grass()?, vw.grass_scale()),
        flowers: terrain.flowers(),
    };
    (sward.outer >= 2.0).then_some(sward)
}

/// The grass of streamed ground; none, but a renderer for the scatter, where
/// only that is wanted.
pub(super) fn grass_of(terrain: &VoxelTerrain, scatter: bool) -> Option<Grass> {
    terrain.grass().or(scatter.then_some(Grass {
        height: 0.0,
        density: 0.0,
        distance: 0.0,
    }))
}

/// A clipmap that only grows `grass`, with no land of its own.
pub(super) fn grass_only(grass: Grass) -> ProcTerrain {
    ProcTerrain::gpu_clipmap(
        crate::terrain::TerrainRules::default(),
        crate::proc_terrain::ClipmapConfig {
            rings: 1,
            resolution: 8,
            cell_size: 1.0,
        },
    )
    .with_layers(None)
    .with_grass(Some(grass))
}

/// The view, the light and the wind of this frame for a clipmap.
pub(super) fn light_clipmap(
    clip: &mut ClipmapRenderer,
    queue: &wgpu::Queue,
    view_proj: glam::Mat4,
    vw: &View,
    proc: &ProcTerrain,
    map: Option<GrassMap>,
) {
    let torch = vw.torch();
    // Set down somewhere, the land has its own round place in the map.
    let round = match map.and_then(|m| m.pose) {
        Some(_) => map.and_then(|m| m.round),
        None => vw.round(),
    };
    clip.prepare(
        queue,
        view_proj,
        vw.light().direction.normalize_or_zero(),
        vw.light().ambient,
        vw.light().color,
        vw.camera().eye(),
        torch.map(|t| t.color.to_vec3()).unwrap_or_default(),
        torch.map_or(0.0, |t| t.radius_m.max(0.0)),
        torch.map_or(2.0, |t| t.curve.max(0.05)),
        SkyLight::from_view(vw),
        f32::from(u8::from(vw.ambient_occlusion().is_some())),
        vw.snow_cover(),
        crate::land_curve::LandCurve::raw(vw.land_curve()),
        crate::round::Round::raw(round),
        proc,
        GrassFrame {
            scale: vw.grass_scale(),
            time: vw.time(),
            wind: vw.wind(),
            // Its lines are in the world's own metres.
            trodden: if map.is_some_and(|m| m.pose.is_some()) {
                Default::default()
            } else {
                vw.trodden()
            },
            map,
        },
    );
}

impl Renderer {
    /// Bring paint and grass of every land set down up to date, and take in
    /// or forget those that came or went.
    pub(super) fn sync_lands(&mut self, world: &World, vw: &View) {
        let placed = world.placed_lands();
        if placed.is_empty() && self.lands.is_empty() {
            return;
        }
        let mut lands = std::mem::take(&mut self.lands);
        lands.retain(|l| l.of(world).is_some());
        for land in placed {
            if !lands.iter().any(|l| l.id == land.id) {
                lands.push(LandGpu {
                    id: land.id,
                    pose: land.pose,
                    voxel: self.voxel.sibling(&self.device, land.pose),
                    paint: GroundPaintGpu::new(
                        &self.device,
                        &self.queue,
                        &self.pipelines.ground_paint_layout,
                    ),
                    grass: None,
                });
            }
        }
        for i in 0..lands.len() {
            let (before, rest) = lands.split_at_mut(i);
            let land = &mut rest[0];
            if let Some(placed) = land.of(world) {
                land.pose = placed.pose;
                land.voxel.stand(&self.queue, placed.pose);
                let layers = (placed.ground.voxel_terrain.as_ref()).and_then(|t| t.ground_layers());
                let mut others =
                    std::iter::once(&self.ground_paint).chain(before.iter().map(|l| &l.paint));
                others.any(|o| land.paint.share_layers(o, layers));
                self.sync_land_paint(land, &placed.ground, world, vw);
                self.sync_land_grass(land, placed, vw);
            }
        }
        self.lands = lands;
    }

    fn sync_land_paint(&self, land: &mut LandGpu, ground: &LandGround, world: &World, vw: &View) {
        let terrain = ground.voxel_terrain.as_ref();
        land.paint.place = Some((land.pose, ground.round));
        land.paint.sync(
            &self.device,
            &self.queue,
            &self.pipelines.ground_paint_layout,
            None,
            terrain.and_then(|t| t.ground_layers()),
            &ground.ground_paint,
            sward(
                terrain,
                ground.ground_map.as_ref(),
                ground.ground_map_far.as_ref(),
                vw,
            ),
            world,
            vw,
        );
    }

    fn sync_land_grass(&mut self, land: &mut LandGpu, placed: &PlacedLand, vw: &View) {
        let ground = &placed.ground;
        let eye = land.pose.to_local(vw.camera().eye());
        let grown = (ground.voxel_terrain.as_ref())
            .zip(ground.ground_map.as_ref())
            .and_then(|(t, map)| Some((t, map, grass_of(t, false)?)))
            .filter(|(.., g)| {
                eye.distance(placed.reach.0) < placed.reach.1 + g.distance
                    && vw.living_in() == SpaceId::DEFAULT
            });
        let Some((terrain, map, grass)) = grown else {
            land.grass = None;
            return;
        };
        let proc = grass_only(grass);
        let clip = land.grass.get_or_insert_with(|| {
            let pipes = self.clipmap_pipes();
            ClipmapRenderer::new(&self.device, &self.queue, pipes, proc.config.clone()).grass_only()
        });
        clip.ensure_layers(&self.device, &self.queue, None);
        clip.ensure_ground_map(&self.device, &self.queue, map);
        clip.ensure_ground_bind(&self.device, &land.paint);
        let dry = terrain.dry_ground().to_vec4();
        let map = GrassMap {
            origin: [map.origin.x, map.origin.y],
            cell: map.cell,
            n: map.n,
            dry: [dry.x, dry.y, dry.z],
            flowers: terrain.flowers(),
            stones: terrain.ground_layers().is_some_and(|l| l.has_stones()),
            wide: None,
            round: ground.round,
            pose: Some(land.pose),
        };
        light_clipmap(clip, &self.queue, self.grass_view(vw), vw, &proc, Some(map));
    }

    /// The view the grass is drawn in, as the frame is jittered.
    pub(super) fn grass_view(&self, vw: &View) -> glam::Mat4 {
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        taa::jittered(vw.camera().view_projection(aspect), self.taa_jitter)
    }

    pub(super) fn clipmap_pipes(&mut self) -> Arc<clipmap::ClipmapPipelines> {
        match self.clipmap_pipelines.get() {
            Some(pipes) => pipes.clone(),
            None => Arc::new(clipmap::ClipmapPipelines::new(
                &self.device,
                HDR_FORMAT,
                &self.shadow.resource_layout,
            )),
        }
    }

    /// Whether any land has ground to draw.
    pub(super) fn land_is_drawn(&self) -> bool {
        self.voxel.is_drawing() || self.lands.iter().any(|l| l.voxel.is_drawing())
    }

    /// [`Self::land_epoch`], and whenever a land is drawn somewhere else:
    /// for the shadows, which must go along at once.
    pub(super) fn land_shadow_epoch(&self) -> u64 {
        let moved: u64 = self.lands.iter().map(|l| l.voxel.moves()).sum();
        self.land_epoch()
            .wrapping_add(moved.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Changes whenever the ground drawn of any land does.
    pub(super) fn land_epoch(&self) -> u64 {
        self.lands.iter().fold(self.voxel.epoch(), |all, l| {
            all.wrapping_mul(0x0000_0100_0000_01B3)
                .wrapping_add(l.voxel.epoch() ^ (u64::from(l.id.0) << 32))
        })
    }

    /// The ground whose bounds pass `test` (see `VoxelTerrainGpu::visible`).
    pub(super) fn land_draws(&self, test: impl Fn(Bounds, Option<&Relief>) -> bool) -> LandDraws {
        LandDraws {
            own: self.voxel.visible(&test),
            placed: self.lands.iter().map(|l| l.voxel.visible(&test)).collect(),
        }
    }

    /// What the main view sees of the lands, for its prepass and its picture.
    pub(super) fn find_main_lands(&mut self, here: bool) {
        let mut draws = std::mem::take(&mut self.main_land_draws);
        draws.own.clear();
        draws.placed.clear();
        if here && self.voxel.is_drawing() {
            self.voxel.visible_in_into(&self.frustum, &mut draws.own);
        }
        if here {
            let seen = self.lands.iter().map(|l| l.voxel.visible_in(&self.frustum));
            draws.placed.extend(seen);
        }
        self.main_land_draws = draws;
    }

    /// Draw `draws` with the pipeline that is set, with each land's paint
    /// where `painted`.
    pub(super) fn draw_lands(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        draws: &LandDraws,
        painted: bool,
    ) {
        if !draws.own.is_empty() {
            if painted {
                pass.set_bind_group(2, self.ground_paint.bind(), &[]);
            }
            self.voxel.draw(pass, &draws.own);
        }
        for (land, seen) in self.lands.iter().zip(&draws.placed) {
            if seen.is_empty() {
                continue;
            }
            if painted {
                pass.set_bind_group(2, land.paint.bind(), &[]);
            }
            land.voxel.draw(pass, seen);
        }
    }

    /// The blades of every land set down, in the main view.
    pub(super) fn draw_land_grass(&self, pass: &mut wgpu::RenderPass<'_>, uniform_slot: usize) {
        let mut any = false;
        for clip in self.lands.iter().filter_map(|l| l.grass.as_ref()) {
            clip.draw_grass(pass, self.shadow.resource_bind());
            any = true;
        }
        if any {
            pass.set_bind_group(0, self.pipelines.scene_bind_group(uniform_slot), &[]);
        }
    }
}
