//! The stored ground: the paint of the streamed ground round the camera,
//! worked out once and kept on the card.
//!
//! Painting the ground is the dearest shading in a streamed world: noise,
//! paint maps, up to eight texture sets in three lattice cells each, joints
//! and crops, for every pixel of every frame, though the ground does not
//! change. Here the finished paint (colour with occlusion, roughness, bumps)
//! is kept in [`RINGS`] square rings round the camera, each twice as wide
//! and half as sharp as the one inside it, and `fs_voxel` reads it with two
//! fetches. What a store seen from above cannot hold stays worked out in the
//! frame: steep faces, dug ground, caves, snow, glowing cracks, ground past
//! the rings, and any tile that is not painted yet.
//!
//! A ring is 16 x 16 tiles and repeats over the world, so a place always
//! falls on the same texels and only the tiles that come into reach are
//! painted as the camera moves, [`BATCH`] a frame, the nearest first. They
//! are painted by the ground's own shader code (`fs_store` in `pipeline`),
//! every size level at its own scale, compressed by a compute pass (BC7
//! and BC5) and copied in; see `World::set_ground_store`.

use super::gpu_kit as kit;
use super::texcomp::{self, Bc7Encoder, BlockLevel};
use crate::memory_budget::{MemoryBudget, Pressure};
use crate::view::View;
use glam::{IVec2, Vec2, Vec3Swizzles};

/// Rings, and how many of them (the inner ones) keep bumps.
pub(crate) const RINGS: usize = 6;
const BUMPY: usize = 4;
/// Tiles across a ring, texels across a tile, size levels: the last one
/// leaves a tile one 4x4 block.
const ACROSS: i32 = 16;
const TILE: u32 = 256;
const LEVELS: u32 = 7;
const SIDE: u32 = TILE * ACROSS as u32;
/// Texels of the small map across a tile, and across a ring.
const AUX_TILE: u32 = 32;
const AUX_SIDE: u32 = AUX_TILE * ACROSS as u32;
/// Metres across the innermost ring (3.9 mm a texel).
const EXTENT: f32 = 16.0;
/// How far from the camera a ring is used, as a share of its width. Its
/// tiles reach half a tile farther at least, so they are made in time.
const REACH: f32 = 0.45;
/// Tiles painted a frame.
const BATCH: usize = 8;
/// What a tile gains a frame as it comes in (of 255).
const FADE_STEP: u8 = 43;
/// Frames without the store after it was given up for memory, before it is
/// tried again.
const REST: u32 = 600;

/// The rings' numbers for the ground's shader.
pub(crate) fn numbers_wgsl() -> String {
    format!(
        "const GS_RINGS = {RINGS};\nconst GS_BUMPY = {BUMPY};\nconst GS_EXTENT = {EXTENT:?};\nconst GS_REACH = {REACH:?};\n"
    )
}

/// Video memory the store takes.
pub(crate) fn bytes() -> u64 {
    let map = texcomp::map_bytes(SIDE, SIDE, LEVELS, true);
    let atlas = texcomp::map_bytes(TILE * BATCH as u32, TILE, LEVELS, false);
    map * (RINGS + BUMPY) as u64 + u64::from(AUX_SIDE * AUX_SIDE * 4) * RINGS as u64 + atlas * 2
}

/// One tile of a ring: the place of the world it is for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tile {
    at: IVec2,
    /// Holds the paint of `at`.
    painted: bool,
    /// Painted from the near paint map all over.
    fine: bool,
    /// Holds paint worth showing, but better can be made.
    stale: bool,
    /// How far it has come in (0..255).
    shown: u8,
}

/// A tile to paint.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Job {
    ring: usize,
    at: IVec2,
}

impl Job {
    /// Its place in the ring's texture, in tiles.
    fn slot(&self) -> IVec2 {
        self.at.rem_euclid(IVec2::splat(ACROSS))
    }
}

/// Metres across a tile of a ring.
fn tile_m(ring: usize) -> f32 {
    EXTENT / ACROSS as f32 * (1 << ring) as f32
}

/// How far from the camera a ring is used (m, along x or z).
fn reach_m(ring: usize) -> f32 {
    EXTENT * REACH * (1 << ring) as f32
}

/// Which tile of the world each place in the rings holds.
struct Rings {
    tiles: Vec<Tile>,
}

impl Rings {
    fn new() -> Self {
        let none = Tile {
            at: IVec2::MAX,
            painted: false,
            fine: false,
            stale: false,
            shown: 0,
        };
        Self {
            tiles: vec![none; RINGS * (ACROSS * ACROSS) as usize],
        }
    }

    fn index(job: &Job) -> usize {
        let s = job.slot();
        job.ring * (ACROSS * ACROSS) as usize + (s.y * ACROSS + s.x) as usize
    }

    /// The paint has changed: nothing held is right.
    fn clear(&mut self) {
        for t in &mut self.tiles {
            t.painted = false;
            t.shown = 0;
        }
    }

    /// The same paint can be made better (textures came back, a paint map
    /// was made again): paint all of it anew, showing the old meanwhile.
    fn repaint(&mut self) {
        for t in &mut self.tiles {
            t.stale = true;
        }
    }

    /// Move the rings to the camera at `eye` (x, z) looking along `look`;
    /// `near` is the part of the world the near paint map covers. Returns up
    /// to `most` tiles to paint now, the most wanted first, and marks them
    /// painted.
    fn plan(&mut self, eye: Vec2, look: Vec2, near: Option<[Vec2; 2]>, most: usize) -> Vec<Job> {
        let mut wanted: Vec<(f32, Job, bool)> = Vec::new();
        for ring in 0..RINGS {
            let side = tile_m(ring);
            let first = (eye / side).round().as_ivec2() - ACROSS / 2;
            for z in 0..ACROSS {
                for x in 0..ACROSS {
                    let at = first + IVec2::new(x, z);
                    let job = Job { ring, at };
                    let tile = &mut self.tiles[Self::index(&job)];
                    if tile.at != at {
                        *tile = Tile {
                            at,
                            painted: false,
                            fine: false,
                            stale: false,
                            shown: 0,
                        };
                    }
                    let lo = at.as_vec2() * side;
                    let fine =
                        near.is_some_and(|[a, b]| lo.cmpge(a).all() && (lo + side).cmple(b).all());
                    if tile.painted && !tile.stale && (tile.fine || !fine) {
                        continue;
                    }
                    let to = lo + side * 0.5 - eye;
                    let mut order = to.length() / side + ring as f32;
                    if to.dot(look) < -side {
                        order += 8.0; // behind the camera
                    }
                    if tile.painted {
                        order += 32.0; // it shows something already
                    }
                    wanted.push((order, job, fine));
                }
            }
        }
        if wanted.len() > most {
            wanted.select_nth_unstable_by(most, |a, b| a.0.total_cmp(&b.0));
            wanted.truncate(most);
        }
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, job, fine) in &wanted {
            let tile = &mut self.tiles[Self::index(job)];
            tile.painted = true;
            tile.stale = false;
            tile.fine = *fine;
        }
        wanted.into_iter().map(|(_, job, _)| job).collect()
    }

    /// Let the painted tiles come in one frame further; the map of how far
    /// each has.
    fn fade(&mut self) -> Vec<u8> {
        for t in &mut self.tiles {
            t.shown = if t.painted {
                t.shown.saturating_add(FADE_STEP)
            } else {
                0
            };
        }
        self.tiles.iter().map(|t| t.shown).collect()
    }
}

/// What paints and compresses the tiles.
pub struct StorePipelines {
    paint: wgpu::RenderPipeline,
    aux: wgpu::RenderPipeline,
    color: Bc7Encoder,
    bumps: Bc7Encoder,
}

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const BUMP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Unorm;
const AUX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A tile as `vs_store` takes it.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TileRaw {
    /// Its corner x and z, its side, the distance it is painted for (m).
    tile: [f32; 4],
    /// Its place in the atlas, places in the atlas, the nearest and the
    /// farthest it is seen from (m).
    slot: [f32; 4],
}

impl TileRaw {
    fn new(job: &Job, place: usize) -> Self {
        let side = tile_m(job.ring);
        let reach = reach_m(job.ring);
        // Where the ring inside it has begun to go over into this one.
        let from = if job.ring == 0 { 0.0 } else { reach * 0.43 };
        Self {
            tile: [
                job.at.x as f32 * side,
                job.at.y as f32 * side,
                side,
                reach * 0.75,
            ],
            slot: [place as f32, BATCH as f32, from, reach],
        }
    }
}

impl StorePipelines {
    pub(crate) fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
    ) -> Self {
        let make = |entry: &str, formats: &[wgpu::TextureFormat]| {
            let targets: Vec<_> = formats.iter().map(|&f| Some(f.into())).collect();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_store"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: size_of::<TileRaw>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(entry),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };
        Self {
            paint: make("fs_store", &[COLOR_FORMAT, BUMP_FORMAT]),
            aux: make("fs_store_aux", &[AUX_FORMAT]),
            color: Bc7Encoder::new(device),
            bumps: Bc7Encoder::bc5(device),
        }
    }
}

/// The store's four maps as the ground's bind group takes them.
struct Maps {
    textures: [wgpu::Texture; 4],
    views: [wgpu::TextureView; 4],
}

impl Maps {
    /// Colour, bumps, the small map, the tiles; one texel each when `full`
    /// is off.
    fn new(device: &wgpu::Device, full: bool) -> Self {
        let make = |label, format, side: u32, layers: usize, levels| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: if full { side } else { 1 },
                    height: if full { side } else { 1 },
                    depth_or_array_layers: if full { layers as u32 } else { 1 },
                },
                mip_level_count: if full { levels } else { 1 },
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if full {
                    format
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                },
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        use wgpu::TextureFormat as F;
        let textures = [
            make(
                "ground-store-color",
                F::Bc7RgbaUnormSrgb,
                SIDE,
                RINGS,
                LEVELS,
            ),
            make("ground-store-bumps", F::Bc5RgUnorm, SIDE, BUMPY, LEVELS),
            make("ground-store-aux", AUX_FORMAT, AUX_SIDE, RINGS, 1),
            make(
                "ground-store-tiles",
                F::R8Unorm,
                ACROSS.unsigned_abs(),
                RINGS,
                1,
            ),
        ];
        let views = textures.each_ref().map(|t| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        });
        Self { textures, views }
    }
}

/// One size level of the atlas the tiles are painted in.
struct AtlasLevel {
    color: wgpu::TextureView,
    bumps: wgpu::TextureView,
    to: BlockLevel,
    encode_color: wgpu::BindGroup,
    encode_bumps: wgpu::BindGroup,
}

/// The store itself, while it is on the card.
struct Store {
    maps: Maps,
    levels: Vec<AtlasLevel>,
    aux: wgpu::Texture,
    aux_view: wgpu::TextureView,
    blocks: [wgpu::Buffer; 2],
    instances: wgpu::Buffer,
    rings: Rings,
    /// The tiles' map as uploaded.
    shown: Vec<u8>,
}

impl Store {
    fn new(device: &wgpu::Device, pipelines: &StorePipelines) -> Self {
        let atlas = |label, format: wgpu::TextureFormat, w, h, levels| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[format.remove_srgb_suffix()],
            })
        };
        let width = TILE * BATCH as u32;
        let color = atlas(
            "ground-store-paint-color",
            COLOR_FORMAT,
            width,
            TILE,
            LEVELS,
        );
        let bumps = atlas("ground-store-paint-bumps", BUMP_FORMAT, width, TILE, LEVELS);
        let aux = atlas(
            "ground-store-paint-aux",
            AUX_FORMAT,
            AUX_TILE * BATCH as u32,
            AUX_TILE,
            1,
        );
        let mut first_block = 0;
        let sizes: Vec<BlockLevel> = (0..LEVELS)
            .map(|l| {
                let to = BlockLevel {
                    width: width >> l,
                    height: TILE >> l,
                    first_block,
                };
                first_block += to.len();
                to
            })
            .collect();
        let blocks = ["ground-store-blocks-color", "ground-store-blocks-bumps"].map(|label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(first_block) * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        let level_view = |t: &wgpu::Texture, level: usize, raw: bool| {
            t.create_view(&wgpu::TextureViewDescriptor {
                format: raw.then(|| t.format().remove_srgb_suffix()),
                base_mip_level: level as u32,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let levels = sizes
            .into_iter()
            .enumerate()
            .map(|(l, to)| AtlasLevel {
                color: level_view(&color, l, false),
                bumps: level_view(&bumps, l, false),
                to,
                encode_color: pipelines.color.bind(
                    device,
                    &level_view(&color, l, true),
                    &blocks[0],
                    to,
                ),
                encode_bumps: pipelines.bumps.bind(
                    device,
                    &level_view(&bumps, l, true),
                    &blocks[1],
                    to,
                ),
            })
            .collect();
        Self {
            maps: Maps::new(device, true),
            levels,
            aux_view: aux.create_view(&Default::default()),
            aux,
            blocks,
            instances: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ground-store-instances"),
                size: (BATCH * size_of::<TileRaw>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            rings: Rings::new(),
            shown: Vec::new(),
        }
    }

    /// Paint `jobs` in the atlas, compress them and copy them to their
    /// places.
    fn paint(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &StorePipelines,
        binds: [&wgpu::BindGroup; 3],
        jobs: &[Job],
    ) {
        let raw: Vec<TileRaw> = jobs
            .iter()
            .enumerate()
            .map(|(i, j)| TileRaw::new(j, i))
            .collect();
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&raw));
        let count = jobs.len() as u32;
        let mut draw = |pipeline: &wgpu::RenderPipeline, targets: &[&wgpu::TextureView]| {
            let attachments: Vec<_> = targets
                .iter()
                .map(|view| {
                    Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })
                })
                .collect();
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ground-store-paint"),
                color_attachments: &attachments,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            for (i, bind) in binds.iter().enumerate() {
                pass.set_bind_group(i as u32, *bind, &[]);
            }
            pass.set_vertex_buffer(0, self.instances.slice(..));
            pass.draw(0..6, 0..count);
        };
        for level in &self.levels {
            draw(&pipelines.paint, &[&level.color, &level.bumps]);
        }
        draw(&pipelines.aux, &[&self.aux_view]);

        let bumpy = jobs.iter().any(|j| j.ring < BUMPY);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ground-store-compress"),
            timestamp_writes: None,
        });
        for (l, level) in self.levels.iter().enumerate() {
            let tile = (TILE >> l) / 4;
            let columns = tile * count;
            pipelines
                .color
                .encode(&mut pass, &level.encode_color, columns, tile);
            if bumpy {
                pipelines
                    .bumps
                    .encode(&mut pass, &level.encode_bumps, columns, tile);
            }
        }
        drop(pass);

        for (i, job) in jobs.iter().enumerate() {
            let slot = job.slot().as_uvec2();
            let at = |tile: u32| wgpu::Origin3d {
                x: slot.x * tile,
                y: slot.y * tile,
                z: job.ring as u32,
            };
            let square = |side: u32| wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            };
            for (l, level) in self.levels.iter().enumerate() {
                let side = TILE >> l;
                let first = level.to.first_block + i as u32 * side / 4;
                for (map, blocks) in self.blocks.iter().enumerate() {
                    if map == 1 && job.ring >= BUMPY {
                        continue;
                    }
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: blocks,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: u64::from(first) * 16,
                                bytes_per_row: Some(level.to.row_blocks() * 16),
                                rows_per_image: None,
                            },
                        },
                        wgpu::TexelCopyTextureInfo {
                            mip_level: l as u32,
                            origin: at(side),
                            ..self.maps.textures[map].as_image_copy()
                        },
                        square(side),
                    );
                }
            }
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d {
                        x: i as u32 * AUX_TILE,
                        y: 0,
                        z: 0,
                    },
                    ..self.aux.as_image_copy()
                },
                wgpu::TexelCopyTextureInfo {
                    origin: at(AUX_TILE),
                    ..self.maps.textures[2].as_image_copy()
                },
                square(AUX_TILE),
            );
        }
    }

    /// Upload how far the tiles have come in, when that changed.
    fn show(&mut self, queue: &wgpu::Queue) {
        let shown = self.rings.fade();
        if shown == self.shown {
            return;
        }
        let across = ACROSS.unsigned_abs();
        queue.write_texture(
            self.maps.textures[3].as_image_copy(),
            &shown,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(across),
                rows_per_image: Some(across),
            },
            wgpu::Extent3d {
                width: across,
                height: across,
                depth_or_array_layers: RINGS as u32,
            },
        );
        self.shown = shown;
    }
}

/// A paint map: which one, and where it lies (the bits of its origin x and
/// z and of the metres between its cells, and its cells across).
pub(crate) type MapKey = (usize, [u32; 4]);

/// What the store was painted from, to know when it no longer holds.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(crate) struct Source {
    /// The texture sets and their laying (`GroundLayers::rev`), 0 for none.
    pub layers: u64,
    /// Goes up when the sets' textures are made anew at another size.
    pub textures: u64,
    /// The near and the far paint map: which, and where they lie.
    pub maps: [MapKey; 2],
    /// The part of the world the near map covers, without its soft edge.
    pub near: Option<[Vec2; 2]>,
    /// The seed of the ground's noise.
    pub seed: f32,
}

impl Source {
    /// Whether what `was` painted, right as it is, is worth painting anew:
    /// the textures came at another size, the game painted a map again in
    /// the same place, or a finer map took the place of a coarse one (after
    /// a step through a doorway the far view's map serves until the fine
    /// one is made). A map that only moved along with the camera is not.
    fn paints_better_than(&self, was: &Source) -> bool {
        const CELL: usize = 2;
        let better = |(old, new): (&MapKey, &MapKey)| {
            let again = old.0 != new.0 && old.1 == new.1;
            again || f32::from_bits(new.1[CELL]) < f32::from_bits(old.1[CELL])
        };
        self.textures != was.textures || was.maps.iter().zip(&self.maps).any(better)
    }
}

/// The stored ground of one renderer: on the card or, where it is switched
/// off or there is no room, small stand-ins the shader skips.
pub(crate) struct GroundStore {
    none: Maps,
    uniform: wgpu::Buffer,
    /// What `uniform` holds.
    at: [f32; 4],
    store: Option<Store>,
    source: Source,
    /// Syncs left before a store given up for memory is tried again.
    rest: u32,
}

impl GroundStore {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            none: Maps::new(device, false),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ground-store-uniform"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            at: [0.0; 4],
            store: None,
            source: Source::default(),
            rest: 0,
        }
    }

    /// The layout's entries from `binding` on: four maps and the numbers.
    pub(crate) fn layout_entries(binding: u32) -> [wgpu::BindGroupLayoutEntry; 5] {
        let stage = wgpu::ShaderStages::FRAGMENT;
        std::array::from_fn(|i| {
            let binding = binding + i as u32;
            if i == 4 {
                kit::uniform(binding, stage)
            } else {
                kit::texture(binding, stage, wgpu::TextureViewDimension::D2Array)
            }
        })
    }

    pub(crate) fn bind_entries(&self, binding: u32) -> [wgpu::BindGroupEntry<'_>; 5] {
        let maps = self.store.as_ref().map_or(&self.none, |s| &s.maps);
        std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: binding + i as u32,
            resource: match maps.views.get(i) {
                Some(view) => wgpu::BindingResource::TextureView(view),
                None => self.uniform.as_entire_binding(),
            },
        })
    }

    /// Video memory held now.
    pub(crate) fn bytes(&self) -> u64 {
        self.store.as_ref().map_or(0, |_| bytes())
    }

    /// Take the store on or give it up, and see whether what it holds is
    /// still right. `source` is `None` while the ground is not painted.
    /// True when the maps are others: bind them anew.
    pub(crate) fn sync(
        &mut self,
        device: &wgpu::Device,
        pipelines: Option<&StorePipelines>,
        source: Option<Source>,
        budget: &MemoryBudget,
        vw: &View,
    ) -> bool {
        self.rest = self.rest.saturating_sub(1);
        let wanted = env_on().unwrap_or(vw.ground_store());
        let (Some(pipelines), Some(source), true) = (pipelines, source, wanted) else {
            return self.store.take().is_some();
        };
        if self.store.is_some() && budget.pressure >= Pressure::Tight {
            // The ground looks the same without it.
            self.rest = REST;
            self.store = None;
            return true;
        }
        let Some(store) = &mut self.store else {
            if self.rest > 0 || budget.forecast(bytes()) != Pressure::Normal {
                return false;
            }
            self.store = Some(Store::new(device, pipelines));
            self.source = source;
            return true;
        };
        let was = std::mem::replace(&mut self.source, source);
        if (was.layers, was.seed) != (source.layers, source.seed) {
            store.rings.clear();
        } else if source.paints_better_than(&was) {
            store.rings.repaint();
        }
        false
    }

    /// Follow the camera and paint what came into reach, in this frame's
    /// commands before anything draws the ground. `scene` and `material`
    /// are any groups 0 and 1 of the ground's pipelines, `ground` its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: Option<&StorePipelines>,
        binds: [&wgpu::BindGroup; 3],
        vw: &View,
    ) {
        let mut at = [0.0; 4];
        if let (Some(store), Some(pipelines)) = (&mut self.store, pipelines) {
            let camera = vw.scene_camera();
            let eye = camera.eye().xz();
            let look = (camera.target() - camera.eye()).xz().normalize_or_zero();
            let jobs = store.rings.plan(eye, look, self.source.near, BATCH);
            if !jobs.is_empty() {
                store.paint(queue, encoder, pipelines, binds, &jobs);
            }
            store.show(queue);
            at = [eye.x, eye.y, self.source.seed, 1.0];
        }
        if at != self.at {
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&at));
            self.at = at;
        }
    }
}

/// `ENGINE_GROUND_STORE=0|1`: overrides `World::set_ground_store`.
fn env_on() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::env::optional_flag("ENGINE_GROUND_STORE").unwrap_or_else(|e| panic!("{e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEAR: Option<[Vec2; 2]> = Some([Vec2::splat(-100.0), Vec2::splat(100.0)]);

    fn settle(rings: &mut Rings, eye: Vec2) -> usize {
        let mut painted = 0;
        loop {
            let jobs = rings.plan(eye, Vec2::X, NEAR, BATCH);
            if jobs.is_empty() {
                return painted;
            }
            painted += jobs.len();
        }
    }

    #[test]
    fn the_rings_paint_each_tile_once_and_only_what_comes_into_reach() {
        let all = RINGS * (ACROSS * ACROSS) as usize;
        let mut rings = Rings::new();
        // The nearest tiles of the finest ring come first.
        let first = rings.plan(Vec2::ZERO, Vec2::X, NEAR, BATCH);
        assert_eq!(first.len(), BATCH);
        assert!(first
            .iter()
            .all(|j| j.ring == 0 && j.at.abs().max_element() <= 2));
        assert_eq!(settle(&mut rings, Vec2::ZERO), all - BATCH);
        // Standing still costs nothing, nor does a step within a tile.
        assert_eq!(settle(&mut rings, Vec2::new(0.4, 0.0)), 0);
        // One tile of the finest ring to the east: one column of it.
        assert_eq!(settle(&mut rings, Vec2::new(0.9, 0.0)), ACROSS as usize);
        // Across the world everything is new.
        assert_eq!(settle(&mut rings, Vec2::splat(5000.0)), all);
    }

    #[test]
    fn a_ring_holds_every_tile_it_is_used_for() {
        let mut rings = Rings::new();
        for eye in [Vec2::new(0.49, -0.51), Vec2::new(-1234.5, 877.7)] {
            settle(&mut rings, eye);
            for ring in 0..RINGS {
                for corner in [Vec2::ONE, Vec2::NEG_ONE, Vec2::new(1.0, -1.0)] {
                    let p = eye + corner * reach_m(ring) * 0.999;
                    let at = (p / tile_m(ring)).floor().as_ivec2();
                    let tile = rings.tiles[Rings::index(&Job { ring, at })];
                    assert!(tile.at == at && tile.painted, "ring {ring} at {p}");
                }
            }
        }
    }

    #[test]
    fn tiles_past_the_near_map_are_painted_again_when_it_reaches_them() {
        let mut rings = Rings::new();
        let small = Some([Vec2::splat(-4.0), Vec2::splat(4.0)]);
        while !rings.plan(Vec2::ZERO, Vec2::X, small, 64).is_empty() {}
        assert!(rings.plan(Vec2::ZERO, Vec2::X, small, 64).is_empty());
        let again = rings.plan(Vec2::ZERO, Vec2::X, NEAR, 64);
        assert_eq!(again.len(), 64);
        // Shown all the while: only a new place starts from nothing.
        for _ in 0..6 {
            rings.fade();
        }
        assert!(again
            .iter()
            .all(|j| rings.tiles[Rings::index(j)].shown == 255));
        rings.clear();
        assert!(rings.fade().iter().all(|&s| s == 0));
    }

    #[test]
    fn a_finer_map_paints_anew_and_one_that_only_moved_does_not() {
        let map = |id, x: f32, cell: f32| (id, [x.to_bits(), 0, cell.to_bits(), 513]);
        let source = |near| Source {
            maps: [near, map(9, 0.0, 6.0)],
            ..Source::default()
        };
        let fine = source(map(1, 0.0, 0.5));
        assert!(!fine.paints_better_than(&fine));
        assert!(!source(map(2, 32.0, 0.5)).paints_better_than(&fine));
        assert!(source(map(2, 0.0, 0.5)).paints_better_than(&fine));
        // Through a doorway: the coarse map first, then the fine one.
        let coarse = source(map(3, 900.0, 1.0));
        assert!(!coarse.paints_better_than(&fine));
        assert!(source(map(4, 896.0, 0.5)).paints_better_than(&coarse));
    }

    #[test]
    fn the_store_takes_what_it_says() {
        assert_eq!(bytes() >> 20, 224);
    }
}
