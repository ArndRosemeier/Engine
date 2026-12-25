//! The surf's side of the water pass: the shore field as a texture, and the
//! patches of fine mesh that draw breaking waves near the eye.

use crate::render::frustum::Frustum;
use crate::water::surf::{sea_cells, PATCH_CELLS, PATCH_SAND, PATCH_SEA};
use crate::water::Water;
use glam::{Vec2, Vec3};
use wgpu::util::DeviceExt;

/// Vertices along a patch, less one: every patch uses the same lattice.
const LATTICE: u16 = 64;
/// Within this distance of the eye (m) a patch is drawn with every vertex of
/// the lattice, an eighth of a metre apart: the lumps of a breaking front are
/// no bigger than a head.
const CLOSE_M: f32 = 13.0;
/// With every other one within this, and with every fourth within the next.
/// The simulation's cells draw the sea beyond.
const NEAR_M: f32 = 26.0;
const MID_M: f32 = 75.0;
/// How far off the sheet that runs up the sand is drawn (m).
const SAND_M: f32 = 260.0;
/// Splashes a patch holds ready near the eye and farther off, as in the shader.
const SPRAY_NEAR: u32 = 640;
const SPRAY_MID: u32 = 96;
/// In the table of steps: the simulation's cells draw the sea there.
const BY_CELLS: u32 = 8;

/// How many patches of each kind to draw, in the order of the list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    close: u32,
    near: u32,
    mid: u32,
    sand: u32,
}

impl Counts {
    pub fn any(&self) -> bool {
        self.sea() + self.sand > 0
    }

    fn sea(&self) -> u32 {
        self.close + self.near + self.mid
    }
}

pub struct SurfGpu {
    indices: wgpu::Buffer,
    /// Index ranges for lattice steps 1, 2, 4 and 8.
    ranges: [std::ops::Range<u32>; 4],
    /// One texel that says "no shore" while there is no field.
    none: wgpu::TextureView,
    field: Option<wgpu::TextureView>,
    /// The field on the card (0: none).
    rev: u64,
    step: f32,
    /// Per patch how finely it is drawn, then the patches to draw.
    table: Vec<u32>,
    patches: usize,
    columns: usize,
    counts: Counts,
}

impl SurfGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let mut indices: Vec<u16> = Vec::new();
        let ranges = [1u16, 2, 4, 8].map(|step| {
            let from = indices.len() as u32;
            for z in (0..LATTICE).step_by(step as usize) {
                for x in (0..LATTICE).step_by(step as usize) {
                    let at = |x: u16, z: u16| z * (LATTICE + 1) + x;
                    let (a, b) = (at(x, z), at(x + step, z));
                    let (c, d) = (at(x, z + step), at(x + step, z + step));
                    indices.extend([a, d, b, a, c, d]);
                }
            }
            from..indices.len() as u32
        });
        let none = field_texture(device, 1, 1).create_view(&Default::default());
        Self {
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("water-surf-indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            ranges,
            none,
            field: None,
            rev: 0,
            step: 1.0,
            table: Vec::new(),
            patches: 0,
            columns: 0,
            counts: Counts::default(),
        }
    }

    pub fn rev(&self) -> u64 {
        self.rev
    }

    /// Size of the field's cells (m).
    pub fn step(&self) -> f32 {
        self.step
    }

    pub fn field(&self) -> &wgpu::TextureView {
        self.field.as_ref().unwrap_or(&self.none)
    }

    /// Words the surf's tables take behind the edge cells: the cell of every
    /// column, the step of every patch, and a list that can name each patch
    /// twice (as sea and as sand).
    pub fn words(&self) -> usize {
        self.columns + 3 * self.patches
    }

    /// Bring the field and the list of patches in step with the water.
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        water: &Water,
        eye: Vec3,
        frustum: &Frustum,
    ) {
        let (Some(field), Some(sea)) = (water.surf.as_ref(), water.sea()) else {
            self.rev = 0;
            self.field = None;
            self.counts = Counts::default();
            self.table.clear();
            (self.columns, self.patches) = (0, 0);
            return;
        };
        if self.rev != field.rev {
            let texture = field_texture(device, field.nx, field.nz);
            queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&field.nodes),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(field.nx * 16),
                    rows_per_image: None,
                },
                texture.size(),
            );
            self.field = Some(texture.create_view(&Default::default()));
            self.rev = field.rev;
            self.step = field.step;
            self.columns = water.region().column_count();
            self.patches = field.patches.len();
        }
        // Which patches to draw, and how finely.
        let size = PATCH_CELLS as f32 * water.region().cell_size;
        let mut table = vec![BY_CELLS; self.patches];
        let (mut close, mut near) = (Vec::new(), Vec::new());
        let (mut mid, mut sand) = (Vec::new(), Vec::new());
        for (i, kind) in field.patches.iter().enumerate() {
            if *kind == 0 {
                continue;
            }
            let at = (i as u32 % field.patches_x, i as u32 / field.patches_x);
            let lo = field.origin + Vec2::new(at.0 as f32, at.1 as f32) * size;
            let away = Vec3::new(lo.x + 0.5 * size, sea.level, lo.y + 0.5 * size).distance(eye);
            if away > SAND_M {
                continue;
            }
            let seen = |below: f32, above: f32| {
                frustum.intersects_aabb(
                    Vec3::new(lo.x - 1.5, sea.level - below, lo.y - 1.5),
                    Vec3::new(lo.x + size + 1.5, sea.level + above, lo.y + size + 1.5),
                )
            };
            if kind & PATCH_SEA != 0 && away < MID_M {
                let (step, list) = if away < CLOSE_M {
                    (1, &mut close)
                } else if away < NEAR_M {
                    (2, &mut near)
                } else {
                    (4, &mut mid)
                };
                table[i] = step;
                if seen(2.0, 3.0) {
                    list.push(i as u32);
                }
            }
            if kind & PATCH_SAND != 0 && seen(2.0, 2.5) {
                sand.push(i as u32);
            }
        }
        self.counts = Counts {
            close: close.len() as u32,
            near: near.len() as u32,
            mid: mid.len() as u32,
            sand: sand.len() as u32,
        };
        table.append(&mut close);
        table.append(&mut near);
        table.append(&mut mid);
        table.append(&mut sand);
        self.table = table;
    }

    /// The cell of every column, behind the edge cells.
    pub fn upload_columns(&self, queue: &wgpu::Queue, edge: &wgpu::Buffer, water: &Water) {
        let (Some(sea), true) = (water.sea(), self.columns > 0) else {
            return;
        };
        let r = water.region();
        let offset = 8 * u64::from(r.cells_x + r.cells_z);
        queue.write_buffer(
            edge,
            offset,
            bytemuck::cast_slice(&sea_cells(water, sea.level)),
        );
    }

    /// The patches of this frame, behind the columns.
    pub fn upload_patches(
        &self,
        queue: &wgpu::Queue,
        edge: &wgpu::Buffer,
        perimeter: usize,
    ) -> Counts {
        if !self.table.is_empty() {
            let offset = 4 * (perimeter + self.columns) as u64;
            queue.write_buffer(edge, offset, bytemuck::cast_slice(&self.table));
        }
        self.counts
    }

    pub fn draw_sea(&self, pass: &mut wgpu::RenderPass<'_>, n: Counts) {
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        let mut from = 0;
        for (range, count) in self.ranges.iter().zip([n.close, n.near, n.mid]) {
            pass.draw_indexed(range.clone(), 0, from..from + count);
            from += count;
        }
    }

    /// Splashes over the patches of `draw_sea`: six points each, a second six
    /// for the patches farther off, as `vs_spray` counts them.
    pub fn draw_spray(&self, pass: &mut wgpu::RenderPass<'_>, n: Counts) {
        let near = n.close + n.near;
        pass.draw(0..6, 0..near * SPRAY_NEAR);
        pass.draw(6..12, near * SPRAY_MID..(near + n.mid) * SPRAY_MID);
    }

    pub fn draw_sand(&self, pass: &mut wgpu::RenderPass<'_>, n: Counts) {
        let first = n.sea();
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(self.ranges[3].clone(), 0, first..first + n.sand);
    }
}

fn field_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("water-shore-field"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
