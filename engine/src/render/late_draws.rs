//! Draws outside GpuScene whose depth can wait for the current pyramid.
//! One upload, one dispatch. Only the main view consumes the results.
use super::{gpu_kit as kit, occlusion, EntityId};
use crate::fast_map::HashMap;
use glam::Vec3;
use std::ops::Range;

// The first five words are DrawIndexedIndirect. Row zero is a DrawIndirect
// for the full-screen water resolve, enabled by any surviving water sheet.
pub(super) const STRIDE: u64 = 64;
const SOURCE: &str = r#"
struct Row {
    indices: u32,
    instances: atomic<u32>,
    first: u32,
    base: i32,
    instance: u32,
    water: u32,
    parts: u32,
    pad: u32,
    lo: vec4<f32>,
    hi: vec4<f32>,
}
@group(0) @binding(0) var<uniform> occ: Params;
@group(0) @binding(1) var pyramid: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> rows: array<Row>;

@compute @workgroup_size(64)
fn test(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + 1u;
    if i > rows[0].instance { return; }
    if rows[i].parts == 0u { return; }
    if may_show(rows[i].lo.xyz, rows[i].hi.xyz) {
        for (var j = 0u; j < rows[i].parts; j++) {
            atomicStore(&rows[i+j].instances, 1u);
        }
        if rows[i].water != 0u { atomicStore(&rows[0].instances, 1u); }
    }
}
"#;

struct Table {
    buffer: wgpu::Buffer,
    params: wgpu::Buffer,
    pyramid: wgpu::TextureView,
    bind: wgpu::BindGroup,
}

#[derive(Default)]
pub(super) struct LateDraws {
    rows: Vec<[u32; 16]>,
    pipeline: Option<wgpu::ComputePipeline>,
    table: Option<Table>,
    pub skins: HashMap<EntityId, usize>,
    water: Option<usize>,
}

impl LateDraws {
    pub fn reset(&mut self) {
        self.rows.clear();
        self.skins.clear();
        self.water = None;
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn add(&mut self, lo: Vec3, hi: Vec3, indices: Range<u32>, water: bool) {
        if water {
            self.water.get_or_insert(self.rows.len());
        }
        let mut row = [0; 16];
        row[0] = indices.end - indices.start;
        row[2] = indices.start;
        row[5] = u32::from(water);
        row[6] = 1;
        row[8..11].copy_from_slice(&lo.to_array().map(f32::to_bits));
        row[12..15].copy_from_slice(&hi.to_array().map(f32::to_bits));
        self.rows.push(row);
    }

    /// One pyramid walk per pose, still one indexed command per material.
    pub fn group_skin(&mut self, start: usize) {
        let parts = &mut self.rows[start..];
        let count = parts.len();
        if let Some((first, rest)) = parts.split_first_mut() {
            first[6] = count as u32;
            for part in rest {
                part[6] = 0;
            }
        }
    }

    pub fn skin(&self, id: EntityId, part: usize) -> Option<(&wgpu::Buffer, u64)> {
        let start = *self.skins.get(&id)?;
        Some((
            &self.table.as_ref()?.buffer,
            (start + part + 1) as u64 * STRIDE,
        ))
    }

    pub fn draw_skin(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        id: EntityId,
        part: usize,
        range: Range<u32>,
    ) {
        if let Some((buf, offset)) = self.skin(id, part) {
            pass.draw_indexed_indirect(buf, offset);
        } else {
            pass.draw_indexed(range, 0, 0..1);
        }
    }

    /// Reserve a disabled candidate when only native water is in view.
    /// Its compute pass can set the same resolve bit as individual sheets.
    pub fn native_water(&mut self) {
        if self.water.is_none() {
            self.add(Vec3::ZERO, Vec3::ZERO, 0..0, true);
            self.rows.last_mut().unwrap()[6] = 0;
        }
    }

    pub fn water_resources(&self) -> Option<(&wgpu::Buffer, &wgpu::TextureView, &wgpu::Buffer)> {
        self.water?;
        let t = self.table.as_ref()?;
        Some((&t.params, &t.pyramid, &t.buffer))
    }

    pub fn water(&self) -> Option<(&wgpu::Buffer, u64)> {
        Some((
            &self.table.as_ref()?.buffer,
            (self.water? + 1) as u64 * STRIDE,
        ))
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (params, pyramid): (&wgpu::Buffer, &wgpu::TextureView),
    ) {
        if self.rows.is_empty() {
            return;
        }
        let size = (self.rows.len() as u64 + 1) * STRIDE;
        let limits = device.limits();
        if size.next_power_of_two() > u64::from(limits.max_storage_buffer_binding_size)
            || self.rows.len().div_ceil(64) > limits.max_compute_workgroups_per_dimension as usize
        {
            // Fall back to the original direct draws for oversized scenes.
            self.reset();
            return;
        }
        let pipeline = self
            .pipeline
            .get_or_insert_with(|| pipeline(device, SOURCE, &[false]));
        if !kit::made_compute(pipeline) {
            // The direct draws until it is there.
            self.reset();
            return;
        }
        if self
            .table
            .as_ref()
            .is_none_or(|t| t.buffer.size() < size || t.params != *params || t.pyramid != *pyramid)
        {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("late-draw-args"),
                size: size.next_power_of_two(),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("late-draw-bind"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(pyramid),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffer.as_entire_binding(),
                    },
                ],
            });
            self.table = Some(Table {
                buffer,
                params: params.clone(),
                pyramid: pyramid.clone(),
                bind,
            });
        }
        let table = self.table.as_ref().unwrap();
        let count = self.rows.len() as u32;
        // The fifth word is outside the four-word non-indexed draw.
        queue.write_buffer(
            &table.buffer,
            0,
            bytemuck::cast_slice(&[3u32, 0, 0, 0, count]),
        );
        queue.write_buffer(&table.buffer, STRIDE, bytemuck::cast_slice(&self.rows));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("late-draw-test"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &table.bind, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
}

/// The test of `shader`. Made when the first draw asks for it, so ask
/// [`kit::made_compute`] before it is used.
pub(super) fn pipeline(
    device: &wgpu::Device,
    shader: &str,
    read_only: &[bool],
) -> wgpu::ComputePipeline {
    let stage = wgpu::ShaderStages::COMPUTE;
    let label = Some("late-draw-test");
    let mut entries = vec![
        kit::uniform(0, stage),
        kit::texture_of(
            1,
            stage,
            wgpu::TextureSampleType::Float { filterable: false },
            wgpu::TextureViewDimension::D2,
        ),
    ];
    entries.extend(
        read_only
            .iter()
            .enumerate()
            .map(|(i, &read)| kit::storage(i as u32 + 2, stage, read)),
    );
    let bind = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label,
        entries: &entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label,
        bind_group_layouts: &[&bind],
        push_constant_ranges: &[],
    });
    let source = format!("{}{shader}", occlusion::BOX_TEST_WGSL);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    kit::beside(device, || {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("test"),
            compilation_options: Default::default(),
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        })
    })
}

#[test]
fn bound_rows_and_water_gate_are_reset_on_a_cut() {
    crate::render::assert_valid_wgsl(&format!("{}{SOURCE}", occlusion::BOX_TEST_WGSL));
    let mut draws = LateDraws::default();
    draws.add(-Vec3::ONE, Vec3::ONE, 7..16, false);
    draws.add(Vec3::ZERO, Vec3::ONE, 0..24, true);
    assert_eq!(&draws.rows[0][..6], &[9, 0, 7, 0, 0, 0]);
    assert_eq!(draws.water, Some(1));
    assert_eq!(draws.rows[1][5], 1);
    draws.reset();
    for _ in 0..4 {
        draws.add(Vec3::ZERO, Vec3::ONE, 7..16, false);
    }
    draws.group_skin(0);
    draws.add(Vec3::ZERO, Vec3::ONE, 0..24, true);
    assert_eq!(
        draws.rows.iter().map(|r| r[6]).collect::<Vec<_>>(),
        [4, 0, 0, 0, 1]
    );
    draws.reset();
    assert!(draws.rows.is_empty() && draws.water.is_none());
}
