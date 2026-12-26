//! Gate the resolve and native surfaces from current-frame depth. A whole
//! coastal region often surrounds the eye. Test the cells actually drawn
//! and sectors of the ocean instead. One survivor enables its entire draw.
use super::{Buffers, Plan, SEA_RINGS};
use crate::render::late_draws::{self, LateDraws};

const SOURCE: &str = r#"
struct Cmd {
    vertices: atomic<u32>,
    count: u32,
    start: u32,
    first: u32,
}
struct Native {
    water: Cmd,
    ground: Cmd,
    sea: Cmd,
    region: vec4<f32>,
    edge: vec4<f32>,
    waves: vec4<f32>,
}
@group(0) @binding(0) var<uniform> occ: Params;
@group(0) @binding(1) var pyramid: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> gate: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> args: Native;
@group(0) @binding(4) var<storage, read> cells: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> columns: array<u32>;
@group(0) @binding(6) var<storage, read> corners: array<u32>;
@group(0) @binding(7) var<storage, read> water: array<u32>;
@group(0) @binding(8) var<storage, read> ground: array<u32>;

fn cell_visible(cell: u32) -> bool {
    let col = columns[cell];
    let nx = u32(args.region.w);
    let p = args.region.xy + vec2<f32>(f32(col % nx), f32(col / nx))*args.region.z;
    // The four vertices interpolate wet levels and dry floor heights
    // of the touching cells (see vs_surface). Include the wet sand lift.
    var lo = 1e30;
    var hi = -1e30;
    for (var k = 0u; k < 16u; k++) {
        let n = corners[cell*16u+k];
        if n == 0xffffffffu { continue; }
        let c = cells[n];
        lo = min(lo, select(c.x, c.x - c.y, c.y >= 0.0 && c.y <= 0.004));
        hi = max(hi, c.x);
    }
    let q = p + vec2<f32>(args.region.z);
    return lo > hi || may_show(vec3<f32>(p.x,lo-0.1,p.y),vec3<f32>(q.x,hi+0.3,q.y));
}

// Ten bands of ten exponential rings. Eight sectors on each of four
// sides. A sector encloses its full trapezoid, including the corners.
fn sea_visible(i:u32) -> bool {
    let side = (i / 8u) % 4u;
    let r = f32(i / 32u)*10.0;
    let near = 3.0*(pow(1.07,r)-1.0)/0.07;
    let far = 3.0*(pow(1.07,r+10.0)-1.0)/0.07;
    let a = args.region.xy;
    let b = args.edge.xy;
    let t = f32(i % 8u)/8.0;
    let start = min(mix(a-near,b+near,t),mix(a-far,b+far,t));
    let end = max(mix(a-near,b+near,t+0.125),mix(a-far,b+far,t+0.125));
    var lo = vec2<f32>(start.x,a.y-far);
    var hi = vec2<f32>(end.x,a.y-near);
    if side == 1u { lo = vec2<f32>(b.x+near,start.y); hi = vec2<f32>(b.x+far,end.y); }
    if side == 2u { lo = vec2<f32>(start.x,b.y+near); hi = vec2<f32>(end.x,b.y+far); }
    if side == 3u { lo = vec2<f32>(a.x-far,start.y); hi = vec2<f32>(a.x-near,end.y); }
    let y = select(args.waves.xy,args.waves.zw,near < 60.0);
    return may_show(vec3<f32>(lo.x,y.x,lo.y)-0.125,vec3<f32>(hi.x,y.y,hi.y)+0.125);
}

@compute @workgroup_size(64)
fn test(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < 320u && args.sea.count != 0u && atomicLoad(&args.sea.vertices)==0u && sea_visible(i) {
        atomicStore(&args.sea.vertices,6u);
        atomicStore(&gate[1],1u);
    }
    if atomicLoad(&args.water.vertices) != 0u { return; }
    var cell = 0u;
    if i < args.water.count { cell = water[i]; }
    else if i < args.water.count + args.ground.count {
        let j = i-args.water.count;
        if args.edge.z > 0.0 { cell = ground[j]; } else { cell = water[i]; }
    } else { return; }
    if cell_visible(cell & 0x7fffffffu) {
        atomicStore(&args.water.vertices,6u);
        atomicStore(&args.ground.vertices,6u);
        atomicStore(&gate[1],1u);
    }
}
"#;

pub(super) struct Native {
    pipeline: wgpu::ComputePipeline,
    args: wgpu::Buffer,
    bind: Option<(wgpu::Buffer, wgpu::BindGroup)>,
}

impl Native {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            pipeline: late_draws::pipeline(
                device,
                SOURCE,
                &[false, false, true, true, true, true, true],
            ),
            args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("water-visible"),
                size: 96,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bind: None,
        }
    }

    pub fn reset_binding(&mut self) {
        self.bind = None;
    }

    pub fn encode<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        late: &LateDraws,
        b: &Buffers,
        p: &Plan,
    ) -> Option<&'a wgpu::Buffer> {
        if !crate::render::gpu_kit::made_compute(&self.pipeline) {
            return None;
        }
        let (params, pyramid, gate) = late.water_resources()?;
        // Sim draws and wet sand can each have up to one entry per cell.
        let groups = p
            .candidates
            .max(if p.sea_visible { 320 } else { 1 })
            .div_ceil(64);
        if groups > device.limits().max_compute_workgroups_per_dimension as usize
            || (!p.on_gpu
                && p.sand > 0
                && p.water_draws > 0
                && !device
                    .features()
                    .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE))
        {
            return None;
        }
        let mut words = [0u32; 24];
        if p.region_visible && !p.on_gpu {
            words[1] = p.water_draws;
            words[5] = p.sand;
            words[7] = p.water_draws;
        }
        if p.sea_visible {
            words[9] = SEA_RINGS * p.perimeter as u32;
        }
        words[12..16].copy_from_slice(&p.params.region.map(f32::to_bits));
        words[16] = p.params.region_max[0].to_bits();
        words[17] = p.params.region_max[1].to_bits();
        words[18] = (u32::from(p.on_gpu) as f32).to_bits();
        words[20..24].copy_from_slice(&p.waves.map(f32::to_bits));
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&words));
        if p.on_gpu && p.region_visible {
            // The simulation already produced these counts in this encoder.
            for off in [4, 20] {
                encoder.copy_buffer_to_buffer(&b.indirect, off, &self.args, off, 4);
            }
        }
        // Both depth resources change together with the late table. The
        // owning water buffers drop this binding on topology allocation.
        if self.bind.as_ref().is_none_or(|(old, _)| old != gate) {
            let storage = [
                gate, &self.args, &b.state, &b.columns, &b.corners, &b.draw, &b.ground,
            ];
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(pyramid),
                },
            ];
            entries.extend(
                storage
                    .iter()
                    .enumerate()
                    .map(|(i, buf)| wgpu::BindGroupEntry {
                        binding: i as u32 + 2,
                        resource: buf.as_entire_binding(),
                    }),
            );
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("water-visible"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            self.bind = Some((gate.clone(), bind));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("water-visible"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind.as_ref().unwrap().1, &[]);
        pass.dispatch_workgroups(groups as u32, 1, 1);
        Some(&self.args)
    }
}

#[test]
fn native_gate_matches_the_resolve_and_surface_draws() {
    assert_eq!(SEA_RINGS, 100);
    crate::render::assert_valid_wgsl(&format!(
        "{}{SOURCE}",
        crate::render::occlusion::BOX_TEST_WGSL
    ));
}
