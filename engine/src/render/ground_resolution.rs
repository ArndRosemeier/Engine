//! Change one ground array at a time. Shrinking copies existing compressed
//! mip levels directly. Restoration uploads one original layer per frame.
//! The old bind group stays valid until the replacement is complete.
use super::*;
use crate::render::{clipmap, material, texcomp};

pub(super) struct Restore {
    kind: usize,
    texture: wgpu::Texture,
    layer: u32,
}

pub(super) fn skip(size: u32, drop: u8) -> u32 {
    // BC7 copies require whole blocks at the base level.
    if !size.is_power_of_two() {
        return 0;
    }
    u32::from(drop).min(size.ilog2().saturating_sub(8))
}

fn allocate(device: &wgpu::Device, old: &wgpu::Texture, size: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ground-paint-layers"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: old.depth_or_array_layers(),
        },
        mip_level_count: size.ilog2() + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: old.format(),
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn copy_chain(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Texture,
    dst: &wgpu::Texture,
    layer: u32,
) {
    let mut encoder = device.create_command_encoder(&Default::default());
    let skip = src.mip_level_count() - dst.mip_level_count();
    for level in 0..dst.mip_level_count() {
        let n = dst.width() >> level;
        let size = wgpu::Extent3d {
            width: n,
            height: n,
            depth_or_array_layers: src.depth_or_array_layers(),
        };
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                mip_level: level + skip,
                ..src.as_image_copy()
            },
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                ..dst.as_image_copy()
            },
            size.physical_size(dst.format()),
        );
    }
    queue.submit([encoder.finish()]);
}

impl GroundPaintGpu {
    pub(crate) fn layer_bytes(&self) -> u64 {
        self.textures
            .iter()
            .map(|t| {
                texcomp::map_bytes(
                    t.width(),
                    t.height(),
                    t.mip_level_count(),
                    t.format().is_compressed(),
                ) * t.depth_or_array_layers() as u64
            })
            .sum()
    }

    fn replace(&mut self, i: usize, texture: wgpu::Texture) {
        self.arrays[i] = clipmap::layer_view(&texture);
        self.textures[i] = texture;
    }

    pub(super) fn resize_layers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layers: &GroundLayers,
        world: &crate::World,
        vw: &View,
    ) -> bool {
        let size = layers.layers()[0].size;
        let wanted = size >> skip(size, vw.texture_mip_drop());
        let Some(i) = self.textures.iter().position(|t| t.width() != wanted) else {
            self.restoring = None;
            return false;
        };
        let old = &self.textures[i];
        if old.width() > wanted {
            self.restoring = None;
            let next = allocate(device, old, wanted);
            copy_chain(device, queue, old, &next, 0);
            self.replace(i, next);
            return true;
        }
        if self
            .restoring
            .as_ref()
            .is_none_or(|r| r.kind != i || r.texture.width() != wanted)
        {
            self.restoring = None;
            let extra = texcomp::map_bytes(
                wanted,
                wanted,
                wanted.ilog2() + 1,
                old.format().is_compressed(),
            ) * layers.len() as u64;
            // Do not immediately reclaim space just freed for other assets.
            if world.memory_budget.forecast(extra).texture_drop()
                > skip(size, vw.texture_mip_drop()) as u8
            {
                return false;
            }
            self.restoring = Some(Restore {
                kind: i,
                texture: allocate(device, old, wanted),
                layer: 0,
            });
        }
        let job = self.restoring.as_mut().expect("started above");
        let source = &layers.layers()[job.layer as usize];
        let (rgba, kind) = match i {
            0 => (&source.albedo, material::MapKind::Color),
            1 => (&source.normal, material::MapKind::Normal),
            _ => (&source.orm, material::MapKind::Data),
        };
        let map = crate::mesh::AlbedoMap {
            width: size,
            height: size,
            rgba: rgba.clone(),
        };
        let part = material::upload_map(device, queue, &map, kind);
        copy_chain(device, queue, &part, &job.texture, job.layer);
        job.layer += 1;
        if job.layer == layers.len() as u32 {
            let complete = self.restoring.take().expect("all layers ready");
            self.replace(i, complete.texture);
            return true;
        }
        false
    }
}
