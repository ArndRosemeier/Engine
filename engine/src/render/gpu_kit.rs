//! One copy of the wgpu setup boilerplate: bind group layout entries,
//! samplers and the one-buffer bind group. Each helper builds exactly the
//! descriptor the hand-written copies built (no dynamic offset, no array
//! count, single-sampled), so a pipeline made through it is the same
//! pipeline. Anything unusual (dynamic offsets, multisampled depth, a
//! sample type chosen at run time) still writes its entry out in full.

/// A uniform buffer, any size.
pub(crate) fn uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    uniform_sized(binding, visibility, None)
}

/// A uniform buffer the layout checks against a minimum size.
pub(crate) fn uniform_sized(
    binding: u32,
    visibility: wgpu::ShaderStages,
    min_binding_size: Option<wgpu::BufferSize>,
) -> wgpu::BindGroupLayoutEntry {
    buffer(
        binding,
        visibility,
        wgpu::BufferBindingType::Uniform,
        min_binding_size,
    )
}

/// A storage buffer, read-only or read-write.
pub(crate) fn storage(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    storage_sized(binding, visibility, read_only, None)
}

/// A storage buffer the layout checks against a minimum size.
pub(crate) fn storage_sized(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
    min_binding_size: Option<wgpu::BufferSize>,
) -> wgpu::BindGroupLayoutEntry {
    buffer(
        binding,
        visibility,
        wgpu::BufferBindingType::Storage { read_only },
        min_binding_size,
    )
}

fn buffer(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
    min_binding_size: Option<wgpu::BufferSize>,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size,
        },
        count: None,
    }
}

/// A filterable float texture (colour, normals, most maps).
pub(crate) fn texture(
    binding: u32,
    visibility: wgpu::ShaderStages,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    texture_of(
        binding,
        visibility,
        wgpu::TextureSampleType::Float { filterable: true },
        view_dimension,
    )
}

/// A single-sampled texture of any sample type (unfilterable float, uint, depth).
pub(crate) fn texture_of(
    binding: u32,
    visibility: wgpu::ShaderStages,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
        count: None,
    }
}

/// A storage texture a shader writes or reads.
pub(crate) fn storage_texture(
    binding: u32,
    visibility: wgpu::ShaderStages,
    access: wgpu::StorageTextureAccess,
    format: wgpu::TextureFormat,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::StorageTexture {
            access,
            format,
            view_dimension,
        },
        count: None,
    }
}

/// A sampler binding.
pub(crate) fn sampler(
    binding: u32,
    visibility: wgpu::ShaderStages,
    kind: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(kind),
        count: None,
    }
}

/// A trilinear sampler: linear in and between mips, the same address mode on
/// all three axes, anisotropy as given (1 = off).
pub(crate) fn linear_sampler(
    device: &wgpu::Device,
    label: &str,
    address: wgpu::AddressMode,
    anisotropy_clamp: u16,
) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: address,
        address_mode_v: address,
        address_mode_w: address,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        anisotropy_clamp,
        ..Default::default()
    })
}

/// A bilinear sampler: linear within a mip, nearest between mips, edges
/// clamped (wgpu's defaults otherwise). For full-screen and one-mip textures.
pub(crate) fn bilinear_sampler(device: &wgpu::Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    })
}

/// A bind group of one buffer at binding 0, bound for `size` bytes from its start.
pub(crate) fn buffer_bind(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    size: Option<wgpu::BufferSize>,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size,
            }),
        }],
    })
}

/// Makes pipelines a running game asks for. In a browser a pipeline made the
/// ordinary way holds every frame until it is compiled; one created inside
/// `make` is compiled beside them, and [`made`] says when it may be used.
/// Natively this only calls `make`: the disk cache and the threads that make
/// pipelines do the same there.
pub(crate) fn beside<R>(device: &wgpu::Device, make: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    return device.pipelines_beside(make);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = device;
        make()
    }
}

/// Whether a render pipeline created inside [`beside`] may be used.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(unused_variables, reason = "always there")
)]
pub(crate) fn made(pipeline: &wgpu::RenderPipeline) -> bool {
    #[cfg(target_arch = "wasm32")]
    return pipeline.is_made();
    #[cfg(not(target_arch = "wasm32"))]
    true
}

/// [`made`] for a compute pipeline.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(unused_variables, reason = "always there")
)]
pub(crate) fn made_compute(pipeline: &wgpu::ComputePipeline) -> bool {
    #[cfg(target_arch = "wasm32")]
    return pipeline.is_made();
    #[cfg(not(target_arch = "wasm32"))]
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn entries_match_the_hand_written_ones() {
        let vis = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        assert_eq!(
            storage(3, vis, true),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: vis,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        );
        assert_eq!(
            texture(1, vis, wgpu::TextureViewDimension::D3),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: vis,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            }
        );
    }
}
