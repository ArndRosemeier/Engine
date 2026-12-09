//! Breadcrumbs on the GPU, so a driver reset can say where the GPU hung.
//!
//! On NVIDIA's Vulkan driver (`VK_NV_device_diagnostic_checkpoints`) the
//! renderer puts a checkpoint into the command stream at every GPU profile
//! mark (after the voxels, after the shadows, ... after the UI). When the
//! device is lost, the driver tells which checkpoint each part of the GPU
//! last passed: the pass after the last one the GPU finished is the one it
//! hung in. That goes into the error and the crash report.
//!
//! The checkpoints cost next to nothing (a few commands a frame) and need no
//! SDK, only the driver. Other GPUs and backends simply have none; the
//! device is then made as usual. `ENGINE_GPU_CHECKPOINTS=0` turns them off.

use super::gpu_profile::Mark;

/// The names of the marks, for the report (index = mark).
const MARK_NAMES: [&str; 15] = [
    "start", "voxel", "shadow", "gi", "prepass", "ao", "scene", "water", "fx", "reflect", "motion",
    "taa", "lens", "post", "ui",
];

/// The checkpoint marker for `mark` in `frame`: never zero.
fn marker(frame: u64, mark: Mark) -> usize {
    (((frame & 0xFF_FFFF) as usize) << 8) | (mark as usize + 1)
}

/// What a marker means: "frame N after <phase>".
fn describe(marker: usize) -> String {
    let mark = (marker & 0xFF).saturating_sub(1);
    let frame = marker >> 8;
    match mark {
        0 => format!("frame {frame}, at its start"),
        m => format!(
            "frame {frame}, after `{}`, before `{}`",
            MARK_NAMES.get(m).copied().unwrap_or("?"),
            MARK_NAMES.get(m + 1).copied().unwrap_or("present")
        ),
    }
}

/// Turns the driver's answer into one line per pipeline stage.
fn summary(points: &[(String, usize)]) -> String {
    if points.is_empty() {
        return "the driver reported no checkpoints".into();
    }
    let mut lines: Vec<String> = points
        .iter()
        .map(|(stage, m)| format!("{stage}: last checkpoint passed {}", describe(*m)))
        .collect();
    lines.dedup();
    lines.join("; ")
}

#[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
mod vulkan {
    use super::*;
    use ash::vk;
    use wgpu::hal::api::Vulkan;

    /// The checkpoint functions and the queue they report on.
    pub struct Checkpoints {
        fns: ash::nv::device_diagnostic_checkpoints::Device,
        queue: vk::Queue,
    }

    // The handles are plain Vulkan handles; Vulkan allows the calls from
    // any thread (the queue query after a loss, marks on an encoder the
    // caller owns).
    unsafe impl Send for Checkpoints {}
    unsafe impl Sync for Checkpoints {}

    fn wanted() -> bool {
        std::env::var("ENGINE_GPU_CHECKPOINTS").map_or(true, |v| v != "0")
    }

    /// Make the device with checkpoints when the adapter is Vulkan and its
    /// driver has them; `None` when it has none (make it as usual).
    pub async fn request_device(
        adapter: &wgpu::Adapter,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Option<Result<(wgpu::Device, wgpu::Queue, Checkpoints), wgpu::RequestDeviceError>> {
        if !wanted()
            || adapter.get_info().backend != wgpu::Backend::Vulkan
            || !adapter.features().contains(desc.required_features)
        {
            return None;
        }
        let name = ash::nv::device_diagnostic_checkpoints::NAME;
        // SAFETY: the raw device is made from this adapter with the
        // extensions and features wgpu-hal asks for (plus the checkpoints),
        // queue family 0 as wgpu-hal's own `open` does, and handed to it.
        let open = unsafe {
            adapter.as_hal::<Vulkan, _, _>(|hal| {
                let hal = hal?;
                if !hal.physical_device_capabilities().supports_extension(name) {
                    return None;
                }
                let mut exts = hal.required_device_extensions(desc.required_features);
                exts.push(name);
                let mut features = hal.physical_device_features(&exts, desc.required_features);
                let priorities = [1.0];
                let family = [vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(0)
                    .queue_priorities(&priorities)];
                let names: Vec<_> = exts.iter().map(|s| s.as_ptr()).collect();
                let info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&family)
                    .enabled_extension_names(&names);
                let info = features.add_to_device_create(info);
                let instance = hal.shared_instance().raw_instance();
                let raw = match instance.create_device(hal.raw_physical_device(), &info, None) {
                    Ok(raw) => raw,
                    Err(e) => return Some(Err(format!("vkCreateDevice: {e}"))),
                };
                let fns = ash::nv::device_diagnostic_checkpoints::Device::new(instance, &raw);
                match hal.device_from_raw(
                    raw,
                    None,
                    &exts,
                    desc.required_features,
                    &desc.memory_hints,
                    0,
                    0,
                ) {
                    Ok(open) => Some(Ok((open, fns))),
                    Err(e) => Some(Err(format!("{e}"))),
                }
            })
        }?;
        let (open, fns) = match open {
            Ok(pair) => pair,
            Err(why) => {
                eprintln!("[engine] GPU checkpoints unavailable ({why}); device made without them");
                return None;
            }
        };
        let queue = open.device.raw_queue();
        // SAFETY: `open` was made from this adapter just above, with at least
        // `desc.required_features`.
        let made = unsafe { adapter.create_device_from_hal(open, desc) };
        Some(made.map(|(device, q)| (device, q, Checkpoints { fns, queue })))
    }

    impl Checkpoints {
        /// Put the checkpoint for `mark` of `frame` into `encoder`.
        pub fn mark(&self, encoder: &mut wgpu::CommandEncoder, frame: u64, mark: Mark) {
            let m = marker(frame, mark);
            // SAFETY: the command buffer is the encoder's own, recording;
            // the marker is an opaque value the driver hands back.
            unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|e| {
                    if let Some(e) = e {
                        self.fns
                            .cmd_set_checkpoint(e.raw_handle(), m as *const std::ffi::c_void);
                    }
                });
            }
        }

        /// Where the GPU was, after the device was lost.
        pub fn report(&self) -> String {
            // SAFETY: the queue belongs to the device the functions were
            // loaded for; the query is allowed after a loss (that is its use).
            let points = unsafe {
                let n = self.fns.get_queue_checkpoint_data_len(self.queue);
                let mut out = vec![vk::CheckpointDataNV::default(); n];
                self.fns.get_queue_checkpoint_data(self.queue, &mut out);
                out.iter()
                    .map(|p| (format!("{:?}", p.stage), p.p_checkpoint_marker as usize))
                    .collect::<Vec<_>>()
            };
            summary(&points)
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
pub use vulkan::{request_device, Checkpoints};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_lost_device_names_the_pass_after_the_last_checkpoint() {
        let m = marker(1234, Mark::ShadowDone);
        assert_eq!(describe(m), "frame 1234, after `shadow`, before `gi`");
        assert_eq!(describe(marker(7, Mark::Start)), "frame 7, at its start");
        assert_eq!(
            describe(marker(7, Mark::UiDone)),
            "frame 7, after `ui`, before `present`"
        );
        let s = summary(&[
            ("TOP_OF_PIPE".into(), marker(9, Mark::SceneDone)),
            ("BOTTOM_OF_PIPE".into(), marker(9, Mark::AoDone)),
        ]);
        assert!(
            s.contains(
                "BOTTOM_OF_PIPE: last checkpoint passed frame 9, after `ao`, before `scene`"
            ),
            "{s}"
        );
    }
}
