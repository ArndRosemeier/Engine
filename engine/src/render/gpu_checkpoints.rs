//! Breadcrumbs on the GPU, so a driver reset can say where the GPU hung.
//!
//! On NVIDIA's Vulkan driver (`VK_NV_device_diagnostic_checkpoints`) the
//! renderer puts a checkpoint into the command stream at every GPU profile
//! mark (after the voxels, after the shadows, ... after the UI). When the
//! device is lost, the driver tells which checkpoint each part of the GPU
//! last passed: the pass after the last one the GPU finished is the one it
//! hung in. That goes into the error and the crash report.
//!
//! AMD's driver (`VK_AMD_buffer_marker`) has the same in another shape: the
//! GPU writes a number into a small buffer in RAM when it begins with a step
//! and another when it is done with it. Our wgpu-hal does that for every pass
//! and every part of the scene (`vulkan/steps.rs` there). The buffer outlives
//! the device, so it is read after the loss, or during the hang
//! (`ENGINE_STOP_ON_HANG=1`).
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

/// The checkpoint marker for `mark` in `frame`: never zero, and within 32 bits.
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

    /// The bytes of AMD's buffer: two words a step (see wgpu-hal's `steps.rs`).
    const WORDS: vk::DeviceSize = 8 * wgpu::hal::vulkan::steps::LINES as vk::DeviceSize;

    /// The driver's own functions for it, and where the answer is.
    enum Kind {
        /// NVIDIA: the queue they report on.
        Checkpoints(ash::nv::device_diagnostic_checkpoints::Device, vk::Queue),
        /// AMD: wgpu-hal follows every pass by itself (`steps.rs` there).
        Steps,
    }

    pub struct Checkpoints(Kind);

    /// A small buffer in RAM that the GPU writes and the CPU reads.
    unsafe fn marker_buffer(
        instance: &ash::Instance,
        card: vk::PhysicalDevice,
        device: &ash::Device,
    ) -> Result<(vk::Buffer, *const u32), vk::Result> {
        let info = vk::BufferCreateInfo::default()
            .size(WORDS)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: a new device nobody else holds yet; the memory is mapped
        // whole, once, and cleared before the GPU can know of it.
        unsafe {
            let buffer = device.create_buffer(&info, None)?;
            let needs = device.get_buffer_memory_requirements(buffer);
            let kinds = instance.get_physical_device_memory_properties(card);
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // RAM before the card's own memory, which a reset may clear.
            let kind = (0..kinds.memory_type_count)
                .filter(|&i| needs.memory_type_bits & (1 << i) != 0)
                .filter(|&i| {
                    kinds.memory_types[i as usize]
                        .property_flags
                        .contains(wanted)
                })
                .min_by_key(|&i| {
                    kinds.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind);
            let memory = device.allocate_memory(&info, None)?;
            device.bind_buffer_memory(buffer, memory, 0)?;
            let words = device.map_memory(memory, 0, WORDS, vk::MemoryMapFlags::empty())?;
            std::ptr::write_bytes(words.cast::<u8>(), 0, WORDS as usize);
            Ok((buffer, words.cast::<u32>()))
        }
    }

    // The handles are plain Vulkan handles; Vulkan allows the calls from
    // any thread (the queue query after a loss, marks on an encoder the
    // caller owns), and the mapped words are only read, one at a time.
    unsafe impl Send for Checkpoints {}
    unsafe impl Sync for Checkpoints {}

    fn wanted() -> bool {
        crate::env::flag("ENGINE_GPU_CHECKPOINTS", true)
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
        // SAFETY: the raw device is made from this adapter with the
        // extensions and features wgpu-hal asks for (plus the checkpoints),
        // queue family 0 as wgpu-hal's own `open` does, and handed to it.
        let open = unsafe {
            adapter.as_hal::<Vulkan, _, _>(|hal| {
                let hal = hal?;
                let name = [
                    ash::nv::device_diagnostic_checkpoints::NAME,
                    ash::amd::buffer_marker::NAME,
                ]
                .into_iter()
                .find(|name| hal.physical_device_capabilities().supports_extension(name))?;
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
                let kind = if name == ash::amd::buffer_marker::NAME {
                    match marker_buffer(instance, hal.raw_physical_device(), &raw) {
                        Ok((buffer, words)) => {
                            let fns = ash::amd::buffer_marker::Device::new(instance, &raw);
                            wgpu::hal::vulkan::steps::follow(fns, buffer, words);
                            watch_steps();
                            Kind::Steps
                        }
                        Err(e) => {
                            raw.destroy_device(None);
                            return Some(Err(format!("a buffer for the marks: {e}")));
                        }
                    }
                } else {
                    let fns = ash::nv::device_diagnostic_checkpoints::Device::new(instance, &raw);
                    // Queue 0 of family 0, the one wgpu-hal takes too.
                    Kind::Checkpoints(fns, raw.get_device_queue(0, 0))
                };
                match hal.device_from_raw(
                    raw,
                    None,
                    &exts,
                    desc.required_features,
                    &desc.memory_hints,
                    0,
                    0,
                ) {
                    Ok(open) => Some(Ok((open, kind))),
                    Err(e) => Some(Err(format!("{e}"))),
                }
            })
        }?;
        let (open, kind) = match open {
            Ok(pair) => pair,
            Err(why) => {
                eprintln!("[engine] GPU checkpoints unavailable ({why}); device made without them");
                return None;
            }
        };
        // SAFETY: `open` was made from this adapter just above, with at least
        // `desc.required_features`.
        let made = unsafe { adapter.create_device_from_hal(open, desc) };
        Some(made.map(|(device, q)| (device, q, Checkpoints(kind))))
    }

    /// Where the card is, by the passes it has begun and not finished.
    fn steps_now() -> String {
        match wgpu::hal::vulkan::steps::unfinished() {
            None => "nobody follows the steps".into(),
            Some((before, open)) => format!(
                "last finished step: {before}; begun and not finished: {}",
                if open.is_empty() {
                    "none".into()
                } else {
                    open.join(", ")
                }
            ),
        }
    }

    /// Stop the program when the card stays at one step (`ENGINE_STOP_ON_HANG=1`):
    /// Windows resets a card after 2 s, and a few resets take the whole PC down.
    /// A thread of its own, because a hung card holds everybody who asks it.
    fn watch_steps() {
        eprintln!("[engine] following the card's steps");
        if !crate::env::flag("ENGINE_STOP_ON_HANG", false) {
            return;
        }
        let watch = || {
            let mut stands: Option<(String, crate::platform::time::Instant, u32)> = None;
            loop {
                crate::platform::thread::sleep(core::time::Duration::from_millis(50));
                let Some((_, open)) = wgpu::hal::vulkan::steps::unfinished() else {
                    continue;
                };
                stands = match (open.first(), stands.take()) {
                    (None, _) => None,
                    (Some(at), Some((was, since, looks))) if *at == was => {
                        if looks >= 12 && since.elapsed().as_millis() > 1200 {
                            stop_hung();
                        }
                        Some((was, since, looks + 1))
                    }
                    (Some(at), _) => Some((at.clone(), crate::platform::time::Instant::now(), 0)),
                };
            }
        };
        // It must keep its turn on a busy machine: not a background thread.
        let spawned = crate::platform::thread::Builder::new() // seam-ok: see above
            .name("card watch".into())
            .spawn(watch);
        if let Err(e) = spawned {
            eprintln!("[engine] nobody watches the card ({e})");
        }
    }

    fn stop_hung() -> ! {
        let why = format!("the card hangs. {}", steps_now());
        eprintln!("error: {why}");
        if let Err(e) = std::fs::write("gpu-hang.txt", &why) {
            eprintln!("gpu-hang.txt: {e}");
        }
        // At once: leaving in good order would ask the driver, which waits.
        #[cfg(windows)]
        // SAFETY: ends this very process.
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            TerminateProcess(GetCurrentProcess(), 1);
        }
        std::process::abort()
    }

    impl Checkpoints {
        /// Put the checkpoint for `mark` of `frame` into `encoder`.
        pub fn mark(&self, encoder: &mut wgpu::CommandEncoder, frame: u64, mark: Mark) {
            let m = marker(frame, mark);
            // SAFETY: the command buffer is the encoder's own, recording; the
            // marker is an opaque value the driver hands back, or a number for
            // one of the buffer's words.
            unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|e| {
                    let Some(e) = e else { return };
                    match &self.0 {
                        Kind::Checkpoints(fns, _) => {
                            fns.cmd_set_checkpoint(e.raw_handle(), m as *const std::ffi::c_void);
                        }
                        Kind::Steps => {}
                    }
                });
            }
        }

        /// Where the GPU was, after the device was lost.
        pub fn report(&self) -> String {
            let points: Vec<_> = match &self.0 {
                // SAFETY: the queue belongs to the device the functions were
                // loaded for; the query is allowed after a loss (that is its use).
                Kind::Checkpoints(fns, queue) => unsafe {
                    let n = fns.get_queue_checkpoint_data_len(*queue);
                    let mut out = vec![vk::CheckpointDataNV::default(); n];
                    fns.get_queue_checkpoint_data(*queue, &mut out);
                    out.iter()
                        .map(|p| (format!("{:?}", p.stage), p.p_checkpoint_marker as usize))
                        .collect()
                },
                Kind::Steps => return steps_now(),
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
