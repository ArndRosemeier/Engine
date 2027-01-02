//! Breadcrumbs on the GPU, so a driver reset can say where the GPU hung.
//!
//! On NVIDIA's Vulkan driver (`VK_NV_device_diagnostic_checkpoints`) the
//! renderer puts a checkpoint into the command stream at every GPU profile
//! mark (after the voxels, after the shadows, ... after the UI). When the
//! device is lost, the driver tells which checkpoint each part of the GPU
//! last passed: the pass after the last one the GPU finished is the one it
//! hung in. That goes into the error and the crash report.
//!
//! `VK_AMD_buffer_marker` has the same in another shape, and says more: the
//! GPU writes a number into a small buffer in RAM when it begins with a step
//! and another when it is done with it. NVIDIA's driver has it too, and it is
//! taken first: after a real hang (RTX 5070, driver 610.88, 2026-12-31) the
//! checkpoints came back empty. Our wgpu-hal does that for every pass
//! and every part of the scene (`vulkan/steps.rs` there). The buffer outlives
//! the device, so it is read after the loss, or during the hang
//! (`ENGINE_STOP_ON_HANG=1`).
//!
//! `VK_EXT_device_fault`, where the driver has it, adds what the driver
//! itself says of the loss: an address the GPU could not read, or none.
//!
//! The checkpoints cost next to nothing (a few commands a frame) and need no
//! SDK, only the driver. Other GPUs and backends simply have none; the
//! device is then made as usual. `ENGINE_GPU_CHECKPOINTS=0` turns them off.

use super::gpu_profile::Mark;

/// The names of the marks, for the report (index = mark).
const MARK_NAMES: [&str; 16] = [
    "start", "voxel", "shadow", "gi", "feed", "prepass", "ao", "scene", "water", "fx", "reflect",
    "motion", "taa", "lens", "post", "ui",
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
        /// Buffer markers: wgpu-hal follows every pass by itself (`steps.rs` there).
        Steps,
    }

    pub struct Checkpoints {
        kind: Kind,
        /// What the driver says of the loss, where it can (`VK_EXT_device_fault`).
        fault: Option<ash::ext::device_fault::Device>,
    }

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

    /// Whether the driver can say what went wrong (the extension alone does
    /// not promise it).
    unsafe fn tells_faults(instance: &ash::Instance, card: vk::PhysicalDevice) -> bool {
        let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut fault);
        // SAFETY: the card is one of this instance's, and `fault` outlives the call.
        unsafe { instance.get_physical_device_features2(card, &mut all) };
        fault.device_fault == vk::TRUE
    }

    /// The driver's word on a lost device.
    fn told_fault(fns: &ash::ext::device_fault::Device) -> String {
        let ask = fns.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: allowed once the device is lost, which is when this is asked;
        // without an info the call only counts.
        let counted = unsafe { ask(fns.device(), &mut counts, std::ptr::null_mut()) };
        if counted != vk::Result::SUCCESS {
            return format!("nothing ({counted:?})");
        }
        let mut addresses =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        // No vendor's dump: it is large, and only the vendor can read it.
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addresses.as_mut_ptr(),
            p_vendor_infos: vendors.as_mut_ptr(),
            ..Default::default()
        };
        // SAFETY: both lists have the lengths that `counts` names, and live.
        let told = unsafe { ask(fns.device(), &mut counts, &mut info) };
        if told != vk::Result::SUCCESS && told != vk::Result::INCOMPLETE {
            return format!("nothing ({told:?})");
        }
        addresses.truncate(counts.address_info_count as usize);
        vendors.truncate(counts.vendor_info_count as usize);
        let words = |text: &[std::ffi::c_char]| {
            let bytes = text.iter().map(|&c| c as u8).take_while(|&c| c != 0);
            String::from_utf8_lossy(&bytes.collect::<Vec<_>>()).into_owned()
        };
        let mut lines = vec![format!("\"{}\"", words(&info.description))];
        lines.extend(addresses.iter().map(|a| {
            format!(
                "{:?} at {:#x} (give or take {:#x})",
                a.address_type, a.reported_address, a.address_precision
            )
        }));
        lines.extend(vendors.iter().map(|v| {
            format!(
                "{} (code {:#x}, data {:#x})",
                words(&v.description),
                v.vendor_fault_code,
                v.vendor_fault_data
            )
        }));
        lines.join("; ")
    }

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
                let has = |name: &&_| hal.physical_device_capabilities().supports_extension(name);
                let name = [
                    ash::amd::buffer_marker::NAME,
                    ash::nv::device_diagnostic_checkpoints::NAME,
                ]
                .into_iter()
                .find(has)?;
                let instance = hal.shared_instance().raw_instance();
                let card = hal.raw_physical_device();
                let faults = has(&ash::ext::device_fault::NAME) && tells_faults(instance, card);
                let mut exts = hal.required_device_extensions(desc.required_features);
                exts.push(name);
                if faults {
                    exts.push(ash::ext::device_fault::NAME);
                }
                let mut features = hal.physical_device_features(&exts, desc.required_features);
                let priorities = [1.0];
                let family = [vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(0)
                    .queue_priorities(&priorities)];
                let names: Vec<_> = exts.iter().map(|s| s.as_ptr()).collect();
                let info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&family)
                    .enabled_extension_names(&names);
                let mut info = features.add_to_device_create(info);
                let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
                if faults {
                    info = info.push_next(&mut fault);
                }
                let raw = match instance.create_device(card, &info, None) {
                    Ok(raw) => raw,
                    Err(e) => return Some(Err(format!("vkCreateDevice: {e}"))),
                };
                let kind = if name == ash::amd::buffer_marker::NAME {
                    match marker_buffer(instance, card, &raw) {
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
                let fault = faults.then(|| ash::ext::device_fault::Device::new(instance, &raw));
                match hal.device_from_raw(
                    raw,
                    None,
                    &exts,
                    desc.required_features,
                    &desc.memory_hints,
                    0,
                    0,
                ) {
                    Ok(open) => Some(Ok((open, Checkpoints { kind, fault }))),
                    Err(e) => Some(Err(format!("{e}"))),
                }
            })
        }?;
        let (open, checkpoints) = match open {
            Ok(pair) => pair,
            Err(why) => {
                eprintln!("[engine] GPU checkpoints unavailable ({why}); device made without them");
                return None;
            }
        };
        // SAFETY: `open` was made from this adapter just above, with at least
        // `desc.required_features`.
        let made = unsafe { adapter.create_device_from_hal(open, desc) };
        Some(made.map(|(device, q)| (device, q, checkpoints)))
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
                    match &self.kind {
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
            match self.fault.as_ref().map(told_fault) {
                Some(fault) => format!("{}. What the driver says: {fault}", self.place()),
                None => self.place(),
            }
        }

        fn place(&self) -> String {
            let points: Vec<_> = match &self.kind {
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
