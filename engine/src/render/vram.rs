//! What the driver says about video memory: how much this program uses and
//! how much it may use (its budget).
//!
//! The driver does not stop a program at the size of the card. Past its
//! budget, Windows (WDDM) keeps the overflow in system memory and pages it
//! in and out as the GPU needs it: nothing fails, the frame rate falls. The
//! engine's own counts (the `gpu memory` line, [`crate::census`]) say what
//! the engine holds; these numbers say what the driver sees, so a game can
//! tell when it nears the edge.
//!
//! Vulkan (`VK_EXT_memory_budget`, which NVIDIA, AMD, Intel and Mesa
//! drivers have) and Metal (the device's allocated size against its
//! recommended working set; on Apple silicon the card shares the system's
//! memory, so that budget is a share of all of it); `None` on other
//! backends or drivers without it.

/// Device-local memory, in bytes, summed over the card's own heaps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramBudget {
    /// What this program uses now.
    pub used: u64,
    /// What the driver lets this program use before it starts paging. It
    /// changes while running (other programs take their share).
    pub budget: u64,
}

/// Ask the driver. Cheap (no GPU work): fine a few times a second.
#[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
pub fn query(device: &wgpu::Device) -> Option<VramBudget> {
    use ash::vk;
    use wgpu::hal::api::Vulkan;
    // SAFETY: only reads the physical device's memory properties through
    // the instance the device was made from; nothing is created or kept.
    unsafe {
        device.as_hal::<Vulkan, _, _>(|hal| {
            let hal = hal?;
            let shared = hal.shared_instance();
            if shared.instance_api_version() < vk::API_VERSION_1_1 {
                return None;
            }
            let instance = shared.raw_instance();
            let physical = hal.raw_physical_device();
            let has_budget = instance
                .enumerate_device_extension_properties(physical)
                .ok()?
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
            if !has_budget {
                return None;
            }
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(physical, &mut props);
            let memory = props.memory_properties;
            let heaps = (memory.memory_heap_count as usize).min(vk::MAX_MEMORY_HEAPS);
            let local: Vec<usize> = (0..heaps)
                .filter(|&i| {
                    memory.memory_heaps[i]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .collect();
            Some(VramBudget {
                used: local.iter().map(|&i| budget.heap_usage[i]).sum(),
                budget: local.iter().map(|&i| budget.heap_budget[i]).sum(),
            })
        })
    }
}

/// Metal: what the device has allocated against the working set Metal
/// recommends for it.
#[cfg(all(not(target_arch = "wasm32"), target_vendor = "apple"))]
pub fn query(device: &wgpu::Device) -> Option<VramBudget> {
    use wgpu::hal::api::Metal;
    // SAFETY: only reads two counters of the device; nothing is created or kept.
    unsafe {
        device.as_hal::<Metal, _, _>(|hal| {
            let raw = hal?.raw_device().lock();
            let budget = raw.recommended_max_working_set_size();
            (budget > 0).then(|| VramBudget {
                used: raw.current_allocated_size(),
                budget,
            })
        })
    }
}

#[cfg(target_arch = "wasm32")]
pub fn query(_device: &wgpu::Device) -> Option<VramBudget> {
    None
}

#[cfg(test)]
mod tests {
    /// The driver's figures move when the program takes memory.
    #[test]
    #[ignore = "full"]
    fn the_driver_reports_use_and_budget() {
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            return;
        };
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let Some(before) = super::query(&device) else {
            eprintln!("driver without VK_EXT_memory_budget");
            return;
        };
        assert!(before.budget > 0, "{before:?}");
        let big = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 << 20,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: false,
        });
        let during = super::query(&device).unwrap();
        eprintln!("before {before:?}, with 256 MiB {during:?}");
        drop(big);
        assert!(during.used >= before.used, "{before:?} -> {during:?}");
    }
}
