//! The resource census (see [`crate::census`]).
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::census::{GpuCensus, ResourceCensus};

impl World {
    /// Counts of what the world and the renderer hold now (see
    /// [`crate::census`]).
    pub fn resource_census(&self) -> ResourceCensus {
        ResourceCensus {
            entities: self.entity_count(),
            animated: self.animated.len(),
            lod_sets: self.lods.len(),
            textures: self.texture_count(),
            lamps: self.lamps.len(),
            decals: self.decals.entries.len(),
            custom_materials: self.custom_material_count(),
            crowd_agents: self
                .crowds
                .iter()
                .flatten()
                .map(|c| c.agents.iter().flatten().count())
                .sum(),
            bodies: self.physics.body_count(),
            sound_voices: self.audio.voice_count(),
            gpu: self.gpu_census,
        }
    }

    pub(crate) fn set_gpu_census(&mut self, gpu: GpuCensus) {
        self.memory_budget
            .sample(gpu.vram_used_mib, gpu.vram_budget_mib);
        self.gpu_census = gpu;
    }

    /// Current driver pressure, after smoothing. No driver budget means Normal.
    pub fn memory_pressure(&self) -> crate::memory_budget::Pressure {
        self.memory_budget.pressure
    }

    /// Requested reduction in texture resolution for scalable assets, in mip levels.
    pub fn texture_mip_drop(&self) -> u8 {
        self.memory_pressure()
            .texture_drop()
            .max(self.auto_tune.as_ref().map_or(0, |t| t.texture_drop))
    }

    pub(crate) fn observe_render_cost(&mut self, dt: f32, render_ms: f32) {
        if let Some(tuner) = self.watching_tuner() {
            tuner.observe_render(dt, render_ms);
        }
    }
}
