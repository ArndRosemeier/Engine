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

    pub(crate) fn set_gpu_census(&mut self, mut gpu: GpuCensus) {
        (gpu.vram_used_mib, gpu.vram_budget_mib) = self.memory_budget.effective(
            gpu.vram_used_mib,
            gpu.vram_budget_mib,
            gpu.buffer_mib + gpu.all_texture_mib,
        );
        self.memory_budget
            .sample(gpu.vram_used_mib, gpu.vram_budget_mib);
        self.gpu_census = gpu;
    }

    /// Save video memory as if the card had only this much (MiB), when the
    /// driver's own budget is larger: detail leaves the card at 85 % of it,
    /// as on a card of that size. `None` goes back to the driver's budget.
    /// `ENGINE_VRAM_BUDGET_MIB` overrides it (to try a game as on a 4 or
    /// 6 GB card). Also [`Settings::vram_budget_mib`](crate::Settings).
    pub fn set_vram_budget_mib(&mut self, mib: Option<u32>) -> EngineResult<()> {
        if mib == Some(0) {
            return Err(EngineError::InvalidValue(
                "a video memory budget of 0 MiB".into(),
            ));
        }
        self.memory_budget.cap_mib = crate::env::number::<u64>("ENGINE_VRAM_BUDGET_MIB")
            .filter(|&m| m > 0)
            .or(mib.map(u64::from));
        Ok(())
    }

    /// The video memory budget the game set, or the environment's
    /// (`ENGINE_VRAM_BUDGET_MIB`), in MiB.
    pub fn vram_budget_mib(&self) -> Option<u64> {
        self.memory_budget.cap_mib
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
