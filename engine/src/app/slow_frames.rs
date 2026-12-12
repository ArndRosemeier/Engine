//! Summarize persistent stalls in the existing hitch record. No rolling log,
//! GPU queries, string formatting or allocations on ordinary frames.
use super::{GpuFrameStats, HitchPhases};

const BLOCK: u32 = 60;
const HIGH: u32 = 12;
const LOW: u32 = 6;

/// Mutate only via SlowFrames::observe.
#[derive(Default)]
pub(super) struct SlowFrames {
    threshold: Option<f32>,
    previous: Sample,
    current: Sample,
    warned: bool,
}

#[derive(Default)]
struct Sample {
    frames: u32,
    slow: u32,
    busiest: [u32; 5],
    slow_ms: f32,
    instances: u64,
    views: u64,
    draws: u64,
}

impl SlowFrames {
    /// Pass None outside logged gameplay. Emit at the crossing itself, so the
    /// warning always shares an already slow frame's single log write.
    pub(super) fn observe(
        &mut self,
        threshold: Option<f32>,
        times: &HitchPhases,
        gpu: &GpuFrameStats,
    ) -> Option<String> {
        if self.threshold != threshold {
            *self = Self {
                threshold,
                ..Self::default()
            };
        }
        let limit = threshold?;
        let s = &mut self.current;
        s.frames += 1;
        let mut warning = None;
        if times.is_slow(limit) {
            s.slow += 1;
            s.slow_ms += times.frame_ms();
            let phases = [
                times.update_ms,
                times.anim_ms,
                times.sync_ms,
                times.render_ms,
                times.between_ms,
            ];
            let top = (0..phases.len())
                .max_by(|&a, &b| phases[a].total_cmp(&phases[b]))
                .unwrap();
            s.busiest[top] += 1;
            s.instances += gpu.cull_instances;
            s.views += u64::from(gpu.cull_views);
            s.draws += u64::from(gpu.indirect_draws);
            if !self.warned && self.previous.slow >= HIGH && s.slow == HIGH {
                self.warned = true;
                let p = &self.previous;
                let n = p.slow + s.slow;
                let frames = p.frames + s.frames;
                let names = ["update", "animation", "sync", "render", "between frames"];
                let dominant = (0..names.len())
                    .max_by_key(|&i| p.busiest[i] + s.busiest[i])
                    .unwrap();
                let phase = names[dominant];
                let mean_ms = (p.slow_ms + s.slow_ms) / n as f32;
                let mean = |a: u64, b: u64| (a + b) as f64 / f64::from(n);
                let views = mean(p.views, s.views);
                let tested = mean(p.instances, s.instances);
                let draws = mean(p.draws, s.draws);
                warning = Some(format!(
                    "WARNING sustained slowdown: {n}/{frames} frames >= {limit:.1}ms. Slow frames averaged {mean_ms:.1}ms. Most often busiest: {phase}. Per slow frame: {views:.1} cull views, {tested:.0} instance tests, {draws:.0} indirect draws."
                ));
            }
        }
        if s.frames == BLOCK {
            if s.slow < LOW && self.previous.slow < LOW {
                self.warned = false;
            }
            self.previous = std::mem::take(s);
        }
        warning
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn block(m: &mut SlowFrames, slow: u32, limit: Option<f32>) -> Vec<String> {
        let gpu = GpuFrameStats {
            cull_views: 7,
            cull_instances: 600,
            indirect_draws: 23,
            ..Default::default()
        };
        (0..BLOCK)
            .filter_map(|i| {
                let time = HitchPhases {
                    render_ms: if i < slow { 25. } else { 1. },
                    ..Default::default()
                };
                m.observe(limit, &time, &gpu)
            })
            .collect()
    }
    #[test]
    fn slow_frames_warn_once_then_rearm_after_two_quiet_blocks() {
        let mut m = SlowFrames::default();
        let limit = Some(25.);
        for count in [1, HIGH - 1, HIGH] {
            assert!(block(&mut m, count, limit).is_empty());
        }
        let messages = block(&mut m, HIGH, limit);
        assert_eq!(messages.len(), 1);
        for part in [
            "24/72",
            "25.0ms",
            "busiest: render",
            "7.0 cull views",
            "600 instance tests",
            "23 indirect",
        ] {
            assert!(messages[0].contains(part));
        }
        for count in [BLOCK, LOW, 0, HIGH, HIGH, 0, 0, HIGH] {
            assert!(block(&mut m, count, limit).is_empty());
        }
        assert_eq!(block(&mut m, HIGH, limit).len(), 1);
    }
    #[test]
    fn slow_frames_do_not_cross_loading_or_threshold_changes() {
        let mut m = SlowFrames::default();
        for limit in [Some(25.), None, None, Some(25.), Some(26.), Some(25.)] {
            assert!(block(&mut m, BLOCK, limit).is_empty());
        }
        assert_eq!(block(&mut m, BLOCK, Some(25.)).len(), 1);
        let source = include_str!("../app.rs");
        assert_eq!(
            source
                .split_whitespace()
                .collect::<String>()
                .matches("slow_frames.observe(")
                .count(),
            1
        );
        assert!(!source.contains("WARNING sustained slowdown"));
    }
}
