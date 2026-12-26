//! Quality presets and a frame-rate auto-tuner.
//!
//! [`World::set_quality`](crate::world::World::set_quality) sets shadows,
//! ambient occlusion, global illumination and the LOD distance bias in one
//! call. [`World::set_target_fps`](crate::world::World::set_target_fps) then
//! keeps the frame rate up by itself: when frames run slow it first draws
//! the scene at a lower render scale (TAA upscales it, down to
//! [`DEFAULT_MIN_RENDER_SCALE`] unless the game sets another floor), then
//! pulls LOD distances in, and only drops a whole feature (GI first, then
//! AO) when that is not enough; with room to spare it brings LOD distances
//! and the render scale back. Sustained render-heavy slowdowns can also
//! reduce the resolution of ground and character maps by up to two levels.
//!
//! The tuner measures wall-clock frame time, so it reads best with vsync off;
//! with vsync on it still steps down when frames miss the target.

use crate::world::{AmbientOcclusion, GlobalIllumination, ShadowSettings};

/// A rendering quality preset. `High` is what a new `World` starts with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Quality {
    /// Short shadows, no AO or GI, near LOD swaps. For weak GPUs.
    Low,
    /// Full shadows and AO, no GI.
    Medium,
    /// Everything on (the default).
    #[default]
    High,
    /// Everything on, LOD detail kept half again as far.
    Ultra,
}

impl Quality {
    pub const ALL: [Quality; 4] = [Quality::Low, Quality::Medium, Quality::High, Quality::Ultra];

    /// Parse `"low"`, `"medium"`, `"high"` or `"ultra"` (any case).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|q| q.name().eq_ignore_ascii_case(name.trim()))
    }

    pub fn name(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Medium => "medium",
            Quality::High => "high",
            Quality::Ultra => "ultra",
        }
    }

    /// The settings this preset stands for.
    pub fn settings(self) -> QualitySettings {
        let shadows = match self {
            Quality::Low => ShadowSettings {
                cascade_end_m: [8.0, 25.0, 70.0],
                far_end_m: 0.0,
                ..ShadowSettings::default()
            },
            Quality::Medium => ShadowSettings {
                far_end_m: 600.0,
                ..ShadowSettings::default()
            },
            _ => ShadowSettings::default(),
        };
        QualitySettings {
            shadows: Some(shadows),
            ambient_occlusion: (self >= Quality::Medium).then(AmbientOcclusion::default),
            global_illumination: (self >= Quality::High).then(GlobalIllumination::default),
            lod_bias: match self {
                Quality::Low => 0.6,
                Quality::Medium => 0.85,
                Quality::High => 1.0,
                Quality::Ultra => 1.5,
            },
            grass: match self {
                Quality::Low => 0.0,
                Quality::Medium => 0.7,
                Quality::High | Quality::Ultra => 1.0,
            },
            screen_space_reflections: (self >= Quality::Medium).then(Default::default),
        }
    }
}

/// What a [`Quality`] preset sets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualitySettings {
    pub shadows: Option<ShadowSettings>,
    pub ambient_occlusion: Option<AmbientOcclusion>,
    pub global_illumination: Option<GlobalIllumination>,
    pub lod_bias: f32,
    /// Grass distance factor (0: no grass). The LOD bias scales it further.
    pub grass: f32,
    /// Screen-space reflections (off on `Low`).
    pub screen_space_reflections: Option<crate::reflections::ScreenSpaceReflections>,
}

/// Lowest LOD bias the tuner goes to before it drops features.
pub(crate) const MIN_TUNED_BIAS: f32 = 0.35;

/// Lowest render scale the tuner goes to unless the game says otherwise
/// ([`World::set_min_render_scale`](crate::world::World::set_min_render_scale)):
/// two thirds of the width, the "quality" step of DLSS and FSR.
pub const DEFAULT_MIN_RENDER_SCALE: f32 = 0.67;

/// The render scales the tuner moves between. Few steps: each change
/// rebuilds the screen-sized targets and starts TAA's history afresh.
const SCALE_STEPS: [f32; 8] = [1.0, 0.9, 0.8, 0.75, 0.7, 0.67, 0.6, 0.5];

/// Slow windows in a row before the picture gives something up (one second).
const DOWN_WINDOWS: u32 = 2;
/// How much farther one raise of the LOD bias reaches. A cut is at least as
/// large, so one cut undoes a raise that was wrong. Few, larger steps: at
/// each one every LOD set picks its levels anew and the grass maps are made
/// again.
const BIAS_RAISE: f32 = 1.15;
/// Calm windows before the first raise of anything; doubles each time a
/// raise had to be taken back soon after, up to `MAX_UP_WINDOWS` (half a
/// minute), and goes down to a quarter when one held. So a view that is a
/// little too dear for the next step comes to rest, and detail is back soon
/// after the player has left it.
const FIRST_UP_WINDOWS: u32 = 6;
const MAX_UP_WINDOWS: u32 = 60;
/// A step down this soon after a raise (windows) means the raise was wrong.
const RAISE_REGRETTED_WITHIN: u32 = 12;

/// What the tuner wants changed this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TuneStep {
    Hold,
    Bias(f32),
    Scale(f32),
}

/// The knobs the tuner reads each frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Knobs {
    pub bias: f32,
    pub scale: f32,
    pub min_scale: f32,
    /// Whether the game has GI and AO on.
    pub gi: bool,
    pub ao: bool,
}

/// State of [`World::set_target_fps`](crate::world::World::set_target_fps).
#[derive(Clone, Debug)]
pub(crate) struct AutoTune {
    pub target_fps: f32,
    /// Bias of the chosen preset: the tuner never goes above it.
    pub max_bias: f32,
    /// The game's render scale: the tuner never goes above it.
    pub max_scale: f32,
    pub texture_drop: u8,
    /// GI and AO held off for speed; the game's settings stay as they are.
    pub gi_off: bool,
    pub ao_off: bool,
    render_slow_s: f32,
    texture_calm_s: f32,
    window_s: f32,
    window_frames: u32,
    slow_windows: u32,
    calm_windows: u32,
    up_windows: u32,
    /// Windows since something was last raised.
    since_raise: Option<u32>,
}

impl AutoTune {
    pub fn new(target_fps: f32, max_bias: f32, max_scale: f32) -> Self {
        Self {
            target_fps,
            max_bias,
            max_scale,
            texture_drop: 0,
            gi_off: false,
            ao_off: false,
            render_slow_s: 0.0,
            texture_calm_s: 0.0,
            window_s: 0.0,
            window_frames: 0,
            slow_windows: 0,
            calm_windows: 0,
            up_windows: FIRST_UP_WINDOWS,
            since_raise: None,
        }
    }

    /// Render wall time includes waiting for the swapchain. It is a proxy
    /// for graphics pressure, so require a sustained deficit. Slow update
    /// and simulation frames alone should never cost texture detail.
    pub fn observe_render(&mut self, dt: f32, render_ms: f32) {
        if !(0.0..0.5).contains(&dt) || dt == 0.0 || !render_ms.is_finite() {
            return;
        }
        let target = self.target_fps.recip();
        if dt > target * 1.08 && render_ms > dt * 500.0 {
            self.render_slow_s += dt;
            self.texture_calm_s = 0.0;
            if self.render_slow_s >= 3.0 {
                self.texture_drop = (self.texture_drop + 1).min(2);
                self.render_slow_s = 0.0;
            }
        } else {
            self.render_slow_s = (self.render_slow_s - dt * 2.0).max(0.0);
            if dt <= target * 1.02 {
                self.texture_calm_s += dt;
                if self.texture_calm_s >= 12.0 {
                    self.texture_drop = self.texture_drop.saturating_sub(1);
                    self.texture_calm_s = 0.0;
                }
            } else {
                self.texture_calm_s = (self.texture_calm_s - dt * 2.0).max(0.0);
            }
        }
    }

    /// Feed one frame; every half second decide on a step. Slow frames lower
    /// the render scale first (to `min_scale`: TAA rebuilds the detail, so it
    /// costs the least to see), then LOD distances, then GI, then AO. Room to
    /// spare brings LOD distances back first, then what was dropped, then the
    /// render scale, a step at a time.
    pub fn tick(&mut self, dt: f32, k: Knobs) -> TuneStep {
        // Ignore hitches (loading, window drags): they are not the steady cost.
        if !(dt.is_finite() && dt > 0.0 && dt < 0.5) {
            return TuneStep::Hold;
        }
        self.window_s += dt;
        self.window_frames += 1;
        if self.window_s < 0.5 {
            return TuneStep::Hold;
        }
        let fps = self.window_frames as f32 / self.window_s;
        self.window_s = 0.0;
        self.window_frames = 0;
        if let Some(n) = &mut self.since_raise {
            *n += 1;
            if *n == FIRST_UP_WINDOWS {
                self.up_windows = (self.up_windows / 4).max(FIRST_UP_WINDOWS);
            }
        }
        if fps < self.target_fps * 0.95 {
            self.calm_windows = 0;
            self.slow_windows += 1;
            self.give_up(fps, k)
        } else if fps < self.target_fps * 0.99 {
            self.calm_windows = 0;
            self.slow_windows = 0;
            TuneStep::Hold
        } else {
            self.slow_windows = 0;
            self.calm_windows += 1;
            self.bring_back(fps, k)
        }
    }

    /// Too slow: what goes next, once it has been slow for long enough.
    fn give_up(&mut self, fps: f32, k: Knobs) -> TuneStep {
        let behind = fps / self.target_fps;
        let floor = k.min_scale.min(self.max_scale);
        let (wait, step) = if k.scale > floor + 1e-3 {
            // Time spent per pixel goes with the pixel count: aim where
            // the target would just be met, at least one step down.
            let want = k.scale * behind.sqrt() * 0.97;
            (
                DOWN_WINDOWS,
                TuneStep::Scale(step_down(k.scale, want, floor)),
            )
        } else if k.bias > MIN_TUNED_BIAS + 1e-3 {
            // Cut harder the further behind we are.
            let bias = k.bias * behind.clamp(0.6, 1.0 / BIAS_RAISE);
            (DOWN_WINDOWS, TuneStep::Bias(bias.max(MIN_TUNED_BIAS)))
        } else {
            // Bias is spent: after two more slow seconds drop a feature.
            (2 * DOWN_WINDOWS, TuneStep::Hold)
        };
        if self.slow_windows < wait {
            return TuneStep::Hold;
        }
        self.slow_windows = 0;
        let raised = self.since_raise.take();
        if raised.is_some_and(|n| n <= RAISE_REGRETTED_WITHIN) {
            self.up_windows = (self.up_windows * 2).min(MAX_UP_WINDOWS);
        }
        if step == TuneStep::Hold {
            // GI first, AO when that is gone (or was never on).
            if k.gi && !self.gi_off {
                self.gi_off = true;
            } else {
                self.ao_off = k.ao;
            }
        }
        step
    }

    /// Room to spare (or pinned at the vsync cap): what comes back next,
    /// once it has been calm for long enough. What was dropped waits for the
    /// full LOD distances: they all have to go again before it does, so it
    /// never comes and goes.
    fn bring_back(&mut self, fps: f32, k: Knobs) -> TuneStep {
        if self.calm_windows < self.up_windows {
            return TuneStep::Hold;
        }
        self.calm_windows = 0;
        let step = if k.bias < self.max_bias - 1e-3 {
            TuneStep::Bias((k.bias * BIAS_RAISE).min(self.max_bias))
        } else if self.gi_off || self.ao_off {
            (self.gi_off, self.ao_off) = (false, false);
            TuneStep::Hold
        } else if k.scale < self.max_scale - 1e-3 {
            let next = step_up(k.scale, self.max_scale);
            // Pessimistic: as if every bit of the frame grew with the pixels.
            let r = k.scale / next;
            if fps * r * r < self.target_fps * 1.02 {
                return TuneStep::Hold;
            }
            TuneStep::Scale(next)
        } else {
            return TuneStep::Hold;
        };
        self.since_raise = Some(0);
        step
    }
}

/// The largest step at or below `want`, at least one below `scale`, not
/// below `floor`.
fn step_down(scale: f32, want: f32, floor: f32) -> f32 {
    let below = SCALE_STEPS
        .into_iter()
        .filter(|s| *s < scale - 1e-3)
        .find(|s| *s <= want + 1e-3);
    below
        .or_else(|| SCALE_STEPS.into_iter().rfind(|s| *s < scale - 1e-3))
        .unwrap_or(floor)
        .max(floor)
}

/// The next step above `scale`, not above `ceiling`.
fn step_up(scale: f32, ceiling: f32) -> f32 {
    SCALE_STEPS
        .into_iter()
        .rfind(|s| *s > scale + 1e-3)
        .unwrap_or(ceiling)
        .min(ceiling)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run `seconds` at `fps` for full-size frames: the frame rate grows as
    /// the render scale shrinks (time per pixel), and the knobs follow the steps.
    fn run(t: &mut AutoTune, fps: f32, seconds: f32, k: &mut Knobs) {
        let mut left = seconds;
        while left > 0.0 {
            let now = fps / (k.scale * k.scale);
            let dt = 1.0 / now;
            left -= dt;
            match t.tick(dt, *k) {
                TuneStep::Bias(b) => k.bias = b,
                TuneStep::Scale(s) => k.scale = s,
                TuneStep::Hold => {}
            }
        }
    }

    #[test]
    fn cpu_stalls_cannot_trigger_texture_churn() {
        let mut t = AutoTune::new(60., 1., 1.);
        for _ in 0..240 {
            t.observe_render(0.06, 17.);
        }
        assert_eq!(t.texture_drop, 0);
        for _ in 0..100 {
            t.observe_render(0.04, 31.);
        }
        assert_eq!(t.texture_drop, 1);
        for _ in 0..240 {
            t.observe_render(0.04, 31.);
        }
        assert_eq!(t.texture_drop, 2);
        for _ in 0..1300 {
            t.observe_render(0.01, 7.);
        }
        assert_eq!(t.texture_drop, 1);
    }

    fn knobs() -> Knobs {
        Knobs {
            bias: 1.0,
            scale: 1.0,
            min_scale: DEFAULT_MIN_RENDER_SCALE,
            gi: true,
            ao: true,
        }
    }

    #[test]
    fn presets_are_ordered() {
        let biases: Vec<f32> = Quality::ALL.iter().map(|q| q.settings().lod_bias).collect();
        assert!(biases.windows(2).all(|w| w[0] < w[1]));
        assert!(Quality::Low.settings().global_illumination.is_none());
        assert!(Quality::High.settings().global_illumination.is_some());
        assert_eq!(Quality::from_name(" Ultra"), Some(Quality::Ultra));
        assert_eq!(Quality::from_name("max"), None);
    }

    #[test]
    fn tuner_lowers_render_scale_first_then_detail_and_recovers() {
        let mut t = AutoTune::new(60.0, 1.0, 1.0);
        let mut k = knobs();
        // 50 fps at full size: two thirds of the pixels give ~110, enough.
        run(&mut t, 50.0, 6.0, &mut k);
        assert!(
            k.scale < 1.0 && k.scale >= DEFAULT_MIN_RENDER_SCALE,
            "scale {}",
            k.scale
        );
        assert_eq!(
            (k.bias, t.gi_off, t.ao_off),
            (1.0, false, false),
            "only the scale moved"
        );
        // Far too slow even at the floor: then LOD, then features.
        run(&mut t, 15.0, 20.0, &mut k);
        assert!((k.scale - DEFAULT_MIN_RENDER_SCALE).abs() < 1e-3);
        assert!(k.bias < 1.0);
        assert!(t.gi_off, "GI dropped once bias was spent");
        // A fast GPU again: detail first, then the scale climbs back.
        run(&mut t, 200.0, 60.0, &mut k);
        assert!((k.bias - 1.0).abs() < 1e-3, "bias recovered to {}", k.bias);
        assert!(
            (k.scale - 1.0).abs() < 1e-3,
            "scale recovered to {}",
            k.scale
        );
    }

    #[test]
    fn tuner_does_not_raise_into_a_slow_frame_rate() {
        // 55 fps at full size, 60 wanted: a lower step holds, full size never.
        let mut t = AutoTune::new(60.0, 1.0, 1.0);
        let mut k = knobs();
        run(&mut t, 55.0, 120.0, &mut k);
        assert!(k.scale < 1.0, "scale {}", k.scale);
        assert!(k.scale >= 0.9 - 1e-3, "one step is enough: {}", k.scale);
    }

    #[test]
    fn tuner_keeps_the_games_scale_as_ceiling_and_floor_rules() {
        assert_eq!(step_down(1.0, 0.95, 0.67), 0.9);
        assert_eq!(step_down(1.0, 0.3, 0.67), 0.67);
        assert_eq!(step_down(0.8, 0.79, 0.5), 0.75);
        assert_eq!(step_up(0.67, 1.0), 0.7);
        assert_eq!(step_up(0.75, 0.75), 0.75);
        assert_eq!(step_up(0.9, 0.85), 0.85);
    }

    #[test]
    fn tuner_steps_down_then_drops_features_then_recovers() {
        // The game keeps full size (scale floor 1): LOD, then features.
        let mut t = AutoTune::new(60.0, 1.0, 1.0);
        let mut k = Knobs {
            min_scale: 1.0,
            ..knobs()
        };
        run(&mut t, 40.0, 2.0, &mut k);
        assert!(k.bias < 0.6, "bias fell to {}", k.bias);
        assert!(!t.gi_off, "bias goes first");
        run(&mut t, 40.0, 10.0, &mut k);
        assert!((k.bias - MIN_TUNED_BIAS).abs() < 1e-3);
        assert!(t.gi_off && t.ao_off, "features dropped once bias was spent");
        run(&mut t, 75.0, 30.0, &mut k);
        assert!((k.bias - 1.0).abs() < 1e-3, "bias recovered to {}", k.bias);
        assert!(!t.gi_off && !t.ao_off, "what was dropped came back");
    }

    /// Guards against a detail that swings for ever in a view the graphics
    /// card or the processor just cannot draw in full: every swing makes the
    /// grass maps and the levels of a whole town anew, twice a second.
    #[test]
    fn tuner_comes_to_rest_where_full_detail_is_a_little_too_dear() {
        let mut t = AutoTune::new(60.0, 1.0, 1.0);
        let mut k = Knobs {
            min_scale: 1.0,
            ..knobs()
        };
        let (mut steps, mut left) = (0, 180.0);
        while left > 0.0 {
            // A part of the frame grows with the LOD distances: 45 fps with
            // all of them, 60 with a little over half.
            let dt = 0.0095 + 0.0127 * k.bias;
            left -= dt;
            match t.tick(dt, k) {
                TuneStep::Bias(b) => {
                    k.bias = b;
                    steps += u32::from(left < 120.0);
                }
                TuneStep::Hold => {}
                other => panic!("{other:?}"),
            }
        }
        assert!(k.bias > 0.4 && k.bias < 0.8, "bias {}", k.bias);
        assert!(steps <= 9, "{steps} changes in the last two minutes");
        // Out of the town: all of it is back within a minute and a half.
        run(&mut t, 90.0, 90.0, &mut k);
        assert!((k.bias - 1.0).abs() < 1e-3, "bias {}", k.bias);
    }

    #[test]
    fn tuner_holds_at_target() {
        let mut t = AutoTune::new(60.0, 1.0, 1.0);
        let mut k = knobs();
        run(&mut t, 60.0, 20.0, &mut k);
        assert_eq!(k, knobs());
    }
}
