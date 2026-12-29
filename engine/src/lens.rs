//! What a camera lens adds: depth of field (things nearer or farther than
//! the focus go soft) and motion blur (things that move fast on screen
//! streak along their motion). Both are off by default; turn them on with
//! [`crate::world::World::set_depth_of_field`] and
//! [`crate::world::World::set_motion_blur`]. They run after TAA on the
//! finished HDR frame, before bloom and tone mapping. In the same place
//! [`crate::world::World::set_painted`] turns the view into an oil painting.
//!
//! `ENGINE_DOF=0` and `ENGINE_MOTION_BLUR=0` switch them off whatever the
//! game asked for, to compare; `=1` switches them on with the defaults
//! where the game set none.

use crate::error::{EngineError, EngineResult};

fn check(name: &str, v: f32, min: f32) -> EngineResult<f32> {
    if v.is_finite() && v >= min {
        Ok(v)
    } else {
        Err(EngineError::InvalidValue(format!(
            "{name} must be finite and >= {min}, got {v}"
        )))
    }
}

/// The whole view as an oil painting, for a moment out of the ordinary: a
/// step into a picture, a dream, a memory. While any of it shows, depth of
/// field and motion blur rest (paint has neither).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Painted {
    /// How much of the view is paint, 0 to 1. Between them the strokes go
    /// one by one, each whole, and leave the view itself.
    pub amount: f32,
    /// A broad stroke's width as a share of the view's height.
    pub stroke: f32,
    /// A colour the paint leans to, in linear light, and how much (0 to 1).
    pub wash: [f32; 3],
    pub wash_share: f32,
}

impl Default for Painted {
    fn default() -> Self {
        Self {
            amount: 1.0,
            stroke: 0.028,
            wash: [1.0; 3],
            wash_share: 0.0,
        }
    }
}

impl Painted {
    pub(crate) fn validate(&self) -> EngineResult<()> {
        check("Painted::amount", self.amount, 0.0)?;
        check("Painted::stroke", self.stroke, 0.002)?;
        check("Painted::wash_share", self.wash_share, 0.0)?;
        for c in self.wash {
            check("Painted::wash", c, 0.0)?;
        }
        Ok(())
    }
}

/// Depth of field: sharp within `range_m` of the focus distance, softer
/// the farther a surface is from it, up to `max_blur_px` (at a 1080 p
/// height; it scales with the window).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthOfField {
    /// Distance from the eye that is sharp, in metres. `None`: whatever is
    /// at the centre of the screen (a character creator, a dialogue).
    pub focus_m: Option<f32>,
    /// Depth around the focus that stays sharp, in metres (both sides).
    pub range_m: f32,
    /// How fast it softens past the range: metres to full blur.
    pub falloff_m: f32,
    /// Largest blur radius in pixels at 1080 p.
    pub max_blur_px: f32,
    /// Blur the near side too (things in front of the focus).
    pub near: bool,
}

impl Default for DepthOfField {
    fn default() -> Self {
        Self {
            focus_m: None,
            range_m: 1.0,
            falloff_m: 6.0,
            max_blur_px: 10.0,
            near: true,
        }
    }
}

impl DepthOfField {
    /// Sharp at `distance_m` from the eye.
    pub fn at(distance_m: f32) -> Self {
        Self {
            focus_m: Some(distance_m),
            ..Self::default()
        }
    }

    /// Sharp at whatever is at the centre of the screen.
    pub fn auto() -> Self {
        Self::default()
    }

    pub fn range(mut self, metres: f32) -> Self {
        self.range_m = metres;
        self
    }

    pub fn falloff(mut self, metres: f32) -> Self {
        self.falloff_m = metres;
        self
    }

    pub fn max_blur(mut self, pixels: f32) -> Self {
        self.max_blur_px = pixels;
        self
    }

    /// Only the far side blurs (portraits against a soft background).
    pub fn far_only(mut self) -> Self {
        self.near = false;
        self
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        if let Some(f) = self.focus_m {
            check("depth of field focus", f, 0.01)?;
        }
        check("depth of field range", self.range_m, 0.0)?;
        check("depth of field falloff", self.falloff_m, 0.01)?;
        check("depth of field max blur", self.max_blur_px, 0.0)?;
        if self.max_blur_px > 32.0 {
            return Err(EngineError::InvalidValue(format!(
                "depth of field max blur is at most 32 px, got {}",
                self.max_blur_px
            )));
        }
        Ok(())
    }
}

/// Motion blur: each pixel streaks along how far it moved on screen during
/// the shutter. Characters, crowds and moving meshes use their own motion
/// (with TAA on); everything else the camera's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionBlur {
    /// Share of the frame the shutter is open: 0.5 is a film camera's
    /// 180 degrees; 1 streaks the whole frame's motion.
    pub shutter: f32,
    /// Longest streak in pixels at 1080 p.
    pub max_px: f32,
    /// Blur from turning and moving the camera too (off: moving things only).
    pub camera: bool,
}

impl Default for MotionBlur {
    fn default() -> Self {
        Self {
            shutter: 0.5,
            max_px: 24.0,
            camera: true,
        }
    }
}

impl MotionBlur {
    pub fn shutter(mut self, share: f32) -> Self {
        self.shutter = share;
        self
    }

    pub fn max(mut self, pixels: f32) -> Self {
        self.max_px = pixels;
        self
    }

    /// Only things that move by themselves blur; the camera does not.
    pub fn objects_only(mut self) -> Self {
        self.camera = false;
        self
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        check("motion blur shutter", self.shutter, 0.0)?;
        if self.shutter > 1.0 {
            return Err(EngineError::InvalidValue(format!(
                "motion blur shutter is at most 1, got {}",
                self.shutter
            )));
        }
        check("motion blur max", self.max_px, 0.0)?;
        if self.max_px > 64.0 {
            return Err(EngineError::InvalidValue(format!(
                "motion blur max is at most 64 px, got {}",
                self.max_px
            )));
        }
        Ok(())
    }
}

/// `ENGINE_DOF` / `ENGINE_MOTION_BLUR`: `Some(false)` for 0 (off whatever
/// the game asked), `Some(true)` for 1 (on with the defaults where the game
/// set none), `None` when unset.
pub(crate) fn env_switch(name: &str) -> Option<bool> {
    crate::env::optional_flag(name).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_settings_refuse_bad_numbers() {
        assert!(DepthOfField::at(5.0).validate().is_ok());
        assert!(DepthOfField::at(-1.0).validate().is_err());
        assert!(DepthOfField::auto().max_blur(80.0).validate().is_err());
        assert!(MotionBlur::default().validate().is_ok());
        assert!(MotionBlur::default().shutter(1.5).validate().is_err());
        assert!(MotionBlur::default().max(f32::NAN).validate().is_err());
    }
}
