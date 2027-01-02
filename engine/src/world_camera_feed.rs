//! A camera whose live picture is shown on things in the world: the screen
//! in front of a pilot, a door camera, a rear mirror, a monitor wall.
//!
//! Part of `impl World`, split from `world.rs` by topic.
//!
//! The picture is an ordinary texture that the engine draws anew from the
//! feed's own camera, with its own lens, before it draws the scene: sky,
//! land, sea, clouds, buildings and bodies of the space the player is in.
//! Grass, particles and spell effects are left out of it, and so is what
//! would be a speck of under three pixels in it. It holds the
//! scene's light as it is, so a screen that gives it back as emission is as
//! bright as a window; a custom material may draw marks over it.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World, screen: EntityId, nose: Vec3, ahead: Vec3) -> EngineResult<()> {
//! // Once: the picture, hung on a mesh with uv 0..1 (v = 0 at the top).
//! let picture = world.create_feed_texture(1536, 512)?;
//! world.set_entity_texture(screen, picture)?;
//! // Each frame: where the camera is and where it looks.
//! world.set_camera_feed(Some(CameraFeed::new(picture, nose, nose + ahead).fov(40.0)))?;
//! # Ok(()) }
//! ```

use super::*;

/// The largest side of a feed's picture, pixels.
const MAX_SIDE: u32 = 4096;

/// A live picture for a texture of [`World::create_feed_texture`]
/// (see the module).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraFeed {
    /// The picture it draws into.
    pub picture: TextureId,
    /// Where it stands and what it looks at.
    pub eye: Vec3,
    pub target: Vec3,
    /// Which way is up in the picture.
    pub up: Vec3,
    /// How much it sees from top to bottom, degrees; its picture's shape
    /// says how much from side to side.
    pub fov_y_deg: f32,
    /// How close things may come before they are cut off, metres.
    pub near_m: f32,
    /// Drawn every frame (1), every second one (2), ... The picture stands
    /// still between.
    pub every: u32,
    /// Draw it with four times the pixels and shrink that: smooth edges, and
    /// thin things that stay. It costs the card's pixels, not the processor.
    pub smooth: bool,
}

impl CameraFeed {
    /// From `eye` at `target`, upright, 45 degrees high, drawn every frame.
    pub fn new(picture: TextureId, eye: impl Into<Vec3>, target: impl Into<Vec3>) -> Self {
        Self {
            picture,
            eye: eye.into(),
            target: target.into(),
            up: Vec3::Y,
            fov_y_deg: 45.0,
            near_m: 0.3,
            every: 1,
            smooth: false,
        }
    }

    /// See [`Self::up`].
    pub fn up(mut self, up: Vec3) -> Self {
        self.up = up;
        self
    }

    /// See [`Self::fov_y_deg`].
    pub fn fov(mut self, degrees: f32) -> Self {
        self.fov_y_deg = degrees;
        self
    }

    /// See [`Self::near_m`].
    pub fn near(mut self, metres: f32) -> Self {
        self.near_m = metres;
        self
    }

    /// See [`Self::every`].
    pub fn every(mut self, frames: u32) -> Self {
        self.every = frames;
        self
    }

    /// See [`Self::smooth`].
    pub fn smooth(mut self, smooth: bool) -> Self {
        self.smooth = smooth;
        self
    }

    /// The camera it draws with, seeing as far as `far` metres. Use
    /// [`Camera::view_projection`] with the picture's width over its height
    /// to find where a place in the world shows in it.
    pub fn camera(&self, far: f32) -> Camera {
        let far = far.max(self.near_m * 2.0);
        Camera::from_parts(
            self.eye,
            self.target,
            self.up,
            self.fov_y_deg,
            self.near_m,
            far,
        )
    }

    fn check(&self) -> EngineResult<()> {
        let look = self.target - self.eye;
        let places = self.eye.is_finite() && look.is_finite() && self.up.is_finite();
        let across = look
            .normalize_or_zero()
            .cross(self.up.normalize_or_zero())
            .length();
        let lens = self.fov_y_deg > 0.5 && self.fov_y_deg < 170.0;
        if !(places && across > 1e-3 && lens && self.near_m > 0.0 && self.near_m.is_finite()) {
            return Err(EngineError::InvalidValue(format!(
                "a camera feed needs a target apart from its eye, an up across its look, \
                 a lens of 0.5 to 170 degrees and a near distance above 0, got {self:?}"
            )));
        }
        if self.every == 0 {
            return Err(EngineError::InvalidValue(
                "a camera feed is drawn every frame (1) or every few, not every 0".into(),
            ));
        }
        Ok(())
    }
}

impl World {
    /// A picture of `width` x `height` pixels for [`Self::set_camera_feed`],
    /// black until a feed draws it. Show it with
    /// [`Self::set_entity_texture`]. A feed's edges are not smoothed over
    /// time as the scene's are: ask for [`CameraFeed::smooth`] where it shows.
    pub fn create_feed_texture(&mut self, width: u32, height: u32) -> EngineResult<TextureId> {
        if width.min(height) == 0 || width.max(height) > MAX_SIDE {
            return Err(EngineError::InvalidValue(format!(
                "a feed's picture has 1 to {MAX_SIDE} pixels a side, got {width}x{height}"
            )));
        }
        let id = self.create_texture_rgba(1, 1, vec![0, 0, 0, 255])?;
        self.feed_textures.insert(id, [width, height]);
        Ok(id)
    }

    /// Draw `feed` into its picture from now on, or nothing (`None`: the
    /// picture keeps what it showed). One feed at a time; set it every frame
    /// for a camera that moves. It is a second view of the world and costs
    /// like one, less its smaller size: nothing is drawn while no body that
    /// shows the picture is in view.
    pub fn set_camera_feed(&mut self, feed: Option<CameraFeed>) -> EngineResult<()> {
        if let Some(f) = &feed {
            f.check()?;
            if !self.feed_textures.contains_key(&f.picture) {
                return Err(EngineError::InvalidValue(format!(
                    "set_camera_feed: {} was not made with create_feed_texture",
                    f.picture
                )));
            }
        }
        self.camera_feed = feed;
        Ok(())
    }

    /// The feed drawn now, if any.
    pub fn camera_feed(&self) -> Option<CameraFeed> {
        self.camera_feed
    }

    /// The pixels of a feed's picture; `None` for any other texture.
    pub(crate) fn feed_size(&self, id: TextureId) -> Option<[u32; 2]> {
        self.feed_textures.get(&id).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_feed_needs_a_picture_of_its_own_and_a_way_to_look() {
        let mut world = World::new();
        let plain = world.create_texture_rgba(1, 1, vec![0; 4]).unwrap();
        let picture = world.create_feed_texture(64, 32).unwrap();
        assert!(world.create_feed_texture(0, 32).is_err());
        assert!(world.create_feed_texture(64, MAX_SIDE + 1).is_err());

        let look = |p| CameraFeed::new(p, Vec3::ZERO, Vec3::Z);
        assert!(world.set_camera_feed(Some(look(plain))).is_err());
        assert!(world
            .set_camera_feed(Some(look(picture).up(Vec3::Z)))
            .is_err());
        assert!(world.set_camera_feed(Some(look(picture).every(0))).is_err());
        assert!(world
            .set_camera_feed(Some(look(picture).fov(f32::NAN)))
            .is_err());
        assert_eq!(world.camera_feed(), None);

        // Straight down, as for a landing, with the nose up in the picture.
        let down = CameraFeed::new(picture, Vec3::ZERO, Vec3::NEG_Y).up(Vec3::Z);
        world.set_camera_feed(Some(down)).unwrap();
        assert_eq!(world.camera_feed(), Some(down));
        let at = down
            .camera(1000.0)
            .view_projection(2.0)
            .project_point3(Vec3::new(0.0, -10.0, 2.0));
        assert!(
            at.x.abs() < 1e-5 && at.y > 0.1,
            "ahead shows above the middle: {at}"
        );
    }
}
