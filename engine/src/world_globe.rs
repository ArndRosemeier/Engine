//! A planet of full size in the world ([`crate::globe`]).

use crate::camera::Camera;
use crate::error::{EngineError, EngineResult};
use crate::globe::sky_map::{CloudJob, CloudMap};
use crate::globe::tree::{CloudFrame, GlobeFrame, Look, Tree, Upload};
use crate::globe::{Globe, GlobePlace};
use crate::world::World;
use glam::{DQuat, DVec3, Mat4, Vec3};
use std::sync::Arc;

/// Above this the air is the globe's alone; below [`LOW_M`] the light, the
/// haze and the weather are the world's.
const HIGH_M: f64 = 26_000.0;
const LOW_M: f64 = 9_000.0;
/// From here to there the globe's own air takes over what one sees of the
/// sky, while streamed land keeps the world's haze. The world's sky ends at
/// the level, and from high up the horizon lies degrees below it.
const SKY_M: (f64, f64) = (1_500.0, 6_000.0);

/// The world's globe, and what the last look at it gave.
pub(crate) struct GlobeState {
    tree: Tree,
    place: GlobePlace,
    /// Where it was in the last frame, in this frame's world.
    before: Option<GlobePlace>,
    drawn_at: Option<GlobePlace>,
    air: Option<Arc<crate::atmosphere::GlobeAir>>,
    frame: Option<GlobeFrame>,
    clouds: Clouds,
}

enum Clouds {
    None,
    Coming(CloudJob),
    There(Arc<CloudMap>),
}

impl Clouds {
    fn map(&mut self, wait: bool) -> Option<Arc<CloudMap>> {
        if let Self::Coming(job) = self {
            *self = Self::There(Arc::new(job.take(wait)?));
        }
        match self {
            Self::There(map) => Some(map.clone()),
            _ => None,
        }
    }
}

impl std::fmt::Debug for GlobeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobeState")
            .field("globe", self.tree.globe())
            .field("place", &self.place)
            .finish_non_exhaustive()
    }
}

impl GlobeState {
    pub(crate) fn take_uploads(&mut self) -> Vec<Upload> {
        std::mem::take(&mut self.tree.uploads)
    }
}

impl World {
    /// Put a planet of full size into the world, or take it away. Its ground
    /// is drawn from orbit down to where streamed land takes over; the air
    /// round it is the world's [`crate::atmosphere::Atmosphere`] (none: it
    /// has none), the sun the first of the space sky's
    /// ([`World::set_space_sky`]) or the physical sky's. Say where it is with
    /// [`World::place_globe`]. See [`crate::globe`].
    pub fn set_globe(&mut self, globe: Option<Globe>) -> EngineResult<()> {
        if let Some(g) = &globe {
            g.validate()?;
        }
        self.globe = globe.map(|g| {
            let below = DVec3::NEG_Y * (g.radius_m() * 3.0);
            Box::new(GlobeState {
                place: GlobePlace::new(below, DQuat::IDENTITY),
                clouds: match g.land.has_clouds() {
                    true => Clouds::Coming(CloudJob::start(&g.land)),
                    false => Clouds::None,
                },
                tree: Tree::new(g),
                before: None,
                drawn_at: None,
                air: None,
                frame: None,
            })
        });
        self.sky_ticked = None;
        Ok(())
    }

    /// The planet of [`World::set_globe`].
    pub fn globe(&self) -> Option<&Globe> {
        self.globe.as_ref().map(|g| g.tree.globe())
    }

    /// Where the planet is now. In flight that comes from whatever keeps the
    /// ship near the world's middle, on the ground from
    /// [`crate::globe::Chart::place`]. Set it each frame.
    pub fn place_globe(&mut self, place: GlobePlace) -> EngineResult<()> {
        let fine = place.middle.is_finite() && place.turn.is_finite();
        let Some(globe) = self.globe.as_mut().filter(|_| fine) else {
            return Err(EngineError::InvalidValue(match fine {
                true => "place_globe: the world has no globe (World::set_globe)".into(),
                false => "place_globe: every number must be finite".into(),
            }));
        };
        globe.place = GlobePlace::new(place.middle, place.turn);
        Ok(())
    }

    pub fn globe_place(&self) -> Option<GlobePlace> {
        self.globe.as_ref().map(|g| g.place)
    }

    /// Metres from the camera down to the planet's radius (its sea).
    pub fn globe_altitude(&self) -> Option<f64> {
        let g = self.globe.as_ref()?;
        let eye = crate::space_sky::world_eye(self.camera().eye(), self.render_origin());
        Some(g.place.to_planet(eye).length() - g.tree.globe().radius_m())
    }

    /// Whether the planet is still being made finer for where the camera is.
    pub fn globe_pending(&self) -> bool {
        self.globe.as_ref().is_some_and(|g| g.tree.is_behind())
    }

    /// Make the planet as fine as it is drawn from here, now: behind a
    /// loading screen, before the first frame.
    pub fn prepare_globe(&mut self) {
        // Wide enough for any window.
        self.look_at_globe(true, 2.4);
    }

    /// The world's middle moved: everything was placed anew, by `old_to_new`.
    /// What the engine keeps of the last frame's view goes along, so the
    /// picture does not smear or jump. Call it in the frame that places
    /// things and the camera anew.
    pub fn carry_view(&mut self, old_to_new: Mat4) -> EngineResult<()> {
        if !old_to_new.is_finite() || old_to_new.determinant().abs() < 1e-6 {
            return Err(EngineError::InvalidValue(
                "carry_view: not a move that can be taken back".into(),
            ));
        }
        self.view_carried = old_to_new * self.view_carried;
        if let Some(was) = self.globe.as_mut().and_then(|g| g.drawn_at.as_mut()) {
            let (_, turn, _) = old_to_new.as_dmat4().to_scale_rotation_translation();
            *was = GlobePlace::new(
                old_to_new.as_dmat4().transform_point3(was.middle),
                turn * was.turn,
            );
        }
        Ok(())
    }

    /// How the world's own middle moved since the last drawn frame.
    pub(crate) fn take_view_carried(&mut self) -> Option<Mat4> {
        let m = std::mem::replace(&mut self.view_carried, Mat4::IDENTITY);
        (m != Mat4::IDENTITY).then_some(m)
    }

    pub(crate) fn globe_state_mut(&mut self) -> Option<&mut GlobeState> {
        self.globe.as_deref_mut()
    }

    pub(crate) fn globe_frame(&self) -> Option<GlobeFrame> {
        self.globe.as_ref()?.frame.clone()
    }

    /// How high the eye is in the air.
    pub(crate) fn air_altitude(&self) -> f32 {
        match self.globe_altitude() {
            Some(high) => high.max(0.0) as f32,
            None => self.camera().eye().y.max(0.0),
        }
    }

    /// The camera, able to see as far as the globe goes.
    pub(crate) fn to_the_globes_edge(&self, camera: Camera) -> Camera {
        let Some(f) = self.globe.as_ref().and_then(|g| g.frame.as_ref()) else {
            return camera;
        };
        let (r, high) = (f.radius, f.altitude.max(0.0) + 10_000.0);
        // To the horizon and past it, where high ground still looks over.
        let edge = (high * (2.0 * r + high)).sqrt() + (2.0 * r * 10_000.0).sqrt();
        let far = (edge * 1.05).max(f64::from(camera.far())) as f32;
        let (fov, near) = (camera.fov_y_degrees(), camera.near());
        camera.with_lens(fov, near, far)
    }

    /// How the globe moved since the last frame, for what is kept of it.
    pub(crate) fn globe_move(&self) -> Option<crate::lands::LandMove> {
        let g = self.globe.as_ref()?;
        let (now, was) = (g.place, g.before?);
        if now == was {
            return None;
        }
        let turn = was.turn * now.turn.conjugate();
        let back = glam::DMat4::from_rotation_translation(turn, was.middle - turn * now.middle);
        let reach = g.tree.globe().radius_m() + f64::from(g.tree.globe().land.highest_m());
        Some(crate::lands::LandMove {
            reach: now.middle.as_vec3().extend(reach as f32),
            back: back.as_mat4(),
        })
    }

    /// Whether the planet has clouds, which then are the sky's.
    pub(crate) fn globe_has_clouds(&self) -> bool {
        self.globe
            .as_ref()
            .is_some_and(|g| !matches!(g.clouds, Clouds::None))
    }

    /// Towards the sun that lights the globe.
    fn globe_sun(&self) -> Vec3 {
        let own = self
            .space_sky()
            .and_then(|s| s.suns.first())
            .map(|s| s.toward);
        own.or_else(|| self.physical_sky().map(|s| s.sun()))
            .unwrap_or(self.light().direction)
            .normalize_or(Vec3::Y)
    }

    /// Before the sky: with a globe the sky's sun is space's, and space shows
    /// by how high the eye is.
    pub(crate) fn tick_globe_sky(&mut self) {
        let Some(altitude) = self.globe_altitude() else {
            return;
        };
        let sun = self.globe_sun();
        let thin = crate::ease::smoothstep(LOW_M, HIGH_M, altitude) as f32;
        if let Some(sky) = self.space_sky.as_mut() {
            let air = match self.atmosphere.is_some() && self.physical_sky.is_some() {
                true => 1.0 - thin,
                false => 0.0,
            };
            if sky.air != air {
                Arc::make_mut(sky).air = air;
                self.sky_ticked = None;
            }
            if let Some(physical) = self.physical_sky.as_mut() {
                physical.toward = Some(sun);
            }
        }
    }

    /// After the sky: choose what of the planet is drawn.
    pub(crate) fn tick_globe(&mut self, aspect: f32) {
        self.look_at_globe(crate::verify::steady_frames(), aspect);
    }

    fn look_at_globe(&mut self, all: bool, aspect: f32) {
        let Some(mut g) = self.globe.take() else {
            return;
        };
        let air = self.atmosphere();
        if g.air.as_ref().map(|a| a.air) != air {
            g.air = self.atmosphere.as_ref().map(|a| Arc::new(a.globe_air()));
        }
        let camera = self.camera();
        let eye = crate::space_sky::world_eye(camera.eye(), self.render_origin());
        let from = g.place.to_planet(eye);
        let inward = g.place.turn.conjugate().as_quat();
        let reach = self.stream().map_or(0.0, |s| s.laid_reach());
        let radius = g.tree.globe().radius_m();
        let look = Look {
            eye: from,
            sides: camera.sides(aspect).map(|s| inward * s),
            covered_m: f64::from(reach) * 0.8,
            time: self.time(),
        };
        g.tree.look(&look, all);
        g.before = g.drawn_at.replace(g.place);
        let altitude = from.length() - radius;
        let like = g.tree.globe().clouds;
        let clouds = g.clouds.map(all).map(|map| CloudFrame {
            map,
            like,
            eye: {
                let period = f64::from(like.size_m) * 8.0;
                let wind = DVec3::new(f64::from(like.wind[0]), 0.0, f64::from(like.wind[1]));
                let at = (from - wind * f64::from(self.time())) / period;
                // Whole turns of the slowest noise, which repeats after 8.
                at.map(|v| v.rem_euclid(8.0)).as_vec3()
            },
        });
        g.frame = Some(GlobeFrame {
            place: GlobePlace {
                middle: g.place.middle - eye,
                turn: g.place.turn,
            },
            radius,
            detail: g.tree.globe().detail,
            sea: g.tree.globe().land.has_sea(),
            water: g.tree.globe().water,
            altitude,
            up: (g.place.turn * from.normalize_or(DVec3::Y)).as_vec3(),
            sun: self.globe_sun(),
            own_sky: self.space_sky().map_or(1.0, |s| {
                let high = crate::ease::smoothstep(SKY_M.0, SKY_M.1, altitude) as f32;
                (1.0 - s.air).max(high)
            }),
            ground_reach: reach,
            draws: Arc::new(g.tree.draws.clone()),
            air: g.air.clone(),
            clouds,
        });
        self.globe = Some(g);
    }
}
