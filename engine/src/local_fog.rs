//! Fog that sits in places: mist in a hollow, haze in a ruined hall, smoke
//! in a room, a fog bank over a lake.
//!
//! The world's haze and atmosphere fill all the air evenly; a [`LocalFog`]
//! is a box or an ellipsoid of fog of its own, seen from outside as well as
//! from inside. The GPU marches the view ray through it every frame, so the
//! fog is lit like a real medium: the sun lights it through its shadow
//! cascades (trees, walls and windows cast beams and shadows into it), the
//! sky and the light probes light it from all round, and lamps light the
//! fog around them, shadows included. It can thin with height (ground mist
//! that pools at the bottom of its box), fade out at its edges, and break
//! into drifting patches.
//!
//! This is not [`crate::FogVolume`]: that one changes the grade and the haze
//! while the camera is inside its box (a zone look); a local fog is a thing
//! in the world you can look at from afar.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World) -> EngineResult<()> {
//! // Morning mist lying 2 m deep in a 60 x 40 m hollow.
//! let mist = world.local_fog_mut().spawn(LocalFog::ground_mist((0.0, 0.0, 0.0), (60.0, 6.0, 40.0)))?;
//! // Dust hanging in a hall, for sunbeams through its windows.
//! world.local_fog_mut().spawn(LocalFog::haze((30.0, 4.0, 0.0), (12.0, 8.0, 20.0)).yaw(15.0))?;
//! // Fade the mist out as the morning goes.
//! if let Some(f) = world.local_fog_mut().get_mut(mist) {
//!     f.opacity = 0.5;
//! }
//! # Ok(()) }
//! ```
use crate::{Color, EngineError, EngineResult};
use glam::Vec3;

/// Most local fogs at once.
pub const MAX_LOCAL_FOGS: usize = 64;

/// The outline of a [`LocalFog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FogShape {
    /// A box, turned by `yaw` (rooms, halls, a valley floor).
    Box,
    /// An ellipsoid inside the same box (a fog bank, a cloud of dust).
    Ellipsoid,
}

/// A box or ellipsoid of fog in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalFog {
    pub shape: FogShape,
    /// The middle of the box (metres).
    pub center: Vec3,
    /// Half the box's width, height and depth before the turn (metres).
    pub half_size: Vec3,
    /// Turn about the vertical, in degrees (0: the box's depth runs along
    /// +Z, like a yaw everywhere else).
    pub yaw_deg: f32,
    /// How thick the fog is where it is thickest: light lost per metre.
    /// 0.02 is a light haze (things 150 m away fade out), 0.1 a fog you
    /// see about 30 m into, 0.4 a mist you can hardly see a hand through.
    /// See [`Self::visibility`].
    pub density: f32,
    /// The fog's colour where light falls on it (its albedo): near white
    /// for water mist, warm grey for dust, dark for soot.
    pub color: Color,
    /// Metres over which the fog thins by e (2.7 times) going up from the
    /// bottom of the box: 1.5 a ground mist lying on the grass; 0 the
    /// same all the way up.
    pub falloff_m: f32,
    /// Metres over which it fades in from each face of the box (or from
    /// the ellipsoid's surface), so it has no hard edge.
    pub edge_m: f32,
    /// How broken it is: 0 even, 1 drifting patches with clear gaps.
    pub patchiness: f32,
    /// The size of the patches (metres).
    pub patch_m: f32,
    /// How the patches drift (m/s): the wind.
    pub wind: Vec3,
    /// How much the fog glows toward the light (0 the same all round, 0.8
    /// strongly forward): looking into the sun through mist.
    pub forward: f32,
    /// Light the fog gives off itself (linear, like emission): marsh
    /// glow, a cursed mist. Black for none.
    pub glow: Color,
    /// Fades the whole fog (0 gone, 1 full).
    pub opacity: f32,
    /// Varies the patches between fogs that look alike.
    pub seed: u32,
}

impl LocalFog {
    /// A box of even fog, `size` metres wide, high and deep, standing on
    /// nothing in particular: the base of the presets.
    pub fn new(center: impl Into<Vec3>, size: impl Into<Vec3>) -> Self {
        Self {
            shape: FogShape::Box,
            center: center.into(),
            half_size: size.into() * 0.5,
            yaw_deg: 0.0,
            density: 0.08,
            color: Color::rgb(222, 226, 232),
            falloff_m: 0.0,
            edge_m: 2.0,
            patchiness: 0.3,
            patch_m: 6.0,
            wind: Vec3::new(0.4, 0.0, 0.15),
            forward: 0.5,
            glow: Color::rgb(0, 0, 0),
            opacity: 1.0,
            seed: 1,
        }
    }

    /// Mist lying on the ground: thick at the bottom of the box, thinning
    /// within a metre or two, in drifting patches. Put the box's bottom at
    /// or a little below the ground (`center` is the box's middle).
    pub fn ground_mist(center: impl Into<Vec3>, size: impl Into<Vec3>) -> Self {
        let size: Vec3 = size.into();
        Self {
            density: 0.22,
            falloff_m: 1.6,
            edge_m: (size.x.min(size.z) * 0.2).clamp(1.0, 12.0),
            patchiness: 0.55,
            patch_m: 7.0,
            wind: Vec3::new(0.35, 0.0, 0.12),
            forward: 0.55,
            ..Self::new(center, size)
        }
    }

    /// Thin dust or haze hanging in still air (a hall, a crypt, a forest
    /// glade): little you notice until a sunbeam or a lamp crosses it.
    pub fn haze(center: impl Into<Vec3>, size: impl Into<Vec3>) -> Self {
        let size: Vec3 = size.into();
        Self {
            density: 0.035,
            color: Color::rgb(226, 214, 192),
            edge_m: (size.min_element() * 0.15).clamp(0.5, 6.0),
            patchiness: 0.25,
            patch_m: 4.0,
            wind: Vec3::new(0.05, 0.02, 0.0),
            forward: 0.65,
            ..Self::new(center, size)
        }
    }

    /// A fog bank: a soft ellipsoid of thick fog (over a lake, in a pass).
    pub fn bank(center: impl Into<Vec3>, size: impl Into<Vec3>) -> Self {
        let size: Vec3 = size.into();
        Self {
            shape: FogShape::Ellipsoid,
            density: 0.12,
            edge_m: size.min_element() * 0.3,
            patchiness: 0.45,
            patch_m: (size.min_element() * 0.3).clamp(3.0, 40.0),
            wind: Vec3::new(0.6, 0.0, 0.2),
            ..Self::new(center, size)
        }
    }

    /// Smoke filling a room or hanging under a ceiling: grey, thicker at
    /// the top (`falloff_m` counts down from the top for smoke; see
    /// [`Self::rising`]).
    pub fn smoke(center: impl Into<Vec3>, size: impl Into<Vec3>) -> Self {
        let size: Vec3 = size.into();
        Self {
            density: 0.12,
            color: Color::rgb(120, 116, 112),
            edge_m: (size.min_element() * 0.15).clamp(0.5, 4.0),
            patchiness: 0.4,
            patch_m: 2.5,
            wind: Vec3::new(0.1, 0.05, 0.0),
            forward: 0.4,
            ..Self::new(center, size)
        }
    }

    /// The fog's thickness as how far you see into it: things `metres`
    /// away have all but vanished (98% gone).
    pub fn visibility(mut self, metres: f32) -> Self {
        self.density = 3.9 / metres.max(0.01);
        self
    }
    pub fn ellipsoid(mut self) -> Self {
        self.shape = FogShape::Ellipsoid;
        self
    }
    pub fn yaw(mut self, degrees: f32) -> Self {
        self.yaw_deg = degrees;
        self
    }
    pub fn density(mut self, v: f32) -> Self {
        self.density = v;
        self
    }
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
    /// Thins by e every `metres` going up from the bottom (0: even).
    pub fn falloff(mut self, metres: f32) -> Self {
        self.falloff_m = metres;
        self
    }
    /// Thickest at the top of the box and thinning downward (smoke under
    /// a ceiling): a negative falloff.
    pub fn rising(mut self, metres: f32) -> Self {
        self.falloff_m = -metres.abs();
        self
    }
    pub fn edge(mut self, metres: f32) -> Self {
        self.edge_m = metres;
        self
    }
    pub fn patchiness(mut self, v: f32) -> Self {
        self.patchiness = v;
        self
    }
    pub fn patch_size(mut self, metres: f32) -> Self {
        self.patch_m = metres;
        self
    }
    pub fn wind(mut self, v: impl Into<Vec3>) -> Self {
        self.wind = v.into();
        self
    }
    pub fn forward(mut self, v: f32) -> Self {
        self.forward = v;
        self
    }
    pub fn glow(mut self, color: Color) -> Self {
        self.glow = color;
        self
    }
    pub fn opacity(mut self, v: f32) -> Self {
        self.opacity = v;
        self
    }
    pub fn seed(mut self, v: u32) -> Self {
        self.seed = v;
        self
    }

    /// The farthest the fog reaches from its centre.
    pub fn reach(&self) -> f32 {
        self.half_size.length()
    }

    /// Whether `p` is inside the box (or the ellipsoid).
    pub fn contains(&self, p: Vec3) -> bool {
        let q = self.local(p);
        match self.shape {
            FogShape::Box => q.abs().cmple(self.half_size).all(),
            FogShape::Ellipsoid => (q / self.half_size).length_squared() <= 1.0,
        }
    }

    /// `p` in the box's own frame (centre at the origin, unturned).
    pub fn local(&self, p: Vec3) -> Vec3 {
        let o = p - self.center;
        let (s, c) = self.yaw_deg.to_radians().sin_cos();
        // Yaw turns +Z toward +X; undo it.
        Vec3::new(o.x * c - o.z * s, o.y, o.x * s + o.z * c)
    }

    pub fn validate(&self) -> EngineResult<()> {
        let numbers = [
            self.yaw_deg,
            self.density,
            self.falloff_m,
            self.edge_m,
            self.patchiness,
            self.patch_m,
            self.forward,
            self.opacity,
        ];
        if !self.center.is_finite()
            || !self.half_size.is_finite()
            || !self.wind.is_finite()
            || numbers.iter().any(|v| !v.is_finite())
        {
            return Err(EngineError::InvalidValue(
                "local fog: every number must be finite".into(),
            ));
        }
        if self.half_size.min_element() < 0.05 || self.half_size.max_element() > 20_000.0 {
            return Err(EngineError::InvalidValue(format!(
                "local fog size must be 0.1 m to 40 km on each side, got {}",
                self.half_size * 2.0
            )));
        }
        if !(0.0..=10.0).contains(&self.density) {
            return Err(EngineError::InvalidValue(format!(
                "local fog density must be 0 to 10 per metre, got {}",
                self.density
            )));
        }
        if self.edge_m < 0.0 || self.patch_m <= 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "local fog edge must not be negative and patch size above 0, got {} and {}",
                self.edge_m, self.patch_m
            )));
        }
        if !(0.0..=1.0).contains(&self.patchiness)
            || !(0.0..=1.0).contains(&self.opacity)
            || !(-0.9..=0.95).contains(&self.forward)
        {
            return Err(EngineError::InvalidValue(format!(
                "local fog patchiness and opacity must be 0 to 1 and forward -0.9 to 0.95, got {}, {}, {}",
                self.patchiness, self.opacity, self.forward
            )));
        }
        Ok(())
    }
}

/// A fog made with [`LocalFogs::spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LocalFogId(u64);

/// The world's local fogs (`World::local_fog_mut`).
#[derive(Debug, Default)]
pub struct LocalFogs {
    items: Vec<(LocalFogId, LocalFog)>,
    next: u64,
}

impl LocalFogs {
    pub fn spawn(&mut self, fog: LocalFog) -> EngineResult<LocalFogId> {
        fog.validate()?;
        if self.items.len() >= MAX_LOCAL_FOGS {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_LOCAL_FOGS} local fogs at once: remove ones far away"
            )));
        }
        self.next += 1;
        let id = LocalFogId(self.next);
        self.items.push((id, fog));
        Ok(id)
    }

    /// Replace a fog's settings (checked; an unknown id is an error).
    pub fn set(&mut self, id: LocalFogId, fog: LocalFog) -> EngineResult<()> {
        fog.validate()?;
        match self.items.iter_mut().find(|(i, _)| *i == id) {
            Some((_, f)) => {
                *f = fog;
                Ok(())
            }
            None => Err(EngineError::InvalidValue(format!(
                "local fog {id:?} does not exist (removed?)"
            ))),
        }
    }

    /// Change a fog in place. Values are checked when it is drawn: a bad
    /// one hides the fog for that frame.
    pub fn get_mut(&mut self, id: LocalFogId) -> Option<&mut LocalFog> {
        self.items
            .iter_mut()
            .find(|(i, _)| *i == id)
            .map(|(_, f)| f)
    }

    pub fn get(&self, id: LocalFogId) -> Option<&LocalFog> {
        self.items.iter().find(|(i, _)| *i == id).map(|(_, f)| f)
    }

    pub fn remove(&mut self, id: LocalFogId) -> bool {
        let before = self.items.len();
        self.items.retain(|(i, _)| *i != id);
        before != self.items.len()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (LocalFogId, &LocalFog)> {
        self.items.iter().map(|(i, f)| (*i, f))
    }

    /// Every fog that is valid and visible, for the renderer.
    pub(crate) fn visible(&self) -> impl Iterator<Item = (LocalFogId, &LocalFog)> {
        self.iter()
            .filter(|(_, f)| f.opacity > 0.0 && f.density > 0.0 && f.validate().is_ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_fogs_spawn_change_and_go() {
        let mut fogs = LocalFogs::default();
        let a = fogs
            .spawn(LocalFog::ground_mist(Vec3::ZERO, (40.0, 6.0, 30.0)))
            .unwrap();
        let b = fogs
            .spawn(LocalFog::haze((10.0, 3.0, 0.0), (8.0, 6.0, 12.0)).yaw(30.0))
            .unwrap();
        assert_ne!(a, b);
        fogs.get_mut(a).unwrap().density = 0.3;
        assert_eq!(fogs.get(a).unwrap().density, 0.3);
        // A broken value hides the fog instead of reaching the GPU.
        fogs.get_mut(b).unwrap().half_size.x = f32::NAN;
        assert_eq!(fogs.visible().count(), 1);
        assert!(fogs.remove(a));
        assert!(!fogs.remove(a));
        assert!(fogs.set(a, LocalFog::new(Vec3::ZERO, Vec3::ONE)).is_err());
        assert!(fogs
            .spawn(LocalFog::new(Vec3::ZERO, (0.0, 1.0, 1.0)))
            .is_err());
        assert!(fogs
            .spawn(LocalFog::new(Vec3::ZERO, Vec3::ONE).patchiness(2.0))
            .is_err());
    }

    #[test]
    fn a_turned_box_holds_what_it_covers() {
        // 20 m along its depth, 2 m across, turned to run along +X.
        let fog = LocalFog::new(Vec3::ZERO, (2.0, 4.0, 20.0)).yaw(90.0);
        assert!(fog.contains(Vec3::new(9.0, 0.0, 0.0)));
        assert!(!fog.contains(Vec3::new(0.0, 0.0, 9.0)));
        let bank = LocalFog::bank(Vec3::ZERO, (10.0, 10.0, 10.0));
        assert!(bank.contains(Vec3::new(4.9, 0.0, 0.0)));
        assert!(!bank.contains(Vec3::new(4.0, 4.0, 0.0)));
        // Visibility is the distance light falls to 2%.
        let v = LocalFog::new(Vec3::ZERO, Vec3::ONE).visibility(39.0);
        assert!((v.density - 0.1).abs() < 1e-6);
    }
}
