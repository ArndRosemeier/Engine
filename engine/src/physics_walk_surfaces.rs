//! The walk surfaces a world holds ([`crate::walk_surface`]).

use crate::walk_surface::{Underfoot, WalkSurface, WalkSurfaceId};
use glam::Vec3;
use std::{collections::BTreeMap, sync::Arc};

/// Where two reach, the one that was added first counts.
#[derive(Default)]
pub(crate) struct WalkSurfaces {
    all: BTreeMap<u32, Arc<dyn WalkSurface>>,
    next: u32,
}

impl WalkSurfaces {
    pub fn add(&mut self, surface: Arc<dyn WalkSurface>) -> WalkSurfaceId {
        let id = WalkSurfaceId(self.next);
        self.next += 1;
        self.all.insert(id.0, surface);
        id
    }

    pub fn remove(&mut self, id: WalkSurfaceId) -> bool {
        self.all.remove(&id.0).is_some()
    }

    pub fn at(&self, p: Vec3) -> Option<(&Arc<dyn WalkSurface>, Underfoot)> {
        (self.all.values()).find_map(|s| s.underfoot(p).map(|u| (s, u)))
    }

    pub fn underfoot(&self, p: Vec3) -> Option<Underfoot> {
        self.at(p).map(|(_, u)| u)
    }

    pub fn way_on(&self, feet: Vec3) -> Option<Vec3> {
        self.at(feet)?.0.way_on(feet)
    }

    pub fn on_the_ground(&self, p: Vec3) -> Option<Vec3> {
        self.at(p)?.0.on_the_ground(p)
    }
}
