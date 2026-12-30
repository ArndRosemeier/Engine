//! Cheap solids: trunks, posts, rocks and boxes that stop walkers.
//!
//! Part of `impl World`, split from `world.rs` by topic. See [`crate::solids`].

use super::*;
use crate::solids::hull::{Shaped, SolidHull};
use crate::solids::{Solid, SolidsId};

impl World {
    /// Adds things that stop a walker, as shapes only: the trunks of trees
    /// drawn as LOD instances, fence posts, rocks, a camp's props. Bodies
    /// and characters bump into them (a collider is made for the ones near
    /// a body or character, and rays and a follow camera's pull-in find
    /// those); movers without physics ask [`Self::slide`]. Cheap: thousands
    /// cost a few pushes each, and no physics call.
    ///
    /// On streamed land use [`Tile::add_solid`](crate::stream::Tile::add_solid)
    /// instead: those come and go with their tile.
    pub fn add_solids(&mut self, solids: Vec<Solid>) -> EngineResult<SolidsId> {
        if let Some(bad) = solids.iter().find(|s| !s.is_valid()) {
            return Err(EngineError::InvalidValue(format!(
                "a solid needs a finite place and a size, got {bad:?}"
            )));
        }
        Ok(self.solids.add(solids, false))
    }

    /// Like [`Self::add_solids`], each with its true shape for bodies and
    /// characters: a rock half in the ground is met where it shows, not where
    /// a post round it would be. The post or box is what movers without
    /// physics go round.
    pub fn add_hulls(&mut self, hulls: Vec<(Solid, SolidHull, Place)>) -> EngineResult<SolidsId> {
        let shaped: Vec<Shaped> = (hulls.into_iter())
            .map(|(stands_for, hull, place)| Shaped {
                stands_for,
                hull,
                place,
            })
            .collect();
        if let Some(bad) = shaped.iter().find(|s| !s.is_valid()) {
            return Err(EngineError::InvalidValue(format!(
                "a hull needs a finite place and a size, got {:?} at {:?}",
                bad.stands_for, bad.place
            )));
        }
        Ok(self.solids.add_shaped(shaped, false))
    }

    /// Takes a set of solids away (whatever rested on them wakes and falls).
    pub fn remove_solids(&mut self, id: SolidsId) {
        if self.solids.remove(id) {
            self.physics.forget_solids(id);
        }
    }

    /// Where a walker of `radius` gets to when it goes from `from` towards
    /// `to` (both its feet): it slides along the solids in its way (trunks,
    /// fences, rocks, collider boxes) and stops where it is wedged. For
    /// things the game moves itself (mobs, animals), which have no
    /// character controller: `let next = world.slide(feet, feet + step, 0.4);`.
    /// The height is `to`'s (put it on the ground yourself); what blocks is
    /// what stands between a step and a head above `from`.
    ///
    /// Solids stand upright in the world. On the walls and the ceiling of a
    /// walk surface ([`Self::add_walk_surface`]) none counts, here and in the
    /// two below: only a character is stopped by them there.
    pub fn slide(&self, from: Vec3, to: Vec3, radius: f32) -> Vec3 {
        if self.on_a_wall(from) {
            return to;
        }
        let mut to = self.solids.slide(from, to, radius);
        for land in self.lands.iter().filter(|l| !l.solids.is_empty()) {
            if land.holds(from) {
                let (a, b) = (land.pose.to_local(from), land.pose.to_local(to));
                to = land.pose.to_world(land.solids.slide(a, b, radius));
            }
        }
        to
    }

    /// A free place for a walker of `radius` at or near `feet`: where to
    /// put someone who would otherwise arrive inside a trunk or a rock (a
    /// teleport, a spawn point from data). `feet` itself when it is free.
    /// On a wall or a ceiling to walk on: the ground there.
    pub fn free_place(&self, feet: Vec3, radius: f32) -> Vec3 {
        if self.on_a_wall(feet) {
            return self.walk_ground(feet).unwrap_or(feet);
        }
        let mut free = self.solids.free_near(feet, radius);
        for land in self.lands.iter().filter(|l| !l.solids.is_empty()) {
            if land.holds(feet) {
                let at = land.pose.to_local(free);
                free = land.pose.to_world(land.solids.free_near(at, radius));
            }
        }
        free
    }

    /// Is a walker of `radius` with its feet at `feet` inside a solid?
    pub fn solid_blocks(&self, feet: Vec3, radius: f32) -> bool {
        if self.on_a_wall(feet) {
            return false;
        }
        self.solids.blocks(feet, radius)
            || (self.lands.iter()).any(|l| {
                !l.solids.is_empty()
                    && l.holds(feet)
                    && l.solids.blocks(l.pose.to_local(feet), radius)
            })
    }

    /// The solids whose footprint comes within `radius` of `center`
    /// (whatever their height), without those on a land set down.
    pub fn solids_near(&self, center: Vec3, radius: f32) -> Vec<Solid> {
        self.solids.near(center, radius)
    }

    /// How many solids the world holds, and how many of them have a
    /// collider now (the ones near bodies and characters; collider boxes
    /// always have theirs and are not counted in the second number).
    pub fn solid_count(&self) -> (usize, usize) {
        (self.solids.len(), self.physics.solid_collider_count())
    }

    /// Enters a collider box into the index of solids (its collider is
    /// physics' own). Tilted boxes are ramps and stairs, walked on: they
    /// stay out.
    pub(crate) fn index_collider_box(&mut self, id: u32, place: &Place, pos: Vec3, half: Vec3) {
        if place.pitch_degrees.abs() > 1.0 || place.roll_degrees.abs() > 1.0 {
            return;
        }
        let set = self
            .solids
            .add(vec![Solid::cuboid(pos, half, place.yaw_degrees)], true);
        self.collider_box_solids.insert(id, set);
    }

    pub(crate) fn unindex_collider_box(&mut self, id: u32) {
        if let Some(set) = self.collider_box_solids.remove(&id) {
            self.solids.remove(set);
        }
    }
}
