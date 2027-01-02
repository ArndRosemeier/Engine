//! Which shadow casters stand still on something that moves: the walls and
//! furniture of a ship under way, seen from a lamp in one of its rooms.
//!
//! Such a lamp's shadow map stays right while the ship flies, as long as
//! nothing moves aboard. So each sync compares where a caster stands on its
//! carrier (the topmost thing it hangs on) with where it stood when it last
//! moved there, and the lamps' maps are kept by that (`clean_lamp_layers` in
//! `renderer_shadows.rs`). Only the carriers of lamps with shadows are followed.

use super::BatchSlot;
use crate::fast_map::HashMap;
use crate::world::{Entity, EntityId, World};
use glam::{Mat4, Vec4Swizzles};

/// Where one caster stands on its carrier, as of its last move aboard.
struct Stand {
    carrier: EntityId,
    places: Vec<Mat4>,
    /// The frame it last moved aboard, or got another shape.
    moved: u64,
}

#[derive(Default)]
pub(super) struct Carried {
    /// The way from the world into each carrier's own metres.
    ways: HashMap<EntityId, Mat4>,
    /// The frame each carrier last moved.
    moved: HashMap<EntityId, u64>,
    stands: HashMap<EntityId, Stand>,
    /// The same for a whole batch, when all of it stands on one carrier.
    batches: HashMap<EntityId, (EntityId, u64)>,
}

/// A carrier that has not moved for so many frames stands.
const STANDS_AFTER: u64 = 20;

impl Carried {
    /// Take this frame's carriers; what stood on another is forgotten.
    pub fn begin(&mut self, carriers: impl Iterator<Item = (EntityId, Mat4)>, frame: u64) {
        let had = self.ways.len();
        let mut kept = 0;
        let mut ways = HashMap::default();
        for (id, m) in carriers {
            let way = m.inverse();
            if self.ways.get(&id).is_some_and(|was| *was != way) {
                self.moved.insert(id, frame);
            }
            if ways.insert(id, way).is_none() {
                kept += usize::from(self.ways.contains_key(&id));
            }
        }
        self.ways = ways;
        if kept < had {
            let ways = &self.ways;
            self.stands.retain(|_, s| ways.contains_key(&s.carrier));
            self.batches.retain(|_, (c, _)| ways.contains_key(c));
            self.moved.retain(|c, _| ways.contains_key(c));
        }
    }

    /// Whether `carrier` moved lately.
    pub fn under_way(&self, carrier: EntityId, frame: u64) -> bool {
        (self.moved.get(&carrier)).is_some_and(|at| frame.saturating_sub(*at) < STANDS_AFTER)
    }

    /// Caster `id` changed on the card: `reshaped` when its mesh did.
    pub fn note(
        &mut self,
        world: &World,
        id: EntityId,
        entity: &Entity,
        reshaped: bool,
        frame: u64,
    ) {
        if self.ways.is_empty() {
            return;
        }
        let Some((carrier, way)) = world
            .carrier_of(id)
            .and_then(|c| Some((c, *self.ways.get(&c)?)))
        else {
            self.stands.remove(&id);
            return;
        };
        let way = way * entity.drawn();
        let count = if entity.instanced {
            entity.instances.len()
        } else {
            1
        };
        let place = |i: usize| match entity.instanced {
            true => way * entity.instances[i].transform,
            false => way,
        };
        // Places this far out are rounded to so much.
        let far = entity.drawn().w_axis.xyz().abs().max_element();
        let stand = self.stands.entry(id).or_insert(Stand {
            carrier,
            places: Vec::new(),
            moved: frame,
        });
        let still = !reshaped
            && stand.carrier == carrier
            && stand.places.len() == count
            && (0..count).all(|i| same_place(stand.places[i], place(i), far));
        if !still {
            stand.carrier = carrier;
            stand.places.clear();
            stand.places.extend((0..count).map(place));
            stand.moved = frame;
        }
    }

    /// The batch of `prototype` changed; `resorted` when other entities are
    /// in it than before.
    pub fn note_batch(
        &mut self,
        prototype: EntityId,
        slots: &[BatchSlot],
        resorted: bool,
        frame: u64,
    ) {
        if self.ways.is_empty() {
            return;
        }
        let stand = |slot: &BatchSlot| self.stands.get(&slot.id);
        let mut drawn = slots.iter().filter(|s| s.active_count != 0);
        let carrier = drawn.clone().find_map(stand).map(|s| s.carrier);
        let Some(carrier) =
            carrier.filter(|c| drawn.all(|slot| stand(slot).is_some_and(|s| s.carrier == *c)))
        else {
            self.batches.remove(&prototype);
            return;
        };
        // (One that has just emptied was noted as moved, too.)
        let last = slots.iter().filter_map(stand).map(|s| s.moved).max();
        let was = self.batches.get(&prototype).map_or(0, |b| b.1);
        let moved = if resorted {
            frame
        } else {
            last.unwrap_or(0).max(was)
        };
        self.batches.insert(prototype, (carrier, moved));
    }

    /// The frame caster `id` (a mesh or a batch) last moved aboard
    /// `carrier`; none when it does not stand on it.
    pub fn moved_aboard(&self, id: EntityId, carrier: EntityId) -> Option<u64> {
        let (on, moved) = match self.batches.get(&id) {
            Some(batch) => *batch,
            None => self.stands.get(&id).map(|s| (s.carrier, s.moved))?,
        };
        (on == carrier).then_some(moved)
    }

    pub fn forget(&mut self, id: EntityId) {
        self.stands.remove(&id);
        self.batches.remove(&id);
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// What was asked to cast into one layer of a lamp that rides on a carrier,
/// and the frame each last moved aboard.
///
/// The ship moves and turns under its casters, so those at the edge of a
/// lamp's view are in it one frame and out the next, by rounding alone. They
/// stand where they stood, seen from the lamp: one that was left out added
/// nothing, and one that was drawn is still right. So only what is new, moved
/// or gone calls for a new map.
#[derive(Default)]
pub(crate) struct Riders(HashMap<EntityId, u64>);

impl Riders {
    /// Take this frame's casters; whether the map still holds. `stands`:
    /// whether one that is not among them is still there, where it was.
    pub fn hold(
        &mut self,
        now: &[(EntityId, u64)],
        mut stands: impl FnMut(EntityId, u64) -> bool,
    ) -> bool {
        let fresh: Vec<_> = (now.iter())
            .filter(|(id, moved)| self.0.get(id) != Some(moved))
            .collect();
        let mut same = fresh.is_empty();
        for (id, moved) in fresh {
            self.0.insert(*id, *moved);
        }
        if self.0.len() != now.len() {
            let here: HashMap<EntityId, ()> = now.iter().map(|(id, _)| (*id, ())).collect();
            let known = self.0.len();
            self.0
                .retain(|id, moved| here.contains_key(id) || stands(*id, *moved));
            same &= self.0.len() == known;
        }
        same
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

/// Whether two places aboard are one, but for the rounding of places `far`
/// metres out in the world. Compared with where the thing stood when it last
/// moved, so that a slow move adds up until it counts.
fn same_place(a: Mat4, b: Mat4, far: f32) -> bool {
    let room = 1.0e-3 + far * f32::EPSILON * 4.0;
    (a.w_axis - b.w_axis).abs().max_element() < room
        && [
            (a.x_axis, b.x_axis),
            (a.y_axis, b.y_axis),
            (a.z_axis, b.z_axis),
        ]
        .iter()
        .all(|(a, b)| (*a - *b).abs().max_element() < 2.0e-4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn a_carrier_is_under_way_until_it_has_stood_a_while() {
        let ship = EntityId::from_raw(1);
        let mut carried = Carried::default();
        let mut at = |x: f32, frame| {
            carried.begin(
                [(ship, Mat4::from_translation(Vec3::X * x))].into_iter(),
                frame,
            );
            carried.under_way(ship, frame)
        };
        assert!(!at(0.0, 1) && !at(0.0, 2));
        assert!(at(0.1, 3) && at(0.1, 2 + STANDS_AFTER));
        assert!(!at(0.1, 3 + STANDS_AFTER));
    }

    #[test]
    fn a_caster_at_the_edge_of_a_lamps_view_asks_for_one_new_map_only() {
        let [wall, edge, door] = [1, 2, 3].map(EntityId::from_raw);
        let mut riders = Riders::default();
        let there = |_: EntityId, _: u64| true;
        assert!(!riders.hold(&[(wall, 1)], there), "the first map is drawn");
        assert!(!riders.hold(&[(wall, 1), (edge, 1)], there));
        for _ in 0..3 {
            assert!(riders.hold(&[(wall, 1)], there));
            assert!(riders.hold(&[(edge, 1), (wall, 1)], there));
        }
        assert!(!riders.hold(&[(wall, 1), (edge, 7)], there), "it moved");
        // Out of view because it is hidden, gone or moved away: drawn anew.
        assert!(!riders.hold(&[(wall, 1)], |id, _| id != edge));
        assert!(riders.hold(&[(wall, 1)], |id, _| id != edge));
        assert!(!riders.hold(&[(wall, 1), (door, 9)], there));
    }

    #[test]
    fn what_stands_still_aboard_is_told_from_what_moves_there() {
        let mut world = World::new();
        let ship = world.spawn_pivot(Place::default());
        let cube = || Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(9, 9, 9)).unwrap();
        let [wall, door, rock] = [0; 3].map(|_| world.spawn(cube()));
        world.attach(wall, ship, Place::new(2.0, 0.0, 1.0)).unwrap();
        world.attach(door, ship, Place::new(0.0, 0.0, 3.0)).unwrap();
        let mut carried = Carried::default();
        for frame in 1..=40u64 {
            let t = frame as f32;
            let at = Place::new(t * 41.0, 300.0 - t, t * -9.0).with_yaw_deg(t * 3.0);
            world.set_place(ship, at).unwrap();
            if frame > 20 {
                let open = Place::new((t - 20.0) * 0.0004, 0.0, 3.0);
                world.set_place(door, open).unwrap();
            }
            let way = world.world_transform(ship).unwrap();
            carried.begin([(ship, way)].into_iter(), 1);
            for id in [wall, door, rock] {
                let entity = world.entity(id).unwrap();
                carried.note(&world, id, entity, false, frame);
            }
        }
        assert_eq!(carried.moved_aboard(wall, ship), Some(1));
        let door = carried.moved_aboard(door, ship).unwrap();
        assert!(door > 36, "a slow door counts too: {door}");
        assert_eq!(carried.moved_aboard(rock, ship), None);
    }
}
