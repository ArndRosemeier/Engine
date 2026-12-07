//! Cheap solids: the trunks, posts, rocks and boxes that fill a land and
//! must stop a walker, without a mesh body each.
//!
//! A forest has thousands of trunks, drawn as LOD instances that cannot
//! carry bodies. A [`Solid`] is only a shape and a place: an upright round
//! post or a box turned about Y. Solids live in a grid index in the
//! [`World`](crate::world::World) (`World::add_solids`, or
//! [`Tile::add_solid`](crate::stream::Tile::add_solid) on streamed land,
//! where they come and go with their tile). Adding and removing them costs a
//! few pushes into a hash map: no physics call.
//!
//! - **Bodies and characters** bump into them: physics makes a collider for
//!   the solids within a few metres of each body and character, and drops it
//!   a few seconds after the last one left. The cost follows the bodies, not
//!   the trees. Rays and sphere sweeps hit those colliders (a follow
//!   camera's pull-in, a ray from the player): solids far from every body
//!   and character are not seen by rays.
//! - **Movers without physics** (mobs, herds, anything the game moves with
//!   `set_place`) ask the index: `World::slide` moves a circle from one
//!   place towards another and slides it round what stands in the way;
//!   `World::solid_blocks` and `World::solids_near` answer the rest.
//!
//! Boxes from `World::add_collider_box` are in the index too (their
//! colliders are always there), so one question covers a town's walls and
//! the wood round it.

use crate::place::Place;
use glam::{IVec2, Vec2, Vec3};
use std::collections::HashMap;

/// A thing that stops a walker, as a shape only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Solid {
    /// An upright round thing standing on `foot`: a trunk, a fence post, a
    /// barrel, a boulder.
    Post {
        /// The middle of its underside.
        foot: Vec3,
        radius: f32,
        height: f32,
    },
    /// A box turned about Y: a stretch of fence, a crate, a slab of rock.
    Box {
        /// Its middle.
        center: Vec3,
        /// Half its size along its own axes.
        half: Vec3,
        /// Engine's yaw: 0 has its own Z along +Z, 90 along +X.
        yaw_deg: f32,
    },
}

/// A walker steps over what ends this far above its feet (m).
const STEP_M: f32 = 0.35;
/// A walker passes under what begins this far above its feet (m).
const HEAD_M: f32 = 1.6;

impl Solid {
    /// An upright round thing `height` tall standing on `foot`.
    pub fn post(foot: impl Into<Vec3>, radius: f32, height: f32) -> Self {
        Solid::Post {
            foot: foot.into(),
            radius,
            height,
        }
    }

    /// A box round `center`, turned by `yaw_deg` about Y.
    pub fn cuboid(center: impl Into<Vec3>, half: impl Into<Vec3>, yaw_deg: f32) -> Self {
        Solid::Box {
            center: center.into(),
            half: half.into(),
            yaw_deg,
        }
    }

    /// The trunk of a model placed at `place`: `radius` and `height` are the
    /// trunk's at scale 1, and grow with the place's scale (and its
    /// stretch). The foot reaches half a metre into the ground, so a trunk
    /// on a slope has no gap under it.
    pub fn trunk(place: &Place, radius: f32, height: f32) -> Self {
        let wide = place.scale * place.stretch.x.max(place.stretch.z);
        let tall = place.scale * place.stretch.y;
        Solid::Post {
            foot: place.position - Vec3::Y * 0.5,
            radius: radius * wide,
            height: height * tall + 0.5,
        }
    }

    /// Its shape is finite and has a size.
    pub fn is_valid(&self) -> bool {
        match *self {
            Solid::Post {
                foot,
                radius,
                height,
            } => foot.is_finite() && radius.is_finite() && radius > 0.0 && height > 0.0,
            Solid::Box {
                center,
                half,
                yaw_deg,
            } => {
                center.is_finite()
                    && half.is_finite()
                    && half.min_element() > 0.0
                    && yaw_deg.is_finite()
            }
        }
    }

    /// Lowest and highest y.
    pub fn y_range(&self) -> (f32, f32) {
        match *self {
            Solid::Post { foot, height, .. } => (foot.y, foot.y + height),
            Solid::Box { center, half, .. } => (center.y - half.y, center.y + half.y),
        }
    }

    /// Its footprint's bounding rectangle (x, z).
    pub fn bounds_xz(&self) -> (Vec2, Vec2) {
        match *self {
            Solid::Post { foot, radius, .. } => {
                let c = Vec2::new(foot.x, foot.z);
                (c - Vec2::splat(radius), c + Vec2::splat(radius))
            }
            Solid::Box {
                center,
                half,
                yaw_deg,
            } => {
                let (s, c) = yaw_deg.to_radians().sin_cos();
                let ex = (half.x * c).abs() + (half.z * s).abs();
                let ez = (half.x * s).abs() + (half.z * c).abs();
                let m = Vec2::new(center.x, center.z);
                (m - Vec2::new(ex, ez), m + Vec2::new(ex, ez))
            }
        }
    }

    /// Does it stand in the way of a walker whose feet are at height `y`
    /// (not stepped over, not walked under)?
    pub fn stops_feet_at(&self, y: f32) -> bool {
        let (lo, hi) = self.y_range();
        hi > y + STEP_M && lo < y + HEAD_M
    }

    /// How far a circle of `radius` round `c` (x, z) must move to stand
    /// clear of the footprint; `None` when it is clear already.
    pub fn push_out(&self, c: Vec2, radius: f32) -> Option<Vec2> {
        match *self {
            Solid::Post {
                foot, radius: r, ..
            } => {
                let d = c - Vec2::new(foot.x, foot.z);
                let reach = r + radius;
                let len2 = d.length_squared();
                if len2 >= reach * reach {
                    return None;
                }
                let len = len2.sqrt();
                // Dead centre: any way out is as good.
                let dir = if len > 1e-5 { d / len } else { Vec2::X };
                Some(dir * (reach - len))
            }
            Solid::Box {
                center,
                half,
                yaw_deg,
            } => {
                // Into the box's own frame: x along its X, y along its Z.
                let (s, co) = yaw_deg.to_radians().sin_cos();
                let (ax, az) = (Vec2::new(co, -s), Vec2::new(s, co));
                let d = c - Vec2::new(center.x, center.z);
                let local = Vec2::new(d.dot(ax), d.dot(az));
                let h = Vec2::new(half.x, half.z);
                let nearest = local.clamp(-h, h);
                let off = local - nearest;
                let out = if off.length_squared() > 1e-10 {
                    // Outside the footprint: away from its nearest point.
                    let len = off.length();
                    if len >= radius {
                        return None;
                    }
                    off / len * (radius - len)
                } else {
                    // Inside: out through the nearest side.
                    let gap = h - local.abs();
                    if gap.x < gap.y {
                        Vec2::new((gap.x + radius) * local.x.signum_or_one(), 0.0)
                    } else {
                        Vec2::new(0.0, (gap.y + radius) * local.y.signum_or_one())
                    }
                };
                Some(ax * out.x + az * out.y)
            }
        }
    }
}

trait SignumOrOne {
    fn signum_or_one(self) -> f32;
}

impl SignumOrOne for f32 {
    /// 1 at zero (and for NaN), else the sign.
    fn signum_or_one(self) -> f32 {
        if self < 0.0 {
            -1.0
        } else {
            1.0
        }
    }
}

/// A set of solids added together (`World::add_solids`): a tile's trunks, a
/// camp's props.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SolidsId(pub(crate) u32);

/// One solid of a set: the set and its place in it.
pub(crate) type SolidKey = (u32, u32);

/// Edge of an index cell (m).
const CELL_M: f32 = 8.0;
/// A solid over more cells than this is kept in one list for all.
const MAX_CELLS: i64 = 1024;

struct Group {
    solids: Vec<Solid>,
    /// Its colliders are someone else's (a collider box): physics makes none.
    has_collider: bool,
}

/// The index of every solid in a world.
#[derive(Default)]
pub(crate) struct Solids {
    groups: HashMap<u32, Group>,
    cells: HashMap<IVec2, Vec<SolidKey>>,
    /// Solids too big for the cells.
    wide: Vec<SolidKey>,
    next: u32,
    count: usize,
}

impl std::fmt::Debug for Solids {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Solids")
            .field("groups", &self.groups.len())
            .field("count", &self.count)
            .finish()
    }
}

fn cell_of(p: Vec2) -> IVec2 {
    (p / CELL_M).floor().as_ivec2()
}

impl Solids {
    /// Adds a set (solids that are not valid are left out). `has_collider`:
    /// physics already has their colliders.
    pub fn add(&mut self, solids: Vec<Solid>, has_collider: bool) -> SolidsId {
        let id = self.next;
        self.next += 1;
        let solids: Vec<Solid> = solids.into_iter().filter(Solid::is_valid).collect();
        for (i, s) in solids.iter().enumerate() {
            let key = (id, i as u32);
            match Self::cells_of(s) {
                Some((lo, hi)) => {
                    for x in lo.x..=hi.x {
                        for z in lo.y..=hi.y {
                            self.cells.entry(IVec2::new(x, z)).or_default().push(key);
                        }
                    }
                }
                None => self.wide.push(key),
            }
        }
        self.count += solids.len();
        self.groups.insert(
            id,
            Group {
                solids,
                has_collider,
            },
        );
        SolidsId(id)
    }

    /// Takes a set away. False when it was gone already.
    pub fn remove(&mut self, id: SolidsId) -> bool {
        let Some(g) = self.groups.remove(&id.0) else {
            return false;
        };
        self.count -= g.solids.len();
        for s in &g.solids {
            match Self::cells_of(s) {
                Some((lo, hi)) => {
                    for x in lo.x..=hi.x {
                        for z in lo.y..=hi.y {
                            let c = IVec2::new(x, z);
                            if let Some(list) = self.cells.get_mut(&c) {
                                list.retain(|k| k.0 != id.0);
                                if list.is_empty() {
                                    self.cells.remove(&c);
                                }
                            }
                        }
                    }
                }
                None => self.wide.retain(|k| k.0 != id.0),
            }
        }
        true
    }

    /// The cells a solid lies on, or `None` when it is too big for cells.
    fn cells_of(s: &Solid) -> Option<(IVec2, IVec2)> {
        let (lo, hi) = s.bounds_xz();
        let (lo, hi) = (cell_of(lo), cell_of(hi));
        let n = (hi.x - lo.x + 1) as i64 * (hi.y - lo.y + 1) as i64;
        (n <= MAX_CELLS).then_some((lo, hi))
    }

    /// How many solids there are.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// A solid by its key (`None` once its set is gone).
    pub fn get(&self, key: SolidKey) -> Option<&Solid> {
        self.groups.get(&key.0)?.solids.get(key.1 as usize)
    }

    /// Whether physics must make this solid's collider itself.
    pub fn wants_collider(&self, key: SolidKey) -> bool {
        self.groups.get(&key.0).is_some_and(|g| !g.has_collider)
    }

    /// Calls `f` for every solid whose cells touch the rectangle (x, z). A
    /// solid on several cells may come more than once.
    pub fn each_in(&self, min: Vec2, max: Vec2, mut f: impl FnMut(SolidKey, &Solid)) {
        let mut visit = |key: SolidKey| {
            if let Some(s) = self.get(key) {
                f(key, s);
            }
        };
        for &key in &self.wide {
            visit(key);
        }
        if self.cells.is_empty() {
            return;
        }
        let (lo, hi) = (cell_of(min), cell_of(max));
        for x in lo.x..=hi.x {
            for z in lo.y..=hi.y {
                if let Some(list) = self.cells.get(&IVec2::new(x, z)) {
                    for &key in list {
                        visit(key);
                    }
                }
            }
        }
    }

    /// The solids whose footprint comes within `radius` of `center` (x, z of
    /// it), whatever their height; each once.
    pub fn near(&self, center: Vec3, radius: f32) -> Vec<Solid> {
        let c = Vec2::new(center.x, center.z);
        let mut keys: Vec<SolidKey> = Vec::new();
        self.each_in(
            c - Vec2::splat(radius),
            c + Vec2::splat(radius),
            |key, s| {
                if s.push_out(c, radius).is_some() {
                    keys.push(key);
                }
            },
        );
        keys.sort_unstable();
        keys.dedup();
        keys.iter().filter_map(|k| self.get(*k).copied()).collect()
    }

    /// Is a walker of `radius` with its feet at `at` inside a solid?
    pub fn blocks(&self, at: Vec3, radius: f32) -> bool {
        let c = Vec2::new(at.x, at.z);
        let mut hit = false;
        self.each_in(c - Vec2::splat(radius), c + Vec2::splat(radius), |_, s| {
            hit |= s.stops_feet_at(at.y) && s.push_out(c, radius).is_some();
        });
        hit
    }

    /// Moves a walker of `radius` from `from` towards `to` (feet) and
    /// returns where it gets to: it slides along what stands in the way and
    /// stops where it is wedged. The height is `to`'s; what blocks is judged
    /// at `from`'s height.
    pub fn slide(&self, from: Vec3, to: Vec3, radius: f32) -> Vec3 {
        if self.count == 0 || !(from.is_finite() && to.is_finite() && radius > 0.0) {
            return to;
        }
        let (a, b) = (Vec2::new(from.x, from.z), Vec2::new(to.x, to.z));
        // Short steps, so a fast mover cannot skip a thin fence.
        let stride = (radius * 0.5).max(0.05);
        let steps = ((a.distance(b) / stride).ceil() as usize).clamp(1, 32);
        let step = (b - a) / steps as f32;
        let (mut p, mut free) = (a, true);
        for _ in 0..steps {
            // Each step starts where the last one was slid to.
            let want = p + step;
            match self.settle(want, from.y, radius) {
                Some(q) => {
                    free &= q == want;
                    p = q;
                }
                None => {
                    free = false;
                    break; // wedged: stay at the last free place
                }
            }
        }
        if free {
            return to; // nothing in the way: exactly where it wanted to go
        }
        Vec3::new(p.x, to.y, p.y)
    }

    /// A free place for a walker of `radius` at or near `feet`: `feet`
    /// itself when nothing stands there, else the nearest place found beside
    /// what does (pushed out of it, or on rings round it up to 6 m away).
    /// `feet` unchanged when nothing free is found.
    pub fn free_near(&self, feet: Vec3, radius: f32) -> Vec3 {
        if !self.blocks(feet, radius) {
            return feet;
        }
        let c = Vec2::new(feet.x, feet.z);
        let at = |p: Vec2| Vec3::new(p.x, feet.y, p.y);
        if let Some(p) = self.settle(c, feet.y, radius) {
            return at(p);
        }
        for ring in 1..=12 {
            let r = ring as f32 * 0.5;
            for k in 0..12 {
                let a = (k as f32 + ring as f32 * 0.5) * std::f32::consts::TAU / 12.0;
                let p = c + Vec2::new(a.cos(), a.sin()) * r;
                if !self.blocks(at(p), radius) {
                    return at(p);
                }
            }
        }
        feet
    }

    /// `p` pushed clear of every solid a walker at height `y` runs into, or
    /// `None` when no free place is found near it.
    fn settle(&self, mut p: Vec2, y: f32, radius: f32) -> Option<Vec2> {
        for _ in 0..4 {
            let mut moved = false;
            let reach = Vec2::splat(radius);
            let at = p;
            self.each_in(at - reach, at + reach, |_, s| {
                if !s.stops_feet_at(y) {
                    return;
                }
                if let Some(out) = s.push_out(p, radius) {
                    // A hair more, so the next pass sees it clear.
                    p += out * 1.001;
                    moved = true;
                }
            });
            if !moved {
                return Some(p);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(solids: Vec<Solid>) -> Solids {
        let mut s = Solids::default();
        s.add(solids, false);
        s
    }

    #[test]
    fn a_walker_slides_round_a_trunk_and_goes_on() {
        let s = index(vec![Solid::post((0.0, 0.0, 5.0), 0.5, 6.0)]);
        // Straight at the trunk, a little off its middle, in small steps.
        let mut p = Vec3::new(0.1, 0.0, 0.0);
        for _ in 0..200 {
            p = s.slide(p, p + Vec3::Z * 0.1, 0.4);
            assert!(
                Vec2::new(p.x, p.z - 5.0).length() >= 0.9 - 1e-3,
                "inside the trunk at {p}"
            );
        }
        assert!(p.z > 8.0, "got past the trunk: {p}");
        assert!(p.x > 0.5, "went round it: {p}");
    }

    #[test]
    fn a_fence_stops_a_walker_and_a_fast_one_too() {
        // A fence along X at z = 3, 10 cm thick, turned boxes on both sides.
        let s = index(vec![Solid::cuboid((0.0, 0.6, 3.0), (5.0, 0.6, 0.05), 0.0)]);
        let slow = s.slide(Vec3::ZERO, Vec3::new(0.0, 0.0, 2.9), 0.4);
        assert!((slow.z - 2.55).abs() < 0.01, "{slow}");
        // One step of 12 m: still on this side.
        let fast = s.slide(Vec3::ZERO, Vec3::new(0.0, 0.0, 12.0), 0.4);
        assert!(fast.z < 2.56, "{fast}");
        // Along it: slides.
        let along = s.slide(Vec3::new(0.0, 0.0, 2.55), Vec3::new(2.0, 0.0, 2.9), 0.4);
        assert!(along.x > 1.9 && along.z < 2.56, "{along}");
        // Turned 90 degrees the fence runs along Z.
        let t = index(vec![Solid::cuboid((3.0, 0.6, 0.0), (5.0, 0.6, 0.05), 90.0)]);
        let hit = t.slide(Vec3::ZERO, Vec3::new(6.0, 0.0, 0.0), 0.4);
        assert!((hit.x - 2.55).abs() < 0.01, "{hit}");
    }

    #[test]
    fn low_and_high_things_do_not_stop_feet() {
        let s = index(vec![
            // A floor slab under the feet, a beam overhead, a kerb.
            Solid::cuboid((0.0, -0.1, 2.0), (2.0, 0.1, 2.0), 0.0),
            Solid::cuboid((0.0, 2.5, 2.0), (2.0, 0.2, 0.2), 0.0),
            Solid::post((0.0, 0.0, 3.0), 0.5, 0.2),
        ]);
        let p = s.slide(Vec3::ZERO, Vec3::new(0.0, 0.0, 4.0), 0.4);
        assert_eq!(p, Vec3::new(0.0, 0.0, 4.0));
        assert!(!s.blocks(Vec3::new(0.0, 0.0, 3.0), 0.4));
        // The same beam at chest height stops them.
        let s = index(vec![Solid::cuboid((0.0, 1.0, 2.0), (2.0, 0.2, 0.2), 0.0)]);
        assert!(s.blocks(Vec3::new(0.0, 0.0, 2.0), 0.4));
    }

    #[test]
    fn removed_sets_are_gone_from_every_cell() {
        let mut s = Solids::default();
        let a = s.add(
            vec![
                Solid::post((0.0, 0.0, 0.0), 0.5, 3.0),
                // A long wall over many cells.
                Solid::cuboid((40.0, 1.0, 0.0), (30.0, 1.0, 0.3), 0.0),
            ],
            false,
        );
        let b = s.add(vec![Solid::post((2.0, 0.0, 0.0), 0.5, 3.0)], true);
        assert_eq!(s.len(), 3);
        assert_eq!(s.near(Vec3::new(1.0, 0.0, 0.0), 1.0).len(), 2);
        assert!(s.blocks(Vec3::new(60.0, 0.0, 0.0), 0.3));
        assert!(s.wants_collider((a.0, 0)) && !s.wants_collider((b.0, 0)));
        assert!(s.remove(a));
        assert!(!s.remove(a));
        assert_eq!(s.len(), 1);
        assert_eq!(s.near(Vec3::new(1.0, 0.0, 0.0), 1.0).len(), 1);
        assert!(!s.blocks(Vec3::new(60.0, 0.0, 0.0), 0.3));
        assert!(s.remove(b));
        assert!(s.cells.is_empty() && s.is_empty());
    }

    #[test]
    fn a_wedged_walker_stays_where_it_was_free() {
        // A dead end: two walls meeting in a corner narrower than the walker.
        let s = index(vec![
            Solid::cuboid((0.0, 1.0, 2.0), (3.0, 1.0, 0.1), 20.0),
            Solid::cuboid((0.0, 1.0, 2.0), (3.0, 1.0, 0.1), -20.0),
        ]);
        let p = s.slide(Vec3::new(2.5, 0.0, 2.0), Vec3::new(0.0, 0.0, 2.0), 0.4);
        assert!(!s.blocks(p, 0.39), "ends free: {p}");
        assert!(p.x > 0.5, "did not pass through the corner: {p}");
    }

    #[test]
    fn a_free_place_is_found_beside_what_stands_there() {
        let s = index(vec![
            Solid::post((0.0, 0.0, 0.0), 0.5, 6.0),
            // A thicket: a block of trunks too close to stand between.
            Solid::cuboid((20.0, 1.0, 0.0), (2.0, 1.0, 2.0), 0.0),
        ]);
        let open = Vec3::new(5.0, 0.0, 5.0);
        assert_eq!(s.free_near(open, 0.4), open);
        let p = s.free_near(Vec3::new(0.1, 0.0, 0.0), 0.4);
        assert!(!s.blocks(p, 0.39) && p.length() < 1.0, "{p}");
        let q = s.free_near(Vec3::new(20.0, 0.0, 0.0), 0.4);
        assert!(!s.blocks(q, 0.39) && (q.x - 20.0).abs() < 3.0, "{q}");
    }

    #[test]
    fn a_trunk_grows_with_its_place() {
        let place = Place::new(3.0, 10.0, 4.0).with_scale(2.0);
        let Solid::Post {
            foot,
            radius,
            height,
        } = Solid::trunk(&place, 0.4, 5.0)
        else {
            panic!("a post");
        };
        assert_eq!(foot, Vec3::new(3.0, 9.5, 4.0));
        assert!((radius - 0.8).abs() < 1e-6 && (height - 10.5).abs() < 1e-6);
        assert!(!Solid::post((0.0, 0.0, 0.0), 0.0, 1.0).is_valid());
        assert!(!Solid::cuboid((0.0, f32::NAN, 0.0), (1.0, 1.0, 1.0), 0.0).is_valid());
    }
}
