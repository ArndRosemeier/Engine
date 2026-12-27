//! In which order the ground's shader looks through the boxes that give caves
//! their own stone ([`crate::ground_paint::GroundLayers::with_under_land_within`]).
//! It skips a group of [`GROUP`] boxes at once, then [`BLOCK`] of them, when none
//! can hold a point: that saves most where boxes of one group lie together.
use glam::Vec3;

pub(super) const GROUP: usize = 16;
pub(super) const BLOCK: usize = 4;

/// A box: its least and its greatest corner.
pub(super) type Bounds = (Vec3, Vec3);

/// The box round all of them.
pub(super) fn round(boxes: impl Iterator<Item = Bounds>) -> Bounds {
    boxes.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |a, b| {
        (a.0.min(b.0), a.1.max(b.1))
    })
}

fn meet(a: &Bounds, b: &Bounds) -> bool {
    a.0.cmple(b.1).all() && b.0.cmple(a.1).all()
}

/// The boxes (highest priority first) so that neighbours come one after another.
/// Where two overlap, the one with the higher priority still comes first, so the
/// first box that holds a point is the same as before.
pub(super) fn near_together(boxes: &[Bounds]) -> Vec<usize> {
    let area = |b: Bounds| {
        let d = b.1 - b.0;
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    // How many boxes over it are not placed yet.
    let mut waits: Vec<usize> = (0..boxes.len())
        .map(|i| boxes[..i].iter().filter(|b| meet(b, &boxes[i])).count())
        .collect();
    let mut left: Vec<usize> = (0..boxes.len()).collect();
    let mut order = Vec::with_capacity(boxes.len());
    let mut group = None;
    while !left.is_empty() {
        if order.len() % GROUP == 0 {
            group = None;
        }
        // The one that makes the group grow least; a new group begins with the first.
        let grown = |i: usize| group.map_or(0.0, |g| area(round([g, boxes[i]].into_iter())));
        let next = (0..left.len())
            .filter(|&k| waits[left[k]] == 0)
            .min_by(|&a, &b| grown(left[a]).total_cmp(&grown(left[b])))
            .unwrap_or(0); // (The first one left never waits.)
        let i = left.remove(next);
        for &later in left.iter().filter(|&&k| k > i) {
            waits[later] -= usize::from(meet(&boxes[i], &boxes[later]));
        }
        group = Some(round(group.into_iter().chain([boxes[i]])));
        order.push(i);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_box_that_holds_a_point_stays_the_same_and_neighbours_come_together() {
        let mut rng = crate::rng::SplitMix64::new(7);
        let mut at = |lo: f32, hi: f32| rng.range(lo, hi);
        // Two places far apart, their rooms listed in turn, each place's whole box last.
        let mut boxes: Vec<Bounds> = (0..60)
            .map(|i| {
                let x = if i % 2 == 0 { 0.0 } else { 5000.0 };
                let min = Vec3::new(x + at(0.0, 80.0), at(-20.0, 0.0), at(0.0, 80.0));
                (
                    min,
                    min + Vec3::new(at(4.0, 20.0), at(3.0, 8.0), at(4.0, 20.0)),
                )
            })
            .collect();
        for x in [0.0, 5000.0] {
            boxes.push((Vec3::new(x, -20.0, 0.0), Vec3::new(x + 100.0, 8.0, 100.0)));
        }
        let order = near_together(&boxes);
        let mut all = order.clone();
        all.sort_unstable();
        assert!(all.into_iter().eq(0..boxes.len()));
        for _ in 0..2000 {
            let x = if at(0.0, 1.0) < 0.5 { 0.0 } else { 5000.0 };
            let p = Vec3::new(x + at(-5.0, 105.0), at(-22.0, 10.0), at(-5.0, 105.0));
            let holds = |i: &usize| p.cmpge(boxes[*i].0).all() && p.cmple(boxes[*i].1).all();
            assert_eq!(
                (0..boxes.len()).find(holds),
                order.iter().copied().find(holds)
            );
        }
        let wide = |g: &[usize]| {
            let (min, max) = round(g.iter().map(|&i| boxes[i]));
            max.x - min.x > 1000.0
        };
        assert!(order.chunks(GROUP).filter(|g| wide(g)).count() <= 1);
        assert!(order.chunks(BLOCK).filter(|g| wide(g)).count() <= 1);
    }
}
