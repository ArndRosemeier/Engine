//! Centre lines in deck space. Paths sharing a point meet there. Projected
//! crossings with different heights never imply a junction.
use super::{Crossing, Ring};
use engine::{architecture::FloorIndex, prelude::*};
use std::f32::consts::TAU;

pub struct StreetPlan {
    pub crossing: Crossing,
    pub floor: FloorIndex,
    pub lanes: Vec<Vec<Vec3>>,
}

/// The two ring ids come from construction, never a proximity search.
/// None is the road end of the approach.
pub(super) type Ends = (Option<usize>, usize);

pub(super) fn lanes(rings: &[Ring], paths: &[Vec<Vec3>], ends: &[Ends]) -> Vec<Vec<Vec3>> {
    let mut lanes = paths.to_vec();
    let mut points = vec![vec![]; rings.len()];
    for (path, &(a, b)) in paths.iter().zip(ends) {
        let n = path.len();
        for (ring, foot, next) in [(a, path[0], path[1]), (Some(b), path[n - 1], path[n - 2])] {
            let Some(i) = ring else { continue };
            let ring = &rings[i];
            let angle = |v: Vec3| (v.x - ring.center.x).atan2(v.z - ring.center.z);
            let mut spoke = vec![foot];
            // Leave a stair along its tangent, clear of the two rails.
            if foot.distance(ring.center) < ring.lane(angle(foot)).distance(ring.center) {
                spoke.push(foot + (foot - next).with_y(0.).normalize() * 1.6);
            }
            let at = angle(*spoke.last().unwrap());
            let p = ring.lane(at);
            points[i].push((at, p));
            spoke.push(p);
            lanes.push(spoke);
        }
    }
    for (ring, mut joins) in rings.iter().zip(points) {
        // Keep the actual radial junctions, subdividing the arc between
        // them so chords do not cut across a trunk or an inner rail.
        joins.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut lane = Vec::new();
        for (i, &(a, p)) in joins.iter().enumerate() {
            lane.push(p);
            let b = joins[(i + 1) % joins.len()].0;
            let turn = if i + 1 == joins.len() {
                b + TAU - a
            } else {
                b - a
            };
            let steps = (turn * 10.).ceil() as usize;
            lane.extend((1..steps).map(|k| ring.lane(a + turn * k as f32 / steps as f32)));
        }
        if let Some(&first) = lane.first() {
            lane.push(first);
            lanes.push(lane);
        }
    }
    lanes
}
