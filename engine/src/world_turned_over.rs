//! Strips drawn from the wrong side, found in the World: see
//! [`crate::turned_over`].

use super::{World, WorldScan};
use crate::fast_map::HashMap;
use crate::inside_out::{InsideOutReport, Shell};
use crate::turned_over::{turned_over, Seen};
use glam::{Mat4, Vec3};

/// Rock this far over a face leaves no room to look down at it.
const HEADROOM_M: [f32; 4] = [0.15, 0.4, 0.9, 1.6];

impl World {
    /// Every open strip or sheet that shows its back to whoever looks down
    /// at it: a rim, a kerb, a ribbon whose faces run the wrong way. See
    /// [`crate::turned_over`]. Copies of one model are told of once, at the
    /// first place it stands. Meshes with a cut-out picture (leaves), a
    /// material of their own and what an animated body wears are left out.
    ///
    /// `rock` says where something solid is that is no mesh of the scene (the
    /// land, a cave's roof): under it nobody looks down at a thing.
    pub fn find_turned_over(
        &self,
        scan: &WorldScan,
        rock: &dyn Fn(Vec3) -> bool,
    ) -> InsideOutReport {
        let found = self.scan_meshes(scan);
        let mut report = InsideOutReport {
            notes: found.notes,
            ..Default::default()
        };
        let mut base = HashMap::default();
        for (space, names) in found.sources {
            base.insert(space, report.sources.len() as u32);
            report.sources.extend(names);
        }
        let boxes: Vec<(Vec3, Vec3)> = (found.standing.iter())
            .map(|s| box_of(&s.mesh.positions, s.transform))
            .collect();
        let mut seen: HashMap<usize, Seen> = HashMap::default();
        let mut looked = HashMap::default();
        for (n, s) in found.standing.iter().enumerate() {
            let skipped = s.worn || s.material().is_some() || s.cut_out(self);
            let known = looked.insert(std::ptr::from_ref(s.mesh), ()).is_some();
            if skipped || known {
                continue;
            }
            for turned in turned_over(s.mesh, s.transform) {
                // Under a roof or a table nobody looks down at it.
                let covered = |p: Vec3| {
                    let under_rock = HEADROOM_M.iter().any(|m| rock(p + Vec3::Y * *m));
                    under_rock
                        || boxes.iter().enumerate().any(|(k, (lo, hi))| {
                            let other = &found.standing[k];
                            let near = k != n
                                && other.space == s.space
                                && (lo.x..=hi.x).contains(&p.x)
                                && (lo.z..=hi.z).contains(&p.z)
                                && hi.y > p.y;
                            near && seen
                                .entry(k)
                                .or_insert_with(|| Seen::new(other.mesh, other.transform))
                                .covers(p, None)
                        })
                };
                if let Some(shell) = turned.shell(covered) {
                    let source = base.get(&s.space).map_or(0, |b| b + s.source);
                    report.shells.push(Shell { source, ..shell });
                }
            }
        }
        let size = |s: &Shell| (s.hi - s.lo).max_element();
        report.shells.sort_by(|a, b| size(b).total_cmp(&size(a)));
        report
    }
}

/// The box round `points` where they stand.
fn box_of(points: &[Vec3], stands: Mat4) -> (Vec3, Vec3) {
    let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (lo, hi) = (points.iter()).fold(start, |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    if lo.x > hi.x {
        return start;
    }
    let corners = (0..8).map(|k| {
        let bit = glam::BVec3::new(k & 1 > 0, k & 2 > 0, k & 4 > 0);
        stands.transform_point3(Vec3::select(bit, hi, lo))
    });
    corners.fold(start, |(lo, hi), p| (lo.min(p), hi.max(p)))
}
