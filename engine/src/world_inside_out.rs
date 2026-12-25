//! Bodies drawn inside out, found in the World: see [`crate::inside_out`].

use super::{World, WorldScan};
use crate::fast_map::HashMap;
use crate::inside_out::{self, InsideOutReport, Shell};

impl World {
    /// Every closed body in the scene whose faces look inwards. See
    /// [`crate::inside_out`]. Copies of one model are told of once, at the
    /// first place it stands.
    pub fn find_inside_out(&self, scan: &WorldScan) -> InsideOutReport {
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
        let mut looked = HashMap::default();
        for s in found.standing {
            let mirrored = s.transform.determinant() < 0.0;
            if looked
                .insert((std::ptr::from_ref(s.mesh), mirrored), ())
                .is_some()
            {
                continue;
            }
            for shell in inside_out::turned(s.mesh, mirrored) {
                // The box round its corners where they stand.
                let corners = (0..8).map(|k| {
                    let bit = glam::BVec3::new(k & 1 > 0, k & 2 > 0, k & 4 > 0);
                    s.transform
                        .transform_point3(glam::Vec3::select(bit, shell.hi, shell.lo))
                });
                let start = (glam::Vec3::INFINITY, glam::Vec3::NEG_INFINITY);
                let (lo, hi) = corners.fold(start, |(lo, hi), p| (lo.min(p), hi.max(p)));
                let source = base.get(&s.space).map_or(0, |b| b + s.source);
                report.shells.push(Shell {
                    lo,
                    hi,
                    source,
                    ..shell
                });
            }
        }
        let size = |s: &Shell| (s.hi - s.lo).max_element();
        report.shells.sort_by(|a, b| size(b).total_cmp(&size(a)));
        report
    }
}
