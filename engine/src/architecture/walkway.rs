use super::invalid;
use super::sweep::{bisect, directions, loft, Frame};
use crate::{Color, EngineResult, Mesh};
use glam::{Vec2, Vec3};

/// An unbanked path. Every section runs horizontally across its centre,
/// even on a slope. Joints are mitered in plan so both edges meet exactly.
pub struct Walkway {
    frames: Vec<Frame>,
}

impl Walkway {
    /// Each pair gives a centre on top of the deck and the full width in
    /// metres. Resample curves before passing them here. Reject vertical
    /// runs and locally folded spans. Non-adjacent spans may cross.
    pub fn new(path: &[(Vec3, f32)]) -> EngineResult<Self> {
        let dirs = directions(path.iter().map(|(p, _)| p.with_y(0.)))?;
        let mut frames = Vec::with_capacity(path.len());
        for (i, &(center, width)) in path.iter().enumerate() {
            if !center.is_finite() || !width.is_finite() || width <= 0. {
                return Err(invalid("invalid walkway centre or width"));
            }
            let tangent = bisect(&dirs, i)?;
            let cosine = tangent.dot(dirs[i.saturating_sub(1)]);
            if cosine < 0.25 {
                return Err(invalid("walkway miter exceeds four half-widths"));
            }
            let right = Vec3::Y.cross(tangent) * (0.5 * width / cosine);
            frames.push(Frame {
                center,
                right,
                up: Vec3::Y,
            });
        }
        for pair in frames.windows(2) {
            check_span(&pair[0], &pair[1])?;
        }
        Ok(Self { frames })
    }

    /// Left and right at each station looking along the path. Use these
    /// for attached rails and supports so they follow the actual joints.
    pub fn edges(&self) -> impl ExactSizeIterator<Item = [Vec3; 2]> + '_ {
        self.frames
            .iter()
            .map(|f| [f.center - f.right, f.center + f.right])
    }

    /// Closed slab with vertical sides, ready for a fixed mesh body.
    pub fn mesh(&self, thickness: f32, color: Color) -> EngineResult<Mesh> {
        if !thickness.is_finite() || thickness <= 0. {
            return Err(invalid("walkway thickness must be finite and positive"));
        }
        let profile = [
            Vec2::new(-1., -thickness),
            Vec2::new(1., -thickness),
            Vec2::X,
            Vec2::NEG_X,
        ];
        loft(&profile, &self.frames, color)
    }
}

fn check_span(a: &Frame, b: &Frame) -> EngineResult<()> {
    for sign in [-1., 1.] {
        let edge = (b.center + sign * b.right) - (a.center + sign * a.right);
        for right in [a.right, b.right] {
            let area = edge.cross(right).y;
            if !area.is_finite() || area <= 0. {
                return Err(invalid(
                    "walkway folds at a bend; widen the turn or narrow the path",
                ));
            }
        }
    }
    Ok(())
}
