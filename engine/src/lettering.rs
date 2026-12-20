//! Lettering fixed to the scenery. Build on a worker and place the returned
//! mesh like any other prop. No camera, world, UI or per-frame work required.
mod layout;
mod relief;
pub(crate) mod typeface;
pub use typeface::SignFont;

use crate::{mesh::Mesh, Color, EngineError, EngineResult};
use ab_glyph::{Font, PxScale};
use glam::Vec3;

/// An area centred at the origin, readable from +Z. Dimensions are in metres.
/// Explicit line breaks are kept. By default the type is centred and fitted
/// uniformly to the box. Use [Self::paragraph] for a left-aligned text block.
#[derive(Clone, Copy, Debug)]
pub struct Inscription {
    font: SignFont,
    width: f32,
    height: f32,
    radius: Option<f32>,
    paragraph: bool,
}

impl Inscription {
    pub fn new(font: SignFont, width: f32, height: f32) -> Self {
        Self {
            font,
            width,
            height,
            radius: None,
            paragraph: false,
        }
    }

    /// Positive radius for the inside of a rotunda, negative for the outside
    /// of a tower. Width follows the arc. Use at most one revolution.
    pub fn curved(mut self, radius: f32) -> Self {
        self.radius = Some(radius);
        self
    }

    /// Wrap at word boundaries, respecting paragraph breaks and a ragged right margin.
    pub fn paragraph(mut self) -> Self {
        self.paragraph = true;
        self
    }

    fn validate(&self) -> EngineResult<()> {
        if [self.width, self.height]
            .iter()
            .any(|n| !n.is_finite() || *n <= 0.)
            || self
                .radius
                .is_some_and(|r| !r.is_finite() || r.abs() * std::f32::consts::TAU < self.width)
        {
            return Err(EngineError::InvalidValue(
                "invalid inscription dimensions or radius".into(),
            ));
        }
        Ok(())
    }

    // x is distance along the arc. Use the same map for the wall and relief.
    fn point(&self, x: f32, y: f32, z: f32) -> Vec3 {
        let Some(r) = self.radius else {
            return Vec3::new(x, y, z);
        };
        let (s, c) = (x / r).sin_cos();
        Vec3::new((r - z) * s, y, r * (1. - c) + z * c)
    }

    /// Solid letters with front, back and sides in a single mesh. Depth
    /// projects towards the reader. Designed for titles, crests and short names.
    pub fn raised(&self, text: &str, depth: f32, colour: Color) -> EngineResult<Mesh> {
        self.validate()?;
        if !depth.is_finite() || depth <= 0. || self.radius.is_some_and(|r| r > 0. && depth >= r) {
            return Err(EngineError::InvalidValue(
                "invalid inscription relief".into(),
            ));
        }
        relief::build(self, text, depth, colour)
    }

    /// A single opaque, lit face with a baked albedo map. No per-letter
    /// geometry. The longest side uses 512 texels. Split long prose across
    /// leaves if the type is too small to reproduce at that resolution.
    pub fn painted(&self, text: &str, ink: Color, ground: Color) -> EngineResult<Mesh> {
        self.validate()?;
        let ppm = 512. / self.width.max(self.height);
        let w = (self.width * ppm).round() as usize;
        let h = (self.height * ppm).round() as usize;
        let f = typeface::font(self.font);
        let layout = layout::fit(self, text, f)?;
        let px = layout.scale * ppm * 0.9;
        let cap = f
            .outline(f.glyph_id('H'))
            .expect("bundled fonts have capitals")
            .bounds;
        if px * (cap.min.y - cap.max.y) < 10. || w < 4 || h < 4 {
            return Err(EngineError::InvalidValue(
                "inscription too dense for one painted face".into(),
            ));
        }
        let mut cov = vec![0.; w * h];
        let scale = PxScale::from(px * f.height_unscaled());
        for (id, p) in layout.glyphs {
            let at = ab_glyph::point(w as f32 * 0.5 + px * p.x, h as f32 * 0.5 - px * p.y);
            typeface::stamp(f, id.with_scale_and_position(scale, at), &mut cov, w, h);
        }
        let bytes = cov
            .into_iter()
            .flat_map(|v| ground.lerp(ink, v).to_srgba8())
            .collect();
        let mut mesh = self.panel(Color::WHITE)?;
        mesh.set_albedo_rgba(w as u32, h as u32, bytes)?;
        Ok(mesh)
    }

    /// The matching blank face with continuous UVs. Useful for a mounting
    /// plate, border or painting with exactly the same bend as the lettering.
    pub fn panel(&self, colour: Color) -> EngineResult<Mesh> {
        self.validate()?;
        let mut mesh = Mesh::new();
        let steps = self
            .radius
            .map_or(1, |r| (self.width / r.abs() * 24.).ceil().max(1.) as usize);
        let mut prev = None;
        for i in 0..=steps {
            let u = i as f32 / steps as f32;
            let x = (u - 0.5) * self.width;
            let mut vertex = |v: f32| {
                let p = mesh.add_point(self.point(x, (0.5 - v) * self.height, 0.))?;
                mesh.set_point_uv(p, [u, v])?;
                mesh.set_point_color(p, colour)?;
                mesh.set_point_normal(p, self.point(x, 0., 1.) - self.point(x, 0., 0.))?;
                Ok::<_, EngineError>(p)
            };
            let pair = (vertex(1.)?, vertex(0.)?);
            if let Some((a, b)) = prev {
                mesh.add_quad(a, pair.0, pair.1, b)?;
            }
            prev = Some(pair);
        }
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests;
