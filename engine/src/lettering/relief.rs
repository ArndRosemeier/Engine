//! Flatten each distinct glyph once per inscription, retaining counters
//! (e.g. the two holes in B). Caps and walls use the same cleaned contours.
use super::{layout, typeface, Inscription};
use crate::{mesh::Mesh, Color, EngineError, EngineResult};
use ab_glyph::{Font, Outline, OutlineCurve, Point};
use clipper2_rust::{
    triangulate_64, union_subjects_64, FillRule, Paths64, Point64, TriangulateResult,
};
use glam::Vec2;
use std::collections::HashMap;

const GRID: f32 = 32.;

fn xy(p: Point) -> Vec2 {
    Vec2::new(p.x, p.y)
}
fn grid(p: Vec2) -> Point64 {
    Point64::new((p.x * GRID).round() as i64, (p.y * GRID).round() as i64)
}

fn contours(outline: Outline, em: f32) -> Paths64 {
    let mut paths = Vec::new();
    let mut path = Vec::new();
    for curve in outline.curves {
        use OutlineCurve::*;
        let (a, b, c, d) = match curve {
            Line(a, d) => (xy(a), xy(a), xy(d), xy(d)),
            Quad(a, b, d) => (
                xy(a),
                xy(a).lerp(xy(b), 2. / 3.),
                xy(d).lerp(xy(b), 2. / 3.),
                xy(d),
            ),
            Cubic(a, b, c, d) => (xy(a), xy(b), xy(c), xy(d)),
        };
        if path.last() != Some(&grid(a)) {
            if path.len() > 2 {
                paths.push(std::mem::take(&mut path));
            }
            path.clear();
            path.push(grid(a));
        }
        let bend = (a - 2. * b + c).length().max((b - 2. * c + d).length());
        let n = if matches!(curve, Line(..)) {
            1
        } else {
            (bend * 500. / em).sqrt().ceil().clamp(1., 24.) as usize
        };
        for i in 1..n {
            let t = i as f32 / n as f32;
            let u = 1. - t;
            path.push(grid(
                a * u * u * u + 3. * b * t * u * u + 3. * c * t * t * u + d * t * t * t,
            ));
        }
        if path.last() != Some(&grid(d)) {
            path.push(grid(d));
        }
    }
    if path.len() > 2 {
        paths.push(path);
    }
    union_subjects_64(&paths, FillRule::NonZero)
}

struct Die {
    sides: Paths64,
    caps: Paths64,
}

impl Die {
    fn new(outline: Outline, em: f32) -> EngineResult<Self> {
        let sides = contours(outline, em);
        let mut caps = Vec::new();
        if triangulate_64(&sides, &mut caps, false) != TriangulateResult::Success || caps.is_empty()
        {
            return Err(EngineError::InvalidMesh(
                "cannot triangulate inscription glyph".into(),
            ));
        }
        Ok(Self { sides, caps })
    }

    fn emit(
        &self,
        mesh: &mut Mesh,
        area: &Inscription,
        base: Vec2,
        scale: f32,
        depth: f32,
        colour: Color,
    ) -> EngineResult<()> {
        let mut vertex = |p: Point64, z: f32| {
            let v = (base + Vec2::new(p.x as f32, p.y as f32) / GRID) * scale;
            let id = mesh.add_point(area.point(v.x, v.y, z))?;
            mesh.set_point_color(id, colour)?;
            Ok::<_, EngineError>(id)
        };
        // Build indexed pairs first so fronts, backs and returns meet exactly.
        let mut pairs = HashMap::new();
        for p in self
            .sides
            .iter()
            .flatten()
            .chain(self.caps.iter().flatten())
        {
            if let std::collections::hash_map::Entry::Vacant(slot) = pairs.entry((p.x, p.y)) {
                slot.insert((vertex(*p, 0.)?, vertex(*p, depth)?));
            }
        }
        let pair = |p: Point64| pairs[&(p.x, p.y)];
        for tri in &self.caps {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(pair);
            mesh.add_triangle(a.1, b.1, c.1)?;
            mesh.add_triangle(c.0, b.0, a.0)?;
        }
        for path in &self.sides {
            let mut a = pair(*path.last().unwrap());
            for &p in path {
                let b = pair(p);
                mesh.add_quad(a.0, b.0, b.1, a.1)?;
                a = b;
            }
        }
        Ok(())
    }
}

pub(super) fn build(
    area: &Inscription,
    text: &str,
    depth: f32,
    colour: Color,
) -> EngineResult<Mesh> {
    let f = typeface::font(area.font);
    let line = layout::fit(area, text, f)?;
    let mut mesh = Mesh::new();
    let mut dies = HashMap::new();
    for (id, base) in line.glyphs {
        if let std::collections::hash_map::Entry::Vacant(slot) = dies.entry(id.0) {
            slot.insert(Die::new(f.outline(id).unwrap(), f.height_unscaled())?);
        }
        dies[&id.0].emit(&mut mesh, area, base, line.scale, depth, colour)?;
    }
    Ok(mesh)
}
