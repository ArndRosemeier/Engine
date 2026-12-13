//! Polygon booleans and offsets (Clipper2) on [`Poly`] rings, in integer
//! centimetres. A [`Shape`] is an outer ring with holes; outer rings come out
//! counter-clockwise, holes clockwise.

use clipper2_rust::{
    ClipType, Clipper64, ClipperOffset, EndType, FillRule, JoinType, Path64, Paths64, Point64,
    PolyTree64,
};

use super::geom2::{point_in_poly, Poly};

const S: f64 = 100.0;

/// An outer ring and its holes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    /// The outer ring (counter-clockwise).
    pub outer: Poly,
    /// Holes (clockwise).
    pub holes: Vec<Poly>,
}

impl Shape {
    /// Membership for clipped ground, excluding any cut-outs.
    pub(super) fn contains(&self, x: f64, z: f64) -> bool {
        point_in_poly(&self.outer, x, z) && !self.holes.iter().any(|h| point_in_poly(h, x, z))
    }
}

fn to_path(p: &[f64]) -> Path64 {
    (0..p.len() / 2)
        .map(|i| {
            Point64::new(
                (p[i * 2] * S).round() as i64,
                (p[i * 2 + 1] * S).round() as i64,
            )
        })
        .collect()
}
fn to_paths(ps: &[Poly]) -> Paths64 {
    ps.iter().map(|p| to_path(p)).collect()
}
fn from_path(path: &Path64) -> Poly {
    let mut out = Vec::with_capacity(path.len() * 2);
    for pt in path {
        out.push(pt.x as f64 / S);
        out.push(pt.y as f64 / S);
    }
    out
}

fn tree_to_shapes(tree: &PolyTree64) -> Vec<Shape> {
    let mut shapes = Vec::new();
    fn visit(tree: &PolyTree64, node: usize, shapes: &mut Vec<Shape>) {
        for &child in tree.nodes[node].children() {
            let mut shape = Shape {
                outer: from_path(tree.nodes[child].polygon()),
                holes: vec![],
            };
            for &h in tree.nodes[child].children() {
                shape.holes.push(from_path(tree.nodes[h].polygon()));
                visit(tree, h, shapes); // islands inside holes
            }
            if shape.outer.len() >= 6 {
                shapes.push(shape);
            }
        }
    }
    visit(tree, 0, &mut shapes);
    shapes
}

fn run(op: ClipType, subj: &[Poly], clip: &[Poly], fill: FillRule) -> Vec<Shape> {
    let mut c = Clipper64::new();
    c.add_subject(&to_paths(subj));
    if !clip.is_empty() {
        c.add_clip(&to_paths(clip));
    }
    let mut tree = PolyTree64::new();
    let mut open = Paths64::new();
    c.execute_tree(op, fill, &mut tree, &mut open);
    tree_to_shapes(&tree)
}

/// Union (non-zero fill).
pub fn union(polys: &[Poly]) -> Vec<Shape> {
    run(ClipType::Union, polys, &[], FillRule::NonZero)
}
/// Difference (non-zero fill).
pub fn difference(subj: &[Poly], clip: &[Poly]) -> Vec<Shape> {
    run(ClipType::Difference, subj, clip, FillRule::NonZero)
}
/// Intersection (non-zero fill).
pub fn intersection(subj: &[Poly], clip: &[Poly]) -> Vec<Shape> {
    run(ClipType::Intersection, subj, clip, FillRule::NonZero)
}
/// Difference where only counter-clockwise area counts.
pub fn difference_pos(subj: &[Poly], clip: &[Poly]) -> Vec<Shape> {
    run(ClipType::Difference, subj, clip, FillRule::Positive)
}
/// Intersection where only counter-clockwise area counts.
pub fn intersection_pos(subj: &[Poly], clip: &[Poly]) -> Vec<Shape> {
    run(ClipType::Intersection, subj, clip, FillRule::Positive)
}
/// Union where only counter-clockwise area counts.
pub fn union_pos(polys: &[Poly]) -> Vec<Shape> {
    run(ClipType::Union, polys, &[], FillRule::Positive)
}

/// Every ring of the shapes, outers and holes.
pub fn shapes_to_polys(shapes: &[Shape]) -> Vec<Poly> {
    let mut out = Vec::new();
    for s in shapes {
        out.push(s.outer.clone());
        out.extend(s.holes.iter().cloned());
    }
    out
}

/// How offset corners are joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    /// Sharp, up to the miter limit.
    Miter,
    /// Rounded.
    Round,
    /// Cut square.
    Square,
}
fn join(j: Join) -> JoinType {
    match j {
        Join::Miter => JoinType::Miter,
        Join::Round => JoinType::Round,
        Join::Square => JoinType::Square,
    }
}

/// How the ends of a stroked polyline are closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    /// Cut flat at the end point.
    Butt,
    /// Rounded.
    Round,
    /// Squared beyond the end point.
    Square,
}

fn offset_tree(
    paths: &Paths64,
    delta: f64,
    jt: JoinType,
    et: EndType,
    miter_limit: f64,
) -> Vec<Shape> {
    let mut co = ClipperOffset::new(miter_limit, 0.25 * S, false, false);
    co.add_paths(paths, jt, et);
    let mut tree = PolyTree64::new();
    co.execute_tree(delta * S, &mut tree);
    tree_to_shapes(&tree)
}

/// Offsets closed polygons (positive grows).
pub fn offset(polys: &[Poly], delta: f64, j: Join, miter_limit: f64) -> Vec<Shape> {
    offset_tree(
        &to_paths(polys),
        delta,
        join(j),
        EndType::Polygon,
        miter_limit,
    )
}

/// Thick strokes along open polylines.
pub fn stroke_polylines(lines: &[Poly], half_width: f64, j: Join, cap: Cap) -> Vec<Shape> {
    let et = match cap {
        Cap::Butt => EndType::Butt,
        Cap::Round => EndType::Round,
        Cap::Square => EndType::Square,
    };
    offset_tree(&to_paths(lines), half_width, join(j), et, 2.0)
}

/// Area of a shape (outer less holes), m².
pub fn shape_area(s: &Shape) -> f64 {
    let mut a = clipper2_rust::area(&to_path(&s.outer)).abs();
    for h in &s.holes {
        a -= clipper2_rust::area(&to_path(h)).abs();
    }
    a / (S * S)
}

/// Rings without self-intersections.
pub fn clean_shapes(polys: &[Poly]) -> Vec<Shape> {
    run(ClipType::Union, polys, &[], FillRule::NonZero)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn booleans_and_offsets() {
        let a = vec![0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0];
        let b = vec![5.0, 5.0, 15.0, 5.0, 15.0, 15.0, 5.0, 15.0];
        let u = union(&[a.clone(), b.clone()]);
        assert_eq!(u.len(), 1);
        assert!((shape_area(&u[0]) - 175.0).abs() < 1e-6);
        let i = intersection(std::slice::from_ref(&a), std::slice::from_ref(&b));
        assert!((shape_area(&i[0]) - 25.0).abs() < 1e-6);
        let d = difference(std::slice::from_ref(&a), &[b]);
        assert!((shape_area(&d[0]) - 75.0).abs() < 1e-6);
        let o = offset(std::slice::from_ref(&a), -1.0, Join::Miter, 2.5);
        assert!((shape_area(&o[0]) - 64.0).abs() < 1e-6);
        let s = stroke_polylines(&[vec![0.0, 0.0, 10.0, 0.0]], 1.0, Join::Round, Cap::Butt);
        assert!((shape_area(&s[0]) - 20.0).abs() < 1e-3);
        assert!(
            super::super::geom2::poly_area(&u[0].outer) > 0.0,
            "outer rings come out counter-clockwise"
        );
    }
}
