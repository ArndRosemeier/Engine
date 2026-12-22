//! Flat polygons on the ground plane (x, z): `[x0, z0, x1, z1, ...]` with no
//! repeated closing vertex. Counter-clockwise (positive signed area with x
//! right and z up) is the canonical winding.

use crate::flat;

/// A polygon or polyline as a flat list of (x, z).
pub type Poly = Vec<f64>;

fn n_of(p: &[f64]) -> usize {
    p.len() / 2
}

/// Signed area (positive when counter-clockwise).
pub fn poly_area(p: &[f64]) -> f64 {
    let n = n_of(p);
    if n == 0 {
        return 0.0;
    }
    let mut a = 0.0;
    let mut j = n - 1;
    for i in 0..n {
        a += p[j * 2] * p[i * 2 + 1] - p[i * 2] * p[j * 2 + 1];
        j = i;
    }
    a * 0.5
}

/// The same ring reversed.
pub fn reverse_poly(p: &[f64]) -> Poly {
    let mut out = Vec::with_capacity(p.len());
    for i in (0..n_of(p)).rev() {
        out.push(p[i * 2]);
        out.push(p[i * 2 + 1]);
    }
    out
}

/// The ring, counter-clockwise.
pub fn ensure_ccw(p: Poly) -> Poly {
    if poly_area(&p) < 0.0 {
        reverse_poly(&p)
    } else {
        p
    }
}

/// Area centroid (the vertex mean for a degenerate ring).
pub fn poly_centroid(p: &[f64]) -> [f64; 2] {
    let n = n_of(p);
    let (mut a, mut cx, mut cz) = (0.0, 0.0, 0.0);
    if n == 0 {
        return [0.0, 0.0];
    }
    let mut j = n - 1;
    for i in 0..n {
        let f = p[j * 2] * p[i * 2 + 1] - p[i * 2] * p[j * 2 + 1];
        a += f;
        cx += (p[j * 2] + p[i * 2]) * f;
        cz += (p[j * 2 + 1] + p[i * 2 + 1]) * f;
        j = i;
    }
    if a.abs() < 1e-9 {
        let (mut sx, mut sz) = (0.0, 0.0);
        for i in 0..n {
            sx += p[i * 2];
            sz += p[i * 2 + 1];
        }
        return [sx / n as f64, sz / n as f64];
    }
    [cx / (3.0 * a), cz / (3.0 * a)]
}

/// [x0, z0, x1, z1].
pub fn poly_bounds(p: &[f64]) -> [f64; 4] {
    let mut b = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for k in 0..n_of(p) {
        let (x, z) = (p[k * 2], p[k * 2 + 1]);
        b[0] = b[0].min(x);
        b[2] = b[2].max(x);
        b[1] = b[1].min(z);
        b[3] = b[3].max(z);
    }
    b
}

/// Even-odd point test.
pub fn point_in_poly(p: &[f64], x: f64, z: f64) -> bool {
    let n = n_of(p);
    if n == 0 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, zi, xj, zj) = (p[i * 2], p[i * 2 + 1], p[j * 2], p[j * 2 + 1]);
        if (zi > z) != (zj > z) && x < ((xj - xi) * (z - zi)) / (zj - zi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Length of the closed outline.
pub fn poly_perimeter(p: &[f64]) -> f64 {
    let n = n_of(p);
    if n == 0 {
        return 0.0;
    }
    let mut s = 0.0;
    let mut j = n - 1;
    for i in 0..n {
        s += (p[i * 2] - p[j * 2]).hypot(p[i * 2 + 1] - p[j * 2 + 1]);
        j = i;
    }
    s
}

/// Squared distance from a point to a segment.
pub fn dist_sq_point_seg(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
    let (dx, dz) = (bx - ax, bz - az);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 {
        (((px - ax) * dx + (pz - az) * dz) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qz) = (ax + dx * t - px, az + dz * t - pz);
    qx * qx + qz * qz
}

/// Distance from a point to the closed outline.
pub fn dist_point_poly_edge(p: &[f64], x: f64, z: f64) -> f64 {
    let n = n_of(p);
    let mut best = f64::INFINITY;
    if n == 0 {
        return best;
    }
    let mut j = n - 1;
    for i in 0..n {
        best = best.min(dist_sq_point_seg(
            x,
            z,
            p[j * 2],
            p[j * 2 + 1],
            p[i * 2],
            p[i * 2 + 1],
        ));
        j = i;
    }
    best.sqrt()
}

/// The closest point on a closed outline.
pub fn closest_on_poly(p: &[f64], x: f64, z: f64) -> [f64; 2] {
    let n = n_of(p);
    let (mut best, mut bx, mut bz) = (f64::INFINITY, x, z);
    if n == 0 {
        return [x, z];
    }
    let mut j = n - 1;
    for i in 0..n {
        let (ax, az) = (p[j * 2], p[j * 2 + 1]);
        let (dx, dz) = (p[i * 2] - ax, p[i * 2 + 1] - az);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 0.0 {
            (((x - ax) * dx + (z - az) * dz) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (qx, qz) = (ax + dx * t, az + dz * t);
        let d = (qx - x).powi(2) + (qz - z).powi(2);
        if d < best {
            best = d;
            bx = qx;
            bz = qz;
        }
        j = i;
    }
    [bx, bz]
}

/// Where segments AB and CD cross: (t along AB, u along CD).
#[allow(clippy::too_many_arguments)]
pub fn seg_intersect(
    ax: f64,
    az: f64,
    bx: f64,
    bz: f64,
    cx: f64,
    cz: f64,
    dx: f64,
    dz: f64,
) -> Option<(f64, f64)> {
    let (rx, rz, sx, sz) = (bx - ax, bz - az, dx - cx, dz - cz);
    let den = rx * sz - rz * sx;
    if den.abs() < 1e-12 {
        return None;
    }
    let (qx, qz) = (cx - ax, cz - az);
    let t = (qx * sz - qz * sx) / den;
    let u = (qx * rz - qz * rx) / den;
    if !(0.0..=1.0).contains(&t) || !(0.0..=1.0).contains(&u) {
        return None;
    }
    Some((t, u))
}

/// Do two simple polygons overlap (edges cross, or one holds a corner of the other)?
pub fn polys_meet(a: &[f64], b: &[f64]) -> bool {
    let (ab, bb) = (poly_bounds(a), poly_bounds(b));
    if ab[0] > bb[2] || ab[2] < bb[0] || ab[1] > bb[3] || ab[3] < bb[1] {
        return false;
    }
    if point_in_poly(b, a[0], a[1]) || point_in_poly(a, b[0], b[1]) {
        return true;
    }
    let (n, m) = (a.len(), b.len());
    let mut i = 0;
    while i < n {
        let (ax, az, bx, bz) = (a[i], a[i + 1], a[(i + 2) % n], a[(i + 3) % n]);
        if !(ax.max(bx) < bb[0] || ax.min(bx) > bb[2] || az.max(bz) < bb[1] || az.min(bz) > bb[3]) {
            let mut j = 0;
            while j < m {
                if seg_intersect(
                    ax,
                    az,
                    bx,
                    bz,
                    b[j],
                    b[j + 1],
                    b[(j + 2) % m],
                    b[(j + 3) % m],
                )
                .is_some()
                {
                    return true;
                }
                j += 2;
            }
        }
        i += 2;
    }
    false
}

/// Pieces and chords from [`split_poly_by_line`].
pub struct Split {
    /// The pieces, each counter-clockwise.
    pub pieces: Vec<Poly>,
    /// Segments of the line inside the polygon, `[x0, z0, x1, z1]`.
    pub chords: Vec<[f64; 4]>,
}

/// Splits a simple polygon by the infinite line through (ox, oz) along (dx, dz).
pub fn split_poly_by_line(p: &[f64], ox: f64, oz: f64, dx: f64, dz: f64) -> Split {
    let n = n_of(p);
    let (nx, nz) = (-dz, dx);
    let mut side: Vec<f64> = (0..n)
        .map(|i| (p[i * 2] - ox) * nx + (p[i * 2 + 1] - oz) * nz)
        .collect();
    for s in side.iter_mut() {
        if s.abs() < 1e-7 {
            *s = 1e-7;
        }
    }
    struct V {
        x: f64,
        z: f64,
        cross: bool,
        t: f64,
        partner: usize,
        visited: bool,
    }
    let mut ring: Vec<V> = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        ring.push(V {
            x: p[i * 2],
            z: p[i * 2 + 1],
            cross: false,
            t: 0.0,
            partner: usize::MAX,
            visited: false,
        });
        if (side[i] > 0.0) != (side[j] > 0.0) {
            let f = side[i] / (side[i] - side[j]);
            let x = p[i * 2] + (p[j * 2] - p[i * 2]) * f;
            let z = p[i * 2 + 1] + (p[j * 2 + 1] - p[i * 2 + 1]) * f;
            ring.push(V {
                x,
                z,
                cross: true,
                t: (x - ox) * dx + (z - oz) * dz,
                partner: usize::MAX,
                visited: false,
            });
        }
    }
    let mut crosses: Vec<usize> = (0..ring.len()).filter(|&i| ring[i].cross).collect();
    if crosses.len() < 2 {
        return Split {
            pieces: vec![ensure_ccw(p.to_vec())],
            chords: vec![],
        };
    }
    // Stable, as Array.prototype.sort.
    crosses.sort_by(|&a, &b| {
        ring[a]
            .t
            .partial_cmp(&ring[b].t)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut chords = Vec::new();
    let mut k = 0;
    while k + 1 < crosses.len() {
        let (a, b) = (crosses[k], crosses[k + 1]);
        ring[a].partner = b;
        ring[b].partner = a;
        chords.push([ring[a].x, ring[a].z, ring[b].x, ring[b].z]);
        k += 2;
    }
    let len = ring.len();
    let mut pieces = Vec::new();
    for start in 0..len {
        if ring[start].visited || ring[start].cross {
            continue;
        }
        let mut out: Poly = Vec::new();
        let mut v = start;
        let mut guard = 0;
        loop {
            if !ring[v].cross {
                ring[v].visited = true;
            }
            out.push(ring[v].x);
            out.push(ring[v].z);
            if ring[v].cross && ring[v].partner != usize::MAX {
                let w = ring[v].partner;
                out.push(ring[w].x);
                out.push(ring[w].z);
                v = (w + 1) % len;
            } else {
                v = (v + 1) % len;
            }
            let more = v != start && guard < len * 2;
            guard += 1;
            if !more {
                break;
            }
        }
        if out.len() >= 6 && poly_area(&out).abs() > 1e-6 {
            pieces.push(ensure_ccw(clean_poly(&out, 1e-4)));
        }
    }
    Split { pieces, chords }
}

/// Removes duplicate and collinear vertices.
pub fn clean_poly(p: &[f64], eps: f64) -> Poly {
    let mut pts: Poly = Vec::new();
    for i in 0..n_of(p) {
        let (x, z) = (p[i * 2], p[i * 2 + 1]);
        let m = pts.len();
        if m >= 2 && (pts[m - 2] - x).abs() < eps && (pts[m - 1] - z).abs() < eps {
            continue;
        }
        pts.push(x);
        pts.push(z);
    }
    let l = pts.len();
    if l >= 4 && (pts[0] - pts[l - 2]).abs() < eps && (pts[1] - pts[l - 1]).abs() < eps {
        pts.truncate(l - 2);
    }
    let mut changed = true;
    while changed && pts.len() >= 8 {
        changed = false;
        let m = pts.len() / 2;
        for i in 0..m {
            let (a, c) = ((i + m - 1) % m, (i + 1) % m);
            let (ax, az, bx, bz, cx, cz) = (
                pts[a * 2],
                pts[a * 2 + 1],
                pts[i * 2],
                pts[i * 2 + 1],
                pts[c * 2],
                pts[c * 2 + 1],
            );
            let cr = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
            let len = (cx - ax).hypot(cz - az);
            if cr.abs() < eps * len.max(1.0) {
                pts.drain(i * 2..i * 2 + 2);
                changed = true;
                break;
            }
        }
    }
    pts
}

/// A minimum-area oriented bounding box.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Obb {
    /// Centre.
    pub cx: f64,
    /// Centre.
    pub cz: f64,
    /// The long-axis direction (unit).
    pub ux: f64,
    /// The long-axis direction (unit).
    pub uz: f64,
    /// Half extent along u.
    pub hu: f64,
    /// Half extent across.
    pub hv: f64,
    /// atan2(uz, ux).
    pub angle: f64,
}

/// The minimum-area oriented bounding box (rotating edges).
pub fn min_area_rect(p: &[f64]) -> Obb {
    let n = n_of(p);
    let mut best = Obb {
        ux: 1.0,
        ..Default::default()
    };
    let mut best_area = f64::INFINITY;
    for i in 0..n {
        let j = (i + 1) % n;
        let (mut ux, mut uz) = (p[j * 2] - p[i * 2], p[j * 2 + 1] - p[i * 2 + 1]);
        let l = ux.hypot(uz);
        if l < 1e-6 {
            continue;
        }
        ux /= l;
        uz /= l;
        let (vx, vz) = (-uz, ux);
        let (mut u0, mut u1, mut v0, mut v1) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for k in 0..n {
            let (x, z) = (p[k * 2], p[k * 2 + 1]);
            let (u, v) = (x * ux + z * uz, x * vx + z * vz);
            u0 = u0.min(u);
            u1 = u1.max(u);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        let area = (u1 - u0) * (v1 - v0);
        if area < best_area {
            best_area = area;
            let (cu, cv) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
            best = Obb {
                cx: cu * ux + cv * vx,
                cz: cu * uz + cv * vz,
                ux,
                uz,
                hu: (u1 - u0) / 2.0,
                hv: (v1 - v0) / 2.0,
                angle: uz.atan2(ux),
            };
        }
    }
    best
}

/// Area over the bounding box's area (1 for a rectangle).
pub fn rectangularity(p: &[f64]) -> f64 {
    let o = min_area_rect(p);
    poly_area(p).abs() / (4.0 * o.hu * o.hv).max(1e-6)
}

/// Chaikin corner cutting of an open polyline (ends kept).
pub fn chaikin(pts: &[f64], iterations: usize) -> Poly {
    let mut cur = pts.to_vec();
    for _ in 0..iterations {
        let n = n_of(&cur);
        if n < 2 {
            break;
        }
        let mut out = vec![cur[0], cur[1]];
        for i in 0..n - 1 {
            let (ax, az, bx, bz) = (cur[i * 2], cur[i * 2 + 1], cur[i * 2 + 2], cur[i * 2 + 3]);
            out.extend_from_slice(&[
                0.75 * ax + 0.25 * bx,
                0.75 * az + 0.25 * bz,
                0.25 * ax + 0.75 * bx,
                0.25 * az + 0.75 * bz,
            ]);
        }
        out.push(cur[cur.len() - 2]);
        out.push(cur[cur.len() - 1]);
        cur = out;
    }
    cur
}

/// Length of an open polyline.
pub fn polyline_length(pts: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut i = 2;
    while i + 1 < pts.len() {
        s += (pts[i] - pts[i - 2]).hypot(pts[i + 1] - pts[i - 1]);
        i += 2;
    }
    s
}

/// Resamples a polyline to about even spacing.
pub fn resample(pts: &[f64], spacing: f64) -> Poly {
    let l = polyline_length(pts);
    let count = ((l / spacing).round() as usize).max(1);
    let mut out = Vec::new();
    let (mut seg, mut seg_start) = (0usize, 0.0);
    let mut seg_len = flat::dist([pts[2], pts[3]], [pts[0], pts[1]]);
    let n = n_of(pts);
    for k in 0..=count {
        let d = (k as f64 / count as f64) * l;
        while seg + 2 < n && seg_start + seg_len < d {
            seg_start += seg_len;
            seg += 1;
            seg_len = (pts[seg * 2 + 2] - pts[seg * 2]).hypot(pts[seg * 2 + 3] - pts[seg * 2 + 1]);
        }
        let t = if seg_len > 0.0 {
            ((d - seg_start) / seg_len).min(1.0)
        } else {
            0.0
        };
        out.push(pts[seg * 2] + (pts[seg * 2 + 2] - pts[seg * 2]) * t);
        out.push(pts[seg * 2 + 1] + (pts[seg * 2 + 3] - pts[seg * 2 + 1]) * t);
    }
    out
}

/// The closest point on an open polyline.
#[derive(Clone, Copy, Debug)]
pub struct OnLine {
    /// Distance.
    pub d: f64,
    /// Arc length to the point.
    pub s: f64,
    /// Segment index.
    pub seg: usize,
    /// The point.
    pub px: f64,
    /// The point.
    pub pz: f64,
}

/// The closest point on an open polyline.
pub fn closest_on_polyline(pts: &[f64], x: f64, z: f64) -> OnLine {
    let (mut best, mut bs, mut bseg, mut bpx, mut bpz) = (f64::INFINITY, 0.0, 0usize, 0.0, 0.0);
    let mut acc = 0.0;
    let mut i = 0;
    while i + 3 < pts.len() {
        let (ax, az, bx, bz) = (pts[i], pts[i + 1], pts[i + 2], pts[i + 3]);
        let (dx, dz) = (bx - ax, bz - az);
        let l2 = dx * dx + dz * dz;
        let len = l2.sqrt();
        let t = if l2 > 0.0 {
            (((x - ax) * dx + (z - az) * dz) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (px, pz) = (ax + dx * t, az + dz * t);
        let d = (px - x) * (px - x) + (pz - z) * (pz - z);
        if d < best {
            best = d;
            bs = acc + len * t;
            bseg = i / 2;
            bpx = px;
            bpz = pz;
        }
        acc += len;
        i += 2;
    }
    OnLine {
        d: best.sqrt(),
        s: bs,
        seg: bseg,
        px: bpx,
        pz: bpz,
    }
}

/// Douglas-Peucker on a closed ring.
pub fn simplify_closed(p: &[f64], tol: f64) -> Poly {
    let n = n_of(p);
    if n <= 4 {
        return p.to_vec();
    }
    let (mut a, mut b, mut best) = (0usize, 0usize, -1.0);
    for i in 0..n {
        let d = (p[i * 2] - p[0]).powi(2) + (p[i * 2 + 1] - p[1]).powi(2);
        if d > best {
            best = d;
            b = i;
        }
    }
    best = -1.0;
    for i in 0..n {
        let d = (p[i * 2] - p[b * 2]).powi(2) + (p[i * 2 + 1] - p[b * 2 + 1]).powi(2);
        if d > best {
            best = d;
            a = i;
        }
    }
    let mut keep = vec![false; n];
    keep[a] = true;
    keep[b] = true;
    let tol2 = tol * tol;
    let mut stack = vec![(a, b), (b, a)];
    while let Some((i, j)) = stack.pop() {
        let (mut max_d, mut idx) = (-1.0, usize::MAX);
        let mut k = (i + 1) % n;
        while k != j {
            let d = dist_sq_point_seg(
                p[k * 2],
                p[k * 2 + 1],
                p[i * 2],
                p[i * 2 + 1],
                p[j * 2],
                p[j * 2 + 1],
            );
            if d > max_d {
                max_d = d;
                idx = k;
            }
            k = (k + 1) % n;
        }
        if idx != usize::MAX && max_d > tol2 {
            keep[idx] = true;
            stack.push((idx, j));
            stack.push((i, idx));
        }
    }
    let mut out = Vec::new();
    for i in 0..n {
        if keep[i] {
            out.push(p[i * 2]);
            out.push(p[i * 2 + 1]);
        }
    }
    out
}

/// Douglas-Peucker on an open polyline (ends kept).
pub fn simplify_open(pts: &[f64], tol: f64) -> Poly {
    let n = n_of(pts);
    if n <= 2 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let tol2 = tol * tol;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, j)) = stack.pop() {
        let (mut max_d, mut idx) = (-1.0, usize::MAX);
        for k in i + 1..j {
            let d = dist_sq_point_seg(
                pts[k * 2],
                pts[k * 2 + 1],
                pts[i * 2],
                pts[i * 2 + 1],
                pts[j * 2],
                pts[j * 2 + 1],
            );
            if d > max_d {
                max_d = d;
                idx = k;
            }
        }
        if idx != usize::MAX && max_d > tol2 {
            keep[idx] = true;
            stack.push((i, idx));
            stack.push((idx, j));
        }
    }
    let mut out = Vec::new();
    for k in 0..n {
        if keep[k] {
            out.push(pts[k * 2]);
            out.push(pts[k * 2 + 1]);
        }
    }
    out
}
