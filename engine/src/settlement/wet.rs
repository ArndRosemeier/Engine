//! Where water touches the plan: rings walked a metre and a half at a time,
//! so a brook narrower than a plot is not stepped over.

use super::geom2::poly_centroid;

/// Samples along a ring's sides this far apart (m).
pub const WET_STEP: f64 = 1.5;

/// The first wet point along a closed ring's sides, or none.
pub fn edge_wet(p: &[f64], wet: &dyn Fn(f64, f64) -> bool, step: f64) -> Option<[f64; 2]> {
    let n = p.len() / 2;
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (p[i * 2], p[i * 2 + 1], p[j * 2], p[j * 2 + 1]);
        let k = (((bx - ax).hypot(bz - az) / step).ceil() as usize).max(1);
        for s in 0..k {
            let x = ax + ((bx - ax) * s as f64) / k as f64;
            let z = az + ((bz - az) * s as f64) / k as f64;
            if wet(x, z) {
                return Some([x, z]);
            }
        }
    }
    None
}

/// Every wet point along a ring's sides, each at least `apart` m from those before.
pub fn edge_wets(
    p: &[f64],
    wet: &dyn Fn(f64, f64) -> bool,
    step: f64,
    apart: f64,
) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    let n = p.len() / 2;
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (p[i * 2], p[i * 2 + 1], p[j * 2], p[j * 2 + 1]);
        let k = (((bx - ax).hypot(bz - az) / step).ceil() as usize).max(1);
        for s in 0..k {
            let x = ax + ((bx - ax) * s as f64) / k as f64;
            let z = az + ((bz - az) * s as f64) / k as f64;
            if wet(x, z) && !out.iter().any(|o| (o[0] - x).hypot(o[1] - z) < apart) {
                out.push([x, z]);
            }
        }
    }
    out
}

/// Whether water touches a polygon anywhere along its sides, or its middle.
pub fn poly_wet(p: &[f64], wet: &dyn Fn(f64, f64) -> bool) -> bool {
    if edge_wet(p, wet, WET_STEP).is_some() {
        return true;
    }
    let c = poly_centroid(p);
    wet(c[0], c[1])
}

/// Whether water lies at (x, z) or `r` m round it (eight ways).
pub fn wet_near(wet: &dyn Fn(f64, f64) -> bool, x: f64, z: f64, r: f64) -> bool {
    if wet(x, z) {
        return true;
    }
    (0..8).any(|a| {
        let t = a as f64 * std::f64::consts::PI / 4.0;
        wet(x + t.cos() * r, z + t.sin() * r)
    })
}
