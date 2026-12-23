//! Medieval layers that are computed: leaded glass and cobbles.

use super::core::{clamp01, mix, rgb, rnd1, smooth, worley, wrapd, TNoise, Tex};

/// Leaded glass: diamond quarries of old crown glass in lead cames, each a
/// little lighter, greener or browner than the next and set out of true.
pub(crate) fn leaded(t: &mut Tex) {
    let w = t.w;
    let n1 = TNoise::new(7501, w);
    let p = 0.11;
    let round = (w / p).round() as i32;
    t.each(|t, u, v, x, y, idx| {
        let (la, lb) = ((x + y) / p, (x - y) / p);
        let came = wrapd(la, 1.0).abs().min(wrapd(lb, 1.0).abs()) * p;
        let lead = smooth(0.0075, 0.004, came);
        // Which quarry: the same one again after a tile either way.
        let (i, j) = (la.floor() as i32, lb.floor() as i32);
        let (a, b) = (i + j, i - j);
        let which = (a.rem_euclid(2 * round) * 97 + b.rem_euclid(2 * round)) as u32;
        let (id, other) = (rnd1(7502, which), rnd1(7503, which));
        let ripple = n1.fbm(u, v, 0.05, 2) * 0.3;
        let gk = 0.13 + ripple * 0.06 + id * id * 0.07;
        let warm = (other - 0.5) * 0.12;
        let (du, dv) = (la - la.floor() - 0.5, lb - lb.floor() - 0.5);
        let tilt = ((id - 0.5) * du + (other - 0.5) * dv) * 0.004;
        t.set(
            idx,
            mix(gk * (0.95 + warm), 0.25, lead),
            mix(gk, 0.25, lead),
            mix(gk * (0.96 - warm), 0.25, lead),
            mix(0.06, 0.5, lead),
            mix(tilt + ripple * 0.0004, 0.003, lead),
        );
    });
}

/// Cobbles: rounded field stones set close in sandy earth, worn smooth.
pub(crate) fn cobbles(t: &mut Tex) {
    let w = t.w;
    let n = ((w / 0.14).round() as i32).max(1);
    let m = w / n as f32;
    let (n1, n2) = (TNoise::new(7601, w), TNoise::new(7602, w));
    let stones = [
        rgb(126, 120, 112),
        rgb(108, 106, 104),
        rgb(94, 96, 100),
        rgb(134, 120, 106),
        rgb(142, 136, 124),
        rgb(116, 110, 100),
        rgb(100, 92, 84),
    ];
    t.each(|t, u, v, _, _, idx| {
        let wu = u + n1.fbm(u, v, 0.3, 2) * 0.004;
        let wv = v + n1.fbm(u + 0.4, v, 0.3, 2) * 0.004;
        let cell = worley(
            7603,
            wu * n as f32 + 0.5,
            wv * n as f32 + 0.5,
            n,
            n,
            0.7,
            true,
        );
        let (ra, rb) = (rnd1(7604, cell.id), rnd1(7605, cell.id));
        let e = cell.edge * m - 0.005 - ra * 0.004;
        let stone = smooth(-0.002, 0.005, e);
        let dome = clamp01(e / (0.045 + rb * 0.02)).powf(0.6) * 0.03;
        let grain = n2.fbm(u, v, 0.015, 3) * 0.002;
        let c = stones[((ra * stones.len() as f32) as usize) % stones.len()];
        let k = (0.85 + rb * 0.3) * (1.0 + grain * 40.0) * (0.75 + 0.25 * clamp01(e / 0.04).sqrt());
        let dirt = smooth(-0.3, 0.6, n2.fbm(u, v, 0.4, 3)) * 0.25;
        t.set(
            idx,
            mix(0.2, mix(c[0] * k, 0.3, dirt), stone),
            mix(0.18, mix(c[1] * k, 0.27, dirt), stone),
            mix(0.14, mix(c[2] * k, 0.2, dirt), stone),
            mix(0.95, 0.7 - dome * 6.0, stone),
            stone * (0.004 + dome) + grain,
        );
    });
}
