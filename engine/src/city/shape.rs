//! Flat shapes of the city: convex rings whose edges remember the street
//! they stand on.
//!
//! Points are `(x, z)`. A ring runs so that its top looks up (+Y): going
//! from a point to the next, the outside is on [`out`]'s side.
use glam::Vec2;

/// Which way is out of a ring along an edge that runs along `t`.
pub fn out(t: Vec2) -> Vec2 {
    Vec2::new(-t.y, t.x)
}

/// A convex ring. `half[i]` belongs to the edge from point `i` to the next:
/// half the width of the street along it.
#[derive(Clone, Debug, Default)]
pub struct Ring {
    pub at: Vec<Vec2>,
    pub half: Vec<f32>,
}

/// Square metres, positive for a ring that runs the right way.
pub fn area(p: &[Vec2]) -> f32 {
    let next = p.iter().cycle().skip(1);
    -0.5 * p.iter().zip(next).map(|(a, b)| a.perp_dot(*b)).sum::<f32>()
}

pub fn middle(p: &[Vec2]) -> Vec2 {
    p.iter().sum::<Vec2>() / p.len().max(1) as f32
}

/// Whether `p` is in a convex ring.
pub fn holds(ring: &[Vec2], p: Vec2) -> bool {
    (0..ring.len()).all(|i| {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        out(b - a).dot(p - a) <= 0.0
    })
}

/// What of a convex polygon lies where `n.dot(p) <= c`.
pub fn clip(ring: &[Vec2], n: Vec2, c: f32) -> Vec<Vec2> {
    let mut to = Vec::with_capacity(ring.len() + 1);
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let (da, db) = (n.dot(a) - c, n.dot(b) - c);
        if da <= 0.0 {
            to.push(a);
        }
        if (da < 0.0 && db > 0.0) || (da > 0.0 && db < 0.0) {
            to.push(a.lerp(b, da / (da - db)));
        }
    }
    to
}

/// What of a convex polygon lies in the box from `lo` to `hi`.
pub fn clip_box(ring: &[Vec2], lo: Vec2, hi: Vec2) -> Vec<Vec2> {
    let mut r = clip(ring, Vec2::X, hi.x);
    r = clip(&r, -Vec2::X, -lo.x);
    r = clip(&r, Vec2::Y, hi.y);
    clip(&r, -Vec2::Y, -lo.y)
}

impl Ring {
    /// The part where `n.dot(p) <= c`, and the cut itself. The new edge gets
    /// `half`.
    pub fn cut(&self, n: Vec2, c: f32, half: f32) -> (Self, Option<(Vec2, Vec2)>) {
        let mut to = Self::default();
        let mut ends = Vec::new();
        let count = self.at.len();
        for i in 0..count {
            let (a, b) = (self.at[i], self.at[(i + 1) % count]);
            let (da, db) = (n.dot(a) - c, n.dot(b) - c);
            if da <= 0.0 {
                to.at.push(a);
                to.half.push(self.half[i]);
            }
            if (da <= 0.0) != (db <= 0.0) {
                let p = a.lerp(b, da / (da - db));
                ends.push(p);
                to.at.push(p);
                to.half.push(if da <= 0.0 { half } else { self.half[i] });
            }
        }
        to.tidy();
        (to, (ends.len() == 2).then(|| (ends[0], ends[1])))
    }

    /// Drops points that lie on top of each other.
    fn tidy(&mut self) {
        let mut i = 0;
        while self.at.len() > 2 && i < self.at.len() {
            let n = self.at.len();
            if self.at[i].distance(self.at[(i + 1) % n]) < 0.05 {
                self.at.remove(i);
                self.half.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Every edge moved in by its own `by(half)`. `None` when an edge is used
    /// up on the way: then the ring is too thin for that.
    pub fn inset(&self, by: impl Fn(f32) -> f32) -> Option<Vec<Vec2>> {
        let n = self.at.len();
        if n < 3 {
            return None;
        }
        let line = |i: usize| {
            let t = (self.at[(i + 1) % n] - self.at[i]).normalize_or_zero();
            (self.at[i] - out(t) * by(self.half[i]), t)
        };
        let mut to = Vec::with_capacity(n);
        for i in 0..n {
            let ((a, s), (b, t)) = (line((i + n - 1) % n), line(i));
            let d = s.perp_dot(t);
            to.push(if d.abs() < 1e-3 {
                b
            } else {
                a + s * ((b - a).perp_dot(t) / d)
            });
        }
        let same = (0..n).all(|i| {
            let j = (i + 1) % n;
            (to[j] - to[i]).dot(self.at[j] - self.at[i]) > 0.0
        });
        same.then_some(to)
    }

    /// The smallest box round it: its long axis, length and width.
    pub fn long_way(&self) -> (Vec2, f32, f32) {
        let n = self.at.len();
        let mut best = (Vec2::X, 0.0, 0.0, f32::MAX);
        for i in 0..n {
            let t = (self.at[(i + 1) % n] - self.at[i]).normalize_or_zero();
            let span = |d: Vec2| {
                let each = self.at.iter().map(|p| p.dot(d));
                each.clone().fold(f32::MIN, f32::max) - each.fold(f32::MAX, f32::min)
            };
            let (l, w) = (span(t), span(t.perp()));
            if l * w < best.3 {
                best = if l >= w {
                    (t, l, w, l * w)
                } else {
                    (t.perp(), w, l, l * w)
                };
            }
        }
        (best.0, best.1, best.2)
    }
}

/// How many steps a quarter of a bend with radius `r` takes, so that it looks round.
pub fn steps(r: f32) -> usize {
    ((r * 0.5).ceil() as usize).clamp(3, 9)
}

/// An oval of half size `h`; `full` from 0 (a pointed lens) over 0.5 (an ellipse) to 1 (nearly a
/// rectangle).
pub fn oval(c: Vec2, h: Vec2, full: f32, along: Vec2, many: usize) -> Vec<Vec2> {
    let power = 2.0 / (1.35 + 2.6 * full * full + 0.7 * full);
    let fine = many * 6;
    let at: Vec<Vec2> = (0..=fine)
        .map(|i| {
            let (s, x) = (-(i as f32) / fine as f32 * std::f32::consts::TAU).sin_cos();
            let round = |v: f32| v.signum() * v.abs().powf(power);
            c + along * (round(x) * h.x) + along.perp() * (round(s) * h.y)
        })
        .collect();
    // Sides of one length all the way round.
    let whole: f32 = at.windows(2).map(|w| w[0].distance(w[1])).sum();
    let (mut far, mut k) = (0.0, 0);
    (0..many)
        .map(|i| {
            let to = whole * i as f32 / many as f32;
            while k + 2 < at.len() && far + at[k].distance(at[k + 1]) < to {
                far += at[k].distance(at[k + 1]);
                k += 1;
            }
            at[k].lerp(at[k + 1], (to - far) / at[k].distance(at[k + 1]).max(1e-4))
        })
        .collect()
}

/// A triangle with very round corners, `r` from its middle to them.
pub fn pebble(c: Vec2, r: f32, along: Vec2, many: usize) -> Vec<Vec2> {
    (0..many)
        .map(|i| {
            let a = -(i as f32) / many as f32 * std::f32::consts::TAU;
            c + along.rotate(Vec2::from_angle(a)) * (r * (0.93 + 0.07 * (3.0 * a).cos()))
        })
        .collect()
}

/// The bend round a corner `c` from the line that halves it to the front: `front` runs from the
/// corner along the wall, `inward` along the line that halves it. Both with their lengths.
pub fn corner(c: Vec2, front: Vec2, inward: Vec2, r: f32) -> Vec<Vec2> {
    let (f, m) = (front.normalize_or(Vec2::X), inward.normalize_or(Vec2::Y));
    let half = f.dot(m).clamp(-1.0, 1.0).acos().clamp(0.35, 1.45);
    let r = (r.min(front.length() * 0.85 * half.tan()))
        .min(inward.length() * 0.45 * half.sin() / (1.0 - half.sin()).max(0.01));
    let o = c + m * (r / half.sin());
    let (from, to) = (-m, (c + f * (r / half.tan()) - o) / r);
    let turn = from.perp_dot(to).atan2(from.dot(to));
    let many = steps(r);
    (0..=many)
        .map(|i| o + from.rotate(Vec2::from_angle(turn * i as f32 / many as f32)) * r)
        .collect()
}

/// A convex ring with its corners rounded by up to `r`.
pub fn round_off(ring: &[Vec2], r: f32) -> Vec<Vec2> {
    let n = ring.len();
    let mut out = Vec::new();
    for i in 0..n {
        let (a, c, b) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        let (back, on) = ((a - c) * 0.5, (b - c) * 0.5);
        let m = (back.normalize_or_zero() + on.normalize_or_zero()).normalize_or(Vec2::X);
        let m = m * back.length().min(on.length()) * 2.0;
        let short = back.length().min(on.length());
        let arc = |to: Vec2| corner(c, to.normalize_or_zero() * short, m, r);
        out.extend(arc(back).into_iter().rev());
        out.extend(arc(on).into_iter().skip(1));
    }
    out
}

/// A rectangle of half size `h` with corners rounded by `r`, turned so that
/// its long side runs along `along`.
pub fn rounded(c: Vec2, h: Vec2, r: f32, along: Vec2, steps: usize) -> Vec<Vec2> {
    let r = r.min(h.x).min(h.y).max(0.0);
    let side = along.perp();
    let mut to = Vec::with_capacity(4 * (steps + 1));
    for (q, (sx, sy)) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        for k in 0..=steps {
            let a = (1.0 - q as f32 - k as f32 / steps.max(1) as f32) * std::f32::consts::FRAC_PI_2;
            let p = Vec2::new(sx * (h.x - r) + r * a.cos(), sy * (h.y - r) + r * a.sin());
            to.push(c + along * p.x + side * p.y);
        }
    }
    to.dedup_by(|a, b| a.distance(*b) < 0.02);
    if to.len() > 1 && to[0].distance(to[to.len() - 1]) < 0.02 {
        to.pop();
    }
    to
}
