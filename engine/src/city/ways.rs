//! The closed ways on which a city's vehicles go. Streets become a net of junctions; at each
//! junction every way in has one way out, so that whoever follows them comes back to where they
//! began. Nobody ever starts or ends: they drive on, round the next corner, and turn round where
//! a street is a dead end.
//!
//! In the streets everybody keeps to one beat: each junction lets each of its ways in through at
//! its own moment of the beat, so two never meet on a crossing, and who is early slows down or
//! waits. All of it is worked out once. Where somebody is depends on the time alone.
use super::plan::{pavement, Street};
use crate::fast_map::HashMap;
use crate::rng::SplitMix64;
use glam::{IVec2, Vec2, Vec3};
use std::f32::consts::PI;

/// Seconds between two places on a way: a junction's round.
pub(super) const BEAT_S: f32 = 18.0;
/// How fast one goes over a junction, and how hard one brakes, metres and seconds.
const CROSS: f32 = 4.0;
const BRAKE: f32 = 2.0;
/// How far before a junction one waits.
const WAIT_M: f32 = CROSS * CROSS / (2.0 * BRAKE);
/// Ends of streets so near another street meet it.
const MEET_M: f32 = 9.0;
/// Who turns by more than this (radians) needs room for it.
const HAIRPIN: f32 = 2.1;
/// Shorter dead ends are left to those who live there.
const STUB_M: f32 = 160.0;

/// A stretch of a way: over a junction and on to the next.
struct Piece {
    /// Points on the ground with their distance from its start.
    line: Vec<(Vec3, f32)>,
    /// Moments with the distance, the speed and its change from then on.
    drive: Vec<[f32; 4]>,
    begins: f32,
}

impl Piece {
    fn long(&self) -> f32 {
        self.line[self.line.len() - 1].1
    }
}

/// A closed way.
pub(super) struct Loop {
    pieces: Vec<Piece>,
    /// Seconds once round, and when its start is passed.
    pub round_s: f32,
    pub first_s: f32,
    /// Its narrowest street.
    pub width: f32,
    pub long: f32,
}

impl Loop {
    /// The place `s` metres into a piece or a little before or after it.
    fn on(&self, mut i: usize, mut s: f32) -> Vec3 {
        let n = self.pieces.len();
        for _ in 0..8 {
            if s < 0.0 {
                i = (i + n - 1) % n;
                s += self.pieces[i].long();
            } else if s > self.pieces[i].long() {
                s -= self.pieces[i].long();
                i = (i + 1) % n;
            } else {
                break;
            }
        }
        let line = &self.pieces[i].line;
        let k = line.partition_point(|p| p.1 < s).clamp(1, line.len() - 1);
        let (a, b) = (line[k - 1], line[k]);
        a.0.lerp(b.0, ((s - a.1) / (b.1 - a.1).max(1e-3)).clamp(0.0, 1.0))
    }

    /// Where somebody is whose front and back are `half` metres off their middle, and which way
    /// they look.
    pub(super) fn at(&self, time: f32, half: f32) -> (Vec3, Vec2) {
        let t = (time - self.first_s).rem_euclid(self.round_s);
        let i = self.pieces.partition_point(|p| p.begins <= t).max(1) - 1;
        let p = &self.pieces[i];
        let t = t - p.begins;
        let [from, s, v, a] = p.drive[p.drive.partition_point(|d| d[0] <= t).max(1) - 1];
        let t = t - from;
        let s = s + v * t + 0.5 * a * t * t;
        let (front, back) = (self.on(i, s + half), self.on(i, s - half));
        let way = front - back;
        (
            (front + back) * 0.5,
            Vec2::new(way.x, way.z).normalize_or(Vec2::X),
        )
    }
}

/// How the ways of one net run.
pub(super) struct Rules {
    /// Streets this wide and wider.
    pub least_m: f32,
    /// Beside the middle, as a share of the street's width.
    pub aside: f32,
    /// In the streets, by the beat; else through the air, evenly and in wide bends.
    pub street: bool,
}

/// A stretch of street between two junctions.
struct Edge {
    ends: [usize; 2],
    points: Vec<Vec2>,
    width: f32,
}

fn long(points: &[Vec2]) -> f32 {
    points.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// The part of a line between two distances.
fn part(points: &[Vec2], from: f32, to: f32) -> Vec<Vec2> {
    let (mut far, mut out) = (0.0, Vec::new());
    for w in points.windows(2) {
        let l = w[0].distance(w[1]).max(1e-4);
        if far + l > from && out.is_empty() {
            out.push(w[0].lerp(w[1], ((from - far) / l).clamp(0.0, 1.0)));
        }
        if far + l >= to {
            out.push(w[0].lerp(w[1], ((to - far) / l).clamp(0.0, 1.0)));
            return out;
        }
        if far + l > from {
            out.push(w[1]);
        }
        far += l;
    }
    out
}

/// How near a line comes to a place, and how far along that is.
fn nearest(points: &[Vec2], p: Vec2) -> (f32, f32, Vec2) {
    let (mut far, mut best) = (0.0, (f32::MAX, 0.0, p));
    for w in points.windows(2) {
        let way = w[1] - w[0];
        let t = ((p - w[0]).dot(way) / way.length_squared().max(1e-6)).clamp(0.0, 1.0);
        let q = w[0] + way * t;
        let l = way.length();
        if q.distance(p) < best.0 {
            best = (q.distance(p), far + l * t, q);
        }
        far += l;
    }
    best
}

/// The net of the streets: its junctions and what lies between them.
fn net(streets: &[&Street], stubs: bool) -> (usize, Vec<Edge>) {
    const CELL: f32 = 64.0;
    let cell = |p: Vec2| (p / CELL).floor().as_ivec2();
    let mut lies: HashMap<IVec2, Vec<usize>> = HashMap::default();
    for (i, s) in streets.iter().enumerate() {
        for p in &s.path {
            let c = cell(*p);
            for (x, z) in (-1..=1).flat_map(|x| (-1..=1).map(move |z| (x, z))) {
                let here = lies.entry(c + IVec2::new(x, z)).or_default();
                if here.last() != Some(&i) {
                    here.push(i);
                }
            }
        }
    }
    let about = |p: Vec2| lies.get(&cell(p)).map_or(&[][..], |v| v);
    let mut nodes: Vec<Vec2> = Vec::new();
    let mut by_cell: HashMap<IVec2, Vec<usize>> = HashMap::default();
    // Where along each street its junctions lie.
    let mut cuts: Vec<Vec<(f32, usize)>> = vec![Vec::new(); streets.len()];
    for (i, s) in streets.iter().enumerate() {
        for (p, mine) in [(s.path[0], 0.0), (s.path[s.path.len() - 1], long(&s.path))] {
            let met = about(p)
                .iter()
                .filter(|j| **j != i)
                .map(|j| (nearest(&streets[*j].path, p), *j))
                .filter(|n| n.0 .0 < MEET_M)
                .min_by(|a, b| a.0 .0.total_cmp(&b.0 .0));
            let (at, width) = met.map_or((p, 0.0), |(m, j)| (m.2, streets[j].width));
            let c = cell(at);
            // Two that run into a wide street side by side make one junction.
            let near = (-1..=1)
                .flat_map(|x| (-1..=1).map(move |z| IVec2::new(x, z)))
                .filter_map(|o| by_cell.get(&(c + o)))
                .flatten()
                .copied()
                .find(|n| nodes[*n].distance(at) < (width * 0.9).max(MEET_M + 3.0));
            let node = near.unwrap_or_else(|| {
                by_cell.entry(c).or_default().push(nodes.len());
                nodes.push(at);
                nodes.len() - 1
            });
            cuts[i].push((mine, node));
            if let Some((m, j)) = met {
                cuts[j].push((m.1, node));
            }
        }
    }
    let mut edges = Vec::new();
    for (s, mut cut) in streets.iter().zip(cuts) {
        cut.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in cut.windows(2) {
            if w[0].1 != w[1].1 && w[1].0 - w[0].0 > 1.0 {
                edges.push(Edge {
                    ends: [w[0].1, w[1].1],
                    points: part(&s.path, w[0].0, w[1].0),
                    width: s.width,
                });
            }
        }
    }
    if !stubs {
        // A junction never loses its last streets.
        loop {
            let mut many = vec![0; nodes.len()];
            edges.iter().flat_map(|e| e.ends).for_each(|n| many[n] += 1);
            let before = edges.len();
            edges.retain(|e| {
                let [a, b] = e.ends.map(|n| many[n]);
                a.min(b) > 1 || a.max(b) < 3 || long(&e.points) > STUB_M
            });
            if edges.len() == before {
                break;
            }
        }
    }
    (nodes.len(), edges)
}

/// A curve from one lane into the next, round as a bend of a road.
fn bend(p: Vec2, d: Vec2, q: Vec2, e: Vec2, wide: bool) -> Vec<Vec2> {
    let turn = d.dot(e).clamp(-1.0, 1.0).acos();
    let (mut d, mut e) = (d, e);
    let mut reach = p.distance(q) / (3.0 * (turn * 0.25).cos().powi(2));
    if turn > HAIRPIN {
        // A dead end or a sharp corner: out first and then round.
        let side = if turn > 2.9 {
            (q - p).dot(d.perp())
        } else {
            d.perp_dot(e)
        };
        let (least, out) = if wide {
            (130.0, 1.0)
        } else {
            (11.0, 0.8 - 0.06 * p.distance(q).min(12.0))
        };
        let out = out * side.signum();
        (d, e) = (
            (d - d.perp() * out).normalize(),
            (e + e.perp() * out).normalize(),
        );
        reach = reach.max(least);
    }
    let (b, c) = (p + d * reach, q - e * reach);
    let steps = if wide { 16 } else { 8 };
    (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let u = 1.0 - t;
            p * (u * u * u) + b * (3.0 * u * u * t) + c * (3.0 * u * t * t) + q * (t * t * t)
        })
        .collect()
}

/// The same lines without corners: points about every `step` metres, each drawn towards its
/// neighbours, and those that say nothing new left out again. Each with its distance.
fn rounded(
    lines: Vec<Vec<Vec2>>,
    next: &[usize],
    before: &[usize],
    step: f32,
) -> Vec<Vec<(Vec2, f32)>> {
    let mut fine: Vec<Vec<Vec2>> = lines
        .iter()
        .map(|l| {
            let whole = long(l);
            let many = (whole / step).ceil().max(3.0) as usize;
            let (mut out, mut k, mut far) = (vec![l[0]], 1, 0.0);
            for i in 1..many {
                let to = whole * i as f32 / many as f32;
                while k + 1 < l.len() && far + l[k - 1].distance(l[k]) < to {
                    far += l[k - 1].distance(l[k]);
                    k += 1;
                }
                let t = (to - far) / l[k - 1].distance(l[k]).max(1e-4);
                out.push(l[k - 1].lerp(l[k], t.clamp(0.0, 1.0)));
            }
            out.push(l[l.len() - 1]);
            out
        })
        .collect();
    for _ in 0..4 {
        // The last point of a line is the first of the next.
        let was = fine.clone();
        for (w, line) in fine.iter_mut().enumerate() {
            let (a, b) = (&was[before[w]], &was[next[w]]);
            let mine = &was[w];
            let m = mine.len();
            for i in 0..m {
                let lo = if i > 0 { mine[i - 1] } else { a[a.len() - 2] };
                let hi = if i + 1 < m { mine[i + 1] } else { b[1] };
                line[i] = mine[i] * 0.5 + (lo + hi) * 0.25;
            }
        }
    }
    let thinned = |l: Vec<Vec2>| {
        let (mut out, mut far, mut from) = (vec![(l[0], 0.0)], 0.0, 0);
        for i in 1..l.len() {
            far += l[i - 1].distance(l[i]);
            let straight = i + 1 < l.len() && i - from < 12 && {
                let way = (l[i + 1] - l[from]).normalize_or(Vec2::X);
                (from + 1..=i).all(|k| (l[k] - l[from]).perp_dot(way).abs() < 0.02)
            };
            if !straight {
                out.push((l[i], far));
                from = i;
            }
        }
        out
    };
    fine.into_iter().map(thinned).collect()
}

/// How long a stretch takes when one goes `v` between its ends.
fn takes(long: f32, v: f32) -> f32 {
    2.0 * (v - CROSS).abs() / BRAKE + (long - (v * v - CROSS * CROSS).abs() / BRAKE) / v
}

/// The fastest one gets on a stretch.
fn top(long: f32, width: f32) -> f32 {
    let most = if width > 20.0 { 11.0f32 } else { 9.0 };
    most.min((CROSS * CROSS + BRAKE * long).sqrt())
}

/// How one drives a stretch in `time` seconds: slower, or with a halt before the junction.
fn drive(long: f32, width: f32, time: f32) -> Vec<[f32; 4]> {
    let mut out: Vec<[f32; 4]> = Vec::new();
    let (mut t, mut s, mut v) = (0.0, 0.0, CROSS);
    let mut go = |for_s: f32, a: f32| {
        if for_s > 1e-4 {
            out.push([t, s, v, a]);
            s += v * for_s + 0.5 * a * for_s * for_s;
            v += a * for_s;
            t += for_s;
        }
    };
    let most = top(long, width);
    // One's pace with a halt: a little slower than the fastest.
    let pace = (0.5 * CROSS * CROSS + BRAKE * (long - WAIT_M)).max(0.0);
    let pace = pace.sqrt().min(most * 0.85);
    let halt = (pace - CROSS) / BRAKE
        + (long - WAIT_M - (2.0 * pace * pace - CROSS * CROSS) / (2.0 * BRAKE)) / pace.max(0.1)
        + pace / BRAKE;
    let start = CROSS / BRAKE;
    if pace >= CROSS && halt + start <= time {
        go((pace - CROSS) / BRAKE, BRAKE);
        go(halt - (pace - CROSS) / BRAKE - pace / BRAKE, 0.0);
        go(pace / BRAKE, -BRAKE);
        go(time - halt - start, 0.0);
        go(start, BRAKE);
        return out;
    }
    let (mut slow, mut fast) = (
        0.3f32.max((CROSS * CROSS - BRAKE * long).max(0.0).sqrt()),
        most,
    );
    for _ in 0..24 {
        let v = (slow + fast) * 0.5;
        if takes(long, v) > time {
            slow = v;
        } else {
            fast = v;
        }
    }
    if (takes(long, fast) - time).abs() > 0.1 {
        // No room to slow down in: one creeps all the way.
        return vec![[0.0, 0.0, long / time, 0.0]];
    }
    let change = (fast - CROSS).abs() / BRAKE;
    let a = (fast - CROSS).signum() * BRAKE;
    go(change, a);
    go((time - 2.0 * change).max(0.0), 0.0);
    go(change, -a);
    out
}

/// All closed ways through the streets.
pub(super) fn loops(
    streets: &[Street],
    height: impl Fn(Vec2) -> f32,
    rules: &Rules,
    rng: &mut SplitMix64,
) -> Vec<Loop> {
    let wide: Vec<&Street> = streets
        .iter()
        .filter(|s| s.width > rules.least_m && s.path.len() > 1)
        .collect();
    let (many, edges) = net(&wide, !rules.street);
    // Each edge both ways: `2 * e` from its first end, `2 * e + 1` back.
    let points = |way: usize| {
        let mut p = edges[way / 2].points.clone();
        if way % 2 == 1 {
            p.reverse();
        }
        p
    };
    let mut leave: Vec<Vec<(f32, usize)>> = vec![Vec::new(); many];
    for way in 0..edges.len() * 2 {
        let p = part(&points(way), 0.0, 14.0);
        let d = p[p.len() - 1] - p[0];
        leave[edges[way / 2].ends[way % 2]].push((d.y.atan2(d.x), way));
    }
    let n = edges.len() * 2;
    // Where each way goes on, who goes first at its end, and how near the junction it ends.
    let (mut next, mut group) = (vec![0; n], vec![(0, 1); n]);
    let (mut trim, mut start) = (vec![0.0f32; n], vec![0.0f32; n]);
    for out in &mut leave {
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        let all = out.len();
        // To the next street on one's own side nobody crosses anybody.
        let mut steps = match all {
            1 => vec![(0, 1)],
            3 if rng.chance(0.5) => vec![(1, 3), (2, 1)],
            3 => vec![(2, 1), (1, 3)],
            4 if rng.chance(0.75) => vec![(2, 2), (3, 1)],
            4 => vec![(3, 1), (2, 2)],
            _ => vec![(all.max(1) - 1, 1)],
        };
        // A little rather the other way than round a hairpin.
        let hairpin = |step: usize| {
            (0..all)
                .map(|i| {
                    let d = (out[i].0 + PI - out[(i + step) % all].0).rem_euclid(2.0 * PI);
                    d.min(2.0 * PI - d)
                })
                .fold(0.0, f32::max)
        };
        if steps.len() > 1 && hairpin(steps[0].0) > HAIRPIN && hairpin(steps[1].0) < HAIRPIN {
            steps.swap(0, 1);
        }
        let (step, groups) = steps[0];
        for i in 0..all {
            let (come, go) = (out[i].1 ^ 1, out[(i + step) % all].1);
            next[come] = go;
            group[come] = (i % groups, groups);
            let across = (out.iter().filter(|o| o.1 != out[i].1))
                .map(|o| edges[o.1 / 2].width * 0.5)
                .fold(0.0, f32::max);
            let least = if rules.street {
                across - pavement(across) + 3.0
            } else {
                60.0
            };

            let mut back = if all == 1 {
                9.0f32.max(least * 0.5)
            } else {
                least
            };
            let between = (out[(i + step) % all].0 - out[i].0).rem_euclid(2.0 * PI);
            if rules.street && groups == 1 && between > PI + HAIRPIN {
                // Between two streets that run close together the lanes meet early.
                let (sin, cos) = (2.0 * PI - between).sin_cos();
                let [a, b] = [come, go].map(|w| edges[w / 2].width * rules.aside);
                back = back.max((a.max(b) * (1.0 + cos)) / sin.max(0.1) + 3.0);
            }
            for (w, back_to) in [(come, &mut trim), (go, &mut start)] {
                back_to[w] = back.min(long(&edges[w / 2].points) * 0.42);
            }
        }
    }
    let lane = |way: usize| {
        let p = points(way);
        let p = part(&p, start[way], long(&p) - trim[way]);
        let aside = edges[way / 2].width * rules.aside;
        let m = p.len();
        (0..m)
            .map(|i| {
                let d = (p[(i + 1).min(m - 1)] - p[i.saturating_sub(1)]).normalize_or(Vec2::X);
                p[i] + d.perp() * aside
            })
            .collect::<Vec<_>>()
    };
    let lanes: Vec<Vec<Vec2>> = (0..n).map(lane).collect();
    // The stretch that ends where `way` ends begins where the way before it ends.
    let mut before = vec![0; n];
    (0..n).for_each(|w| before[next[w]] = w);
    let lines: Vec<Vec<Vec2>> = (0..n)
        .map(|w| {
            let (a, b) = (&lanes[before[w]], &lanes[w]);
            let (p, q) = (a[a.len() - 1], b[0]);
            let d = (p - a[a.len() - 2]).normalize_or(Vec2::X);
            let e = (b[1] - q).normalize_or(Vec2::X);
            (bend(p, d, q, e, !rules.street).into_iter())
                .chain(b[1..].iter().copied())
                .collect()
        })
        .collect();
    let lines = rounded(lines, &next, &before, if rules.street { 1.4 } else { 12.0 });
    let far = |w: usize| lines[w][lines[w].len() - 1].1;
    let passes = if rules.street {
        let quick: Vec<f32> = (0..n)
            .map(|w| takes(far(w), top(far(w), edges[w / 2].width)))
            .collect();
        moments(&leave, &next, &before, &group, &quick, rng)
    } else {
        Vec::new()
    };
    let mut seen = vec![false; n];
    let mut all = Vec::new();
    for first in 0..n {
        if seen[first] {
            continue;
        }
        let (mut pieces, mut t, mut w) = (Vec::new(), 0.0, first);
        let (mut narrow, mut whole) = (f32::MAX, 0.0);
        while !seen[w] {
            seen[w] = true;
            let width = edges[w / 2].width;
            let (drive, time) = if rules.street {
                let quick = takes(far(w), top(far(w), width));
                let time = quick + (passes[w] - passes[before[w]] - quick).rem_euclid(BEAT_S);
                (drive(far(w), width, time), time)
            } else {
                // One metre a second: who flies here says how fast.
                (vec![[0.0, 0.0, 1.0, 0.0]], far(w))
            };
            pieces.push(Piece {
                line: (lines[w].iter())
                    .map(|(p, far)| (Vec3::new(p.x, height(*p), p.y), *far))
                    .collect(),
                drive,
                begins: t,
            });
            t += time;
            whole += far(w);
            narrow = narrow.min(width);
            w = next[w];
        }
        all.push(Loop {
            pieces,
            round_s: t,
            first_s: if rules.street {
                passes[before[first]]
            } else {
                0.0
            },
            width: narrow,
            long: whole,
        });
    }
    all
}

/// The moment of the beat at which each way in may pass its junction, chosen so that one waits
/// little on the way from junction to junction.
fn moments(
    leave: &[Vec<(f32, usize)>],
    next: &[usize],
    before: &[usize],
    group: &[(usize, usize)],
    quick: &[f32],
    rng: &mut SplitMix64,
) -> Vec<f32> {
    let mut at: Vec<f32> = (0..next.len()).map(|_| rng.range(0.0, BEAT_S)).collect();
    let loss = |at: &[f32], w: usize| {
        let waits = (at[w] - at[before[w]] - quick[w]).rem_euclid(BEAT_S);
        waits + 40.0 * (waits - BEAT_S + 6.0).max(0.0)
    };
    for _ in 0..5 {
        for out in leave.iter().filter(|o| !o.is_empty()) {
            let come: Vec<usize> = out.iter().map(|o| o.1 ^ 1).collect();
            let groups = group[come[0]].1;
            // Where nobody crosses anybody, each has a moment of its own.
            let sets: Vec<&[usize]> = match groups {
                1 => come.chunks(1).collect(),
                _ => vec![&come],
            };
            for set in sets {
                let mut best = (f32::MAX, 0.0);
                for k in 0..36 {
                    let from = k as f32 * BEAT_S / 36.0;
                    for &w in set {
                        at[w] = from + group[w].0 as f32 * BEAT_S / groups as f32;
                    }
                    let sum = set
                        .iter()
                        .map(|&w| loss(&at, w) + loss(&at, next[w]))
                        .sum::<f32>();
                    if sum < best.0 {
                        best = (sum, from);
                    }
                }
                for &w in set {
                    at[w] = best.1 + group[w].0 as f32 * BEAT_S / groups as f32;
                }
            }
        }
    }
    at
}
