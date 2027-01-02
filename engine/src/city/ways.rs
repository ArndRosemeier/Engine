//! The closed ways on which a city's vehicles go. Streets become a net of junctions; at each
//! junction every way in has one way out, so that whoever follows them comes back to where they
//! began. Nobody ever starts or ends: they drive on, round the next corner, and turn round where
//! a street is a dead end.
//!
//! In the streets everybody keeps to one beat: each junction lets each of its ways in through at
//! its own moment of the beat, so two never meet on a crossing, and who is early slows down or
//! waits. All of it is worked out once. Where somebody is depends on the time alone.
//!
//! The moments are found by trying: [`Followed`] says who would meet on a junction, and once it is
//! known how fast everybody goes, [`Laid::still_meet`] follows one whole beat and those who meet
//! all the same choose again. Where that does not help, a street is left without traffic.
use super::plan::{pavement, Street};
use crate::fast_map::HashMap;
use crate::parallel::shared_out;
use crate::rng::SplitMix64;
use glam::{IVec2, Vec2, Vec3};
use rayon::prelude::*;
use std::f32::consts::PI;

/// Seconds between two places on a way: a junction's round.
pub(super) const BEAT_S: f32 = 18.0;
/// How fast one goes over a junction, and how hard one brakes, metres and seconds.
const CROSS: f32 = 4.0;
const BRAKE: f32 = 2.0;
/// Coaches keep to streets wider than this.
pub(super) const COACH_M: f32 = 14.0;
/// How far before a junction one waits.
const WAIT_M: f32 = CROSS * CROSS / (2.0 * BRAKE);
/// Ends of streets so near another street meet it.
const MEET_M: f32 = 9.0;
/// Who turns by more than this (radians) needs room for it.
const HAIRPIN: f32 = 2.1;
/// Who turns by more than this (radians) within a foot and a half turns on the spot.
const SHARP: f32 = 0.17;
/// How tight a bend may be, metres.
const BEND_M: f32 = 3.6;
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
        let s = gone(&p.drive, t);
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
    /// The slots of the beat in which one passes its two junctions, once they are chosen.
    slots: [Option<usize>; 2],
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
                .find(|n| nodes[*n].distance(at) < (width + 5.0).max(MEET_M + 7.0));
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
                    slots: [None; 2],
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
    if turn > HAIRPIN && (wide || p.distance(q) < 1.7 * BEND_M) {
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
    if !wide && turn < HAIRPIN {
        // The next street lies behind: round in a wider bend.
        let over = (q - p).normalize_or(d);
        reach *= 1.0 - 1.5 * (d.dot(over).min(0.0) + e.dot(over).min(0.0));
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
    let (many, mut edges) = net(&wide, !rules.street);
    let seed = rng.next_u64();
    // A junction at which one cannot get round or past each other loses its least street, for
    // those who drive: a few in a great city.
    let mut tries = if rules.street { 12 } else { 1 };
    loop {
        tries -= 1;
        let laid = lay(many, &edges, rules, seed);
        let bad = if tries > 0 { laid.sharp() } else { Vec::new() };
        if !bad.is_empty() {
            leave_out(&mut edges, &laid, &bad);
            continue;
        }
        let (timed, met) = laid.timed(&mut edges, rules, seed);
        if tries > 0 && !met.is_empty() {
            let bad: Vec<usize> = met.iter().flat_map(|m| [m.0, m.1]).collect();
            leave_out(&mut edges, &laid, &bad);
            continue;
        }
        return laid.closed(&edges, timed, height);
    }
}

/// Takes the least street out of each of these junctions, told by a way in.
fn leave_out(edges: &mut Vec<Edge>, laid: &Laid, bad: &[usize]) {
    let mut many: HashMap<usize, usize> = HashMap::default();
    for n in edges.iter().flat_map(|e| e.ends) {
        *many.entry(n).or_default() += 1;
    }
    let mut out: Vec<usize> = Vec::new();
    for &w in bad {
        let two = [w / 2, laid.next[w] / 2];
        if two.iter().any(|e| out.contains(e)) {
            continue;
        }
        let least = two.into_iter().min_by(|a, b| {
            let of = |e: usize| {
                let lonely = edges[e].ends.iter().any(|n| many[n] < 3);
                (lonely, edges[e].width, long(&edges[e].points))
            };
            of(*a)
                .partial_cmp(&of(*b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out.extend(least);
    }
    // Those who met there choose anew; everybody else keeps to what is settled.
    let there: Vec<usize> = out.iter().flat_map(|e| edges[*e].ends).collect();
    for e in edges.iter_mut() {
        if e.ends.iter().any(|n| there.contains(n)) {
            e.slots = [None; 2];
        }
    }
    let mut i = 0;
    edges.retain(|_| {
        i += 1;
        !out.contains(&(i - 1))
    });
}

/// The lanes of a net: for each way (an edge in one direction) the line from the end of the way
/// before it to its own end.
struct Laid {
    next: Vec<usize>,
    before: Vec<usize>,
    lines: Vec<Vec<(Vec2, f32)>>,
}

/// How one drives each way, and how long that takes.
type Driven = Vec<(Vec<[f32; 4]>, f32)>;
/// The slot of the beat in which each way passes its junction, and how it is driven.
type Timed = (Vec<usize>, Driven);

/// Lays the lanes and where each goes on at its junction.
fn lay(many: usize, edges: &[Edge], rules: &Rules, seed: u64) -> Laid {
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
    // Where each way goes on, and how near the junction it ends and begins.
    let mut next = vec![0; n];
    let (mut trim, mut start) = (vec![0.0f32; n], vec![0.0f32; n]);
    for (node, out) in leave.iter_mut().enumerate() {
        let mut rng = SplitMix64::new(seed ^ node as u64);
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        let all = out.len();
        // By how many streets each goes on, the liked ones first.
        let mut steps: Vec<usize> = match all {
            3 if rng.chance(0.5) => vec![1, 2],
            4 if rng.chance(0.75) => vec![2, 3, 1],
            // To the next street on one's own side nobody crosses anybody.
            _ => (1..all).rev().collect(),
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
        if let Some(at) = steps.iter().position(|s| hairpin(*s) < HAIRPIN) {
            steps.swap(0, at);
        } else if all == 3 {
            // One either way: from far side to far side there is more room for it.
            steps[0] = 1;
        }
        let step = steps.first().copied().unwrap_or(0);
        for i in 0..all {
            let (come, go) = (out[i].1 ^ 1, out[(i + step) % all].1);
            next[come] = go;
            // Who goes the same way the other way round goes as far beside the middle.
            let twin = 2 * step == all;
            let across = (out.iter().filter(|o| twin || o.1 != out[i].1))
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
            // Round a sharp corner the lanes meet early, and the bend needs room.
            let corner = (out[i].0 - out[(i + step) % all].0).rem_euclid(2.0 * PI);
            if rules.street && all > 1 && corner < 1.9 {
                let [a, b] = [come, go].map(|w| edges[w / 2].width * rules.aside);
                back = back.max((a.max(b) + BEND_M) / (corner * 0.5).tan().max(0.1));
            }
            for (w, back_to) in [(come, &mut trim), (go, &mut start)] {
                back_to[w] = back.min(long(&edges[w / 2].points) * 0.42);
            }
        }
    }
    // The middle of a stretch between its junctions, without the tiny steps in which a line beside
    // it would run back.
    let middle = |way: usize| {
        let p = points(way);
        let mut p = part(&p, start[way], long(&p) - trim[way]);
        let last = p[p.len() - 1];
        p.dedup_by(|b, a| a.distance(*b) < 1.5);
        if p.len() > 1 && p[p.len() - 1] != last {
            p.pop();
        }
        if p[p.len() - 1] != last {
            p.push(last);
        }
        p
    };
    let lane = |way: usize| {
        let p = middle(way);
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
            if next[w ^ 1] == before[w] ^ 1 && before[w] != w ^ 1 {
                // Somebody comes the other way: both keep beside one middle.
                let (a, c) = (middle(before[w]), middle(w));
                let (p, q) = (a[a.len() - 1], c[0]);
                let d = (p - a[a.len() - 2]).normalize_or(Vec2::X);
                let e = (c[1] - q).normalize_or(Vec2::X);
                let m = bend(p, d, q, e, !rules.street);
                let [from, to] = [before[w], w].map(|w| edges[w / 2].width * rules.aside);
                let last = m.len() - 1;
                return (0..=last)
                    .map(|i| {
                        let d = match i {
                            0 => d,
                            i if i == last => e,
                            i => (m[i + 1] - m[i - 1]).normalize_or(Vec2::X),
                        };
                        m[i] + d.perp() * (from + (to - from) * i as f32 / last as f32)
                    })
                    .chain(b[1..].iter().copied())
                    .collect();
            }
            let (p, q) = (a[a.len() - 1], b[0]);
            let d = (p - a[a.len() - 2]).normalize_or(Vec2::X);
            let e = (b[1] - q).normalize_or(Vec2::X);
            (bend(p, d, q, e, !rules.street).into_iter())
                .chain(b[1..].iter().copied())
                .collect()
        })
        .collect();
    let lines = rounded(lines, &next, &before, if rules.street { 1.4 } else { 12.0 });
    Laid {
        next,
        before,
        lines,
    }
}

impl Laid {
    fn far(&self, w: usize) -> f32 {
        self.lines[w][self.lines[w].len() - 1].1
    }

    /// The place `s` metres along a way, or a little before or after it.
    fn on(&self, w: usize, s: f32) -> Vec2 {
        if s < 0.0 {
            let b = self.before[w];
            along(&self.lines[b], (self.far(b) + s).max(0.0))
        } else if s > self.far(w) {
            along(&self.lines[self.next[w]], s - self.far(w))
        } else {
            along(&self.lines[w], s)
        }
    }

    /// Who stands `s` metres along a way.
    fn stands(&self, w: usize, s: f32, half: Vec2) -> Stands {
        let (front, back) = (self.on(w, s + 2.0), self.on(w, s - 2.0));
        Stands {
            at: (front + back) * 0.5,
            way: (front - back).normalize_or(Vec2::X),
            half,
        }
    }

    /// The ways in from which one would turn on the spot.
    fn sharp(&self) -> Vec<usize> {
        const STEP_M: f32 = 0.4;
        let turns = |w: &usize| {
            let on = self.next[*w];
            let way = |i: i32| self.stands(on, i as f32 * STEP_M, Vec2::ZERO).way;
            on != *w ^ 1 && (-10..150).any(|i| way(i).angle_to(way(i + 1)).abs() > SHARP)
        };
        let all = 0..self.next.len();
        shared_out(|| all.into_par_iter().filter(turns).collect())
    }

    /// When everybody passes their junctions and how they drive between them, and who meets all
    /// the same.
    fn timed(&self, edges: &mut [Edge], rules: &Rules, seed: u64) -> (Timed, Vec<(usize, usize)>) {
        let (n, far) = (self.next.len(), |w: usize| self.far(w));
        let mut rng = SplitMix64::new(seed);
        let mut met = Vec::new();
        let widths: Vec<f32> = edges.iter().map(|e| e.width).collect();
        let width = |w: usize| widths[w / 2];
        let quick: Vec<f32> = (0..n)
            .map(|w| takes(far(w), top(far(w), width(w))))
            .collect();
        let mut passes = vec![0; n];
        let mut drives: Vec<(Vec<[f32; 4]>, f32)> = Vec::new();
        if rules.street {
            let broad = |w: usize| width(w) > COACH_M;
            let goes = self.followed(broad);
            let slot = |w: usize| edges[w / 2].slots[w % 2];
            let mut all: Vec<usize> = (0..n).filter(|w| slot(*w).is_none()).collect();
            passes = (0..n)
                .map(|w| slot(w).unwrap_or_else(|| rng.int(0, SLOTS as u32 - 1) as usize))
                .collect();
            let drive = |w: usize, passes: &[usize]| {
                let time = moment(passes[w]) - moment(passes[self.before[w]]) - quick[w];
                let time = quick[w] + time.rem_euclid(BEAT_S);
                (drive(far(w), width(w), time), time)
            };
            drives = shared_out(|| (0..n).into_par_iter().map(|w| drive(w, &passes)).collect());
            let mut meets: Vec<Option<Vec<(usize, u64)>>> = vec![None; n];
            // What nobody can know before it is settled how fast each goes: who still meets is
            // told so, and chooses again.
            for _ in 0..14 {
                let new: Vec<usize> = all
                    .iter()
                    .copied()
                    .filter(|w| meets[*w].is_none())
                    .collect();
                let of = |w: &usize| goes.meets(*w);
                let found: Vec<_> = shared_out(|| new.par_iter().map(of).collect());
                for (w, m) in new.iter().zip(found) {
                    meets[*w] = Some(m);
                }
                choose(&all, &self.next, &self.before, &meets, &quick, &mut passes);
                for &w in &all {
                    for w in [w, self.next[w]] {
                        drives[w] = drive(w, &passes);
                    }
                }
                met = self.still_meet(&drives, &passes, broad, &goes.round(&all));
                if met.is_empty() {
                    met = self.still_meet(&drives, &passes, broad, &goes.round(&[]));
                }
                if met.is_empty() {
                    break;
                }
                all.clear();
                for &(a, b) in &met {
                    for (a, b) in [(a, b), (b, a)] {
                        let bit = 1 << ((passes[b] + SLOTS - passes[a]) % SLOTS);
                        let mine = meets[a].get_or_insert_with(|| goes.meets(a));
                        match mine.iter_mut().find(|m| m.0 == b) {
                            Some(m) => m.1 |= bit,
                            None => mine.push((b, bit)),
                        }
                        all.extend([a, self.before[a], self.next[a]]);
                        all.extend(mine.iter().map(|m| m.0));
                    }
                }
                all.sort_unstable();
                all.dedup();
            }
            for (w, slot) in passes.iter().enumerate() {
                edges[w / 2].slots[w % 2] = Some(*slot);
            }
        } else {
            // One metre a second: who flies here says how fast.
            drives.extend((0..n).map(|w| (vec![[0.0, 0.0, 1.0, 0.0]], far(w))));
        }
        ((passes, drives), met)
    }

    /// How each goes over its junction: at least this far and at most that far by each tick.
    fn followed(&self, broad: impl Fn(usize) -> bool + Sync) -> Followed {
        let follow = |w: usize| {
            let half = size(broad(w) && broad(self.next[w]));
            (0..FOLLOW[0] + FOLLOW[1])
                .map(|i| {
                    let t = (i as f32 - FOLLOW[0] as f32) * TICK_S;
                    [0.0, BRAKE * 0.5].map(|a| {
                        let s = CROSS * t + a * t.max(0.0).powi(2);
                        self.stands(w, self.far(w) + s, half)
                    })
                })
                .collect::<Vec<_>>()
        };
        let goes: Vec<Vec<[Stands; 2]>> =
            shared_out(|| (0..self.next.len()).into_par_iter().map(follow).collect());
        let mut by_cell: HashMap<IVec2, Vec<usize>> = HashMap::default();
        for (w, g) in goes.iter().enumerate() {
            by_cell.entry(Followed::cell(g)).or_default().push(w);
        }
        Followed { goes, by_cell }
    }

    /// Who drives into whom all the same, as the junctions whose moments brought them together.
    fn still_meet(
        &self,
        drives: &[(Vec<[f32; 4]>, f32)],
        passes: &[usize],
        broad: impl Fn(usize) -> bool + Sync,
        who: &[usize],
    ) -> Vec<(usize, usize)> {
        const CELL: f32 = 12.0;
        let at = |tick: usize| {
            let now = tick as f32 * TICK_S;
            let mut here: Vec<(IVec2, Stands, usize)> = Vec::new();
            for &w in who {
                let (drive, time) = &drives[w];
                let mut t = (now - moment(passes[self.before[w]])).rem_euclid(BEAT_S);
                while t < *time {
                    let stands = self.stands(w, gone(drive, t), size(broad(w)));
                    let junction = if t * 2.0 < *time { self.before[w] } else { w };
                    here.push(((stands.at / CELL).floor().as_ivec2(), stands, junction));
                    t += BEAT_S;
                }
            }
            here.sort_unstable_by_key(|h| (h.0.x, h.0.y));
            let mut met = Vec::new();
            for (i, a) in here.iter().enumerate() {
                for o in [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1)] {
                    let c = (a.0.x + o.0, a.0.y + o.1);
                    let from = if o == (0, 0) {
                        i + 1
                    } else {
                        here.partition_point(|h| (h.0.x, h.0.y) < c)
                    };
                    let those = here[from..].iter();
                    for b in those.take_while(|h| (h.0.x, h.0.y) == c) {
                        if a.2 != b.2 && a.1.apart(b.1) < 0.1 {
                            met.push((a.2, b.2));
                        }
                    }
                }
            }
            met
        };
        let ticks = 0..SLOTS * FINE;
        shared_out(|| ticks.into_par_iter().flat_map_iter(at).collect())
    }

    /// The closed ways these make.
    fn closed(
        &self,
        edges: &[Edge],
        (passes, mut drives): Timed,
        height: impl Fn(Vec2) -> f32,
    ) -> Vec<Loop> {
        let n = self.next.len();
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
                let (drive, time) = std::mem::take(&mut drives[w]);
                pieces.push(Piece {
                    line: (self.lines[w].iter())
                        .map(|(p, far)| (Vec3::new(p.x, height(*p), p.y), *far))
                        .collect(),
                    drive,
                    begins: t,
                });
                t += time;
                whole += self.far(w);
                narrow = narrow.min(edges[w / 2].width);
                w = self.next[w];
            }
            all.push(Loop {
                pieces,
                round_s: t,
                first_s: moment(passes[self.before[first]]),
                width: narrow,
                long: whole,
            });
        }
        all
    }
}

/// A vehicle on the ground: its middle, where it looks, and half its length and width.
#[derive(Clone, Copy)]
pub(super) struct Stands {
    pub at: Vec2,
    pub way: Vec2,
    pub half: Vec2,
}

impl Stands {
    /// How far two are apart; below 0 they stand in each other.
    pub(super) fn apart(self, other: Self) -> f32 {
        let between = other.at - self.at;
        let reach = |c: Self, n: Vec2| {
            (c.way.dot(n) * c.half.x).abs() + (c.way.perp().dot(n) * c.half.y).abs()
        };
        [self.way, self.way.perp(), other.way, other.way.perp()]
            .map(|n| between.dot(n).abs() - reach(self, n) - reach(other, n))
            .into_iter()
            .fold(f32::MIN, f32::max)
    }
}

/// The moments of a beat one may choose from, and how finely one is followed over a junction.
const SLOTS: usize = 36;
const FINE: usize = 2;
const TICK_S: f32 = BEAT_S / (SLOTS * FINE) as f32;
/// For how many ticks before and after its moment one is followed.
const FOLLOW: [usize; 2] = [14, 22];

/// Everybody on their way over a junction, and who passes near whom.
struct Followed {
    goes: Vec<Vec<[Stands; 2]>>,
    by_cell: HashMap<IVec2, Vec<usize>>,
}

impl Followed {
    fn cell(goes: &[[Stands; 2]]) -> IVec2 {
        const CELL: f32 = 48.0;
        (goes[FOLLOW[0]][0].at / CELL).floor().as_ivec2()
    }

    /// Who passes near a way's end.
    fn near(&self, w: usize) -> impl Iterator<Item = usize> + '_ {
        let c = Self::cell(&self.goes[w]);
        (-1..=1)
            .flat_map(move |x| (-1..=1).map(move |z| c + IVec2::new(x, z)))
            .filter_map(|c| self.by_cell.get(&c))
            .flatten()
            .copied()
    }

    /// These ways, those that go on from them and all near by; nobody named is everybody.
    fn round(&self, those: &[usize]) -> Vec<usize> {
        let mut is = vec![those.is_empty(); self.goes.len()];
        for w in those.iter().flat_map(|w| self.near(*w)) {
            // A way and the same one back share a street: whoever is on either is near.
            is[w] = true;
            is[w ^ 1] = true;
        }
        (0..is.len()).filter(|w| is[*w]).collect()
    }

    /// Who would drive into somebody at the end of `w`, with the moments, as bits, by which they
    /// must not be later.
    fn meets(&self, w: usize) -> Vec<(usize, u64)> {
        self.near(w)
            .filter(|v| *v != w)
            .map(|v| (v, self.bits(w, v)))
            .filter(|m| m.1 != 0)
            .collect()
    }

    fn bits(&self, w: usize, v: usize) -> u64 {
        let (a, b) = (&self.goes[w], &self.goes[v]);
        let mut bits = 0u64;
        for later in -(SLOTS as i32) / 2..SLOTS as i32 / 2 {
            let met = (0..a.len()).any(|i| {
                let j = i as i32 - later * FINE as i32;
                let Some(theirs) = usize::try_from(j).ok().and_then(|j| b.get(j)) else {
                    return false;
                };
                a[i].iter().any(|p| {
                    theirs.iter().any(|q| {
                        let far = p.half.length() + q.half.length();
                        p.at.distance_squared(q.at) < far * far && p.apart(*q) < 0.2
                    })
                })
            });
            if met {
                bits |= 1 << later.rem_euclid(SLOTS as i32);
            }
        }
        bits
    }
}

/// The place `s` metres along a line.
fn along(line: &[(Vec2, f32)], s: f32) -> Vec2 {
    let k = line.partition_point(|p| p.1 < s).clamp(1, line.len() - 1);
    let (a, b) = (line[k - 1], line[k]);
    a.0.lerp(b.0, ((s - a.1) / (b.1 - a.1).max(1e-3)).clamp(0.0, 1.0))
}

/// Half the length and width of who may drive in a street, with a little room.
fn size(broad: bool) -> Vec2 {
    if broad {
        Vec2::new(5.3, 1.35)
    } else {
        Vec2::new(2.5, 1.05)
    }
}

/// How far somebody has come after `t` seconds.
fn gone(drive: &[[f32; 4]], t: f32) -> f32 {
    let [from, s, v, a] = drive[drive.partition_point(|d| d[0] <= t).max(1) - 1];
    let t = t - from;
    s + v * t + 0.5 * a * t * t
}

/// When a slot of the beat begins.
fn moment(slot: usize) -> f32 {
    slot as f32 * BEAT_S / SLOTS as f32
}

/// Chooses anew the slots of the beat in which the ways in `those` pass their junctions: nobody
/// drives into anybody, and one waits little on the way from junction to junction.
fn choose(
    those: &[usize],
    next: &[usize],
    before: &[usize],
    meets: &[Option<Vec<(usize, u64)>>],
    quick: &[f32],
    at: &mut [usize],
) {
    let waits = |at: &[usize], w: usize| {
        let waits = (moment(at[w]) - moment(at[before[w]]) - quick[w]).rem_euclid(BEAT_S);
        waits + 40.0 * (waits - BEAT_S + 6.0).max(0.0)
    };
    for _ in 0..8 {
        for &w in those {
            let mut best = (f32::MAX, 0);
            for slot in 0..SLOTS {
                at[w] = slot;
                let met = (meets[w].iter().flatten())
                    .filter(|(v, bits)| bits >> ((at[*v] + SLOTS - slot) % SLOTS) & 1 == 1)
                    .count();
                let sum = waits(at, w) + waits(at, next[w]) + 2000.0 * met as f32;
                if sum < best.0 {
                    best = (sum, slot);
                }
            }
            at[w] = best.1;
        }
    }
}
