//! Wild herds: animals that live together on open land, not each for itself
//! in a pen.
//!
//! The herd grazes round one pasture, then goes on to the next together.
//! Young keep beside their mothers, a few adults graze less and keep watch.
//! A danger that comes near ([`Herds::set_dangers`]) makes the watchers look
//! up and call; one that comes nearer, or a blow ([`Herds::alarm`]), makes
//! the whole herd run the same way, the scare passing from one to the next.
//! Mothers wait for their young. When it is over they look back, gather and
//! graze again. What happens is told in [`Herds::take_events`], for sounds.

use super::{
    decide, pick, point_in, random_in, range, stop, unit, Act, Beast, HerdId, HerdState, Herds,
    Kind,
};
use crate::angle::wrap_deg as wrap180;
use crate::flat;
use glam::{Mat4, Vec2, Vec3};
use std::sync::Arc;

/// How a wild herd lives ([`super::Herd::wild`]). Distances in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct Wild {
    /// Where it likes to graze, in its range. Empty: anywhere in the range.
    pub pastures: Vec<Vec2>,
    /// How long it stays at one pasture, in seconds (min, max).
    pub stay_s: (f32, f32),
    /// A danger nearer than this is seen: heads up.
    pub notice_m: f32,
    /// A danger nearer than this: the herd runs.
    pub bolt_m: f32,
    /// How far it runs.
    pub flee_m: f32,
    /// Share of the adults that keep watch (0..1; at least one).
    pub watch: f32,
}

impl Default for Wild {
    fn default() -> Self {
        Self {
            pastures: Vec::new(),
            stay_s: (120.0, 300.0),
            notice_m: 60.0,
            bolt_m: 25.0,
            flee_m: 120.0,
            watch: 0.2,
        }
    }
}

impl Wild {
    pub(super) fn problem(&self) -> Option<&'static str> {
        let pos = |v: f32| v.is_finite() && v > 0.0;
        if self.pastures.iter().any(|p| !p.is_finite()) {
            return Some("a wild herd's pastures must be finite");
        }
        if !pos(self.stay_s.0) || self.stay_s.1 < self.stay_s.0 || !self.stay_s.1.is_finite() {
            return Some("a wild herd's stay must be > 0 and min <= max");
        }
        if !pos(self.flee_m) || !(self.bolt_m >= 0.0 && self.notice_m >= self.bolt_m) {
            return Some("a wild herd needs flee > 0 and notice >= bolt >= 0");
        }
        if !self.notice_m.is_finite() || !(0.0..=1.0).contains(&self.watch) {
            return Some("a wild herd's notice must be finite and its watch within 0..=1");
        }
        None
    }
}

/// Something wild herds are afraid of, where it is now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Danger {
    pub at: Vec2,
    /// How much they fear it: 1 is seen and fled at the herd's own
    /// distances, 2 at twice those, 0.5 (someone who creeps) at half.
    pub dread: f32,
}

/// What a wild herd did ([`Herds::take_events`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HerdNews {
    /// This animal saw a danger and called.
    Warned,
    /// This animal took flight.
    Bolted,
    /// The flight is over.
    Calmed,
    /// The herd sets out for another pasture.
    MovedOn,
}

/// One thing a wild herd did, and where.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HerdEvent {
    pub herd: HerdId,
    /// The animal (its [`super::AnimalView::index`]).
    pub index: usize,
    pub at: Vec2,
    pub news: HerdNews,
}

/// Places animals must not go: true for what is barred.
pub(super) struct Barred(Arc<dyn Fn(Vec2) -> bool + Send + Sync>);

impl Barred {
    fn at(&self, p: Vec2) -> bool {
        (self.0)(p)
    }
}

impl std::fmt::Debug for Barred {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Barred")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mood {
    Calm,
    /// A danger is in sight, for this long.
    Wary {
        from: Vec2,
        secs: f32,
    },
    Flight {
        from: Vec2,
        goal: Vec2,
        secs: f32,
    },
}

/// What an animal will do in a moment: a scare takes time to pass through a
/// herd, and nobody sets out at the same instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Cue {
    Look,
    Go,
    Bolt,
}

/// What a wild animal has besides a penned one.
#[derive(Clone, Debug, Default)]
pub(super) struct Kin {
    pub mother: Option<usize>,
    pub watches: bool,
    pub cue: Option<(f32, Cue)>,
    /// How far it turns off its way, round something (degrees), and when it
    /// looks again.
    pub detour: f32,
    pub look_in: f32,
    /// The bends on its way to another pasture, the next one last.
    pub bends: Vec<Vec2>,
}

#[derive(Debug)]
pub(super) struct WildState {
    set: Wild,
    pub pasture: Vec2,
    stay: f32,
    mood: Mood,
    /// It does not mind a danger it has looked at long enough, for so long.
    used_to_it: f32,
    /// Where the adults' middle is.
    centre: Vec2,
    /// The bends on the way to the pasture, the next one last.
    way: Vec<Vec2>,
}

impl WildState {
    pub fn new(set: Wild, at: Vec2, rng: &mut u64) -> Self {
        let stay = range(set.stay_s, rng) * (0.3 + 0.7 * unit(rng));
        Self {
            set,
            pasture: at,
            stay,
            mood: Mood::Calm,
            used_to_it: 0.0,
            centre: at,
            way: Vec::new(),
        }
    }
}

/// The line a body lies along on the ground, and half its width.
fn body(b: &Beast, k: &Kind) -> (Vec2, Vec2, f32) {
    let fwd = Vec2::from(flat::toward(b.yaw)) * b.scale;
    (
        b.at + fwd * k.spine.0,
        b.at + fwd * k.spine.1,
        k.half_width * b.scale,
    )
}

/// The room between two bodies (below 0: one is in the other), and the way
/// from the second to the first.
fn gap(a: (Vec2, Vec2, f32), b: (Vec2, Vec2, f32)) -> (f32, Vec2) {
    let mut best = (f32::MAX, Vec2::ZERO);
    for p in [a.0, a.1, (a.0 + a.1) * 0.5] {
        let (d, t) = flat::to_line(p, b.0, b.1);
        if d < best.0 {
            best = (d, p - b.0.lerp(b.1, t));
        }
    }
    for p in [b.0, b.1, (b.0 + b.1) * 0.5] {
        let (d, t) = flat::to_line(p, a.0, a.1);
        if d < best.0 {
            best = (d, a.0.lerp(a.1, t) - p);
        }
    }
    let away = (a.0 + a.1 - b.0 - b.1).normalize_or(Vec2::X);
    (best.0 - a.2 - b.2, best.1.normalize_or(away))
}

/// How far a band of this herd spreads round its middle.
pub(super) fn spread(h: &HerdState, k: &Kind) -> f32 {
    let n = h.beasts.iter().filter(|b| !b.taken).count() as f32;
    k.animal.space_m * n.sqrt() * (1.1 - 0.5 * k.animal.flocking)
}

/// Speed by size: a body half as large swings its legs faster, so it is more
/// than half as fast.
fn by_size(b: &Beast) -> f32 {
    b.scale.sqrt()
}

/// The herd's own thoughts, before its animals move.
pub(super) fn think(
    h: &mut HerdState,
    id: HerdId,
    kinds: &[Kind],
    dangers: &[Danger],
    barred: Option<&Barred>,
    dt: f32,
    events: &mut Vec<HerdEvent>,
) {
    let Some(mut w) = h.wild.take() else { return };
    let alive = || h.beasts.iter().enumerate().filter(|(_, b)| !b.taken);
    let grown = || alive().filter(|(_, b)| b.kin.mother.is_none());
    let n = grown().count();
    if n > 0 {
        w.centre = grown().map(|(_, b)| b.at).sum::<Vec2>() / n as f32;
    }
    // The danger felt strongest, and who is nearest to it.
    let felt = (dangers.iter())
        .flat_map(|d| alive().map(move |(i, b)| (b.at.distance(d.at) / d.dread.max(1e-3), i, d.at)))
        .min_by(|a, b| a.0.total_cmp(&b.0));
    w.used_to_it -= dt;
    let fresh = match w.mood {
        Mood::Flight { secs, .. } => secs > 4.0,
        _ => true,
    };
    if let Some((_, first, from)) = felt.filter(|f| fresh && f.0 < w.set.bolt_m) {
        let flee_m = w.set.flee_m;
        bolt(h, &mut w, kinds, from, first, flee_m, barred);
    }
    match &mut w.mood {
        Mood::Calm => {
            if let Some((_, first, from)) =
                felt.filter(|f| f.0 < w.set.notice_m && w.used_to_it <= 0.0)
            {
                wary(h, &mut w, id, kinds, from, first, events);
            } else {
                // The stay begins when they get there (or cannot).
                let first = h.beasts.iter().find(|b| !b.taken);
                let there = first
                    .is_none_or(|b| w.centre.distance(w.pasture) < 1.5 * spread(h, &kinds[b.kind]));
                if there || !h.beasts.iter().any(|b| !b.taken && b.goes()) {
                    w.stay -= dt;
                }
                if w.stay <= 0.0 {
                    w.stay = range(w.set.stay_s, &mut h.rng);
                    move_on(h, &mut w, id, kinds, None, barred, events);
                }
            }
        }
        Mood::Wary { from, secs } => {
            *secs += dt;
            let seen = felt.filter(|f| f.0 < w.set.notice_m * 1.15);
            if let Some((_, _, at)) = seen {
                *from = at;
            }
            let (from, secs) = (*from, *secs);
            if seen.is_none() && secs > 4.0 {
                w.mood = Mood::Calm;
            } else if secs > 14.0 {
                // It stays where it is: the herd goes on, away from it.
                w.mood = Mood::Calm;
                w.used_to_it = 30.0;
                move_on(h, &mut w, id, kinds, Some(from), barred, events);
            } else {
                for b in h.beasts.iter_mut() {
                    if let Act::Watch { from: f } = &mut b.act {
                        *f = from;
                        if b.kin.watches {
                            b.left = b.left.max(1.0);
                        }
                    }
                }
            }
        }
        Mood::Flight { secs, .. } => {
            *secs += dt;
            let running = h.beasts.iter().any(|b| {
                !b.taken
                    && (matches!(b.act, Act::Run { fleeing: true, .. })
                        || matches!(b.kin.cue, Some((_, Cue::Bolt))))
            });
            if !running {
                w.mood = Mood::Calm;
                w.pasture = w.centre;
                w.stay = range(w.set.stay_s, &mut h.rng);
                w.used_to_it = 6.0;
                let first = (h.beasts.iter().position(|b| !b.taken)).unwrap_or(0);
                events.push(HerdEvent {
                    herd: id,
                    index: first,
                    at: w.centre,
                    news: HerdNews::Calmed,
                });
            }
        }
    }
    h.wild = Some(w);
}

/// Heads up, the watchers first; one of them calls.
pub(super) fn wary(
    h: &mut HerdState,
    w: &mut WildState,
    id: HerdId,
    kinds: &[Kind],
    from: Vec2,
    first: usize,
    events: &mut Vec<HerdEvent>,
) {
    w.mood = Mood::Wary { from, secs: 0.0 };
    // The watcher nearest to it calls; without one, whoever saw it.
    let caller = (h.beasts.iter().enumerate())
        .filter(|(_, b)| !b.taken && b.kin.watches && b.upright())
        .min_by(|a, b| {
            let d = |b: &Beast| b.at.distance_squared(from);
            d(a.1).total_cmp(&d(b.1))
        })
        .map_or(first, |(i, _)| i);
    for (i, b) in h.beasts.iter_mut().enumerate() {
        let late = if i == caller {
            0.0
        } else if b.kin.watches {
            0.2 + 0.6 * unit(&mut h.rng)
        } else {
            0.9 + 1.8 * unit(&mut h.rng)
        };
        b.kin.cue = Some((late, Cue::Look));
    }
    let b = &mut h.beasts[caller];
    if b.upright() {
        let k = &kinds[b.kind];
        b.kin.cue = None;
        b.act = Act::Watch { from };
        b.left = 4.0;
        if k.warn_s > 0.0 && k.can_look(b, from) {
            b.act = Act::Warn;
            b.left = k.warn_s;
        }
    }
    events.push(HerdEvent {
        herd: id,
        index: caller,
        at: b.at,
        news: HerdNews::Warned,
    });
}

/// The whole herd runs from `from`; `first` felt it first.
pub(super) fn bolt(
    h: &mut HerdState,
    w: &mut WildState,
    kinds: &[Kind],
    from: Vec2,
    first: usize,
    flee_m: f32,
    barred: Option<&Barred>,
) {
    let away = (w.centre - from).normalize_or(Vec2::from(flat::toward(360.0 * unit(&mut h.rng))));
    let size = (h.beasts.iter().map(|b| kinds[b.kind].half_len * b.scale)).fold(1.0, f32::max);
    // Straight away from it if that way is open, else the best way round.
    let mut best = (f32::MIN, w.centre + away * flee_m);
    for off in [0.0f32, 25.0, -25.0, 50.0, -50.0, 80.0, -80.0, 115.0, -115.0] {
        let dir = Vec2::from_angle(off.to_radians()).rotate(away);
        let mut open = 0.0;
        let step = size * 0.8;
        while open < flee_m {
            let p = w.centre + dir * (open + step);
            if !point_in(&h.inner, p) || barred.is_some_and(|b| b.at(p)) {
                break;
            }
            open += step;
        }
        let open = open.min(flee_m);
        let goal = w.centre + dir * open;
        let score = goal.distance(from) / flee_m + 0.6 * off.to_radians().cos();
        if score > best.0 {
            best = (score, goal);
        }
    }
    w.mood = Mood::Flight {
        from,
        goal: best.1,
        secs: 0.0,
    };
    let start = h.beasts[first].at;
    for b in h.beasts.iter_mut() {
        // The scare runs through the herd at some 25 m/s.
        let late = b.at.distance(start) / 25.0 + 0.45 * unit(&mut h.rng);
        b.kin.cue = Some((late, Cue::Bolt));
    }
}

/// On to another pasture, away from `shun` if there is something to shun.
fn move_on(
    h: &mut HerdState,
    w: &mut WildState,
    id: HerdId,
    kinds: &[Kind],
    shun: Option<Vec2>,
    barred: Option<&Barred>,
    events: &mut Vec<HerdEvent>,
) {
    let mut best = (f32::MIN, w.pasture);
    for i in 0..12 {
        let p = match w.set.pastures.len() {
            0 => random_in(&h.inner, &mut h.rng),
            n if i < n => w.set.pastures[i],
            n => w.set.pastures[pick(n, &mut h.rng)],
        };
        let d = p.distance(w.centre);
        // Somewhere else, but not the far end of the country.
        let mut score = (d / 40.0).min(1.0) - d / 400.0 + unit(&mut h.rng) * 0.6;
        if let Some(s) = shun {
            score += ((p.distance(s) - w.centre.distance(s)) / w.set.notice_m).clamp(-2.0, 1.0);
        }
        if score > best.0 {
            best = (score, p);
        }
    }
    w.way.clear();
    if let Some(barred) = barred {
        let size = (h.beasts.iter().map(|b| kinds[b.kind].half_len * b.scale)).fold(1.0, f32::max);
        match way_round(w.centre, best.1, size, &h.pen, barred) {
            Some(way) => w.way = way,
            None => return, // no way there: it stays
        }
    }
    w.pasture = best.1;
    let mut leader: Option<usize> = None;
    for (i, b) in h.beasts.iter_mut().enumerate() {
        if b.taken || b.kin.mother.is_some() {
            continue;
        }
        let late = if leader.is_none() {
            0.0
        } else {
            1.5 + 9.0 * unit(&mut h.rng)
        };
        leader = leader.or(Some(i));
        b.kin.cue = Some((late, Cue::Go));
    }
    if let Some(index) = leader {
        events.push(HerdEvent {
            herd: id,
            index,
            at: h.beasts[index].at,
            news: HerdNews::MovedOn,
        });
    }
}

/// The bends of a way from `a` to `b` that stays in `range` and off what is
/// barred, the first one last; None when there is none. Looks at the land in
/// steps of a few body lengths, and only where the search comes by.
fn way_round(a: Vec2, b: Vec2, size: f32, range: &[Vec2], barred: &Barred) -> Option<Vec<Vec2>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let bad = |p: Vec2| {
        let side = [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y];
        !point_in(range, p) || barred.at(p) || side.iter().any(|s| barred.at(p + *s * size))
    };
    let clear = |p: Vec2, q: Vec2| {
        let n = (p.distance(q) / size).ceil().max(1.0) as usize;
        (1..n).all(|i| !bad(p.lerp(q, i as f32 / n as f32)))
    };
    if clear(a, b) {
        return Some(Vec::new());
    }
    let cell = (a.distance(b) / 40.0).max(size * 1.5);
    let at = |c: (i32, i32)| a + Vec2::new(c.0 as f32, c.1 as f32) * cell;
    let mut from = crate::fast_map::HashMap::default();
    let mut open = BinaryHeap::new();
    // Costs in centimetres: whole numbers sort the same everywhere.
    let cm = |m: f32| (m * 100.0) as u32;
    from.insert((0, 0), ((0, 0), 0u32));
    open.push(Reverse((cm(a.distance(b)), (0i32, 0i32))));
    for _ in 0..4000 {
        let Reverse((_, c)) = open.pop()?;
        if at(c).distance(b) <= cell * 1.5 && clear(at(c), b) {
            // Back along it, leaving out every bend one can see past.
            let mut cells = vec![at(c)];
            let mut c = c;
            while c != (0, 0) {
                c = from[&c].0;
                cells.push(at(c));
            }
            let (mut bends, mut seen) = (Vec::new(), b);
            for pair in cells.windows(2) {
                if !clear(seen, pair[1]) {
                    bends.push(pair[0]);
                    seen = pair[0];
                }
            }
            return Some(bends);
        }
        let so_far = from[&c].1;
        for (dx, dz) in [
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (1, 1),
            (-1, 1),
            (-1, -1),
            (1, -1),
        ] {
            let next = (c.0 + dx, c.1 + dz);
            let cost = so_far + cm(cell * ((dx * dx + dz * dz) as f32).sqrt());
            if from.get(&next).is_some_and(|f| f.1 <= cost) || bad(at(next)) {
                continue;
            }
            from.insert(next, (c, cost));
            open.push(Reverse((cost + cm(at(next).distance(b)), next)));
        }
    }
    None
}

/// Before an animal moves: what it was told a moment ago, and its mother.
pub(super) fn heed(
    h: &mut HerdState,
    i: usize,
    b: &mut Beast,
    k: &Kind,
    dt: f32,
    id: HerdId,
    events: &mut Vec<HerdEvent>,
) {
    let Some(w) = &h.wild else { return };
    let (centre, pasture, mood) = (w.centre, w.pasture, w.mood);
    if !b.goes() {
        b.kin.bends.clear();
    }
    if let Some((late, cue)) = b.kin.cue {
        b.kin.cue = Some((late - dt, cue));
        if late - dt <= 0.0 {
            let room = spread(h, k);
            let own = ((b.at - centre) * 0.8).clamp_length_max(room);
            let lies = matches!(b.act, Act::Lying | Act::LieDown);
            if lies && cue != Cue::Look {
                // First on its feet.
                b.act = Act::GetUp;
                b.left = k.up_s.max(0.6);
            }
            if b.act == Act::GetUp && cue != Cue::Look {
                b.kin.cue = Some((b.left.max(0.05), cue));
                if b.left <= dt {
                    b.act = Act::Stand(None);
                }
            } else {
                b.kin.cue = None;
                match (cue, mood) {
                    (Cue::Look, Mood::Wary { from, .. }) if b.upright() && !b.goes() => {
                        b.act = Act::Watch { from };
                        b.left = range((3.0, 7.0), &mut h.rng);
                    }
                    (Cue::Go, _) => {
                        b.act = Act::Walk {
                            to: pasture + own,
                            grazing: false,
                        };
                        b.kin.bends.clone_from(&w.way);
                        let (mut at, mut long) = (b.at, 0.0);
                        for p in w.way.iter().rev().chain([&pasture]) {
                            long += at.distance(*p);
                            at = *p;
                        }
                        b.left = 20.0 + 2.0 * long / k.walk_mps;
                    }
                    (Cue::Bolt, Mood::Flight { goal, .. }) => {
                        let runs = matches!(b.act, Act::Run { fleeing: true, .. });
                        b.act = Act::Run {
                            to: goal + own,
                            fleeing: true,
                        };
                        b.left = 20.0 + 3.0 * goal.distance(b.at) / k.fast();
                        if !runs {
                            events.push(HerdEvent {
                                herd: id,
                                index: i,
                                at: b.at,
                                news: HerdNews::Bolted,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    follow(h, i, b, k, mood);
}

/// A young one keeps beside its mother.
fn follow(h: &mut HerdState, i: usize, b: &mut Beast, k: &Kind, mood: Mood) {
    let Some(mut m) = b.kin.mother else { return };
    if h.beasts.get(m).is_none_or(|o| o.taken) {
        // Lost her: the nearest grown one takes it on.
        let next = (h.beasts.iter().enumerate())
            .filter(|(j, o)| *j != i && !o.taken && o.kin.mother.is_none())
            .min_by(|x, y| x.1.at.distance(b.at).total_cmp(&y.1.at.distance(b.at)));
        let Some((j, _)) = next else { return };
        m = j;
        b.kin.mother = Some(j);
    }
    let her = &h.beasts[m];
    let length = k.half_len * b.scale * 2.0;
    if !b.upright() {
        // Up, when she goes.
        if b.act != Act::GetUp && (her.goes() || b.at.distance(her.at) > length * 2.6) {
            b.act = Act::GetUp;
            b.left = k.up_s.max(0.6);
        } else if b.act == Act::GetUp && b.left <= 0.0 {
            b.act = Act::Stand(None);
            b.left = 0.5;
        }
        return;
    }
    let fwd = Vec2::from(flat::toward(her.yaw));
    // Her body between it and the danger; when she faces that, as it stands.
    let here = fwd.perp().dot(b.at - her.at).signum();
    let side = match mood {
        Mood::Wary { from, .. } | Mood::Flight { from, .. } => {
            let off = fwd.perp().dot((her.at - from).normalize_or_zero());
            if off.abs() > 0.5 {
                off.signum()
            } else {
                here
            }
        }
        Mood::Calm => here,
    };
    let beside = her.at + fwd.perp() * side * (length * 0.55 + k.half_width * her.scale);
    let (d, off) = (b.at.distance(her.at), b.at.distance(beside));
    let flees = her.act.state() == super::AnimalState::Fleeing;
    let ahead = beside + fwd * her.speed * 1.2;
    if flees {
        if b.kin.cue.is_none() {
            b.act = Act::Run {
                to: ahead,
                fleeing: true,
            };
            b.left = b.left.max(3.0);
        }
    } else if matches!(b.act, Act::Run { fleeing: true, .. }) {
        if b.kin.cue.is_none() && off < length {
            b.act = Act::Watch { from: her.at };
            b.left = 2.0;
        } else {
            b.act = Act::Run {
                to: beside,
                fleeing: true,
            };
        }
    } else if !b.goes() && gap(body(b, k), her.shape).0 < 0.0 {
        // She turned, and it stands in her way: quickly out of it.
        b.act = Act::Run {
            to: beside,
            fleeing: false,
        };
        b.left = 4.0;
    } else if her.goes() && off > length * 0.5 || d > length * 2.6 {
        // It trots when it has fallen behind, else walks at her side.
        let late = off > length * 1.5 || her.speed > k.walk_mps * by_size(b);
        b.act = if late && k.run_mps > 0.0 {
            Act::Run {
                to: ahead,
                fleeing: false,
            }
        } else {
            Act::Walk {
                to: ahead,
                grazing: false,
            }
        };
        b.left = b.left.max(4.0);
    }
}

/// What a wild animal does next by itself.
pub(super) fn choose(h: &mut HerdState, i: usize, b: &mut Beast, k: &Kind) {
    if let Some(Mood::Wary { from, .. }) = h.wild.as_ref().map(|w| w.mood) {
        // Nobody lies down now; some take a bite between two looks.
        if b.upright() {
            b.act = match pick(3, &mut h.rng) {
                0 if !k.animal.graze.is_empty() => Act::Graze(0),
                _ => Act::Watch { from },
            };
            b.left = range((2.5, 6.0), &mut h.rng);
            return;
        }
    }
    let young = b
        .kin
        .mother
        .and_then(|m| h.beasts.get(m))
        .map(|m| (m.at, m.act));
    if let (true, Some((at, hers))) = (b.upright(), young) {
        let length = k.half_len * b.scale * 2.0;
        let r = unit(&mut h.rng);
        if matches!(hers, Act::Lying) && k.animal.rest.is_some() && r < 0.45 {
            b.act = Act::LieDown;
            b.left = k.down_s.max(0.6);
            return;
        }
        if r > 0.84 && k.run_mps > 0.0 {
            // A dash round her, for nothing at all.
            let way = Vec2::from(flat::toward(360.0 * unit(&mut h.rng)));
            b.act = Act::Run {
                to: at + way * length * range((1.6, 2.4), &mut h.rng),
                fleeing: false,
            };
            b.left = 8.0;
            return;
        }
    }
    decide(h, i, b, k);
    if b.kin.watches && unit(&mut h.rng) < 0.7 {
        // On its feet, head up.
        if matches!(b.act, Act::Graze(_) | Act::LieDown) {
            b.act = Act::Stand(None);
            b.left = range((5.0, 12.0), &mut h.rng);
        }
    }
}

/// What may lie in an animal's way.
pub(super) struct Way<'a> {
    /// Where something of a radius gets to between two places.
    pub slide: &'a dyn Fn(Vec2, Vec2, f32) -> Vec2,
    pub barred: Option<&'a Barred>,
}

/// On towards `to`, round the others and round what stands in the way.
#[allow(clippy::too_many_arguments)]
pub(super) fn go(
    h: &mut HerdState,
    i: usize,
    b: &mut Beast,
    k: &Kind,
    to: Vec2,
    runs: bool,
    grazing: bool,
    way: &Way,
    dt: f32,
) {
    let Some(w) = &h.wild else { return };
    let (centre, mood) = (w.centre, w.mood);
    let fleeing = matches!(b.act, Act::Run { fleeing: true, .. });
    let length = k.half_len * b.scale * 2.0;
    // The next bend, as far to the side of it as it goes beside the others.
    let to = match b.kin.bends.last() {
        Some(bend) if b.at.distance(*bend) > length * 1.5 => *bend,
        Some(_) => {
            b.kin.bends.pop();
            b.kin.bends.last().copied().unwrap_or(to)
        }
        None => to,
    };
    let d = to - b.at;
    let dist = d.length();
    let mut full = if runs {
        k.fast()
    } else if grazing {
        k.graze_walk_mps
    } else {
        k.animal.wander_mps.unwrap_or(k.walk_mps)
    } * by_size(b);
    let arrived = dist < (length * 0.12).max(0.3);
    if arrived || b.left <= 0.0 {
        b.speed = 0.0;
        match mood {
            Mood::Flight { from, .. } if fleeing => {
                b.act = Act::Watch { from };
                b.left = range((4.0, 8.0), &mut h.rng);
            }
            _ => stop(h, b, k),
        }
        return;
    }
    let me = body(b, k);
    let mut dir = d / dist;
    let mut push = Vec2::ZERO;
    let mut tight = false;
    let fwd = Vec2::from(flat::toward(b.yaw));
    for (j, o) in h.beasts.iter().enumerate() {
        let near = length + k.half_len * o.scale + 2.0;
        if j == i || o.taken || o.at.distance_squared(b.at) > near * near {
            continue;
        }
        let kin = b.kin.mother == Some(j) || o.kin.mother == Some(i);
        // `gap` needs the other's own kind only for its shape; herds of
        // several kinds keep that in the beast.
        let (room, away) = gap(me, o.shape);
        let comfort = if kin { 0.25 } else { 0.5 } * k.animal.space_m.min(length * 0.5);
        if room < comfort {
            dir += away * (1.0 - room / comfort).min(2.0) * if kin { 0.5 } else { 1.1 };
        }
        if room < 0.0 {
            push += away * -room;
            tight |= away.dot(fwd) < -0.2;
        }
    }
    if b.kin.mother.is_none() {
        // Together: those far in front ease off, a mother waits for hers.
        let ahead = (b.at - centre).dot(d / dist);
        if fleeing && ahead > length * 1.5 {
            full *= 0.8;
        }
        let young = (h.beasts.iter()).filter(|o| !o.taken && o.kin.mother == Some(i));
        let lag = young
            .map(|o| (o.at - b.at).dot(-d / dist))
            .fold(0.0, f32::max);
        full *= (1.25 - lag / (length * 2.0)).clamp(0.3, 1.0);
    }
    // Round trunks, rocks and water: look ahead a few times a second.
    b.kin.look_in -= dt;
    let want = flat::yaw_of(dir);
    if b.kin.look_in <= 0.0 {
        b.kin.look_in = 0.25 + 0.1 * unit(&mut h.rng);
        b.kin.detour = detour(b, k, want, b.kin.detour, dist, full, way);
    }
    let diff = wrap180(want + b.kin.detour - b.yaw);
    let facing = (1.0 - diff.abs() / 140.0).clamp(0.0, 1.0);
    let mut speed = full * (0.3 + 0.7 * facing);
    if b.kin.mother.is_none() || !runs {
        // Ease in to the stop.
        speed = speed.min(full * (dist / (0.6 * full)).sqrt().max(0.35));
    }
    if tight {
        speed *= 0.35;
        b.left -= dt * 2.0;
    }
    let turn = k.animal.turn_dps * if runs { 3.0 } else { 1.0 };
    let next = b.arc(k, diff, turn * dt, speed * dt);
    let next = next + push.clamp_length_max((0.6 * full + 0.4) * dt);
    if way.barred.is_some_and(|f| f.at(next) && !f.at(b.at))
        || (!fleeing && !point_in(&h.pen, next))
    {
        // Not into the water, not out of its range.
        b.left -= dt * 6.0;
        b.speed = 0.0;
        b.kin.look_in = 0.0;
        return;
    }
    b.at = next;
    b.speed = speed;
}

/// How far to turn off the heading `want` to get past what is ahead.
fn detour(b: &Beast, k: &Kind, want: f32, was: f32, dist: f32, speed: f32, way: &Way) -> f32 {
    let r = k.half_width * b.scale;
    let reach = (k.half_len * b.scale * 2.0 + speed * 1.5).min(dist.max(r * 2.0));
    let mut best = (f32::MIN, 0.0);
    for off in [0.0f32, 20.0, -20.0, 40.0, -40.0, 65.0, -65.0, 95.0, -95.0] {
        let dir = Vec2::from(flat::toward(want + off));
        let to = b.at + dir * reach;
        let mut open = (way.slide)(b.at, to, r).distance(to);
        open = (1.0 - open / reach).max(0.0);
        if let Some(barred) = way.barred {
            let dry = (1..=6).take_while(|i| !barred.at(b.at + dir * reach * (*i as f32 / 6.0)));
            open = open.min(dry.count() as f32 / 6.0);
        }
        // Straight on if it can, and no dithering between left and right.
        let score = open - off.abs() / 320.0 - wrap180(off - was).abs() / 900.0;
        if score > best.0 {
            best = (score, off);
        }
        if off == 0.0 && open > 0.98 {
            break;
        }
    }
    best.1
}

impl Kind {
    /// Its running speed at scale 1, by the run clip or a hurried walk.
    fn fast(&self) -> f32 {
        if self.run_mps > 0.0 {
            self.run_mps
        } else {
            self.animal.wander_mps.unwrap_or(self.walk_mps) * 1.9
        }
    }

    /// Whether `from` is somewhere before it, so it can call without turning.
    fn can_look(&self, b: &Beast, from: Vec2) -> bool {
        wrap180(flat::yaw_to(b.at, from) - b.yaw).abs() < 100.0
    }
}

impl Beast {
    /// On its feet, not lying, going down or getting up.
    pub(super) fn upright(&self) -> bool {
        !matches!(self.act, Act::Lying | Act::LieDown | Act::GetUp)
    }

    fn goes(&self) -> bool {
        matches!(self.act, Act::Walk { .. } | Act::Run { .. })
    }

    pub(super) fn reshape(&mut self, k: &Kind) {
        self.shape = body(self, k);
    }
}

impl Herds {
    /// What wild herds fear now, and where it is: people, hunters, engines.
    /// Give all of it every frame, or whenever it moved.
    pub fn set_dangers(&mut self, dangers: impl IntoIterator<Item = Danger>) {
        self.dangers.clear();
        let ok = |d: &Danger| d.at.is_finite() && d.dread.is_finite() && d.dread > 0.0;
        self.dangers.extend(dangers.into_iter().filter(ok));
    }

    /// Where wild herds cannot go: true at water, cliffs, a town. They look
    /// ahead with it and turn aside. It is asked in the world's metres, so
    /// give it anew when the world's middle moves ([`Self::carry`]).
    pub fn set_barred(&mut self, barred: Option<Arc<dyn Fn(Vec2) -> bool + Send + Sync>>) {
        self.barred = barred.map(Barred);
    }

    /// What the wild herds did since the last call: play the sounds to it.
    pub fn take_events(&mut self) -> Vec<HerdEvent> {
        std::mem::take(&mut self.events)
    }

    /// The world's middle moved and everything is placed anew by
    /// `old_to_new` ([`crate::world::World::carry_view`]): the herds, their
    /// pens, pastures and dangers go along. They stand in their new places
    /// after the next [`Self::tick`].
    pub fn carry(&mut self, old_to_new: Mat4) {
        if !old_to_new.is_finite() {
            return;
        }
        let ahead = old_to_new.transform_vector3(Vec3::Z);
        let turned = flat::yaw_of(ahead);
        for h in self.herds.iter_mut().flatten() {
            let heights = h.beasts.iter().filter_map(|b| b.placed.map(|p| p.3));
            let (sum, n) = heights.fold((0.0, 0.0), |(s, n), y| (s + y, n + 1.0));
            let level = if n > 0.0 { sum / n } else { 0.0 };
            let carry = |p: &mut Vec2, y: f32| {
                let q = old_to_new.transform_point3(Vec3::new(p.x, y, p.y));
                *p = Vec2::new(q.x, q.z);
            };
            let all = h.pen.iter_mut().chain(&mut h.inner).chain(&mut h.draws);
            all.for_each(|p| carry(p, level));
            if let Some(w) = &mut h.wild {
                let spots = [&mut w.pasture, &mut w.centre];
                (spots.into_iter().chain(&mut w.set.pastures)).for_each(|p| carry(p, level));
                match &mut w.mood {
                    Mood::Calm => {}
                    Mood::Wary { from, .. } => carry(from, level),
                    Mood::Flight { from, goal, .. } => {
                        carry(from, level);
                        carry(goal, level);
                    }
                }
            }
            if let Some(w) = &mut h.wild {
                w.way.iter_mut().for_each(|p| carry(p, level));
            }
            for b in &mut h.beasts {
                b.kin.bends.iter_mut().for_each(|p| carry(p, level));
                carry(&mut b.at, b.placed.map_or(level, |p| p.3));
                b.yaw = super::wrap360(b.yaw + turned);
                b.placed = None;
                let k = &self.kinds[b.kind];
                b.reshape(k);
                match &mut b.act {
                    Act::Walk { to, .. } | Act::Run { to, .. } => carry(to, level),
                    Act::Watch { from } | Act::Flee { from, .. } => carry(from, level),
                    _ => {}
                }
            }
        }
        for d in &mut self.dangers {
            let q = old_to_new.transform_point3(Vec3::new(d.at.x, 0.0, d.at.y));
            d.at = Vec2::new(q.x, q.z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    fn square(m: f32) -> Vec<Vec2> {
        [(0.0, 0.0), (m, 0.0), (m, m), (0.0, m)]
            .map(Vec2::from)
            .to_vec()
    }

    /// A herd of six with two young on a flat range of 300 m.
    fn herd(world: &mut World, wild: Wild) -> (Herds, HerdId) {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        let limits = crate::limits::EngineLimits::default();
        let model = Arc::new(AnimatedModel::load_with(path, examples, &limits).unwrap());
        let animal = |name: &str| {
            Animal::new(name, model.clone(), "idle", "walk")
                .walk_speed(1.2)
                .run("walk", 4.0)
                .warn("idle")
                .space(3.0)
        };
        let mut herds = Herds::new();
        let big = herds.add_animal(animal("big").scale(1.0, 1.0)).unwrap();
        let small = herds.add_animal(animal("small").scale(0.5, 0.5)).unwrap();
        let pen = Herd::new(square(300.0)).animals(big, 6).young(small, 2);
        let id = herds
            .add_herd(world, pen.seed(5).wild(wild), &|_, _| 0.0)
            .unwrap();
        (herds, id)
    }

    fn wild() -> Wild {
        Wild {
            pastures: vec![Vec2::new(150.0, 150.0)],
            stay_s: (1.0e5, 1.0e5),
            ..Wild::default()
        }
    }

    fn run(world: &mut World, herds: &mut Herds, seconds: f32) {
        for _ in 0..(seconds * 30.0) as usize {
            herds.tick(world, 1.0 / 30.0, &|_, _| 0.0).unwrap();
        }
    }

    fn widest(herds: &Herds, id: HerdId) -> f32 {
        let at: Vec<Vec2> = herds.animals(id).map(|a| a.at).collect();
        let middle = at.iter().copied().sum::<Vec2>() / at.len() as f32;
        at.iter().map(|p| p.distance(middle)).fold(0.0, f32::max)
    }

    #[test]
    #[ignore = "full"]
    fn a_wild_herd_flees_together_with_its_young_and_calms_down() {
        let mut world = World::new();
        let (mut herds, id) = herd(&mut world, wild());
        run(&mut world, &mut herds, 30.0);
        assert!(widest(&herds, id) < 25.0, "grazes together");
        let hunter = Vec2::new(150.0, 105.0);
        herds.set_dangers([Danger {
            at: hunter,
            dread: 1.0,
        }]);
        run(&mut world, &mut herds, 1.0);
        let news: Vec<HerdNews> = herds.take_events().iter().map(|e| e.news).collect();
        assert!(news.contains(&HerdNews::Warned), "{news:?}");
        assert!(!news.contains(&HerdNews::Bolted), "{news:?}");
        // It strikes: all eight run, and nobody is left behind.
        assert_eq!(herds.alarm(id, hunter, 100.0, 90.0), 8);
        run(&mut world, &mut herds, 12.0);
        let bolted = herds.take_events();
        let n = bolted.iter().filter(|e| e.news == HerdNews::Bolted).count();
        assert!(n >= 6, "{n} of 8 told that they ran");
        run(&mut world, &mut herds, 50.0);
        for a in herds.animals(id) {
            assert!(a.at.distance(hunter) > 70.0, "{a:?}");
            assert_ne!(a.state, AnimalState::Fleeing);
        }
        assert!(widest(&herds, id) < 30.0, "still one herd");
        let calm = herds.take_events();
        assert!(calm.iter().any(|e| e.news == HerdNews::Calmed));
    }

    #[test]
    #[ignore = "full"]
    fn it_moves_on_to_another_pasture_and_keeps_out_of_the_water() {
        let mut world = World::new();
        let set = Wild {
            pastures: vec![Vec2::new(60.0, 150.0), Vec2::new(240.0, 150.0)],
            stay_s: (40.0, 41.0),
            ..Wild::default()
        };
        let (mut herds, id) = herd(&mut world, set);
        // A lake between the two, with land north and south of it.
        let lake = |p: Vec2| p.distance(Vec2::new(150.0, 150.0)) < 25.0;
        herds.set_barred(Some(Arc::new(lake)));
        let middle = |herds: &Herds| herds.animals(id).map(|a| a.at.x).sum::<f32>() / 8.0;
        let west = middle(&herds) < 150.0;
        let mut crossed = false;
        for _ in 0..300 {
            run(&mut world, &mut herds, 1.0);
            assert!(herds.animals(id).all(|a| !lake(a.at)), "one went swimming");
            crossed |= (middle(&herds) < 130.0) != west && (middle(&herds) > 170.0) == west;
        }
        assert!(crossed, "the herd reached the other pasture");
    }

    #[test]
    #[ignore = "full"]
    fn a_herd_goes_along_when_the_worlds_middle_moves() {
        let mut world = World::new();
        let (mut herds, id) = herd(&mut world, wild());
        run(&mut world, &mut herds, 1.0);
        let was: Vec<AnimalView> = herds.animals(id).collect();
        let turn = Mat4::from_rotation_y(0.5) * Mat4::from_translation(Vec3::new(9.0, 0.0, -4.0));
        herds.carry(turn);
        herds.tick(&mut world, 0.0, &|_, _| 0.0).unwrap();
        for (a, b) in was.iter().zip(herds.animals(id)) {
            let to = turn.transform_point3(Vec3::new(a.at.x, 0.0, a.at.y));
            assert!(b.at.distance(Vec2::new(to.x, to.z)) < 1e-3);
            assert!(wrap180(b.yaw - a.yaw - 0.5f32.to_degrees()).abs() < 1e-2);
        }
    }
}
