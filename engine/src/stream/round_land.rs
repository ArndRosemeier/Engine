//! A round place ([`crate::round`]) as land that streams: the volume and the
//! far ground ask it like any other generator, whose flat ground lies out of
//! the way below, and the maps of paint and grass cover the whole of it.
use super::{WorldGenerator, CAVE_BELOW_M};
use crate::ground_map::GroundMap;
use crate::ground_paint::PaintMap;
use crate::round::{solid_at, Round, RoundGenerator};
use glam::{Vec2, Vec3};

/// The flat ground under a round place, so far below that nothing meets it.
const OUT_OF_THE_WAY_M: f32 = 64.0;

/// Points along a side of the maps at most, and metres between them at least.
const PAINT_POINTS: f32 = 2000.0;
const GRASS_POINTS: f32 = 1500.0;
const POINT_M: f32 = 0.5;

pub(super) struct RoundLand(pub Box<dyn RoundGenerator>);

impl RoundLand {
    fn reach(&self) -> Vec3 {
        let shell = if self.0.round().inside {
            self.0.crust_m()
        } else {
            0.0
        };
        self.0.round().reach(self.0.relief_m() + shell + 1.0)
    }
}

impl WorldGenerator for RoundLand {
    fn height(&self, _: f32, _: f32) -> f32 {
        self.0.round().centre.y - self.reach().y - OUT_OF_THE_WAY_M
    }

    fn density(&self, p: Vec3, _: f32) -> f32 {
        solid_at(&*self.0, p)
    }

    fn solid_above(&self, min: Vec2, max: Vec2) -> Option<f32> {
        let (c, r) = (self.0.round().centre, self.reach());
        let over = min.x < c.x + r.x && max.x > c.x - r.x && min.y < c.z + r.z && max.y > c.z - r.z;
        over.then_some(c.y + r.y)
    }

    fn round_ground(&self) -> Option<&dyn RoundGenerator> {
        Some(&*self.0)
    }
}

/// Whether a cube of ground this wide lies wholly in the open air.
pub(super) fn is_air(gen: &dyn RoundGenerator, middle: Vec3, size: f32) -> bool {
    let far = size * 0.5 * 3f32.sqrt();
    let round = gen.round();
    let past_end = round.drum.map_or(f32::NEG_INFINITY, |(axis, half)| {
        (middle - round.centre).dot(axis).abs() + far - half
    });
    round.altitude(middle) - far > gen.relief_m() && (past_end < 0.0 || !round.inside)
}

/// How far before a drum's end its bare rock begins, metres.
const END_M: f32 = 0.6;

/// The density at `p` in metres and whether a surface there is bare rock: a
/// cave, the outside of a hollow place, or the end of a drum.
pub(super) fn sample(gen: &dyn RoundGenerator, p: Vec3) -> (f32, bool) {
    let round = gen.round();
    let ground = gen.height(round.ground_under(p));
    let end = round
        .drum
        .is_some_and(|(axis, half)| (p - round.centre).dot(axis).abs() > half - END_M);
    let bare = end || round.altitude(p) < ground - CAVE_BELOW_M;
    (solid_at(gen, p), bare)
}

fn spacing(round: Round, points: f32) -> f32 {
    (round.map_side() / points).max(POINT_M)
}

/// A point of the map's square on the bare shape. The square's empty third
/// asks for places on the faces beside it, which nobody reads.
fn on_map(round: Round) -> impl Fn(f32, f32) -> Vec3 + Sync {
    move |x, z| round.from_map(Vec3::new(x, 0.0, z))
}

pub(super) fn grass_map(gen: &dyn RoundGenerator) -> GroundMap {
    let round = gen.round();
    let half = round.map_side() * 0.5;
    let at = on_map(round);
    GroundMap::build_up_to(
        1600,
        Vec2::splat(half),
        half,
        spacing(round, GRASS_POINTS),
        &|x, z| {
            let p = at(x, z);
            [gen.height(p), gen.green(p), 0.0, gen.wild(p), 0.5]
        },
    )
}

pub(super) fn paint_map(gen: &dyn RoundGenerator) -> PaintMap {
    let round = gen.round();
    let half = round.map_side() * 0.5;
    let at = on_map(round);
    PaintMap::build(
        Vec2::splat(half),
        half,
        spacing(round, PAINT_POINTS),
        &|x, z| gen.paint(at(x, z)),
    )
}
