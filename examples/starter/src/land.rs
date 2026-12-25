//! The land: its shape, its paint and what stands on it.
//!
//! Each idea is one small function of a place (`track`, `wood`, `rock`), and
//! everything asks the same ones: the paint, the grass, the trees and the
//! stones then agree without anything being placed by hand. Change `lie` and
//! `track_x` for other land, `Models::build` for another wood.
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::landform::CliffFace;
use engine::mesh::Growth;
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{FarFoliage, Tile, WorldGenerator};

/// How high the lake stands, where it lies and how far its bowl reaches.
const LAKE_Y: f32 = 0.0;
const LAKE: Vec2 = Vec2::new(-200.0, 250.0);

// The ground's texture sets, in the order `layers` gives them.
const TURF: usize = 0;
const FOREST: usize = 1;
const TRACK: usize = 2;
const EARTH: usize = 3;
const ROCK: usize = 4;
const SCREE: usize = 5;

/// How far the grass blades reach; past it the turf takes their colour.
pub const GRASS_M: f32 = 60.0;

/// The ground's texture sets with what lies on each: stones on the track and
/// the scree, leaves, twigs, ferns and mushrooms under the trees.
pub fn layers() -> EngineResult<GroundLayers> {
    let grey = rgb(140, 134, 124);
    GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(NaturalLayer::ForestFloor)).clone(),
        (*texture_layer(GroundLayer::GravelPath)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::RockFace)).clone(),
        (*texture_layer(NaturalLayer::Scree)).clone(),
    ])?
    .with_crop(TURF, rgb(104, 112, 52), GRASS_M)?
    .with_stones(TRACK, Stones::new(0.7, 0.12, grey).like_ground(0.5))?
    .with_stones(EARTH, Stones::new(0.35, 0.16, grey).like_ground(0.4))?
    .with_stones(SCREE, Stones::new(0.9, 0.3, grey).like_ground(0.5))?
    .with_scatter_rules([
        ScatterRule::new(ScatterKind::Shard)
            .on_layers(&[SCREE])
            .density(0.7)
            .scale(0.7, 1.8)
            .like_ground(0.5),
        ScatterRule::new(ScatterKind::Leaf)
            .on_layers(&[FOREST])
            .density(0.8)
            .reach(24.0),
        ScatterRule::new(ScatterKind::Twig)
            .on_layers(&[FOREST])
            .density(0.6),
        ScatterRule::new(ScatterKind::Fern)
            .on_layers(&[FOREST])
            .density(0.6)
            .clump(8.0, 0.6),
        ScatterRule::new(ScatterKind::Mushroom)
            .on_layers(&[FOREST])
            .density(0.2),
        ScatterRule::new(ScatterKind::Reed)
            .on_layers(&[TURF, EARTH])
            .altitude(LAKE_Y - 0.5, LAKE_Y + 0.6),
    ])
}

/// The models the tiles place: templates spawned once, with no places.
pub struct Models {
    /// Trees with the radius of their trunks, which stop a walker.
    trees: Vec<(LodId, f32)>,
    shrubs: Vec<LodId>,
    ferns: Vec<LodId>,
    logs: Vec<LodId>,
    blocks: Vec<LodId>,
    slabs: Vec<LodId>,
    /// The wood's crowns from kilometres away.
    far: Option<FarFoliage>,
}

impl Models {
    /// Generating models is the slow part of the start: use every core.
    pub fn build(world: &mut World) -> EngineResult<Self> {
        use TreeSpecies::{Birch, Linden, Oak, Pine};
        let wood = [Oak, Birch, Pine, Oak, Linden, Birch, Pine, Oak];
        let kinds: Vec<usize> = (0..wood.len()).collect();
        // Lichen on the bark; no tree is as clean as the generator's.
        let old = Decay {
            lichen: 0.6,
            sparse: 0.1,
            ..Decay::default()
        };
        let trees = build_all(&kinds, |&k| tree_model_decayed(wood[k], k as u32, &old))?;
        let shrubs = build_all(&[0, 1, 2], |&v| shrub_model(v))?;
        let ferns = build_all(&[0, 1, 2], |&v| fern_model(v))?;
        let logs = build_all(&[0usize, 1, 2, 3], |&v| {
            deadwood_model_mossy(wood[v], v as u32, v != 3, 0.8)
        })?;
        // Two broken blocks to lie about, three slabs for the beds of a face.
        let rocks = build_all(&[0u32, 1, 2, 3, 4], |&k| {
            let shape = if k < 2 {
                RockShape::Block
            } else {
                RockShape::Slab
            };
            let mut rock = rock_model_with(shape, k, Some(NaturalLayer::RockFace))?;
            for mesh in [&mut rock.near, &mut rock.mid, &mut rock.far] {
                mesh.set_growth(Growth::weathered())?;
            }
            Ok(rock)
        })?;
        let mut template = |levels: Vec<LodLevel>| world.spawn_lod(levels);
        Ok(Self {
            far: trees[0].far_foliage(),
            trees: trees
                .iter()
                .map(|t| Ok((template(t.lod_levels())?, t.trunk_radius)))
                .collect::<EngineResult<_>>()?,
            shrubs: shrubs
                .iter()
                .map(|t| template(t.lod_levels()))
                .collect::<EngineResult<_>>()?,
            ferns: ferns
                .iter()
                .map(|t| template(t.lod_levels()))
                .collect::<EngineResult<_>>()?,
            logs: logs
                .iter()
                .map(|t| template(t.lod_levels()))
                .collect::<EngineResult<_>>()?,
            blocks: rocks[..2]
                .iter()
                .map(|r| template(r.lod_levels_scaled(1.5)))
                .collect::<EngineResult<_>>()?,
            slabs: rocks[2..]
                .iter()
                .map(|r| template(r.lod_levels_scaled(2.0)))
                .collect::<EngineResult<_>>()?,
        })
    }
}

/// A wooded hillside over a lake, with a track along it.
pub struct Land {
    pub noise: Noise,
    pub models: Models,
}

/// Where the track runs: x for a z.
pub fn track_x(z: f32) -> f32 {
    (z * 0.021).sin() * 9.0 + (z * 0.008 + 1.0).sin() * 16.0
}

impl Land {
    /// The land before the track was trodden into it.
    fn lie(&self, x: f32, z: f32) -> f32 {
        let n = |scale: f32, at: f32| self.noise.fbm2(x * scale + at, z * scale - at, 4, 2.0, 0.5);
        let from_track = x - track_x(z);
        // A hillside: wooded above the track, falling to the lake below it.
        // The track itself goes gently downhill.
        let above = smoothstep(0.0, 150.0, from_track) * 32.0;
        let below = smoothstep(4.0, 150.0, -from_track) * 32.0;
        let down = smoothstep(-40.0, 260.0, z) * 10.0;
        let hills = smoothstep(350.0, 1500.0, Vec2::new(x, z).length()) * (n(0.0011, 9.0) + 0.35);
        let mut h = 41.0 + above - below - down;
        h += n(0.012, 0.0) * 6.0 + n(0.09, 3.0) * 0.8 + hills * 190.0;
        // The crag: a step in the hillside that shows its rock.
        let along = smoothstep(26.0, 40.0, z) * (1.0 - smoothstep(66.0, 84.0, z));
        let edge = 11.0 + n(0.05, 5.0) * 5.0;
        h += smoothstep(edge, edge + 2.4, from_track)
            * (1.0 - smoothstep(edge + 14.0, edge + 50.0, from_track))
            * along
            * 9.0;
        let bowl = 1.0 - smoothstep(80.0, 190.0, Vec2::new(x, z).distance(LAKE));
        h + (LAKE_Y - 6.0 - h) * bowl
    }

    /// 1 on the track, 0 off it, with a ragged edge.
    fn track(&self, x: f32, z: f32) -> f32 {
        let ragged = self.noise.fbm2(x * 0.5, z * 0.5, 3, 2.0, 0.5) * 1.1;
        1.0 - smoothstep(1.2, 2.2, (x - track_x(z)).abs() + ragged)
    }

    /// How deep in the wood a place is, 0 open to 1 closed. It keeps off
    /// the lake and the track, and opens into a park of lone trees on the
    /// valley side, so the view stays free.
    fn wood(&self, x: f32, z: f32) -> f32 {
        let patch = smoothstep(
            -0.12,
            0.12,
            self.noise.fbm2(x * 0.009, z * 0.009, 3, 2.0, 0.5),
        );
        let off = x - track_x(z);
        let clear = if off > 0.0 {
            smoothstep(9.0, 26.0, off)
        } else {
            smoothstep(25.0, 60.0, -off) * (0.07 + 0.93 * smoothstep(140.0, 230.0, -off))
        };
        let dry = smoothstep(LAKE_Y + 1.5, LAKE_Y + 5.0, self.height(x, z));
        patch.max(smoothstep(20.0, 45.0, off) * 0.9) * clear * dry
    }

    /// Rise per metre.
    fn steep(&self, x: f32, z: f32) -> f32 {
        let dx = self.height(x + 0.7, z) - self.height(x - 0.7, z);
        let dz = self.height(x, z + 0.7) - self.height(x, z - 0.7);
        dx.hypot(dz) / 1.4
    }

    /// Bare rock, 0 to 1: wherever the land is too steep for soil.
    fn rock(&self, x: f32, z: f32) -> f32 {
        smoothstep(0.95, 1.3, self.steep(x, z))
    }

    /// Stones that fell off a rock face, 0 to 1: its foot.
    fn scree(&self, x: f32, z: f32) -> f32 {
        // Rock a few metres uphill, on the east side of this place.
        let above = self.rock(x + 2.5, z).max(self.rock(x + 5.0, z) * 0.7);
        above * (1.0 - self.rock(x, z))
    }
}

impl WorldGenerator for Land {
    fn height(&self, x: f32, z: f32) -> f32 {
        let off = (x - track_x(z)).abs();
        let own = 1.0 - smoothstep(1.8, 11.0, off);
        if own <= 0.0 {
            return self.lie(x, z);
        }
        // Level across and a little sunk.
        let trodden = self.lie(track_x(z), z) - 0.15;
        let lie = self.lie(x, z);
        lie + (trodden - lie) * own
    }

    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        let mut left = 1.0;
        let mut lay = |layer: usize, share: f32| {
            w[layer] += left * share.clamp(0.0, 1.0);
            left *= 1.0 - share.clamp(0.0, 1.0);
        };
        lay(ROCK, self.rock(x, z));
        // Gravel worn through to the earth in places.
        let grit = 0.55 + 0.9 * self.noise.fbm2(x * 0.35 + 7.0, z * 0.35, 3, 2.0, 0.5);
        lay(TRACK, self.track(x, z) * (grit + 0.25).clamp(0.45, 1.0));
        lay(SCREE, self.scree(x, z));
        // Earth beside the track, round the lake and in worn patches.
        let beside = 1.0 - smoothstep(1.8, 3.6, (x - track_x(z)).abs());
        let shore = 1.0 - smoothstep(LAKE_Y + 0.2, LAKE_Y + 1.4, self.height(x, z));
        let worn = smoothstep(0.1, 0.4, self.noise.fbm2(x * 0.11, z * 0.11, 3, 2.0, 0.5));
        lay(EARTH, beside.max(shore).max(worn * 0.35));
        // Leaves over dark soil, not leaves alone.
        let wood = self.wood(x, z);
        lay(EARTH, wood * 0.35);
        lay(FOREST, wood * 1.1);
        lay(TURF, 1.0);
        w
    }

    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let bare = self.rock(x, z).max(self.track(x, z)).max(self.scree(x, z));
        // The meadow is no lawn: it dries out in drifts.
        let dry = smoothstep(-0.35, 0.3, self.noise.fbm2(x * 0.02, z * 0.02, 4, 2.0, 0.5));
        Some(GroundCover {
            green: (1.0 - bare) * (1.0 - 0.75 * self.wood(x, z)) * (0.95 - 0.55 * dry),
            snow_line: 1.0e4,
            soil: 0.3,
        })
    }

    /// Long grass with seed heads and flowers, in drifts and along the track.
    fn wild(&self, x: f32, z: f32) -> f32 {
        let drift = smoothstep(-0.2, 0.3, self.noise.fbm2(x * 0.03, z * 0.03, 3, 2.0, 0.5));
        let trodden = 1.0 - smoothstep(1.6, 3.4, (x - track_x(z)).abs());
        drift * 0.7 * (1.0 - trodden) * (1.0 - self.wood(x, z)) * (1.0 - self.rock(x, z))
    }

    /// Broken beds and blocks where the ground is steep.
    fn cliff_face(&self, _x: f32, _z: f32) -> Option<CliffFace> {
        Some(CliffFace::new(1.0).beds(2.5).depth(0.8).joints(4.0))
    }

    fn water_level(&self, x: f32, z: f32) -> Option<f32> {
        (Vec2::new(x, z).distance(LAKE) < 200.0).then_some(LAKE_Y)
    }

    fn has_water(&self) -> bool {
        true
    }

    fn far_foliage(&self, x: f32, z: f32, _height: f32, _green: f32) -> Option<FarFoliage> {
        let coverage = self.wood(x, z);
        (coverage > 0.1).then_some(FarFoliage {
            coverage,
            ..self.models.far?
        })
    }

    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let (min, max, seed) = (tile.min(), tile.max(), tile.seed());
        let scatter = |salt: u32, sunk: f32| {
            Scatter::new(seed ^ salt)
                .rect(min.x, min.y, max.x, max.y)
                .on_ground(move |x, z| self.height(x, z) - sunk)
        };
        let m = &self.models;
        // A place is taken when its own die falls under how likely it is there.
        let die = |x: f32, z: f32| {
            let roll = engine::rng::hash2i(seed, (x * 10.0) as i32, (z * 10.0) as i32);
            (roll >> 8) as f32 / (1 << 24) as f32
        };

        let trees = scatter(1, 0.15)
            .spacing(6.5)
            .scale_range(0.75, 1.2)
            .only_where(|x, z| die(x, z) < self.wood(x, z) * 0.9 && self.steep(x, z) < 0.7)
            .places()?;
        for (i, p) in trees.into_iter().enumerate() {
            let (model, trunk) = m.trees[i % m.trees.len()];
            tile.place(model, p);
            tile.add_solid(Solid::trunk(&p, trunk, 5.0));
        }
        // Shrubs like the edge of the wood best.
        let shrubs = scatter(2, 0.1)
            .spacing(4.5)
            .scale_range(0.5, 1.2)
            .only_where(|x, z| {
                let wood = self.wood(x, z);
                die(x, z) < wood * (1.0 - wood) * 2.2 + 0.05 && self.track(x, z) <= 0.0
            })
            .places()?;
        for (i, p) in shrubs.into_iter().enumerate() {
            tile.place(m.shrubs[i % m.shrubs.len()], p);
        }
        let ferns = scatter(5, 0.05)
            .spacing(1.9)
            .scale_range(0.7, 1.5)
            .only_where(|x, z| {
                let drift = self.noise.fbm2(x * 0.06, z * 0.06, 3, 2.0, 0.5) + 0.55;
                die(x, z) < self.wood(x, z) * drift && self.rock(x, z) < 0.3
            })
            .places()?;
        for (i, p) in ferns.into_iter().enumerate() {
            tile.place(m.ferns[i % m.ferns.len()], p);
        }
        let logs = scatter(3, 0.05)
            .spacing(17.0)
            .only_where(|x, z| die(x, z) < self.wood(x, z) * 0.7 && self.steep(x, z) < 0.35)
            .places()?;
        for (i, p) in logs.into_iter().enumerate() {
            tile.place(m.logs[i % m.logs.len()], p);
        }
        // Broken stone: many blocks under the rock faces, a few anywhere.
        let rocks = scatter(4, 0.25)
            .spacing(3.2)
            .scale_range(0.25, 1.3)
            .only_where(|x, z| {
                die(x, z) < self.scree(x, z) * 0.7 + 0.012 && (x - track_x(z)).abs() > 3.0
            })
            .places()?;
        for (i, p) in rocks.into_iter().enumerate() {
            tile.place(m.blocks[i % m.blocks.len()], p);
            tile.add_solid(engine::rocks::rock_solid(0.9, 1.2, &p));
        }
        // The rock face itself: voxels carry its big steps, slabs laid in
        // its beds, all looking out of the hill, its ledges and shadows.
        let slabs = scatter(6, 0.0)
            .spacing(0.8)
            .scale_range(0.9, 1.9)
            .only_where(|x, z| die(x, z) < self.rock(x, z))
            .places()?;
        for (i, p) in slabs.into_iter().enumerate() {
            let (x, z) = (p.position.x, p.position.z);
            let out = Vec2::new(
                self.height(x - 1.0, z) - self.height(x + 1.0, z),
                self.height(x, z - 1.0) - self.height(x, z + 1.0),
            );
            let turn = out.x.atan2(out.y).to_degrees() + (die(z, x) - 0.5) * 20.0;
            let proud = out.normalize_or_zero() * 0.35 * p.scale;
            let at = p.position + Vec3::new(proud.x, -0.3 * p.scale, proud.y);
            let slab = Place::new(at.x, at.y, at.z).with_yaw_deg(turn);
            tile.place(m.slabs[i % m.slabs.len()], slab.with_scale(p.scale));
        }
        Ok(())
    }
}
