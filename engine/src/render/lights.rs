//! Lamps on the GPU: the lamp list, a world-space grid that tells each pixel
//! which lamps reach it, and the shadow maps of the lamps that cast shadows.
//!
//! The grid is three nested boxes of 32 x 16 x 32 cells around the camera:
//! 4 m cells out to 64 m, 8 m cells out to 128 m, then 32 m cells out to
//! 512 m. Each cell lists the lamps whose reach (a ball, not its box)
//! touches it, so a pixel loops over a handful of lamps, not hundreds. Being in world space, it works the same for every view
//! (portals, the GI probes) without any per-view rebuild.
//!
//! Shadowed lamps get layers in one depth-texture array: six (a cube) for a
//! point lamp, one for a spotlight.

use super::shadow::CasterView;
use crate::fast_map::HashMap;
use crate::hierarchy::{Carriage, Ride};
use crate::lamps::{BodySphere, Lamp, LampShape, MAX_SHADOW_LAMPS};
use crate::world::EntityId;
use glam::{IVec3, Mat4, Vec2, Vec3};

pub const MAX_LAMPS: usize = 256;
pub const GRID: IVec3 = IVec3::new(32, 16, 32);
pub const CELLS: usize = (GRID.x * GRID.y * GRID.z) as usize;
/// Cell sizes of the nested boxes, finest first (`LAMP_CELL_M` in WGSL).
pub const CELL_M: [f32; 3] = [4.0, 8.0, 32.0];
pub const MAX_INDICES: usize = 1 << 18;
pub const SHADOW_LAYERS: usize = 6 * MAX_SHADOW_LAMPS;
/// Rows of four numbers that hold the age of every shadow layer
/// ([`pack_ages`]). The shaders' `ShadowUniforms::lamp_age` has as many.
pub const AGE_ROWS: usize = 2;
const _: () = assert!(SHADOW_LAYERS <= AGE_ROWS * 4 * 8);
pub const SHADOW_SIZE: u32 = 512;
/// The most important lamps of a frame that also light the air around them
/// (haze, fog, rain): a glow along every view ray that passes them.
pub const AIR_LAMPS: usize = 4;
/// Point-lamp cube faces are a little wider than 90 degrees so the shadow
/// filter never reads past a face's edge.
const FACE_FOV_DEG: f32 = 96.0;
const SHADOW_NEAR: f32 = 0.05;

/// One lamp as the shaders read it (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLamp {
    /// xyz position, w range.
    pub pos_range: [f32; 4],
    /// rgb colour times intensity, w first shadow layer (-1: no shadow), and
    /// behind the point how much of its shadows it lacks ([`Casting`]).
    pub color: [f32; 4],
    /// xyz spot direction, w cosine of the outer cone (-2 for point lamps).
    pub dir_cos: [f32; 4],
    /// x cosine of the inner cone, y 1 for a spotlight, z the radius of
    /// the sphere round the carrier a point lamp lights evenly (0: none;
    /// its centre is then in `dir_cos.xyz`), w how much of its
    /// light walls hold (0: there are none).
    pub extra: [f32; 4],
    /// Those walls ([`crate::rooms::Room::walled`]): xyz the middle of the
    /// box, w the cosine of its turn about Y, times the box's taper
    /// ([`crate::rooms::Room::tapered`]).
    pub walls: [f32; 4],
    /// xyz half its size, w the sine of its turn, times the taper.
    pub walls_half: [f32; 4],
}

/// How far past its walls a lamp's light fades out (`LAMP_WALL_M` in WGSL).
const LAMP_WALL_M: f32 = 0.25;
/// The same while they hold a part of it only: the far side of a wall is
/// outside already (`LAMP_EDGE_M` in WGSL).
const LAMP_EDGE_M: f32 = 0.02;

/// The box that holds a lamp's light, as the shaders read it. A lamp with
/// shadows (`layer` 0 or more) needs none: its shadows are the walls, and
/// let the light out through the door.
fn walls_of(lamp: &Lamp, layer: f32) -> Option<([f32; 4], [f32; 4], f32)> {
    let (room, held) = lamp.walls.filter(|(room, _)| layer < 0.0 || !room.walled)?;
    let along = room.rotation * Vec3::X;
    let turn = Vec3::new(along.x, 0.0, along.z).normalize_or(Vec3::X);
    let (c, h) = (room.center, room.half);
    let (cos, sin) = (turn.x * room.taper, -turn.z * room.taper);
    Some(([c.x, c.y, c.z, cos], [h.x, h.y, h.z, sin], held))
}

/// Everything the renderer uploads for lamps this frame.
#[derive(Debug, Default)]
pub struct LampFrame {
    pub lamps: Vec<GpuLamp>,
    /// `CELL_M.len() * CELLS` packed cell headers (offset << 8 | count),
    /// then indices.
    pub cells: Vec<u32>,
    /// Lowest corner of each nested box.
    pub origins: [Vec3; CELL_M.len()],
    /// View-projection of each shadow layer, in layer order.
    pub shadow_views: Vec<Mat4>,
    /// For each shadow layer, the body that does not cast into it: the
    /// carrier of that layer's lamp ([`Lamp::shadow_ignore`]).
    pub shadow_ignores: Vec<Option<EntityId>>,
    /// For each shadow layer, what its lamp moves along with, and the
    /// layer's view in that carrier's own metres.
    pub shadow_rides: Vec<Option<Ride>>,
    /// The layer of the rain view ([`rain_view`]), when there is one.
    pub rain_layer: Option<u32>,
}

pub fn grid_origin(eye: Vec3, cell: f32) -> Vec3 {
    let half = GRID.as_vec3() * 0.5;
    ((eye / cell).floor() - half) * cell
}

fn cell_index(g: IVec3) -> usize {
    ((g.y * GRID.z + g.z) * GRID.x + g.x) as usize
}

/// The six cube-face view-projections of a point lamp, in the order the
/// shader picks them: +X, -X, +Y, -Y, +Z, -Z.
pub fn cube_views(p: Vec3, range: f32) -> [Mat4; 6] {
    let proj = glam::camera::rh::proj::directx::perspective(
        FACE_FOV_DEG.to_radians(),
        1.0,
        SHADOW_NEAR,
        range.max(SHADOW_NEAR * 2.0),
    );
    let faces = [
        (Vec3::X, Vec3::Y),
        (-Vec3::X, Vec3::Y),
        (Vec3::Y, Vec3::Z),
        (-Vec3::Y, Vec3::Z),
        (Vec3::Z, Vec3::Y),
        (-Vec3::Z, Vec3::Y),
    ];
    faces.map(|(dir, up)| proj * glam::camera::rh::view::look_at_mat4(p, p + dir, up))
}

pub fn spot_view(p: Vec3, dir: Vec3, angle_deg: f32, range: f32) -> Mat4 {
    let dir = dir.normalize();
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let fov = (angle_deg + 8.0).min(170.0).to_radians();
    glam::camera::rh::proj::directx::perspective(
        fov,
        1.0,
        SHADOW_NEAR,
        range.max(SHADOW_NEAR * 2.0),
    ) * glam::camera::rh::view::look_at_mat4(p, p + dir, up)
}

/// Metres the rain view ([`rain_view`]) covers on each side of its centre,
/// and how far above and below the centre it reaches.
pub const RAIN_VIEW_HALF_M: f32 = 40.0;
const RAIN_VIEW_DEPTH_M: f32 = 120.0;

/// The rain view: a depth map looking straight down over `centre`, so a
/// surface can tell whether anything stands between it and the sky (a roof,
/// an arch, a tree). Snapped to its texel grid, so it does not shimmer as
/// the camera moves.
pub fn rain_view(centre: Vec3) -> Mat4 {
    let texel = RAIN_VIEW_HALF_M * 2.0 / SHADOW_SIZE as f32;
    let c = Vec3::new(
        (centre.x / texel).round() * texel,
        (centre.y / 4.0).round() * 4.0,
        (centre.z / texel).round() * texel,
    );
    let h = RAIN_VIEW_HALF_M;
    let top = c + Vec3::Y * RAIN_VIEW_DEPTH_M;
    glam::camera::rh::proj::directx::orthographic(-h, h, -h, h, 0.0, RAIN_VIEW_DEPTH_M * 2.0)
        * glam::camera::rh::view::look_at_mat4(top, c, -Vec3::Z)
}

/// Whether a shadow layer last drawn with `drawn` is drawn this frame with
/// `vp`: every `every` frames, staggered by layer, or at once for a new view.
fn layer_due(drawn: Option<Mat4>, vp: Mat4, layer: usize, frame_no: u64, every: u32) -> bool {
    drawn != Some(vp) || (frame_no + layer as u64).is_multiple_of(u64::from(every.max(1)))
}

/// How many frames old each layer's map is, four bits a layer.
fn pack_ages(ages: &[u8]) -> [[u32; 4]; AGE_ROWS] {
    let mut out = [[0; 4]; AGE_ROWS];
    for (i, age) in ages.iter().enumerate() {
        out[i / 32][i / 8 % 4] |= u32::from(*age.min(&15)) << (i % 8 * 4);
    }
    out
}

/// Whether a lamp at `p` reaching `r` metres belongs on this frame's list:
/// its light touches one of the `views`, or the GI box (`gi_box`, lowest
/// and highest corner), whose probes pick up lamplight from every side and
/// carry it into view as bounce.
pub fn lamp_counts(
    p: Vec3,
    r: f32,
    views: &[super::frustum::Frustum],
    gi_box: Option<(Vec3, Vec3)>,
) -> bool {
    views.iter().any(|v| v.intersects_sphere(p, r))
        || gi_box.is_some_and(|(lo, hi)| p.clamp(lo, hi).distance_squared(p) <= r * r)
}

/// Seconds in which a lamp's shadows come and go when another lamp takes its
/// place among those that cast them.
const SHADOWS_COME_S: f32 = 0.4;
/// A lamp that casts shadows keeps its place against one this much less
/// important than it would take to be chosen anew.
const KEEPS_ITS_SHADOWS: f32 = 1.25;

/// Which lamps cast shadows, from frame to frame. Without shadows a lamp
/// shines through walls: where its place among the few that cast them goes to
/// another in one frame, whole walls go from dark to lit. So its shadows fade
/// in and out, and it keeps its place until they are gone.
#[derive(Debug, Default)]
pub struct Casting {
    /// How much of its shadows each casting lamp has: above 0, to 1.
    shares: HashMap<u32, f32>,
    /// The lamps of the last frame: one not among them lit nothing on the
    /// screen, and starts with all its shadows.
    there: HashMap<u32, ()>,
    time: Option<f32>,
}

impl Casting {
    /// The next frame's casters, among `wish`: each lamp that wants shadows,
    /// with its importance, the most important first.
    fn step(&mut self, time: f32, budget: usize, wish: &[(u32, f32)], all: &[u32]) {
        let dt = self.time.map_or(0.0, |was| (time - was).max(0.0));
        self.time = Some(time);
        self.shares
            .retain(|id, _| wish.iter().any(|(w, _)| w == id));
        let mut ranked: Vec<(u32, f32)> = (wish.iter())
            .map(|(id, score)| {
                let kept = self.shares.contains_key(id);
                (*id, score * if kept { KEEPS_ITS_SHADOWS } else { 1.0 })
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let step = dt / SHADOWS_COME_S;
        for (i, (id, _)) in ranked.iter().enumerate() {
            if let Some(share) = self.shares.get_mut(id) {
                *share = (*share + if i < budget { step } else { -step }).min(1.0);
            }
        }
        self.shares.retain(|_, share| *share > 0.0);
        for (id, _) in ranked.iter().take(budget) {
            if self.shares.len() >= budget {
                break;
            }
            let new = !self.there.contains_key(id);
            let share = if new { 1.0 } else { step.clamp(1e-3, 1.0) };
            self.shares.entry(*id).or_insert(share);
        }
        // (A smaller budget than a moment ago holds at once.)
        for (id, _) in ranked.iter().rev() {
            if self.shares.len() <= budget {
                break;
            }
            self.shares.remove(id);
        }
        self.there.clear();
        self.there.extend(all.iter().map(|id| (*id, ())));
    }
}

/// Choose this frame's lamps, give the most important ones shadow layers and
/// build the cell grid. `visible` says whether a sphere touches the view.
/// With each lamp comes the sphere round the carrier it lights evenly
/// ([`Lamp::even_on_carrier`]), when it has one.
pub fn build_frame(
    lamps: impl Iterator<Item = (u32, Lamp, Option<BodySphere>, Option<Carriage>)>,
    eye: Vec3,
    time: f32,
    shadow_budget: usize,
    casting: &mut Casting,
    rain: Option<Mat4>,
    visible: impl Fn(Vec3, f32) -> bool,
) -> LampFrame {
    let origins = CELL_M.map(|cell| grid_origin(eye, cell));
    let reach = GRID.x as f32 * 0.5 * CELL_M[CELL_M.len() - 1] * 0.94;

    // Candidates that can light something on screen, most important first.
    type Chosen = (f32, u32, Lamp, f32, Option<BodySphere>, Option<Carriage>);
    let mut chosen: Vec<Chosen> = lamps
        .filter_map(|(seed, lamp, carrier, carriage)| {
            let intensity = lamp.intensity_at(time, seed);
            if intensity <= 0.0 {
                return None;
            }
            let gap = (lamp.position.distance(eye) - lamp.range).max(0.0);
            // Fade out before the grid ends instead of popping.
            let fade = 1.0 - ((gap - reach * 0.8) / (reach * 0.2)).clamp(0.0, 1.0);
            if fade <= 0.0 || !visible(lamp.position, lamp.range) {
                return None;
            }
            let score = intensity * lamp.range / (1.0 + gap * gap);
            Some((score, seed, lamp, intensity * fade, carrier, carriage))
        })
        .collect();
    chosen.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    chosen.truncate(MAX_LAMPS);

    let mut frame = LampFrame {
        origins,
        ..Default::default()
    };
    // The rain view takes the first layer, ahead of the lamps.
    if let Some(view) = rain {
        frame.rain_layer = Some(0);
        frame.shadow_views.push(view);
        frame.shadow_ignores.push(None);
        frame.shadow_rides.push(None);
    }
    let wish: Vec<(u32, f32)> = (chosen.iter())
        .filter(|c| c.2.shadows)
        .map(|c| (c.1, c.0))
        .collect();
    let all: Vec<u32> = chosen.iter().map(|c| c.1).collect();
    casting.step(time, shadow_budget, &wish, &all);
    for (_, seed, lamp, intensity, carrier, carriage) in &chosen {
        let mut layer = -1.0;
        if let Some(share) = casting.shares.get(seed) {
            let need = match lamp.shape {
                LampShape::Point => 6,
                LampShape::Spot { .. } => 1,
            };
            if frame.shadow_views.len() + need <= SHADOW_LAYERS {
                // (As `lamp_visibility` takes it apart again.)
                layer = frame.shadow_views.len() as f32 + (1.0 - share) * 0.999;
                // Of a lamp that moves along with something, the views are
                // made in its carrier's metres: there they stay the same.
                let (at, turned) = carriage
                    .as_ref()
                    .map_or((lamp.position, None), |c| (c.position, c.direction));
                let views = match lamp.shape {
                    LampShape::Point => cube_views(at, lamp.range).to_vec(),
                    LampShape::Spot {
                        direction,
                        angle_deg,
                        ..
                    } => vec![spot_view(
                        at,
                        turned.unwrap_or(direction),
                        angle_deg,
                        lamp.range,
                    )],
                };
                let into = carriage.map(|c| (c, c.way.inverse()));
                for view in views {
                    let world = into.map_or(view, |(_, into)| view * into);
                    frame.shadow_views.push(world);
                    frame.shadow_rides.push(into.map(|(c, _)| Ride {
                        carrier: c.carrier,
                        view,
                        indoors: c.indoors,
                    }));
                    frame.shadow_ignores.push(lamp.shadow_ignore);
                }
            }
        }
        let c = lamp.color.to_vec3() * *intensity;
        let (dir_cos, mut extra) = match lamp.shape {
            // A point lamp has no direction: its slots carry the sphere
            // round the body it lights evenly.
            LampShape::Point => match carrier {
                Some((c, r)) if *r > 0.0 => ([c.x, c.y, c.z, -2.0], [-2.0, 0.0, *r, 0.0]),
                _ => ([0.0, -1.0, 0.0, -2.0], [-2.0, 0.0, 0.0, 0.0]),
            },
            LampShape::Spot {
                direction,
                angle_deg,
                softness,
            } => {
                let d = direction.normalize();
                let outer = (angle_deg * 0.5).to_radians();
                let inner = outer * (1.0 - softness.clamp(0.0, 1.0));
                (
                    [d.x, d.y, d.z, outer.cos()],
                    [inner.cos().max(outer.cos() + 1e-4), 1.0, 0.0, 0.0],
                )
            }
        };
        let (walls, walls_half, held) = walls_of(lamp, layer).unwrap_or_default();
        extra[3] = held;
        frame.lamps.push(GpuLamp {
            pos_range: [
                lamp.position.x,
                lamp.position.y,
                lamp.position.z,
                lamp.range,
            ],
            color: [c.x, c.y, c.z, layer],
            dir_cos,
            extra,
            walls,
            walls_half,
        });
    }

    frame.cells = cell_lists(&frame.lamps, &origins);
    frame
}

/// Whether the walls round a lamp (if any hold its light) let some of it
/// into the cell with its lowest corner at `corner`: false only when the
/// cell lies wholly beyond them, so a street's cells do not list the lamps
/// of the houses beside it.
fn walls_let_into(lamp: &GpuLamp, corner: Vec3, cell: f32) -> bool {
    if lamp.extra[3] < 1.0 {
        return true;
    }
    // (As if it did not taper: a cell more does no harm.)
    let (c, s) = Vec2::new(lamp.walls[3], lamp.walls_half[3])
        .normalize_or(Vec2::X)
        .into();
    let d = corner + cell * 0.5 - Vec3::from_slice(&lamp.walls[..3]);
    let q = Vec3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
    // Half the cell as wide as it looks along the walls.
    let turned = (c.abs() + s.abs()) * cell * 0.5;
    let reach = Vec3::from_slice(&lamp.walls_half[..3])
        + Vec3::new(turned, cell * 0.5, turned)
        + LAMP_WALL_M
        + 0.01;
    q.abs().cmple(reach).all()
}

impl GpuLamp {
    /// How much of its light reaches `p` with nothing in between, and how
    /// much of its shadows falls there (0 none, 1 all): what
    /// `lamp_falloff_dist` and `lamp_visibility` say on the card.
    pub fn light_at(&self, p: Vec3) -> (f32, f32) {
        let to = Vec3::from_slice(&self.pos_range[..3]) - p;
        let (d2, r) = (to.length_squared(), self.pos_range[3]);
        if d2 >= r * r {
            return (0.0, 0.0);
        }
        let x = d2 / (r * r);
        let mut a = (1.0 - x * x).powi(2) / (d2 + 0.25);
        if self.extra[1] > 0.5 {
            let along = -to
                .normalize_or_zero()
                .dot(Vec3::from_slice(&self.dir_cos[..3]));
            let (lo, hi) = (self.dir_cos[3], self.extra[0]);
            a *= crate::rng::smoothstep(lo, hi, along);
        }
        if self.extra[3] > 0.0 {
            let d = p - Vec3::from_slice(&self.walls[..3]);
            let turn = Vec2::new(self.walls[3], self.walls_half[3]);
            let taper = turn.length().max(1e-4);
            let (c, s) = (turn / taper).into();
            let q = Vec3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
            let mut half = Vec3::from_slice(&self.walls_half[..3]);
            half.x *= taper + (1.0 - taper) * (q.z / half.z * 0.5 + 0.5).clamp(0.0, 1.0);
            let out = (q.abs() - half).max(Vec3::ZERO);
            let edge = if self.extra[3] < 1.0 {
                LAMP_EDGE_M
            } else {
                LAMP_WALL_M
            };
            let inside = (1.0 - out.length() / edge).clamp(0.0, 1.0);
            a *= 1.0 + (inside - 1.0) * self.extra[3];
        }
        let casts = self.color[3];
        let bright = self.color[0].max(self.color[1]).max(self.color[2]);
        (
            a * bright,
            if casts < 0.0 {
                0.0
            } else {
                1.0 - casts.fract()
            },
        )
    }
    pub fn at(&self) -> Vec3 {
        Vec3::from_slice(&self.pos_range[..3])
    }
}

/// The grid of [`LampFrame::cells`]: which lamps reach each cell.
fn cell_lists(lamps: &[GpuLamp], origins: &[Vec3; CELL_M.len()]) -> Vec<u32> {
    // Cells wholly inside the next finer box are never read.
    let covered = |level: usize| {
        if level == 0 {
            return (IVec3::ONE, IVec3::ZERO);
        }
        let (fine, cell) = (origins[level - 1], CELL_M[level]);
        let lo = ((fine - origins[level]) / cell).ceil().as_ivec3();
        let hi = ((fine + GRID.as_vec3() * CELL_M[level - 1] - origins[level]) / cell)
            .floor()
            .as_ivec3()
            - IVec3::ONE;
        (lo, hi)
    };
    let covered = [covered(0), covered(1), covered(2)];
    // Every (cell, lamp) pair where the lamp's ball touches the cell.
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for (i, lamp) in lamps.iter().enumerate() {
        let p = Vec3::from_slice(&lamp.pos_range[..3]);
        // A little more than it reaches: a pixel on a cell's face may round
        // to either side.
        let r = lamp.pos_range[3] + 0.01;
        for (level, (&origin, cell)) in origins.iter().zip(CELL_M).enumerate() {
            let at = p - origin;
            let lo = ((at - r) / cell).floor().as_ivec3().max(IVec3::ZERO);
            let hi = ((at + r) / cell).floor().as_ivec3().min(GRID - IVec3::ONE);
            let (inner_lo, inner_hi) = covered[level];
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    for x in lo.x..=hi.x {
                        let g = IVec3::new(x, y, z);
                        if g.cmpge(inner_lo).all() && g.cmple(inner_hi).all() {
                            continue;
                        }
                        let corner = g.as_vec3() * cell;
                        let nearest = at.clamp(corner, corner + cell);
                        if nearest.distance_squared(at) <= r * r
                            && walls_let_into(lamp, origin + corner, cell)
                        {
                            pairs.push(((level * CELLS + cell_index(g)) as u32, i as u32));
                        }
                    }
                }
            }
        }
    }
    // Count, prefix-sum, fill.
    let headers = CELL_M.len() * CELLS;
    let mut cells = vec![0u32; headers];
    for &(c, _) in &pairs {
        let n = &mut cells[c as usize];
        *n = (*n + 1).min(255);
    }
    let limit = (headers + MAX_INDICES) as u32;
    let mut offset = headers as u32;
    for head in &mut cells {
        let n = (*head).min(limit - offset);
        *head = (offset << 8) | n;
        offset += n;
    }
    cells.resize(offset as usize, 0);
    let mut fill = vec![0u8; headers];
    for &(c, i) in &pairs {
        let (head, k) = (cells[c as usize], &mut fill[c as usize]);
        if u32::from(*k) < head & 255 {
            cells[((head >> 8) + u32::from(*k)) as usize] = i;
            *k += 1;
        }
    }
    cells
}

/// WGSL: lamp lighting, after the bindings `lamps`, `lamp_cells`,
/// `lamp_views`, `lamp_shadow_map` and `shadow_samp` and the shadow uniform
/// fields `lamp_origin0` (w = lamp count), `lamp_origin1` and `lamp_origin2`.
pub const LAMP_EVAL_WGSL: &str = r#"
struct GpuLamp {
    pos_range: vec4<f32>,
    color: vec4<f32>,
    dir_cos: vec4<f32>,
    extra: vec4<f32>,
    walls: vec4<f32>,
    walls_half: vec4<f32>,
};

const LAMP_GRID: vec3<i32> = vec3<i32>(32, 16, 32);
const LAMP_CELLS: u32 = 16384u;
const LAMP_CELL_M: vec3<f32> = vec3<f32>(4.0, 8.0, 32.0);
const LAMP_SHADOW_TEXEL: f32 = 1.0 / 512.0;
// The tangent of half FACE_FOV_DEG.
const LAMP_FACE_TAN: f32 = 1.1106125;

fn lamp_cell_in(p: vec3<f32>, origin: vec3<f32>, cell_m: f32, first: u32) -> u32 {
    let g = vec3<i32>(floor((p - origin) / cell_m));
    if any(g < vec3<i32>(0)) || any(g >= LAMP_GRID) {
        return 0xffffffffu;
    }
    return first + u32((g.y * LAMP_GRID.z + g.z) * LAMP_GRID.x + g.x);
}

fn lamp_cell(p: vec3<f32>) -> u32 {
    let near = lamp_cell_in(p, shadow.lamp_origin0.xyz, LAMP_CELL_M.x, 0u);
    if near != 0xffffffffu {
        return near;
    }
    let mid = lamp_cell_in(p, shadow.lamp_origin1.xyz, LAMP_CELL_M.y, LAMP_CELLS);
    if mid != 0xffffffffu {
        return mid;
    }
    return lamp_cell_in(p, shadow.lamp_origin2.xyz, LAMP_CELL_M.z, 2u * LAMP_CELLS);
}

// Where `p` falls in a lamp's shadow layers: (u, v, depth, layer), or a
// negative layer when it lies outside them (then it is lit).
fn lamp_shadow_coord(first: i32, spot: bool, lamp_p: vec3<f32>, p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    let d = p - lamp_p;
    var layer = first;
    if !spot {
        // The cube stands as what carries the lamp does: its first view
        // looks along the carrier's X, with Y up and Z to the right.
        let v = lamp_views[first] * vec4<f32>(d, 0.0);
        let own = vec3<f32>(v.w, vec2<f32>(v.y, v.x) * LAMP_FACE_TAN);
        let a = abs(own);
        if a.x >= a.y && a.x >= a.z {
            layer += select(1, 0, own.x > 0.0);
        } else if a.y >= a.z {
            layer += select(3, 2, own.y > 0.0);
        } else {
            layer += select(5, 4, own.z > 0.0);
        }
    }
    let dist = length(d);
    // Texels grow with distance, and so must the offset off the surface.
    // The point is looked up where it stood when this layer's map was drawn
    // (shadow_lag).
    let age = (shadow.lamp_age[layer / 32][layer / 8 % 4] >> u32(layer % 8 * 4)) & 15u;
    let bias_p = p + shadow_lag * f32(age) + n * (0.015 + dist * 0.012);
    let clip = lamp_views[layer] * vec4<f32>(bias_p, 1.0);
    if clip.w <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    return vec4<f32>(uv, ndc.z - 0.00002, f32(layer));
}

// How much of a lamp reaches `p`: 1 lit, 0 in shadow. `casts` is the lamp's
// `color.w`: its first layer, and behind the point the share of its shadows
// that is not there, while they come or go.
fn lamp_visibility(casts: f32, spot: bool, lamp_p: vec3<f32>, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let c = lamp_shadow_coord(i32(casts), spot, lamp_p, p, n);
    if c.w < 0.0 {
        return 1.0;
    }
    var s = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let o = vec2<f32>(f32(x), f32(y)) * LAMP_SHADOW_TEXEL * 1.25;
            s += textureSampleCompareLevel(lamp_shadow_map, shadow_samp, c.xy + o, i32(c.w), c.z);
        }
    }
    return mix(s / 9.0, 1.0, fract(casts));
}

// One tap of the same: for points in the air, where many are averaged.
fn lamp_visibility_tap(casts: f32, spot: bool, lamp_p: vec3<f32>, p: vec3<f32>) -> f32 {
    let c = lamp_shadow_coord(i32(casts), spot, lamp_p, p, vec3<f32>(0.0));
    if c.w < 0.0 {
        return 1.0;
    }
    let s = textureSampleCompareLevel(lamp_shadow_map, shadow_samp, c.xy, i32(c.w), c.z);
    return mix(s, 1.0, fract(casts));
}

struct LampFalloff {
    dir: vec3<f32>,
    strength: f32,
    dist: f32,
};

// What the walls round a lamp let through to `p`: 1 inside them, fading to
// 0 within LAMP_WALL_M beyond (Room::walled).
const LAMP_WALL_M: f32 = 0.25;
const LAMP_EDGE_M: f32 = 0.02;
fn lamp_walls(lamp: GpuLamp, p: vec3<f32>) -> f32 {
    let d = p - lamp.walls.xyz;
    let turn = vec2<f32>(lamp.walls.w, lamp.walls_half.w);
    let taper = max(length(turn), 1e-4);
    let c = turn.x / taper;
    let s = turn.y / taper;
    let q = vec3<f32>(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
    var half = lamp.walls_half.xyz;
    half.x *= mix(taper, 1.0, saturate(q.z / half.z * 0.5 + 0.5));
    let out = max(abs(q) - half, vec3<f32>(0.0));
    return saturate(1.0 - length(out) / select(LAMP_WALL_M, LAMP_EDGE_M, lamp.extra.w < 1.0));
}

// How one lamp reaches `p`: direction to the lamp, strength, and distance.
// Inverse square, softened near the bulb, windowed to zero at range, narrowed
// by a spot's cone. `soft` (m²) softens it further for things with a size: a
// puff of smoke beside a flame is a volume, not a point touching the bulb.
fn lamp_falloff_dist(lamp: GpuLamp, p: vec3<f32>, soft: f32) -> LampFalloff {
    let to = lamp.pos_range.xyz - p;
    let d2 = dot(to, to);
    let r = lamp.pos_range.w;
    if d2 >= r * r {
        return LampFalloff(vec3<f32>(0.0), 0.0, 0.0);
    }
    let dist = sqrt(d2);
    let l = to / max(dist, 1e-4);
    let x = d2 / (r * r);
    let window = (1.0 - x * x) * (1.0 - x * x);
    var a = window / (d2 + 0.25 + soft);
    if lamp.extra.y > 0.5 {
        a *= smoothstep(lamp.dir_cos.w, lamp.extra.x, dot(-l, lamp.dir_cos.xyz));
    }
    if lamp.extra.w > 0.0 {
        a *= mix(1.0, lamp_walls(lamp, p), lamp.extra.w);
    }
    return LampFalloff(l, a, dist);
}

fn lamp_falloff(lamp: GpuLamp, p: vec3<f32>, soft: f32) -> vec4<f32> {
    let f = lamp_falloff_dist(lamp, p, soft);
    return vec4<f32>(f.dir, f.strength);
}

// Below this share of its light a lamp is not worth reckoning with. A light
// that shines across a whole hollow world is seen from much farther off.
fn lamp_faint(lamp: GpuLamp) -> f32 {
    let bright = max(lamp.color.r, max(lamp.color.g, lamp.color.b));
    return 1e-4 * min(1.0, 100.0 / max(bright, 1.0));
}

// Radius of a lamp's glowing part, for its highlight (metres).
const LAMP_BULB_M: f32 = 0.08;

// How much of a lamp's light reaches `p` as the even glow it gives its
// carrier (Lamp::even_on_carrier): 1 on an animated character's surface
// well inside the sphere round the carrier's body, fading to 0 at its rim
// (anyone standing close), 0 everywhere else.
fn lamp_carrier_share(lamp: GpuLamp, p: vec3<f32>) -> f32 {
    let r = lamp.extra.z;
    if look.character <= 0.0 || r <= 0.0 || lamp.extra.y > 0.5 {
        return 0.0;
    }
    return 1.0 - smoothstep(r - 0.2, r, distance(p, lamp.dir_cos.xyz));
}

// The even glow itself: as strong all over as the lamp's light
// LAMP_CARRIER_M away, softly brighter where the surface faces the eye, so
// the body keeps its form; no dark side, no shadow, no highlight to swing
// about.
const LAMP_CARRIER_M: f32 = 1.4;
fn lamp_carrier_light(diffuse_color: vec3<f32>, n: vec3<f32>, v: vec3<f32>, lamp: GpuLamp) -> vec3<f32> {
    let facing = mix(0.55, 1.0, max(dot(n, v), 0.0));
    return diffuse_color * lamp.color.rgb * (facing / (LAMP_CARRIER_M * LAMP_CARRIER_M + 0.25));
}

// How much of a glowing floor's light is left at `p` (`World::set_floor_glow`):
// it fades upward, and outward past the floor's edge.
fn floor_glow_at(p: vec3<f32>) -> f32 {
    let rise = shadow.floor_glow.w;
    if rise <= 0.0 {
        return 0.0;
    }
    let past = max(distance(p.xz, shadow.floor_at.xz) - shadow.floor_at.w, 0.0) / rise;
    return exp(-max(p.y - shadow.floor_at.y, 0.0) / rise - past);
}

// The light of a glowing floor on a surface: all of it on what faces down,
// half on a wall, next to none on what faces up, and its reflection in what
// is smooth or metal.
fn floor_light(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, p: vec3<f32>,
        roughness: f32, metallic: f32) -> vec3<f32> {
    let near = floor_glow_at(p);
    if near < 0.002 {
        return vec3<f32>(0.0);
    }
    let seen = 0.52 - 0.48 * n.y;
    let mirror = reflect(-v, n).y;
    let blur = 0.08 + 0.9 * roughness;
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let grazing = pow(1.0 - max(dot(n, v), 0.0), 5.0) * (1.0 - roughness);
    let f = f0 + (vec3<f32>(1.0) - f0) * grazing;
    let shine = f * smoothstep(blur, -blur, mirror);
    return (base * (1.0 - metallic) * seen + shine) * shadow.floor_glow.rgb * near;
}

// Light from every lamp reaching `p` and from a glowing floor.
fn lamp_light(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, p: vec3<f32>,
        roughness: f32, metallic: f32) -> vec3<f32> {
    return floor_light(base, n, v, p, roughness, metallic)
        + lamps_alone(base, n, v, p, roughness, metallic);
}

// Light from every lamp reaching `p`, shaded like the sun (GGX specular).
fn lamps_alone(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, p: vec3<f32>,
        roughness_in: f32, metallic_in: f32) -> vec3<f32> {
    if shadow.lamp_origin0.w < 0.5 {
        return vec3<f32>(0.0);
    }
    let cell = lamp_cell(p);
    if cell == 0xffffffffu {
        return vec3<f32>(0.0);
    }
    let head = lamp_cells[cell];
    let count = head & 255u;
    if count == 0u {
        return vec3<f32>(0.0);
    }
    let offset = head >> 8u;
    let roughness = clamp(roughness_in, 0.045, 1.0);
    let metallic = clamp(metallic_in, 0.0, 1.0);
    let diffuse_color = base * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let nv = max(dot(n, v), 1e-4);
    let alpha = roughness * roughness;
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let gv = nv / (nv * (1.0 - k) + k);
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let lamp = lamps[lamp_cells[offset + i]];
        let falloff = lamp_falloff_dist(lamp, p, 0.0);
        // The carrier of a lamp that lights it evenly takes that share of
        // its light as a glow, the rest as from any other lamp.
        let even = lamp_carrier_share(lamp, p);
        if even > 0.0 {
            sum += lamp_carrier_light(diffuse_color, n, v, lamp) * even;
        }
        var a = falloff.strength * (1.0 - even);
        if a <= lamp_faint(lamp) {
            continue;
        }
        let l = falloff.dir;
        let nl = dot(n, l);
        // Skin takes light a little past its shadow line (see look_wrap).
        let wrap = look_wrap(nl);
        if nl <= 0.0 && max(wrap.r, max(wrap.g, wrap.b)) <= 0.0 && look.scatter.a <= 0.0 {
            continue;
        }
        if lamp.color.w >= 0.0 {
            a *= lamp_visibility(lamp.color.w, lamp.extra.y > 0.5, lamp.pos_range.xyz, p, n);
            if a <= lamp_faint(lamp) {
                continue;
            }
        }
        var lit = diffuse_color * wrap + look_through(base, n, v, l);
        if nl > 0.0 {
            let h = safe_half(l, v);
            let nh = max(dot(n, h), 0.0);
            let lh = max(dot(l, h), 0.0);
            // A lamp is a small sphere, not a point (Karis 2013): widening the
            // highlight by its size seen from here keeps its reflection in
            // still water or polish a streak instead of a pinpoint, and the
            // (alpha / widened)^2 factor keeps the light it reflects the same.
            let ar = min(alpha + LAMP_BULB_M / (2.0 * max(falloff.dist, 0.05)), 1.0);
            let a2 = ar * ar;
            let dd = nh * nh * (a2 - 1.0) + 1.0;
            let dist = a2 / (PI * dd * dd) * (alpha / ar) * (alpha / ar);
            let g = gv * (nl / (nl * (1.0 - k) + k));
            let f = f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - lh, 0.0), 5.0);
            // Capped like the sun's highlight (see pbr_shade): a point lamp's
            // mirror image on smooth paint or glass has no upper bound, and a
            // value past the half-float range is stored as infinity.
            let spec = min(dist * g * f / (4.0 * nv) * PI, vec3<f32>(SUN_SPEC_MAX));
            lit += diffuse_color * nl + spec + look_sheen(n, v, l, nl) + look_strands(base, n, v, l);
        }
        sum += lit * lamp.color.rgb * a;
    }
    return sum;
}

// Single-pass two-sided lamp shading for thin foliage/grass blades: looks up
// the lamp cell, evaluates falloff, and runs shadow PCF once per lamp instead
// of calling `lamp_light` twice (for `n` and `-n`).
fn lamp_light_two_sided(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, p: vec3<f32>,
        roughness: f32, metallic: f32, back_scale: f32) -> vec3<f32> {
    // A blade shows the floor whichever side of it looks down.
    let down = select(n, -n, n.y > 0.0);
    return floor_light(base, down, v, p, 1.0, 0.0) * (0.5 + 0.5 * back_scale)
        + lamps_two_sided(base, n, v, p, roughness, metallic, back_scale);
}

fn lamps_two_sided(base: vec3<f32>, n: vec3<f32>, v: vec3<f32>, p: vec3<f32>,
        roughness_in: f32, metallic_in: f32, back_scale: f32) -> vec3<f32> {
    if shadow.lamp_origin0.w < 0.5 {
        return vec3<f32>(0.0);
    }
    let cell = lamp_cell(p);
    if cell == 0xffffffffu {
        return vec3<f32>(0.0);
    }
    let head = lamp_cells[cell];
    let count = head & 255u;
    if count == 0u {
        return vec3<f32>(0.0);
    }
    let offset = head >> 8u;
    let roughness = clamp(roughness_in, 0.045, 1.0);
    let metallic = clamp(metallic_in, 0.0, 1.0);
    let diffuse_color = base * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let alpha = roughness * roughness;
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let nv_front = max(dot(n, v), 1e-4);
    let nv_back = max(dot(-n, v), 1e-4);
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let lamp = lamps[lamp_cells[offset + i]];
        let falloff = lamp_falloff_dist(lamp, p, 0.0);
        var a = falloff.strength;
        if a <= lamp_faint(lamp) {
            continue;
        }
        let l = falloff.dir;
        let nl = dot(n, l);
        let front = nl >= 0.0;
        let side_nl = abs(nl);
        if side_nl <= 0.0 {
            continue;
        }
        let side_n = select(-n, n, front);
        if lamp.color.w >= 0.0 {
            a *= lamp_visibility(lamp.color.w, lamp.extra.y > 0.5, lamp.pos_range.xyz, p, side_n);
            if a <= lamp_faint(lamp) {
                continue;
            }
        }
        let side_nv = select(nv_back, nv_front, front);
        let side_scale = select(back_scale, 1.0, front);
        let h = safe_half(l, v);
        let nh = max(dot(side_n, h), 0.0);
        let lh = max(dot(l, h), 0.0);
        let ar = min(alpha + LAMP_BULB_M / (2.0 * max(falloff.dist, 0.05)), 1.0);
        let a2 = ar * ar;
        let dd = nh * nh * (a2 - 1.0) + 1.0;
        let dist = a2 / (PI * dd * dd) * (alpha / ar) * (alpha / ar);
        let g = (side_nv / (side_nv * (1.0 - k) + k)) * (side_nl / (side_nl * (1.0 - k) + k));
        let f = f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - lh, 0.0), 5.0);
        let spec = min(dist * g * f / (4.0 * side_nv) * PI, vec3<f32>(SUN_SPEC_MAX));
        sum += (diffuse_color * side_nl + spec) * lamp.color.rgb * (a * side_scale);
    }
    return sum;
}

// Lamplight and a floor's glow scattered by a small volume at `p` (smoke, dust, rain): no
// surface, so no facing and no highlight; light from every side counts.
// `soft` is the volume's size squared (see lamp_falloff).
fn lamp_scatter(p: vec3<f32>, soft: f32) -> vec3<f32> {
    return shadow.floor_glow.rgb * (0.5 * floor_glow_at(p)) + lamps_scatter(p, soft);
}

fn lamps_scatter(p: vec3<f32>, soft: f32) -> vec3<f32> {
    if shadow.lamp_origin0.w < 0.5 {
        return vec3<f32>(0.0);
    }
    let cell = lamp_cell(p);
    if cell == 0xffffffffu {
        return vec3<f32>(0.0);
    }
    let head = lamp_cells[cell];
    let count = head & 255u;
    if count == 0u {
        return vec3<f32>(0.0);
    }
    let offset = head >> 8u;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let lamp = lamps[lamp_cells[offset + i]];
        let falloff = lamp_falloff(lamp, p, soft);
        var a = falloff.w;
        if a <= lamp_faint(lamp) {
            continue;
        }
        if lamp.color.w >= 0.0 {
            a *= lamp_visibility(lamp.color.w, lamp.extra.y > 0.5, lamp.pos_range.xyz, p, falloff.xyz);
        }
        sum += lamp.color.rgb * a;
    }
    // A sphere lit from one side, seen from anywhere: a quarter on average.
    return sum * 0.25;
}
"#;

/// GPU side: lamp list, cell grid, shadow views and the shadow texture.
pub struct LampResources {
    pub lamps: wgpu::Buffer,
    pub cells: wgpu::Buffer,
    pub views: wgpu::Buffer,
    pub array_view: wgpu::TextureView,
    pub layer_views: Vec<wgpu::TextureView>,
    /// One uniform buffer and bind group per shadow layer, in the cascade
    /// layout, so the sun's caster pipelines draw lamp shadows too.
    pub layer_bufs: Vec<wgpu::Buffer>,
    pub layer_binds: Vec<wgpu::BindGroup>,
    /// This frame's shadow views (one per used layer).
    pub frame_views: Vec<Mat4>,
    /// This frame's body left out of each layer (see [`LampFrame::shadow_ignores`]).
    pub frame_ignores: Vec<Option<EntityId>>,
    /// See [`LampFrame::shadow_rides`].
    pub frame_rides: Vec<Option<Ride>>,
    /// The view each layer was last drawn with (see
    /// `World::set_lamp_shadow_refresh`).
    pub drawn: Vec<Option<Mat4>>,
    /// A clean stationary lamp or rain layer doubles as its own cache.
    pub clean: Vec<Option<super::shadow::StaticShadowKey>>,
    /// What casts into each layer of a lamp aboard something that moves.
    pub riders: Vec<super::carried::Riders>,
    /// How many frames old each layer's map is ([`Self::age_layers`]).
    ages: Vec<u8>,
    /// Which lamps cast shadows, from frame to frame.
    pub casting: Casting,
}

impl LampResources {
    pub fn new(
        device: &wgpu::Device,
        cascade_layout: &wgpu::BindGroupLayout,
        element_states: &wgpu::Buffer,
        surfaces: &super::surface_rows::SurfaceTable,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let storage = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let lamps = storage("lamps", MAX_LAMPS * std::mem::size_of::<GpuLamp>());
        let cells = storage("lamp-cells", (CELL_M.len() * CELLS + MAX_INDICES) * 4);
        let views = storage("lamp-shadow-views", SHADOW_LAYERS * 64);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lamp-shadow-maps"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: SHADOW_LAYERS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: super::shadow::SHADOW_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("lamp-shadow-array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let layer_views = (0..SHADOW_LAYERS as u32)
            .map(|i| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("lamp-shadow-layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    aspect: wgpu::TextureAspect::DepthOnly,
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let layer_bufs: Vec<wgpu::Buffer> = (0..SHADOW_LAYERS)
            .map(|_| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("lamp-shadow-layer-uniform"),
                    contents: bytemuck::bytes_of(&CasterView::flat(Mat4::IDENTITY, [0.0; 4])),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
            })
            .collect();
        let layer_binds = layer_bufs
            .iter()
            .map(|buf| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lamp-shadow-layer-bind"),
                    layout: cascade_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: element_states.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: surfaces.buffer.as_entire_binding(),
                        },
                    ],
                })
            })
            .collect();
        Self {
            lamps,
            cells,
            views,
            array_view,
            layer_views,
            layer_bufs,
            layer_binds,
            frame_views: Vec::new(),
            frame_ignores: Vec::new(),
            frame_rides: Vec::new(),
            drawn: vec![None; SHADOW_LAYERS],
            clean: vec![None; SHADOW_LAYERS],
            riders: (0..SHADOW_LAYERS).map(|_| Default::default()).collect(),
            ages: vec![0; SHADOW_LAYERS],
            casting: Casting::default(),
        }
    }

    /// Whether layer `layer` is drawn this frame (frame `frame_no`) with
    /// view `vp`, redrawing each layer every `every` frames (staggered by
    /// layer) or at once when it last held another view; marks it drawn.
    pub fn needs_refresh(&self, layer: usize, vp: Mat4, frame_no: u64, every: u32) -> bool {
        layer_due(self.drawn[layer], vp, layer, frame_no, every)
    }

    /// Counts how old each layer's map is in frame `frame_no`, whose views
    /// are `views`: 0 for one drawn in it, else a frame older than before.
    /// Call it once a frame, before [`Self::due`] marks the layers drawn.
    pub fn age_layers(
        &mut self,
        views: &[Mat4],
        frame_no: u64,
        every: u32,
    ) -> [[u32; 4]; AGE_ROWS] {
        for (i, vp) in views.iter().enumerate() {
            self.ages[i] = if self.needs_refresh(i, *vp, frame_no, every) {
                0
            } else {
                self.ages[i].saturating_add(1)
            };
        }
        pack_ages(&self.ages[..views.len()])
    }

    pub fn due(&mut self, layer: usize, vp: Mat4, frame_no: u64, every: u32) -> bool {
        let due = self.needs_refresh(layer, vp, frame_no, every);
        if due {
            self.drawn[layer] = Some(vp);
        }
        due
    }

    /// Upload a frame; returns the lamp count.
    pub fn upload(&mut self, queue: &wgpu::Queue, frame: &LampFrame, wind: [f32; 4]) -> usize {
        if !frame.lamps.is_empty() {
            queue.write_buffer(&self.lamps, 0, bytemuck::cast_slice(&frame.lamps));
            queue.write_buffer(&self.cells, 0, bytemuck::cast_slice(&frame.cells));
        }
        let mats: Vec<[[f32; 4]; 4]> = frame
            .shadow_views
            .iter()
            .map(|m| m.to_cols_array_2d())
            .collect();
        if !mats.is_empty() {
            queue.write_buffer(&self.views, 0, bytemuck::cast_slice(&mats));
        }
        for (buf, m) in self.layer_bufs.iter().zip(&frame.shadow_views) {
            let view = CasterView::flat(*m, wind);
            queue.write_buffer(buf, 0, bytemuck::bytes_of(&view));
        }
        self.frame_views.clone_from(&frame.shadow_views);
        self.frame_ignores.clone_from(&frame.shadow_ignores);
        self.frame_rides.clone_from(&frame.shadow_rides);
        frame.lamps.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_layers_age_reaches_its_own_four_bits() {
        let ages: Vec<u8> = (0..SHADOW_LAYERS).map(|i| (i % 23) as u8).collect();
        let packed = pack_ages(&ages);
        for (i, age) in ages.iter().enumerate() {
            // As `lamp_shadow_coord` reads it.
            let read = (packed[i / 32][i / 8 % 4] >> (i % 8 * 4)) & 15;
            assert_eq!(read, u32::from(*age).min(15), "layer {i}");
        }
        let rows = format!("lamp_age: array<vec4<u32>, {AGE_ROWS}>");
        assert!(super::super::shadow::SHADOW_UNIFORMS_WGSL.contains(&rows));
    }

    #[test]
    fn a_lamp_on_a_ship_keeps_its_views_while_the_ship_flies_and_turns() {
        let on_ship = |way: Mat4| {
            let at = Vec3::new(2.0, 1.5, -4.0);
            let lamp = Lamp::point(way.transform_point3(at), Color::WHITE, 5.0, 9.0).shadows(true);
            let carriage = Carriage {
                carrier: EntityId::test(3),
                way,
                position: at,
                direction: None,
                indoors: false,
            };
            let lamps = [(1, lamp, None, Some(carriage))].into_iter();
            let (eye, casting) = (lamp.position, &mut Casting::default());
            (
                at,
                build_frame(lamps, eye, 0.0, 1, casting, None, |_, _| true),
            )
        };
        let (_, rest) = on_ship(Mat4::IDENTITY);
        let turn = glam::Quat::from_euler(glam::EulerRot::YXZ, 2.1, 0.7, -0.4);
        let way = Mat4::from_rotation_translation(turn, Vec3::new(900.0, 420.0, -310.0));
        let (at, far) = on_ship(way);
        assert_eq!(rest.shadow_rides, far.shadow_rides);
        for i in 0..200 {
            let i = i as f32;
            let d = Vec3::new((i * 1.7).sin(), (i * 2.3).cos(), (i * 0.9).sin()) * 3.0;
            let p = way.transform_point3(at + d).extend(1.0);
            // As `lamp_shadow_coord` finds the face.
            let lamp = Vec3::from_slice(&far.lamps[0].pos_range);
            let v = far.shadow_views[0] * (p.truncate() - lamp).extend(0.0);
            let tan = (FACE_FOV_DEG * 0.5).to_radians().tan();
            assert!(LAMP_EVAL_WGSL.contains(&format!("LAMP_FACE_TAN: f32 = {tan:.7};")));
            let own = Vec3::new(v.w, v.y * tan, v.x * tan);
            assert!(own.abs_diff_eq(d, 2e-3), "{own} is {d}");
            let axis = own.abs().max_position();
            let c = far.shadow_views[axis * 2 + usize::from(own[axis] < 0.0)] * p;
            assert!(
                c.w > 0.0 && c.x.abs() <= c.w && c.y.abs() <= c.w,
                "{d}: {c}"
            );
        }
    }

    /// Lamps that light no carrier evenly and hang on nothing.
    fn bare(
        lamps: impl IntoIterator<Item = (u32, Lamp)>,
    ) -> impl Iterator<Item = (u32, Lamp, Option<BodySphere>, Option<Carriage>)> {
        lamps
            .into_iter()
            .map(|(seed, lamp)| (seed, lamp, None, None))
    }

    #[test]
    #[ignore = "full"]
    fn a_lamp_lighting_its_carrier_evenly_carries_the_body_sphere() {
        let body = EntityId::test(7);
        let lantern = Lamp::point(Vec3::new(0.2, 0.9, 0.0), Color::WHITE, 2.0, 9.0)
            .carried_by(body)
            .even_on_carrier();
        let lamps = [
            (1, lantern, Some((Vec3::new(0.0, 0.9, 0.0), 1.2)), None),
            (
                2,
                Lamp::point(Vec3::new(3.0, 2.0, 0.0), Color::WHITE, 4.0, 8.0),
                None,
                None,
            ),
        ];
        let f = build_frame(
            lamps.into_iter(),
            Vec3::ZERO,
            0.0,
            4,
            &mut Casting::default(),
            None,
            |_, _| true,
        );
        let carried = f.lamps.iter().find(|l| l.pos_range[0] == 0.2).unwrap();
        assert_eq!(carried.dir_cos, [0.0, 0.9, 0.0, -2.0]);
        assert_eq!(carried.extra[2], 1.2);
        let other = f.lamps.iter().find(|l| l.pos_range[0] == 3.0).unwrap();
        assert_eq!(
            other.extra[2], 0.0,
            "a lamp with no carrier lights nobody evenly"
        );
    }
    use crate::color::Color;
    use crate::rooms::Room;

    fn read_cell(frame: &LampFrame, p: Vec3) -> Vec<u32> {
        let c = frame
            .origins
            .iter()
            .zip(CELL_M)
            .enumerate()
            .find_map(|(level, (&origin, cell))| {
                let g = ((p - origin) / cell).floor().as_ivec3();
                let inside = g.cmpge(IVec3::ZERO).all() && g.cmplt(GRID).all();
                inside.then(|| level * CELLS + cell_index(g))
            })
            .expect("inside the outer box");
        let head = frame.cells[c];
        let (off, n) = ((head >> 8) as usize, (head & 255) as usize);
        frame.cells[off..off + n].to_vec()
    }

    #[test]
    fn walls_hold_a_lamp_that_casts_no_shadow() {
        let turn = 0.7f32;
        let room = Room::new(Vec3::new(4.0, 1.5, 2.0), Vec3::new(5.0, 1.5, 3.0))
            .rotated(glam::Quat::from_rotation_y(turn))
            .walled();
        let mut lamp = Lamp::point(room.center, Color::WHITE, 5.0, 9.0);
        lamp.walls = Some((room, 1.0));
        let lamps = [(1, lamp), (2, lamp.shadows(true))];
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.0,
            4,
            &mut Casting::default(),
            None,
            |_, _| true,
        );
        for l in &f.lamps {
            // Shadows do the walls' work, and let light out of the door.
            assert_eq!(l.extra[3], f32::from(l.color[3] < 0.0));
        }
        // The shader's sum, on corners just inside and just outside.
        let l = f.lamps.iter().find(|l| l.extra[3] > 0.5).unwrap();
        let (c, s) = (l.walls[3], l.walls_half[3]);
        for (at, inside) in [(0.98, true), (1.02, false)] {
            for (x, z) in [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                let p = room.center + room.rotation * (room.half * Vec3::new(x, 0.5, z) * at);
                let d = p - Vec3::from_slice(&l.walls[..3]);
                let q = Vec3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
                let held = q.abs().cmple(Vec3::from_slice(&l.walls_half[..3])).all();
                assert_eq!((held, room.contains(p)), (inside, inside));
            }
        }
        // Every cell some light gets into lists the lamp, and none beyond.
        let i = f.lamps.iter().position(|l| l.extra[3] > 0.5).unwrap() as u32;
        for x in -40..40 {
            for z in -40..40 {
                let p = room.center + Vec3::new(x as f32 * 0.23, 0.2, z as f32 * 0.23);
                let q = room.rotation.inverse() * (p - room.center);
                let past = (q.abs() - room.half).max(Vec3::ZERO).length();
                let lit = past < LAMP_WALL_M && p.distance(room.center) < lamp.range;
                let listed = read_cell(&f, p).contains(&i);
                assert!(listed || !lit, "{p} is lit");
                assert!(!listed || past < CELL_M[0] * 1.8, "{p} is far outside");
            }
        }
    }

    #[test]
    fn each_cell_lists_the_lamps_that_reach_it() {
        let lamps = vec![
            (
                1,
                Lamp::point(Vec3::new(10.0, 1.0, 0.0), Color::WHITE, 5.0, 6.0),
            ),
            (
                2,
                Lamp::point(Vec3::new(-30.0, 1.0, 0.0), Color::WHITE, 5.0, 6.0),
            ),
            (
                3,
                Lamp::point(Vec3::new(300.0, 1.0, 0.0), Color::WHITE, 50.0, 40.0),
            ),
        ];
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.0,
            4,
            &mut Casting::default(),
            None,
            |_, _| true,
        );
        assert_eq!(f.lamps.len(), 3);
        let near_a = read_cell(&f, Vec3::new(11.0, 1.0, 0.0));
        let near_far = read_cell(&f, Vec3::new(300.0, 1.0, 0.0));
        let a = f.lamps.iter().position(|l| l.pos_range[0] == 10.0).unwrap() as u32;
        let far = f
            .lamps
            .iter()
            .position(|l| l.pos_range[0] == 300.0)
            .unwrap() as u32;
        assert!(near_a.contains(&a) && !near_a.contains(&far));
        assert!(near_far.contains(&far));
        assert!(read_cell(&f, Vec3::new(60.0, 1.0, 60.0)).is_empty());
    }

    /// Wherever a lamp reaches, the point's cell lists it, on both sides of
    /// the seams between the boxes; and the lists stay short.
    #[test]
    fn no_lamp_is_missing_from_a_cell_it_reaches() {
        let eye = Vec3::new(13.0, 40.0, -7.0);
        let lamps = (0..60u32).map(|i| {
            let (a, d) = (i as f32 * 2.4, 3.0 + i as f32 * 4.0);
            let at = eye + Vec3::new(a.cos() * d, (i % 5) as f32 - 2.0, a.sin() * d);
            (i, Lamp::point(at, Color::WHITE, 5.0, 9.0))
        });
        let f = build_frame(
            bare(lamps),
            eye,
            0.0,
            0,
            &mut Casting::default(),
            None,
            |_, _| true,
        );
        assert_eq!(f.lamps.len(), 60);
        let (mut listed, mut reached) = (0, 0);
        for lamp in f.lamps.iter().enumerate() {
            let (i, at) = (lamp.0 as u32, Vec3::from_slice(&lamp.1.pos_range[..3]));
            for k in 0..12 {
                let (a, d) = (k as f32 * 2.1, 8.9 * (k as f32 / 11.0));
                let p = at + Vec3::new(a.cos(), (k as f32 * 1.3).sin(), a.sin()).normalize() * d;
                let cell = read_cell(&f, p);
                assert!(cell.contains(&i), "lamp {i} at {at} reaches {p}");
                listed += cell.len();
                reached += f
                    .lamps
                    .iter()
                    .filter(|l| Vec3::from_slice(&l.pos_range[..3]).distance(p) < l.pos_range[3])
                    .count();
            }
        }
        assert!(listed < reached * 3, "{listed} listed, {reached} reach");
    }

    #[test]
    fn a_carried_lamp_leaves_its_carrier_out_of_its_own_layers_only() {
        let body = EntityId::test(7);
        let lamps = [
            (
                1,
                Lamp::point(Vec3::new(0.2, 0.9, 0.0), Color::WHITE, 5.0, 8.0)
                    .shadows(true)
                    .carried_by(body),
            ),
            (
                2,
                Lamp::point(Vec3::new(3.0, 2.0, 0.0), Color::WHITE, 4.0, 8.0).shadows(true),
            ),
        ];
        let rain = rain_view(Vec3::ZERO);
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.0,
            4,
            &mut Casting::default(),
            Some(rain),
            |_, _| true,
        );
        assert_eq!(f.shadow_ignores.len(), f.shadow_views.len());
        assert_eq!(f.shadow_ignores[0], None, "the rain view");
        assert!(f.shadow_ignores[1..7].iter().all(|i| *i == Some(body)));
        assert!(f.shadow_ignores[7..13].iter().all(|i| i.is_none()));
    }

    #[test]
    fn shadows_go_to_the_most_important_lamps_within_budget() {
        let lamps = (0..6).map(|i| {
            (
                i,
                Lamp::point(Vec3::new(i as f32 * 20.0, 1.0, 0.0), Color::WHITE, 5.0, 8.0)
                    .shadows(true),
            )
        });
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.0,
            2,
            &mut Casting::default(),
            None,
            |_, _| true,
        );
        assert_eq!(f.shadow_views.len(), 12);
        let shadowed: Vec<f32> = f
            .lamps
            .iter()
            .filter(|l| l.color[3] >= 0.0)
            .map(|l| l.pos_range[0])
            .collect();
        assert_eq!(shadowed, vec![0.0, 20.0]);
    }

    #[test]
    fn shadows_go_from_lamp_to_lamp_without_a_jump() {
        // Two lamps on a line and shadows for one: walking past, the other becomes the nearer.
        let lamps = [(1, -4.0), (2, 4.0)].map(|(id, x)| {
            let lamp = Lamp::point(Vec3::X * x, Color::WHITE, 3.0, 6.0).shadows(true);
            (id, lamp)
        });
        let mut casting = Casting::default();
        let mut was: Option<[f32; 2]> = None;
        for i in 0..240 {
            let (time, x) = (i as f32 / 60.0, i as f32 / 10.0 - 12.0);
            let eye = Vec3::new(x, 0.0, 0.0);
            let f = build_frame(bare(lamps), eye, time, 1, &mut casting, None, |_, _| true);
            assert!(f.shadow_views.len() <= 6, "one lamp at a time");
            let share = [-4.0, 4.0].map(|x| {
                let lamp = f.lamps.iter().find(|l| l.pos_range[0] == x).unwrap();
                lamp.light_at(Vec3::X * x).1
            });
            for (now, was) in share.iter().zip(was.unwrap_or(share)) {
                assert!((now - was).abs() < 0.06, "frame {i}: {was} to {now}");
            }
            was = Some(share);
        }
        assert_eq!(was, Some([0.0, 1.0]));
        // A lamp nobody saw a moment ago has all its shadows at once.
        let mut casting = Casting::default();
        let one = |id: usize| [lamps[id]];
        build_frame(
            bare(one(0)),
            Vec3::ZERO,
            0.0,
            2,
            &mut casting,
            None,
            |_, _| true,
        );
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.1,
            2,
            &mut casting,
            None,
            |_, _| true,
        );
        assert!(f.lamps.iter().all(|l| l.color[3].fract() == 0.0));
    }

    #[test]
    fn hidden_and_dark_lamps_are_skipped() {
        let lamps = vec![
            (
                1,
                Lamp::point(Vec3::new(5.0, 0.0, 0.0), Color::WHITE, 0.0, 6.0),
            ),
            (
                2,
                Lamp::point(Vec3::new(-5.0, 0.0, 0.0), Color::WHITE, 3.0, 6.0),
            ),
        ];
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.0,
            4,
            &mut Casting::default(),
            None,
            |p, _| p.x > 0.0,
        );
        assert!(f.lamps.is_empty());
    }

    #[test]
    #[ignore = "full"]
    fn a_lamp_behind_the_camera_still_lights_the_gi_box() {
        // Camera at the origin looking down -Z; a lamp 6 m behind it.
        let vp = glam::camera::rh::proj::directx::perspective(1.0, 1.6, 0.1, 100.0)
            * glam::camera::rh::view::look_at_mat4(Vec3::ZERO, -Vec3::Z, Vec3::Y);
        let views = [super::super::frustum::Frustum::from_view_projection(vp)];
        let behind = Vec3::new(0.0, 2.0, 6.0);
        assert!(
            !lamp_counts(behind, 3.0, &views, None),
            "out of view, no GI"
        );
        let gi = Some((Vec3::splat(-32.0), Vec3::splat(32.0)));
        assert!(lamp_counts(behind, 3.0, &views, gi), "it bounces into view");
        let far = Vec3::new(0.0, 2.0, 150.0);
        assert!(
            !lamp_counts(far, 3.0, &views, gi),
            "outside the box it adds nothing"
        );
        assert!(
            lamp_counts(Vec3::new(0.0, 0.0, -10.0), 3.0, &views, None),
            "in view"
        );
    }

    #[test]
    fn cube_faces_look_along_their_axes() {
        let views = cube_views(Vec3::ZERO, 10.0);
        for (i, dir) in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z]
            .into_iter()
            .enumerate()
        {
            let c = views[i] * (dir * 5.0).extend(1.0);
            let ndc = c.truncate() / c.w;
            assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4 && ndc.z > 0.0 && ndc.z < 1.0);
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_rain_view_takes_the_first_layer_ahead_of_lamp_shadows() {
        let lamps = vec![(
            1,
            Lamp::spot(
                Vec3::new(0.0, 3.0, 0.0),
                -Vec3::Y,
                60.0,
                Color::WHITE,
                5.0,
                8.0,
            )
            .shadows(true),
        )];
        let rain = rain_view(Vec3::new(3.0, 0.0, 4.0));
        let f = build_frame(
            bare(lamps),
            Vec3::ZERO,
            0.0,
            4,
            &mut Casting::default(),
            Some(rain),
            |_, _| true,
        );
        assert_eq!(f.rain_layer, Some(0));
        assert_eq!(f.shadow_views.len(), 2);
        assert_eq!(
            f.lamps[0].color[3], 1.0,
            "the lamp's shadow moved to layer 1"
        );
        // Straight down: a point above another lands on the same texel, nearer.
        let top = rain * Vec3::new(3.0, 5.0, 4.0).extend(1.0);
        let low = rain * Vec3::new(3.0, 0.0, 4.0).extend(1.0);
        assert!((top.x - low.x).abs() < 1e-5 && (top.y - low.y).abs() < 1e-5);
        assert!(top.z / top.w < low.z / low.w && low.z / low.w <= 1.0);
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn lamp_faces_take_turns_and_new_views_draw_at_once() {
        let a = Mat4::from_translation(Vec3::X);
        let b = Mat4::from_translation(Vec3::Y);
        // A layer holding another view (or none) is drawn at once.
        assert!(layer_due(None, a, 0, 1, 3));
        assert!(layer_due(Some(b), a, 0, 1, 3));
        // The same view: once in three frames, and six faces share the frames.
        let drawn: Vec<usize> = (0..6).filter(|&l| layer_due(Some(a), a, l, 7, 3)).collect();
        assert_eq!(drawn.len(), 2);
        assert!((0..3).all(|f| (0..6).any(|l| layer_due(Some(a), a, l, f, 3))));
        // Every frame with 1.
        assert!((0..6).all(|l| layer_due(Some(a), a, l, 5, 1)));
    }
}
