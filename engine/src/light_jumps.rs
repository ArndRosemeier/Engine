//! Find lamplight that jumps: a wall or a door frame that goes from dark to
//! lit in one frame while somebody walks past.
//!
//! A game switches a lamp on when it likes. What jumps without anybody having
//! touched a switch is a fault: a lamp left out because its room is not in
//! view, or one that loses its shadows and shines through a wall. A
//! [`LightCheck`] looks at the world after each step of a test, without a
//! window: it asks the renderer's own rules which lamps burn and which cast
//! shadows, and reckons what reaches the surfaces in view. Solid bodies
//! throw the shadows, so what is only drawn throws none here.
use crate::fast_map::HashMap;
use crate::render::frustum::Frustum;
use crate::render::lights::{build_frame, lamp_counts, Casting, GpuLamp};
use crate::world::{EntityId, World};
use glam::Vec3;
use std::fmt;

/// Points looked at across and down the view.
const ACROSS: usize = 15;
const DOWN: usize = 9;
/// Farther surfaces are not looked at, metres.
const FAR_M: f32 = 12.0;
/// How much the light may change in a frame, on the scale of a lamp's
/// intensity at a metre, and as a share of what was there.
const SLACK: f32 = 0.05;
const SHARE: f32 = 0.2;
/// A lamp that goes on burning may be turned up or down by this much of an
/// intensity in a frame, and gain or lose this share of its shadows:
/// somebody's dimmer or a fade, not a jump.
const DIMMED: f32 = 0.2;
const FADED: f32 = 0.1;

/// A place whose light jumped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightJump {
    /// The step of the check, from 0.
    pub step: usize,
    pub at: Vec3,
    /// The lamplight there in the step before and in this one.
    pub was: f32,
    pub now: f32,
    /// Where the lamp stands that did most of it.
    pub lamp: Vec3,
}

impl fmt::Display for LightJump {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            step,
            at,
            was,
            now,
            lamp,
        } = self;
        write!(f, "step {step}: light at {at:.1} went from {was:.2} to {now:.2}, by the lamp at {lamp:.1}")
    }
}

/// Looks at the lamplight after each step. See the [module](self).
#[derive(Default)]
pub struct LightCheck {
    casting: Casting,
    was: HashMap<u32, GpuLamp>,
    time: f32,
    steps: usize,
    finds: Vec<LightJump>,
    walker: Option<EntityId>,
}

impl LightCheck {
    pub fn new() -> Self {
        Self::default()
    }

    /// Look through this body: the one whose eyes the camera is.
    pub fn eyes_of(mut self, walker: EntityId) -> Self {
        self.walker = Some(walker);
        self
    }

    /// Everything found so far, at most the worst place of a step.
    pub fn finds(&self) -> &[LightJump] {
        &self.finds
    }

    /// Look at the world as it is now, `dt` seconds after the last time. Set
    /// the camera first.
    pub fn step(&mut self, world: &mut World, dt: f32) {
        let aspect = 16.0 / 9.0;
        world.update_room_visibility(aspect);
        world.step_lamp_spill(dt);
        self.time += dt;
        let vp = world.camera().view_projection(aspect);
        let view = [Frustum::from_view_projection(vp)];
        let eye = world.camera().eye();
        let ids: Vec<(u32, Vec3)> = (world.lamps_in_view(world.living_in()))
            .map(|(id, lamp, ..)| (id.0, lamp.position))
            .collect();
        let frame = build_frame(
            (world.lamps_in_view(world.living_in()))
                .map(|(id, lamp, on, way)| (id.0, lamp, on, way)),
            eye,
            self.time,
            world.lamp_shadow_budget(),
            &mut self.casting,
            None,
            |p, r| lamp_counts(p, r, &view, None),
        );
        let now: HashMap<u32, GpuLamp> = (frame.lamps.iter())
            .filter_map(|l| {
                let id = ids.iter().find(|(_, at)| *at == l.at())?.0;
                Some((id, *l))
            })
            .collect();
        let was = std::mem::replace(&mut self.was, now);
        self.steps += 1;
        if self.steps == 1 {
            return;
        }
        // Only what changed can have made a jump.
        let changed = |id: &u32| match (was.get(id), self.was.get(id)) {
            (Some(a), Some(b)) => {
                a.light_at(a.at() + 0.5 * Vec3::Y) != b.light_at(b.at() + 0.5 * Vec3::Y)
            }
            _ => true,
        };
        let odd: Vec<u32> = (was
            .keys()
            .chain(self.was.keys().filter(|id| !was.contains_key(id))))
        .filter(|id| changed(id))
        .copied()
        .collect();
        if odd.is_empty() {
            return;
        }
        let mut worst: Option<LightJump> = None;
        let back = vp.inverse();
        for i in 0..ACROSS * DOWN {
            let (x, y) = (i % ACROSS, i / ACROSS);
            let on = |k: usize, n: usize| (k as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let far = back.project_point3(Vec3::new(on(x, ACROSS), on(y, DOWN), 0.5));
            let Some(hit) = world.cast_ray_ignoring(eye, far - eye, FAR_M, self.walker) else {
                continue;
            };
            let p = hit.point + hit.normal * 0.02;
            let light = |lamp: Option<&GpuLamp>| {
                let Some(lamp) = lamp else { return 0.0 };
                let (light, shade) = lamp.light_at(p);
                let to = lamp.at() - p;
                let light = light * to.normalize_or_zero().dot(hit.normal).max(0.0);
                if light <= 0.0 || shade <= 0.0 {
                    return light;
                }
                // (A lamp may hang within its own casing.)
                let gone = world
                    .cast_ray_ignoring(p, to, to.length() - 0.15, self.walker)
                    .is_some();
                if gone {
                    light * (1.0 - shade)
                } else {
                    light
                }
            };
            let change = |id: &u32| {
                let (then, now) = (was.get(id), self.was.get(id));
                // As if its shadows had been as they are.
                let then = then.map(|then| {
                    let mut then = *then;
                    let casts = now.map_or(-1.0, |l| l.color[3]);
                    if then.color[3].min(casts) >= 0.0
                        && (then.color[3].fract() - casts.fract()).abs() < FADED
                    {
                        then.color[3] = casts;
                    }
                    then
                });
                let then = then.as_ref();
                let (a, b) = (light(then), light(now));
                let bright = |l: &GpuLamp| l.color[0].max(l.color[1]).max(l.color[2]);
                match (then.map(bright), now.map(bright)) {
                    // As if it had been as bright before.
                    (Some(then), Some(now)) if then > 0.0 && (now - then).abs() < DIMMED => {
                        b - a * now / then
                    }
                    _ => b - a,
                }
            };
            let total: f32 = odd.iter().map(change).sum();
            if total.abs() <= SLACK || worst.is_some_and(|w| (w.now - w.was).abs() >= total.abs()) {
                continue;
            }
            let before: f32 = was.values().map(|l| light(Some(l))).sum();
            if total.abs() <= SHARE * before.max(before + total) {
                continue;
            }
            let most = odd
                .iter()
                .max_by(|a, b| change(a).abs().total_cmp(&change(b).abs()));
            let lamp = most.and_then(|id| self.was.get(id).or(was.get(id)));
            worst = Some(LightJump {
                step: self.steps - 1,
                at: hit.point,
                was: before,
                now: before + total,
                lamp: lamp.map_or(Vec3::ZERO, GpuLamp::at),
            });
        }
        self.finds.extend(worst);
    }
}
