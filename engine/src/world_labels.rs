//! Text in the world: labels over entities and floating text.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::labels::{FloatText, Label, FLOAT_LIFE};

/// Most floating texts alive at once; the oldest go first.
const MAX_FLOAT_TEXTS: usize = 256;

impl World {
    /// Hang `label` over `id` (replacing its label). It moves with the
    /// entity and is removed when the entity is despawned.
    pub fn set_label(&mut self, id: EntityId, label: Label) -> EngineResult<()> {
        label.validate()?;
        self.insert(id, label)
    }

    pub fn remove_label(&mut self, id: EntityId) {
        self.remove::<Label>(id);
    }

    pub fn label(&self, id: EntityId) -> Option<&Label> {
        self.get::<Label>(id)
    }

    /// Text that rises from `at` and fades over about a second: damage
    /// numbers, "+10", "Locked".
    pub fn float_text(&mut self, at: impl Into<Vec3>, text: impl Into<String>, color: Color) {
        let at = at.into();
        if !at.is_finite() {
            return;
        }
        if self.float_texts.len() >= MAX_FLOAT_TEXTS {
            self.float_texts.remove(0);
        }
        self.float_texts.push(FloatText {
            at,
            text: text.into(),
            color,
            age: 0.0,
        });
    }

    /// Floating texts still rising.
    pub fn float_text_count(&self) -> usize {
        self.float_texts.len()
    }

    /// Labels drawn on the last frame (in view, near enough, not hidden).
    pub fn labels_on_screen(&self) -> usize {
        self.labels_on_screen
    }

    /// Where the world point `at` shows on a `width` x `height` view, in
    /// the same units (pixels from the top left), or `None` when it is
    /// behind the camera.
    pub fn screen_point(&self, at: impl Into<Vec3>, width: f32, height: f32) -> Option<Vec2> {
        let (w, h) = (width.max(1.0), height.max(1.0));
        project_point(
            self.camera.view_projection(w / h),
            self.drawn_at(at.into()),
            w,
            h,
        )
    }

    pub(crate) fn age_float_texts(&mut self, dt: f32) {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        for f in &mut self.float_texts {
            f.age += dt;
        }
        self.float_texts.retain(|f| f.age < FLOAT_LIFE);
    }

    /// Draw labels and floating text over the scene (after the game's
    /// update, so they use this frame's camera).
    pub(crate) fn draw_labels(&mut self, ctx: &egui::Context, dt: f32) {
        self.age_float_texts(dt);
        // A window that takes the screen takes the names too.
        if crate::ui_skin::input::with(ctx, |r| r.page_open())
            || self.float_texts.is_empty() && self.query::<Label>().next().is_none()
        {
            self.labels_on_screen = 0;
            return;
        }
        let screen = ctx.screen_rect();
        let (w, h) = (screen.width().max(1.0), screen.height().max(1.0));
        let vp = self.camera.view_projection(w / h);
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("engine_labels"),
        ));
        let eye = self.camera.eye();
        let to_screen = |p: Vec2| screen.min + egui::vec2(p.x, p.y);
        let on_screen = |p: Vec2| p.x > -200.0 && p.x < w + 200.0 && p.y > -50.0 && p.y < h + 50.0;
        // The labels in view, nearest first: a nearer name keeps its place
        // and one behind it that would cover it steps up above it.
        let mut items: Vec<LabelItem> = Vec::new();
        for (id, label) in self.query::<Label>() {
            let Some(m) = self.matrix_of(id) else {
                continue;
            };
            let at = m.w_axis.truncate() + Vec3::Y * label.above;
            let dist = at.distance(eye);
            let marked = label.mark.is_some();
            if dist > label.max_distance && !marked {
                continue;
            }
            let Some(p) = project_point(vp, self.drawn_at(at), w, h).filter(|p| on_screen(*p))
            else {
                continue;
            };
            if label.hidden_by_walls {
                let blocked = self
                    .cast_ray(eye, at - eye, dist)
                    .is_some_and(|hit| hit.entity != Some(id) && hit.distance < dist - 0.3);
                if blocked {
                    continue;
                }
            }
            // Fade out over the last quarter of the range (a marked one
            // stays); shrink a little far away.
            let fade = if marked {
                1.0
            } else {
                ((label.max_distance - dist) / (label.max_distance * 0.25)).clamp(0.0, 1.0)
            };
            let shrink = (12.0 / dist.max(1.0)).clamp(0.7, 1.0);
            let size = label.size * shrink * label.look.scale;
            let mark = label.mark.map(|c| (c, label.mark_size * shrink));
            items.push(LabelItem {
                at: p,
                dist,
                text: label.text.clone(),
                size,
                color: label.color,
                fade,
                mark,
                look: label.look,
            });
        }
        items.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        let boxes: Vec<(Vec2, Vec2)> = items
            .iter()
            .map(|i| {
                let reach = i.look.reach() * i.size / 14.0;
                let b = label_box(&i.text, i.size, i.mark.map(|m| m.1));
                (i.at, b + Vec2::splat(2.0 * reach))
            })
            .collect();
        let placed = place_labels(&boxes);
        // A marked name's chevron bobs gently over it.
        let bob = (self.time() * std::f32::consts::TAU * 0.8).sin();
        for (i, p) in items.iter().zip(placed) {
            let reach = i.look.reach() * i.size / 14.0;
            let r = crate::hud::styled_text(
                &painter,
                to_screen(p) - egui::vec2(0.0, reach),
                egui::Align2::CENTER_BOTTOM,
                &i.text,
                i.size,
                i.color,
                i.fade,
                &i.look,
            );
            if let Some((c, w)) = i.mark {
                let top = to_screen(p).y - reach - (i.size * 1.2).max(r.height()) - reach;
                let tip = egui::pos2(to_screen(p).x, top - 3.0 - (1.0 + bob) * w * 0.12);
                crate::hud::chevron(&painter, tip, w, c, i.fade);
            }
        }
        let shown = items.len();
        for f in &self.float_texts {
            let (at, alpha) = f.now();
            if let Some(p) = project_point(vp, self.drawn_at(at), w, h).filter(|p| on_screen(*p)) {
                crate::hud::shadowed_text(
                    &painter,
                    to_screen(p),
                    egui::Align2::CENTER_CENTER,
                    &f.text,
                    22.0,
                    f.color,
                    alpha,
                );
            }
        }
        self.labels_on_screen = shown;
    }
}

/// A label in view.
struct LabelItem {
    /// Screen point (bottom centre).
    at: Vec2,
    dist: f32,
    text: String,
    /// Text size this frame (distance shrink and look scale in it).
    size: f32,
    color: Color,
    fade: f32,
    /// Its chevron's colour and width.
    mark: Option<(Color, f32)>,
    look: crate::labels::NameLook,
}

/// About how big a label is on screen (px): wide and tall, with the room
/// its chevron (`mark` points wide) takes over the text.
pub(crate) fn label_box(text: &str, size: f32, mark: Option<f32>) -> Vec2 {
    let mark_h = mark.map_or(0.0, |w| w * 0.62 + 3.0 + w * 0.24);
    Vec2::new(
        text.chars().count() as f32 * size * 0.55 + 4.0,
        size * 1.2 + mark_h,
    )
}

/// Where labels go so none covers another: `boxes` are (bottom centre,
/// size) nearest first; each keeps its place unless it would overlap one
/// placed before it, then it steps up above that one (at most a few rows,
/// so a crowd's names stack instead of flying off).
pub(crate) fn place_labels(boxes: &[(Vec2, Vec2)]) -> Vec<Vec2> {
    let mut placed: Vec<(Vec2, Vec2)> = Vec::with_capacity(boxes.len());
    for &(at, size) in boxes {
        let mut p = at;
        for _ in 0..6 {
            let hit = placed.iter().find(|(q, s)| {
                (p.x - q.x).abs() * 2.0 < size.x + s.x && p.y > q.y - s.y && p.y - size.y < q.y
            });
            match hit {
                Some((q, s)) => p.y = q.y - s.y,
                None => break,
            }
        }
        placed.push((p, size));
    }
    placed.into_iter().map(|(p, _)| p).collect()
}

#[inline]
fn project_point(vp: Mat4, at: Vec3, w: f32, h: f32) -> Option<Vec2> {
    let clip = vp * at.extend(1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    Some(Vec2::new((ndc.x + 1.0) * 0.5 * w, (1.0 - ndc.y) * 0.5 * h))
}
