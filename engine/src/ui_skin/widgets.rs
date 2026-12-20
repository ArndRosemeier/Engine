//! HUD widgets: portraits with crescent gauges, the ability arc, the target
//! astrolabe, a compass, buffs, pips, a bar, round buttons, the log, the
//! tooltip and toasts. Positions and sizes are in design units.

use super::paint::{self, polar, Grad, Xf};
use super::ui::{back_out, ease_out, rgbaf, Hit, SkinUi};
use egui::{pos2, vec2, Align2, Color32, Id, Pos2, Rect, Shape, Stroke, Vec2};
use std::hash::Hash;

/// Where a portrait's name goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LabelSide {
    #[default]
    Below,
    Right,
    Hidden,
}

/// A portrait in a brass ring with crescent gauges for health (left) and
/// power (right).
#[derive(Clone, Debug, Default)]
pub struct Portrait<'a> {
    /// Image file (relative to the skin's folder).
    pub image: Option<&'a str>,
    pub radius: f32,
    /// 0..1.
    pub health: f32,
    /// 0..1 mana, zeal, energy: `None` for no right gauge.
    pub power: Option<f32>,
    pub name: &'a str,
    pub subtitle: &'a str,
    /// A pulsing red ring: this one has the enemy's attention.
    pub threat: bool,
    pub label: LabelSide,
}

/// A small stack of chevrons that shows how fast something refills (health,
/// mana): unlit, they say nothing comes back; each one lights in turn as the
/// rate climbs, with a partly lit one for the part in between, and a glow
/// that runs up the stack faster the quicker it goes. A drain turns the
/// bottom chevron round to point down.
#[derive(Clone, Copy, Debug)]
pub struct RateChevrons<'a> {
    /// Palette colour of the lit chevrons ("health", "power").
    pub color: &'a str,
    /// The rate against normal: 1 lights one chevron, `count` lights all;
    /// below 0 it drains.
    pub level: f32,
    /// How many chevrons stand in the stack.
    pub count: usize,
    /// A golden rim on the lit ones: a boost (sitting) speeds it up.
    pub boosted: bool,
    /// Dimmed: the pool is full, nothing is coming back.
    pub idle: bool,
}

/// A mark on the compass: a cardinal letter, a place, a flame for a camp.
#[derive(Clone, Copy, Debug)]
pub struct CompassMark<'a> {
    /// Degrees, 0 = north, 90 = east.
    pub bearing: f32,
    pub label: &'a str,
    pub icon: CompassIcon,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CompassIcon {
    None,
    /// A flickering flame (a camp, a bind point).
    Flame,
    /// A coloured dot (a quest giver, a friend).
    Dot(Color32),
}

/// The target frame.
#[derive(Clone, Debug, Default)]
pub struct Target<'a> {
    pub name: &'a str,
    /// The name's colour (how dangerous it is); `None` for the skin's.
    pub name_color: Option<Color32>,
    /// How the name's letters are drawn: bigger, bold, slanted or edged
    /// (a mob's rank). Plain by default.
    pub name_look: crate::labels::NameLook,
    pub subtitle: &'a str,
    pub image: Option<&'a str>,
    pub health: f32,
    /// What it casts and how far along (0..1).
    pub cast: Option<(&'a str, f32)>,
    /// Who it is attacking.
    pub target_of_target: Option<&'a str>,
    /// The astrolabe over the frame, its arm pointing this many degrees
    /// from straight up (one angle per target in the list, so tabbing
    /// swings it); `None` draws the frame without it.
    pub astrolabe: Option<f32>,
    /// Where the target is from the one looking at it, in degrees
    /// clockwise from straight ahead (0 ahead, 90 to the right, 180
    /// behind): a small pointer on the portrait's rim shows which way to
    /// turn. `None` (or a dead target) draws none.
    pub toward_deg: Option<f32>,
    pub dead: bool,
}

/// A buff or debuff: a little moon whose phase is the time used up.
#[derive(Clone, Copy, Debug)]
pub struct Buff<'a> {
    pub image: &'a str,
    /// Seconds left; `None` for an aura that lasts.
    pub left: Option<f32>,
    pub total: f32,
    /// Warm (gold) glow for buffs from abilities, cool for the rest.
    pub warm: bool,
    /// Replaces the time under it.
    pub label: Option<&'a str>,
}

/// One socket of the ability arc.
#[derive(Clone, Copy, Debug, Default)]
pub struct AbilitySlot<'a> {
    pub image: Option<&'a str>,
    pub key: &'a str,
    /// Seconds of cooldown left and the full cooldown.
    pub cooldown_left: f32,
    pub cooldown_total: f32,
    /// False greys it (no mana, wrong target).
    pub usable: bool,
    /// Its key is held: the socket presses in.
    pub pressed: bool,
    /// An on/off power that is on now (a song, a stance, a form): the socket
    /// is lit, a warm halo breathing round a warm rim, until it goes off.
    pub active: bool,
}

/// The ability arc: sockets on a wide circle below the screen.
#[derive(Clone, Copy, Debug)]
pub struct Hotbar<'a> {
    /// Centre of the big circle the arc is part of (below the canvas).
    pub center: Pos2,
    pub radius: f32,
    /// Angle of the outermost sockets from straight up (degrees).
    pub spread_deg: f32,
    pub slots: &'a [AbilitySlot<'a>],
    /// The global cooldown left, 0..1.
    pub gcd: f32,
    /// The player's own cast: name and progress 0..1.
    pub cast: Option<(&'a str, f32)>,
}

/// What happened on a row of buffs ([`SkinUi::buffs_hit`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuffsHit {
    pub hovered: Option<usize>,
    /// The hovered buff's centre (for a tooltip beside it).
    pub hovered_at: Pos2,
    /// Clicked (a game ends its own buff on a click).
    pub clicked: Option<usize>,
    /// Right-clicked.
    pub secondary_clicked: Option<usize>,
}

/// What happened on the ability arc.
#[derive(Clone, Copy, Debug, Default)]
pub struct HotbarHit {
    pub clicked: Option<usize>,
    pub hovered: Option<usize>,
    /// The hovered socket's centre (for a tooltip above it).
    pub hovered_at: Pos2,
    /// Right-clicked socket.
    pub secondary_clicked: Option<usize>,
    /// The socket a drag began on (pressed and moved a few points).
    pub drag_started: Option<usize>,
    /// The socket the button was let go over (a drop target).
    pub released: Option<usize>,
}

/// A glyph for a round button.
#[derive(Clone, Copy, Debug)]
pub enum Glyph<'a> {
    Bag,
    Close,
    /// Two crossed swords (attack, auto-attack).
    Swords,
    Image(&'a str),
    Text(&'a str),
}

/// A tooltip: a title and lines, each `(text, style)` where style is a
/// text style of the skin (`tip`, `quiet`) or a palette colour (`good`).
#[derive(Clone, Copy, Debug)]
pub struct Tooltip<'a> {
    pub title: &'a str,
    pub title_color: Option<Color32>,
    pub lines: &'a [(&'a str, &'a str)],
    pub width: f32,
}

/// The dark glowing red of a round toggle that is on.
const EMBER: [f32; 4] = [0.34, 0.1, 0.05, 1.0];

fn black(a: f32) -> [f32; 4] {
    [0.0, 0.0, 0.0, a]
}

impl<'a> SkinUi<'a> {
    /// A portrait at `at` with its gauges, name and idle motion. Returns
    /// what the pointer did (click a party member to target them).
    pub fn portrait(&self, id: impl Hash, at: Pos2, p: &Portrait) -> Hit {
        let id = Id::new(("skin-portrait", Id::new(id)));
        let m = self.skin.motion.clone();
        let k = self.skin.shape.clone();
        let r = p.radius.max(8.0);
        let big = r > 40.0;
        let xf = Xf::translate(at.x, at.y);
        let c = Pos2::ZERO;
        let px = self.px(xf);
        let hit = self.hit_circle(id, xf, c, r + 22.0);
        let hov = self.spring(id.with("hover"), hit.hovered, m.hover);
        let seed = (at.x * 0.013 + at.y * 0.007).fract();
        let box_ = |rr: f32| Rect::from_center_size(c, Vec2::splat(rr * 2.0));

        // Shadow, so the ring reads on a bright sky.
        self.glow(xf, c + vec2(0.0, 3.0), r + 16.0, r + 36.0, black(1.0), 0.45);
        self.fill(
            xf,
            &paint::disc(c, r + 22.0, px),
            "glass_dark",
            box_(r + 22.0),
            1.0,
            seed,
        );

        // Ticks turning slowly; under the pointer they turn a little further.
        let dir = if big { 1.0 } else { -1.0 };
        let period = if big { m.ring_spin } else { m.ring_spin_slow };
        let turn = self.spin(period) * dir + hov * m.hover_turn_deg;
        let n = if big {
            k.portrait_ticks
        } else {
            (k.portrait_ticks * 3 / 4).max(8)
        };
        self.ticks(
            xf.then(Xf::rotate_deg(turn)),
            c,
            r + 20.0,
            n,
            if big { 5.0 } else { 4.0 },
            1.2,
            self.skin.rgba("brass_hi"),
            0.7,
        );

        // Gauges: a crescent on each side.
        let (g0, g1) = (r + 6.5, r + 17.5);
        self.fill(
            xf,
            &paint::band(c, g0, g1, 0.0, 360.0, px),
            "gauge_track",
            box_(g1),
            1.0,
            seed,
        );
        let arc = k.gauge_arc;
        let gauge = |a0: f32, frac: f32, mat: &str, glow: &str| {
            let frac = frac.clamp(0.0, 1.0);
            if frac <= 0.001 {
                return;
            }
            let a1 = a0 + arc * frac * if a0 > 180.0 { 1.0 } else { -1.0 };
            let (lo, hi) = (a0.min(a1), a0.max(a1));
            let bb = box_(g1);
            self.fill_color(
                xf,
                &paint::band(c, r + 4.0, r + 20.0, lo, hi, px),
                self.skin.rgba(glow),
                0.22,
            );
            self.fill(
                xf,
                &paint::band(c, r + 7.5, r + 16.5, lo, hi, px),
                mat,
                bb,
                1.0,
                seed,
            );
            for a in [a0, a1] {
                self.fill(
                    xf,
                    &paint::disc(polar(c, r + 12.0, a), 4.5, px),
                    mat,
                    bb,
                    1.0,
                    seed,
                );
            }
            // A bright bead where the gauge ends.
            self.glow(
                xf,
                polar(c, r + 12.0, a1),
                1.0,
                5.0,
                self.skin.rgba("frost"),
                0.55,
            );
        };
        gauge(200.0, p.health, "health", "health_hi");
        if let Some(pw) = p.power {
            gauge(160.0, pw, "power", "power_hi");
        }
        // Crack lines over the gauges: the light sits under the glass.
        self.fill(
            xf,
            &paint::band(c, g0, g1, 0.0, 360.0, px),
            "gauge_track",
            box_(g1),
            0.6,
            seed + 0.3,
        );
        self.ring_mat(xf, c, r + 19.0, 1.5, "brass", 1.0);
        self.filigree(xf, c, r + 19.0, if big { 8 } else { 6 }, big);

        // A little moon orbiting the ring.
        let orbit = self.spin(if big { m.orbit } else { m.orbit_slow }) * dir + seed * 360.0;
        let mc = polar(c, r + 19.0, orbit);
        let mr = if big { 4.5 } else { 3.0 };
        self.glow(xf, mc, mr * 0.6, mr * 2.6, self.skin.rgba("frost"), 0.35);
        self.fill_color(xf, &paint::disc(mc, mr, px), self.skin.rgba("frost"), 1.0);
        self.ring_line(xf, mc, mr, 1.0, self.skin.rgba("brass"), 1.0);

        // The portrait in its rim.
        self.ring_mat(xf, c, r + 3.0, 4.0, "brass", 1.0);
        self.fill(xf, &paint::disc(c, r + 1.0, px), "iron", box_(r), 1.0, 0.0);
        if let Some(img) = p.image {
            self.disc_image(xf, c, r, img, 1.0);
        }
        // Inner vignette.
        self.fill_grad(
            xf,
            &paint::disc(c, r, px),
            Grad::Radial([0.5, 0.5, 0.5]),
            vec![(0.72, black(0.0)), (1.0, black(0.5))],
            box_(r),
            1.0,
        );
        // Low health: frost creeps over like an eclipse.
        if p.health < k.low_health {
            let ph = ((k.low_health - p.health.max(0.0)) / k.low_health.max(1e-3)
                * k.low_health_max)
                .min(k.low_health_max);
            if let Some(g) = paint::phase(c, r, ph, 0.0, px) {
                self.fill(xf, &g, "frost", box_(r), 0.8, seed);
            }
        }
        self.fill(xf, &paint::disc(c, r, px), "shine", box_(r), 1.0, 0.0);

        if p.threat {
            let pulse = 0.65 + 0.35 * self.wave(m.threat_pulse, 0.0);
            self.glow(
                xf,
                c,
                r + 22.0,
                r + 34.0,
                self.skin.rgba("threat"),
                0.35 * pulse,
            );
            self.ring_line(xf, c, r + 24.0, 3.0, self.skin.rgba("threat"), pulse);
        }

        // A mote now and then drifting up from a big portrait.
        if big {
            self.motes(xf, id.with("motes"), 1.5, |h1, h2| {
                polar(c, r + 20.0 + h2 * 30.0, h1 * 360.0)
            });
        }

        match p.label {
            LabelSide::Below => {
                self.text(
                    xf,
                    pos2(0.0, r + 44.0),
                    Align2::CENTER_BOTTOM,
                    p.name,
                    "name",
                    1.0,
                );
                self.text(
                    xf,
                    pos2(0.0, r + 48.0),
                    Align2::CENTER_TOP,
                    p.subtitle,
                    "small",
                    1.0,
                );
            }
            LabelSide::Right => {
                self.text(
                    xf,
                    pos2(r + 36.0, -4.0),
                    Align2::LEFT_BOTTOM,
                    p.name,
                    "name",
                    1.0,
                );
                self.text(
                    xf,
                    pos2(r + 36.0, 1.0),
                    Align2::LEFT_TOP,
                    p.subtitle,
                    "small",
                    1.0,
                );
            }
            LabelSide::Hidden => {}
        }
        hit
    }

    /// A row of `count` pips (combo points, zeal), `lit` of them glowing.
    pub fn pips(&self, at: Pos2, count: usize, lit: usize) {
        let xf = Xf::translate(at.x, at.y);
        let px = self.px(xf);
        let m = &self.skin.motion;
        for i in 0..count {
            let c = pos2((i as f32 - (count as f32 - 1.0) * 0.5) * 20.0, 0.0);
            self.fill_color(xf, &paint::disc(c, 7.0, px), self.skin.rgba("iron_lo"), 1.0);
            self.ring_line(xf, c, 7.0, 1.5, self.skin.rgba("brass"), 1.0);
            if i < lit {
                let tw = 0.775
                    + 0.225
                        * self.wave(
                            m.twinkle,
                            i as f32 * 0.35 / m.twinkle.max(0.1) * std::f32::consts::TAU,
                        );
                self.glow(xf, c, 3.0, 12.0, self.skin.rgba("zeal"), 0.35 * tw);
                self.fill_color(xf, &paint::disc(c, 5.0, px), self.skin.rgba("zeal"), tw);
                self.glow(
                    xf,
                    c + vec2(-1.5, -1.5),
                    0.5,
                    2.5,
                    [1.0, 1.0, 1.0, 1.0],
                    0.6 * tw,
                );
            }
        }
    }

    /// An armillary compass: a tilted ring with the marks ahead of the
    /// player (`yaw` degrees, 0 = north) sliding along it. It sways gently.
    pub fn compass(&self, at: Pos2, half_width: f32, yaw: f32, marks: &[CompassMark]) {
        let m = &self.skin.motion;
        let sway = m.sway_deg * self.wave(m.sway, 0.0);
        let xf = Xf::translate(at.x, at.y).then(Xf::rotate_deg(sway));
        let w = half_width;
        let tilt = 0.32;
        let pt = |a: f32| pos2(a.to_radians().sin() * w, -a.to_radians().cos() * w * tilt);
        let arc: Vec<Pos2> = (-90..=90).step_by(3).map(|a| pt(a as f32)).collect();
        self.line(xf, &arc, 4.0, black(1.0), 0.25);
        self.line(xf, &arc, 2.0, self.skin.rgba("brass"), 1.0);
        let inner: Vec<Pos2> = (-84..=84)
            .step_by(3)
            .map(|a| pt(a as f32) + vec2(0.0, 3.0))
            .collect();
        self.line(xf, &inner, 1.0, self.skin.rgba("brass_hi"), 0.35);
        let rel = |b: f32| ((b - yaw + 540.0).rem_euclid(360.0)) - 180.0;
        let fade = |a: f32| (1.0 - ((a.abs() - 55.0) / 25.0).clamp(0.0, 1.0)).powf(1.5);
        for d in (0..360).step_by(15) {
            if d % 90 == 0 {
                continue;
            }
            let a = rel(d as f32);
            if a.abs() > 80.0 {
                continue;
            }
            let p = pt(a);
            self.line(
                xf,
                &[p - vec2(0.0, 3.0), p + vec2(0.0, 3.0)],
                1.0,
                self.skin.rgba("brass_hi"),
                0.5 * fade(a),
            );
        }
        for mk in marks {
            let a = rel(mk.bearing);
            if a.abs() > 80.0 {
                continue;
            }
            let p = pt(a);
            let al = fade(a);
            match mk.icon {
                CompassIcon::Flame => self.flame(xf, p, 1.0, al),
                CompassIcon::Dot(col) => {
                    let px = self.px(xf);
                    self.glow(xf, p, 2.0, 9.0, rgbaf(col), 0.5 * al);
                    self.fill_color(xf, &paint::disc(p, 4.0, px), rgbaf(col), al);
                }
                CompassIcon::None => {}
            }
            if !mk.label.is_empty() {
                let style = if mk.label == "N" {
                    "compass_north"
                } else {
                    "compass"
                };
                let below = !matches!(mk.icon, CompassIcon::None);
                let at = if below { p + vec2(0.0, 12.0) } else { p };
                self.text(
                    xf,
                    at,
                    if below {
                        Align2::CENTER_TOP
                    } else {
                        Align2::CENTER_CENTER
                    },
                    mk.label,
                    style,
                    al,
                );
            }
        }
        // The pointer: where the player faces.
        let tri = [pos2(0.0, -26.0), pos2(7.0, -12.0), pos2(-7.0, -12.0)];
        self.polygon(xf, &tri, self.skin.rgba("brass_hi"), 1.0);
    }

    /// A small flame (camps on the compass, the bind point on a map).
    pub(crate) fn flame(&self, xf: Xf, at: Pos2, size: f32, alpha: f32) {
        let m = &self.skin.motion;
        let t = self.loop_t();
        let f = if m.flame_flicker > 0.0 && !self.reduced() {
            1.0 + 0.1 * (t * 9.0).sin() + 0.05 * (t * 23.0).sin()
        } else {
            1.0
        };
        let fx = xf.then(Xf::translate(at.x, at.y));
        let pts: Vec<Pos2> = (0..=28)
            .map(|i| {
                // A teardrop, point up: x = sin t * sin(t/2), y = -cos t.
                let t = i as f32 / 28.0 * std::f32::consts::TAU;
                let r = 7.0 * size;
                pos2(
                    t.sin() * (t * 0.5).sin() * r * 0.8 * (2.0 - f),
                    (-t.cos() * r) * f + 1.0 * size,
                )
            })
            .collect();
        self.glow(
            fx,
            pos2(0.0, 1.0),
            2.0 * size,
            10.0 * size,
            self.skin.rgba("hit"),
            0.35 * alpha,
        );
        self.polygon(fx, &pts, self.skin.rgba("hit"), alpha);
        let core: Vec<Pos2> = pts
            .iter()
            .map(|p| pos2(p.x * 0.45, p.y * 0.5 + 2.5 * size))
            .collect();
        self.polygon(fx, &core, self.skin.rgba("warm"), alpha * 0.9);
    }

    /// A filled convex polygon (anti-aliased by egui).
    pub(crate) fn polygon(&self, xf: Xf, pts: &[Pos2], color: [f32; 4], alpha: f32) {
        let sx = self.to_screen(xf);
        let pts: Vec<Pos2> = pts.iter().map(|p| sx.apply(*p)).collect();
        self.painter.add(Shape::convex_polygon(
            pts,
            paint::to_color32(color, alpha),
            Stroke::NONE,
        ));
    }

    /// The target frame: the target's portrait, name, health and what it
    /// casts, with a pointer on the portrait's rim towards it and, if asked
    /// for, an astrolabe of moon-glass with a swinging arm over it.
    pub fn target(&self, id: impl Hash, at: Pos2, t: &Target) -> Hit {
        let id = Id::new(("skin-target", Id::new(id)));
        let xf = Xf::translate(at.x, at.y);
        let px = self.px(xf);
        // Without the astrolabe the frame takes clicks only where it draws.
        let top = if t.astrolabe.is_some() { -100.0 } else { -20.0 };
        let hit = self
            .hit(
                id,
                xf,
                Rect::from_min_max(pos2(-250.0, top), pos2(240.0, 120.0)),
                |_| true,
            )
            .0;
        if let Some(arm_deg) = t.astrolabe {
            self.astrolabe(id, xf, arm_deg);
        }

        // Portrait.
        let pc = pos2(-196.0, 34.0);
        self.glow(xf, pc + vec2(0.0, 3.0), 34.0, 52.0, black(1.0), 0.45);
        self.fill(
            xf,
            &paint::disc(pc, 38.0, px),
            "iron",
            Rect::from_center_size(pc, Vec2::splat(76.0)),
            1.0,
            0.0,
        );
        if let Some(img) = t.image {
            let g = paint::disc(pc, 34.0, px);
            let bb = Rect::from_center_size(pc, Vec2::splat(68.0));
            let tint = if t.dead {
                Color32::from_gray(110)
            } else {
                Color32::WHITE
            };
            self.image_in(xf, &g, bb, img, tint, if t.dead { 0.6 } else { 1.0 });
        }
        self.fill(
            xf,
            &paint::disc(pc, 34.0, px),
            "shine",
            Rect::from_center_size(pc, Vec2::splat(68.0)),
            0.8,
            0.0,
        );
        self.ring_mat(xf, pc, 36.5, 3.0, "brass", 1.0);
        self.filigree(xf, pc, 36.5, 6, false);
        if let Some(deg) = t.toward_deg.filter(|_| !t.dead) {
            self.toward_pip(xf, pc, 47.0, deg);
        }

        // Name, health, cast.
        let st = self.skin.text_style("target_name");
        self.text_look(
            xf,
            pos2(0.0, 36.0),
            Align2::CENTER_BOTTOM,
            t.name,
            &st,
            t.name_color.map(rgbaf),
            1.0,
            &t.name_look,
        );
        self.text(
            xf,
            pos2(0.0, 40.0),
            Align2::CENTER_TOP,
            t.subtitle,
            "small",
            1.0,
        );
        let bar = Rect::from_min_size(pos2(-150.0, 64.0), vec2(300.0, 14.0));
        self.fill_color(
            xf,
            &paint::round_rect(bar.expand(1.0), paint::corners([8.0; 4]), px),
            self.skin.rgba("brass_lo"),
            1.0,
        );
        self.fill_color(
            xf,
            &paint::round_rect(bar, paint::corners([7.0; 4]), px),
            [0.1, 0.055, 0.04, 1.0],
            1.0,
        );
        let h = t.health.clamp(0.0, 1.0);
        if h > 0.0 {
            let full = bar.shrink(2.0);
            let f = Rect::from_min_size(full.min, vec2(full.width() * h, full.height()));
            self.fill(
                xf,
                &paint::round_rect(f, paint::corners([5.0; 4]), px),
                "health_bar",
                full,
                1.0,
                0.0,
            );
            let shine = Rect::from_min_size(
                f.min + vec2(2.0, 1.0),
                vec2((f.width() - 4.0).max(0.0), 2.5),
            );
            self.fill_color(
                xf,
                &paint::round_rect(shine, paint::corners([1.2; 4]), px),
                [1.0, 1.0, 1.0, 1.0],
                0.22,
            );
        }
        self.text(
            xf,
            pos2(162.0, 71.0),
            Align2::LEFT_CENTER,
            &format!("{:.0}%", h * 100.0),
            "number",
            1.0,
        );
        if let Some((what, prog)) = t.cast {
            let cb = Rect::from_min_size(pos2(-120.0, 86.0), vec2(240.0, 8.0));
            self.fill_color(
                xf,
                &paint::round_rect(cb.expand(1.0), paint::corners([5.0; 4]), px),
                [0.24, 0.35, 0.54, 1.0],
                1.0,
            );
            self.fill_color(
                xf,
                &paint::round_rect(cb, paint::corners([4.0; 4]), px),
                [0.08, 0.1, 0.15, 1.0],
                1.0,
            );
            let f = Rect::from_min_size(
                cb.min + vec2(1.0, 1.0),
                vec2((cb.width() - 2.0) * prog.clamp(0.0, 1.0), 6.0),
            );
            self.fill(
                xf,
                &paint::round_rect(f, paint::corners([3.0; 4]), px),
                "enemy_cast",
                cb,
                1.0,
                0.0,
            );
            self.text(xf, pos2(0.0, 100.0), Align2::CENTER_TOP, what, "small", 1.0);
        }
        if let Some(tot) = t.target_of_target {
            self.text(
                xf,
                pos2(176.0, 30.0),
                Align2::LEFT_CENTER,
                &format!("\u{2192} {tot}"),
                "small",
                1.0,
            );
        }
        hit
    }

    /// The tilted glass half-ring over the target frame, its star chart and
    /// the arm that swings to `arm_deg`, then idles like a pendulum.
    fn astrolabe(&self, id: Id, xf: Xf, arm_deg: f32) {
        let m = self.skin.motion.clone();
        let px = self.px(xf);
        let tilt = 0.42;
        // The glass half-ring, tilted like an astrolabe seen from below.
        let mut g = paint::band(Pos2::ZERO, 210.0, 230.0, -90.0, 90.0, px * 1.8);
        for p in &mut g.pts {
            p.y *= tilt;
        }
        let bb = Rect::from_min_max(pos2(-230.0, -230.0 * tilt), pos2(230.0, 0.0));
        self.fill(xf, &g, "glass_band", bb, 1.0, 0.2);
        if self.skin.shape.star_chart > 0 {
            // A faint night glass under the chart, so its stars read on a bright sky.
            let mut inner = paint::band(Pos2::ZERO, 2.0, 210.0, -90.0, 90.0, px * 1.8);
            for p in &mut inner.pts {
                p.y *= tilt;
            }
            self.fill_color(xf, &inner, self.skin.rgba("night"), 0.3);
            self.star_chart(xf, 208.0, tilt);
        }
        let rim: Vec<Pos2> = (-90..=90)
            .step_by(2)
            .map(|a| {
                let a = (a as f32).to_radians();
                pos2(a.sin() * 230.0, -a.cos() * 230.0 * tilt)
            })
            .collect();
        self.line(xf, &rim, 2.0, self.skin.rgba("brass"), 1.0);
        let rim_in: Vec<Pos2> = rim
            .iter()
            .map(|p| pos2(p.x * 210.0 / 230.0, p.y * 210.0 / 230.0))
            .collect();
        self.line(xf, &rim_in, 1.0, self.skin.rgba("brass_lo"), 0.9);
        for i in 0..=24 {
            let a = (-90.0 + i as f32 * 7.5_f32).to_radians();
            let l = if i % 4 == 0 { 206.0 } else { 214.0 };
            let p0 = pos2(a.sin() * 222.0, -a.cos() * 222.0 * tilt);
            let p1 = pos2(a.sin() * l, -a.cos() * l * tilt);
            self.line(xf, &[p0, p1], 1.0, self.skin.rgba("brass_hi"), 0.6);
        }
        // The arm swings to the target, then idles like a pendulum.
        let swing = self.glide(id.with("arm"), arm_deg, m.target_swing);
        let pend = m.pendulum_deg * self.wave(m.pendulum, 0.0);
        let arm = xf.then(Xf::rotate_deg(swing + pend));
        self.line(
            arm,
            &[pos2(0.0, 0.0), pos2(0.0, -92.0)],
            3.0,
            black(1.0),
            0.3,
        );
        self.line(
            arm,
            &[pos2(0.0, 0.0), pos2(0.0, -92.0)],
            2.0,
            self.skin.rgba("brass_hi"),
            1.0,
        );
        self.glow(
            arm,
            pos2(0.0, -92.0),
            2.0,
            12.0,
            self.skin.rgba("frost"),
            0.3,
        );
        self.fill_color(
            arm,
            &paint::disc(pos2(0.0, -92.0), 5.0, px),
            self.skin.rgba("frost"),
            1.0,
        );
        self.ring_line(
            arm,
            pos2(0.0, -92.0),
            5.0,
            1.0,
            self.skin.rgba("brass"),
            1.0,
        );
        self.fill(
            xf,
            &paint::disc(Pos2::ZERO, 9.0, px),
            "brass",
            Rect::from_center_size(Pos2::ZERO, Vec2::splat(18.0)),
            1.0,
            0.0,
        );
        self.fill(
            xf,
            &paint::disc(Pos2::ZERO, 9.0, px),
            "shine",
            Rect::from_center_size(Pos2::ZERO, Vec2::splat(18.0)),
            1.0,
            0.0,
        );
    }

    /// A small pointer standing out from a portrait's rim at `rim`, `deg`
    /// clockwise from straight up: where the target lies from the viewer.
    fn toward_pip(&self, xf: Xf, c: Pos2, rim: f32, deg: f32) {
        let tip = paint::polar(c, rim + 15.0, deg);
        let base = paint::polar(c, rim, deg);
        let side = paint::polar(Pos2::ZERO, 8.0, deg + 90.0).to_vec2();
        let arrow = [tip, base + side, base - side];
        let shadow = arrow.map(|p| p + vec2(0.8, 1.2));
        self.glow(
            xf,
            paint::polar(c, rim + 6.0, deg),
            4.0,
            18.0,
            self.skin.rgba("warm"),
            0.55,
        );
        self.polygon(xf, &shadow, black(1.0), 0.6);
        self.polygon(xf, &arrow, self.skin.rgba("brass_hi"), 1.0);
        let mut edge = arrow.to_vec();
        edge.push(tip);
        self.line(xf, &edge, 1.6, black(1.0), 0.75);
    }

    /// Buffs in a row from `at`, `spacing` apart: little moons breathing a
    /// soft glow, their phase the time used up. Returns the hovered one.
    pub fn buffs(&self, id: impl Hash, at: Pos2, spacing: f32, buffs: &[Buff]) -> Option<usize> {
        self.buffs_hit(id, at, spacing, buffs).hovered
    }

    /// [`Self::buffs`], also saying which buff was clicked or right-clicked
    /// (to end one's own buff) and where the hovered one is.
    pub fn buffs_hit(&self, id: impl Hash, at: Pos2, spacing: f32, buffs: &[Buff]) -> BuffsHit {
        let id = Id::new(("skin-buffs", Id::new(id)));
        let m = self.skin.motion.clone();
        let mut out = BuffsHit::default();
        for (i, b) in buffs.iter().enumerate() {
            let xf = Xf::translate(at.x + i as f32 * spacing, at.y);
            let px = self.px(xf);
            let c = Pos2::ZERO;
            let breath = 0.5 + 0.5 * self.wave(m.breathe, i as f32 * 2.1);
            let col = self.skin.rgba(if b.warm { "warm" } else { "glass" });
            let r = 33.0 + breath * 6.0;
            self.glow(
                xf,
                c,
                r * 0.5,
                r,
                col,
                (0.45 + 0.5 * breath) * if b.warm { 0.85 } else { 0.7 },
            );
            let hit = self.hit_circle(id.with(i), xf, c, 22.0);
            if hit.hovered {
                out.hovered = Some(i);
                out.hovered_at = pos2(at.x + i as f32 * spacing, at.y);
            }
            if hit.clicked {
                out.clicked = Some(i);
            }
            if hit.secondary_clicked {
                out.secondary_clicked = Some(i);
            }
            self.fill_color(
                xf,
                &paint::disc(c, 22.0, px),
                self.skin.rgba("iron_lo"),
                1.0,
            );
            self.disc_image(xf, c, 16.5, b.image, 1.0);
            if let Some(left) = b.left {
                let used = 1.0 - left / b.total.max(1e-3);
                if let Some(g) = paint::phase(c, 16.5, used, 0.0, px) {
                    self.fill(
                        xf,
                        &g,
                        "frost",
                        Rect::from_center_size(c, Vec2::splat(33.0)),
                        0.85,
                        i as f32 * 0.37,
                    );
                }
            }
            self.fill(
                xf,
                &paint::disc(c, 16.5, px),
                "shine",
                Rect::from_center_size(c, Vec2::splat(33.0)),
                0.8,
                0.0,
            );
            self.ring_line(xf, c, 19.0, 1.0, self.skin.rgba("glass"), 0.35);
            self.ring_mat(xf, c, 22.0, 2.0, "brass", 1.0);
            let label = match (b.label, b.left) {
                (Some(l), _) => l.to_string(),
                (None, None) => "aura".into(),
                (None, Some(s)) if s > 60.0 => format!("{} min", (s / 60.0).ceil()),
                (None, Some(s)) => format!("{} s", s.ceil().max(0.0)),
            };
            self.text(
                xf,
                pos2(0.0, 31.0),
                Align2::CENTER_TOP,
                &label,
                "small",
                1.0,
            );
        }
        out
    }

    /// The ability arc. Cooldowns frost the sockets over like a moon's
    /// phase; when one clears, a glint runs round its rim.
    pub fn hotbar(&self, id: impl Hash, h: &Hotbar) -> HotbarHit {
        let id = Id::new(("skin-hotbar", Id::new(id)));
        let m = self.skin.motion.clone();
        let k = self.skin.shape.clone();
        let xf = Xf::IDENTITY;
        let px = self.px(xf);
        let (cc, rr) = (h.center, h.radius);
        let n = h.slots.len();
        let spread = h.spread_deg;
        let band = spread + 2.6;
        let bb = Rect::from_center_size(
            polar(cc, rr, 0.0),
            vec2(2.0 * rr * band.to_radians().sin() + 100.0, 200.0),
        );

        // Shadow under the band, then the glass.
        self.fill_color(
            xf,
            &paint::band(
                cc + vec2(0.0, 6.0),
                rr - 54.0,
                rr + 54.0,
                -band,
                band,
                px * 6.0,
            ),
            black(1.0),
            0.28,
        );
        self.fill(
            xf,
            &paint::band(cc, rr - 48.0, rr + 48.0, -band, band, px),
            "hotbar",
            bb,
            1.0,
            0.11,
        );
        self.fill(
            xf,
            &paint::band(cc, rr + 15.0, rr + 45.0, -band, band, px),
            "hotbar_rim",
            bb,
            1.0,
            0.0,
        );
        let step = if n > 1 {
            2.0 * spread / (n - 1) as f32
        } else {
            0.0
        };
        if k.hotbar_shards && n > 1 {
            for i in 0..n - 1 {
                let a = -spread + (i as f32 + 0.5) * step;
                let p = polar(cc, rr, a);
                let sx = Xf::translate(p.x, p.y).then(Xf::rotate_deg(a));
                let pts = [
                    pos2(0.0, -30.0),
                    pos2(7.0, -6.0),
                    pos2(2.0, 22.0),
                    pos2(-6.0, 4.0),
                ];
                self.polygon(sx, &pts, self.skin.rgba("glass"), 0.24);
                let mut ring = pts.to_vec();
                ring.push(pts[0]);
                self.line(sx, &ring, 1.2, self.skin.rgba("brass"), 1.0);
            }
        }
        for (r, w) in [(rr + 48.0, 2.5), (rr - 48.0, 2.5)] {
            self.fill(
                xf,
                &paint::band(cc, r - w * 0.5, r + w * 0.5, -band, band, px),
                "brass",
                bb,
                1.0,
                0.0,
            );
        }
        let sockets: Vec<f32> = (0..n).map(|i| -spread + i as f32 * step).collect();
        self.hotbar_filigree(xf, cc, rr, band, &sockets);
        // Dotted engraving.
        let dots = ((2.0 * band).to_radians() * (rr + 40.0) / 9.0) as i32;
        for d in 0..dots {
            let a = -band + 2.0 * band * d as f32 / dots as f32;
            let a1 = a + (2.0 / (rr + 40.0)).to_degrees();
            self.line(
                xf,
                &[polar(cc, rr + 40.0, a), polar(cc, rr + 40.0, a1)],
                1.0,
                self.skin.rgba("brass_lo"),
                1.0,
            );
        }
        if h.gcd > 0.0 {
            self.fill_color(
                xf,
                &paint::band(cc, rr - 41.0, rr - 39.0, -band + 1.0, band - 1.0, px),
                self.skin.rgba("brass_hi"),
                h.gcd.min(1.0),
            );
        }
        // Light motes rising off the glass.
        self.motes(xf, id.with("motes"), m.mote_every, |h1, h2| {
            polar(cc, rr + (h2 * 60.0 - 30.0), (h1 * 2.0 - 1.0) * band * 0.95)
        });

        let mut out = HotbarHit::default();
        for (i, s) in h.slots.iter().enumerate() {
            let a = -spread + i as f32 * step;
            let p = polar(cc, rr, a);
            let sid = id.with(i);
            let base = Xf::translate(p.x, p.y).then(Xf::rotate_deg(a));
            let hit = self.hit_circle(sid, base, Pos2::ZERO, 36.0);
            if hit.hovered {
                out.hovered = Some(i);
                out.hovered_at = p;
            }
            if hit.clicked {
                out.clicked = Some(i);
            }
            if hit.secondary_clicked {
                out.secondary_clicked = Some(i);
            }
            if hit.drag_started {
                out.drag_started = Some(i);
            }
            if hit.released {
                out.released = Some(i);
            }
            let hov = self.spring(sid.with("hover"), hit.hovered, m.hover);
            let press = self.spring(sid.with("press"), hit.pressed || s.pressed, 0.12);
            let sx = base.then(Xf::scale(1.0 - 0.06 * press.clamp(0.0, 1.0)));
            let c = Pos2::ZERO;
            let spx = self.px(sx);
            let b36 = Rect::from_center_size(c, Vec2::splat(72.0));
            let b30 = Rect::from_center_size(c, Vec2::splat(60.0));
            self.glow(sx, c + vec2(0.0, 3.0), 30.0, 44.0, black(1.0), 0.4);
            // On: a warm halo that breathes like a buff (no sweep along the arc).
            let lit = self
                .spring(sid.with("lit"), s.active, m.hover)
                .clamp(0.0, 1.0);
            if lit > 0.01 {
                let breath = 0.5 + 0.5 * self.wave(m.breathe, i as f32 * 1.7);
                self.glow(
                    sx,
                    c,
                    34.0,
                    50.0 + 6.0 * breath,
                    self.skin.rgba("warm"),
                    lit * (0.55 + 0.35 * breath),
                );
            }
            self.fill(sx, &paint::disc(c, 36.0, spx), "iron", b36, 1.0, 0.0);
            let dir = if i % 2 == 1 { 1.0 } else { -1.0 };
            let period = if i % 2 == 1 {
                m.ring_spin
            } else {
                m.ring_spin_slow
            };
            let turn = self.spin(period) * dir + hov * m.hover_turn_deg;
            self.ticks(
                sx.then(Xf::rotate_deg(turn)),
                c,
                36.0,
                k.socket_ticks,
                3.0,
                1.0,
                self.skin.rgba("brass_hi"),
                0.7 + 0.3 * hov.clamp(0.0, 1.0),
            );
            if let Some(img) = s.image {
                let g = paint::disc(c, 30.0, spx);
                let tint = if s.usable {
                    Color32::WHITE
                } else {
                    Color32::from_gray(120)
                };
                self.image_in(sx, &g, b30, img, tint, 1.0);
            }
            // Cooldown frost.
            let cd = if s.cooldown_left > 0.0 && s.cooldown_total > 0.0 {
                (s.cooldown_left / s.cooldown_total).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let frost = if h.gcd > 0.0 && cd == 0.0 {
                h.gcd * k.gcd_frost
            } else {
                cd
            };
            if let Some(g) = paint::phase(c, 30.0, frost, 0.0, spx) {
                self.fill(sx, &g, "frost", b30, 1.0, i as f32 * 0.29);
            }
            // The socket's own fine cracks.
            let crack = [pos2(-30.0, -6.0), pos2(-8.0, -12.0), pos2(4.0, -30.0)];
            let crack2 = [pos2(-8.0, -12.0), pos2(10.0, 8.0), pos2(30.0, 4.0)];
            let crack3 = [pos2(10.0, 8.0), pos2(2.0, 30.0)];
            for cpts in [&crack[..], &crack2[..], &crack3[..]] {
                self.line(sx, cpts, 1.0, self.skin.rgba("frost"), 0.22);
            }
            self.fill(sx, &paint::disc(c, 30.0, spx), "shine", b30, 1.0, 0.0);
            self.ring_mat(sx, c, 31.0, 2.5, "brass", 1.0);
            if lit > 0.01 {
                self.ring_line(sx, c, 33.5, 2.0, self.skin.rgba("warm"), 0.9 * lit);
            }
            if hov > 0.01 {
                self.ring_line(
                    sx,
                    c,
                    32.5,
                    1.0,
                    self.skin.rgba("brass_hi"),
                    0.6 * hov.clamp(0.0, 1.0),
                );
            }
            if s.cooldown_left > 1.5 {
                let txt = if s.cooldown_left > 60.0 {
                    format!("{}m", (s.cooldown_left / 60.0).ceil())
                } else {
                    format!("{}", s.cooldown_left.ceil())
                };
                self.text(
                    sx,
                    pos2(0.0, 0.0),
                    Align2::CENTER_CENTER,
                    &txt,
                    "cooldown",
                    1.0,
                );
            }
            self.text(sx, pos2(0.0, 40.0), Align2::CENTER_TOP, s.key, "key", 1.0);
            // Ready again: a glint runs round the rim.
            let since = self.fell(sid.with("cd"), s.cooldown_left > 0.0);
            if since >= 0.0 && since < m.glint && !self.reduced() {
                let k = since / m.glint;
                let ang = 300.0 * ease_out(k);
                let g = paint::band(c, 31.5, 34.5, ang, ang + 24.0, spx);
                self.fill_color(sx, &g, [1.0, 1.0, 1.0, 1.0], 1.0 - k);
                self.glow(
                    sx,
                    polar(c, 33.0, ang + 12.0),
                    1.0,
                    9.0,
                    self.skin.rgba("frost"),
                    0.7 * (1.0 - k),
                );
            }
        }

        // The player's cast: a bead running along a short arc above.
        if let Some((what, prog)) = h.cast {
            let prog = prog.clamp(0.0, 1.0);
            let r = rr + 72.0;
            let track = paint::band(cc, r - 7.0, r + 7.0, -9.0, 9.0, px);
            self.fill(xf, &track, "track", bb, 1.0, 0.0);
            for a in [-9.0f32, 9.0] {
                self.fill(
                    xf,
                    &paint::disc(polar(cc, r, a), 7.0, px),
                    "track",
                    bb,
                    1.0,
                    0.0,
                );
            }
            let a1 = -9.0 + 18.0 * prog;
            if a1 > -8.95 {
                let cb = Rect::from_min_max(
                    polar(cc, r, -9.0) - vec2(0.0, 10.0),
                    polar(cc, r, 9.0) + vec2(0.0, 10.0),
                );
                self.fill(
                    xf,
                    &paint::band(cc, r - 3.0, r + 3.0, -9.0, a1, px),
                    "cast",
                    cb,
                    1.0,
                    0.0,
                );
                self.fill(
                    xf,
                    &paint::disc(polar(cc, r, -9.0), 3.0, px),
                    "cast",
                    cb,
                    1.0,
                    0.0,
                );
            }
            let bead = polar(cc, r, a1);
            self.glow(xf, bead, 4.0, 18.0, self.skin.rgba("warm"), 0.5);
            self.fill_color(xf, &paint::disc(bead, 9.0, px), self.skin.rgba("moon"), 1.0);
            self.ring_line(xf, bead, 9.0, 2.0, self.skin.rgba("brass"), 1.0);
            self.text(
                xf,
                polar(cc, r + 14.0, 0.0),
                Align2::CENTER_BOTTOM,
                what,
                "name",
                1.0,
            );
        }
        out
    }

    /// Light motes drifting up and fading. `place(h1, h2)` turns two
    /// random numbers into a starting point.
    pub(crate) fn motes(&self, xf: Xf, id: Id, every: f32, place: impl Fn(f32, f32) -> Pos2) {
        let m = &self.skin.motion;
        if self.reduced() || every <= 0.0 || m.mote_life <= 0.0 {
            return;
        }
        let px = self.px(xf);
        let t = self.t;
        let seed = id.value();
        let first = ((t - m.mote_life) / every).floor().max(0.0) as u64;
        let last = (t / every).floor().max(0.0) as u64;
        for n in first..=last {
            let born = n as f32 * every;
            let age = t - born;
            if !(0.0..m.mote_life).contains(&age) {
                continue;
            }
            let h = |k: u64| super::state::hash01(n.wrapping_mul(31).wrapping_add(k), seed);
            let k = age / m.mote_life;
            let start = place(h(1), h(2));
            let drift = (h(3) * 30.0 - 15.0) * k;
            let p = start + vec2(drift, -m.mote_rise * ease_out(k));
            let a = if k < 0.2 {
                k / 0.2 * 0.9
            } else {
                0.9 * (1.0 - (k - 0.2) / 0.8)
            };
            let col = if h(4) < 0.7 {
                self.skin.rgba("frost")
            } else {
                self.skin.rgba("zeal")
            };
            let r = 1.0 + h(5) * 1.8;
            self.glow(xf, p, r * 0.3, r * 3.0, col, a * 0.35);
            self.fill_color(xf, &paint::disc(p, r, px), col, a);
        }
    }

    /// A [`RateChevrons`] stack centred on `at`. The hit covers the stack,
    /// for a tooltip that says why it is so.
    pub fn rate_chevrons(&self, id: impl Hash, at: Pos2, g: &RateChevrons) -> Hit {
        const W: f32 = 9.0; // half width
        const H: f32 = 6.0; // rise of the tip
        const STEP: f32 = 11.0;
        let n = g.count.max(1);
        let xf = Xf::IDENTITY;
        let tall = STEP * (n as f32 - 1.0);
        let base_y = at.y + tall * 0.5;
        let color = self.skin.rgba(g.color);
        let gold = self.skin.rgba("zeal");
        let draining = g.level < 0.0;
        let level = g.level.abs();
        let idle = if g.idle { 0.45 } else { 1.0 };
        // The pulse runs bottom to top; quicker as the rate climbs.
        let period = (1.6 / level.max(0.25)).clamp(0.35, 6.4);
        let run = if self.reduced() {
            -1.0
        } else {
            (self.loop_t() / period).fract() * (n as f32 + 1.0) - 0.5
        };
        for i in 0..n {
            let y = base_y - STEP * i as f32;
            let down = draining && i == 0;
            let tip = if down { H } else { -H };
            let pts = [
                pos2(at.x - W, y - tip * 0.5),
                pos2(at.x, y + tip * 0.5),
                pos2(at.x + W, y - tip * 0.5),
            ];
            // The groove every chevron has, lit or not.
            self.line(xf, &pts, 5.5, self.skin.rgba("iron_lo"), 0.8 * idle);
            self.line(xf, &pts, 3.2, self.skin.rgba("iron_hi"), 0.95 * idle);
            let lit = if draining {
                if down {
                    level.min(1.0)
                } else {
                    0.0
                }
            } else {
                (level - i as f32).clamp(0.0, 1.0)
            };
            if lit <= 0.0 {
                continue;
            }
            let near = (1.0 - (run - i as f32).abs()).max(0.0);
            let pulse = if g.idle { 0.0 } else { near * near };
            let a = (0.35 + 0.65 * lit) * idle;
            self.glow(
                xf,
                pos2(at.x, y),
                1.0,
                11.0 + 4.0 * pulse,
                color,
                (0.18 + 0.4 * pulse) * lit * idle,
            );
            if g.boosted {
                self.line(xf, &pts, 3.4, gold, 0.75 * lit * idle);
            }
            self.line(xf, &pts, 2.0, color, a);
            self.line(
                xf,
                &pts,
                0.8,
                [1.0, 1.0, 1.0, 1.0],
                0.55 * pulse * lit * idle,
            );
        }
        let r = Rect::from_center_size(at, vec2(2.0 * W + 6.0, tall + 2.0 * H + 8.0));
        self.hit_rect(id, r)
    }

    /// A thin bar with notches (experience).
    pub fn notched_bar(&self, rect: Rect, value: f32, notches: u32) {
        let xf = Xf::IDENTITY;
        let px = self.px(xf);
        let r = rect.height() * 0.5;
        self.fill_color(
            xf,
            &paint::round_rect(rect.expand(1.0), paint::corners([r + 1.0; 4]), px),
            self.skin.rgba("brass_dk"),
            1.0,
        );
        self.fill_color(
            xf,
            &paint::round_rect(rect, paint::corners([r; 4]), px),
            [0.08, 0.07, 0.09, 1.0],
            1.0,
        );
        let v = value.clamp(0.0, 1.0);
        if v > 0.0 {
            let f = Rect::from_min_size(
                rect.min + vec2(1.0, 1.0),
                vec2((rect.width() - 2.0) * v, rect.height() - 2.0),
            );
            self.fill(
                xf,
                &paint::round_rect(f, paint::corners([r - 1.0; 4]), px),
                "cast",
                rect,
                1.0,
                0.0,
            );
            self.glow(
                xf,
                pos2(f.max.x, f.center().y),
                0.5,
                6.0,
                self.skin.rgba("brass_hi"),
                0.5,
            );
        }
        for i in 1..notches {
            let x = rect.min.x + rect.width() * i as f32 / notches as f32;
            self.fill_color(
                xf,
                &paint::disc(pos2(x, rect.center().y), 1.5, px),
                self.skin.rgba("brass_lo"),
                1.0,
            );
        }
    }

    /// A round brass button with a glyph and a label under it. Big ones
    /// get a ring of ticks and wiggle now and then to be noticed.
    pub fn round_button(
        &self,
        id: impl Hash,
        at: Pos2,
        radius: f32,
        glyph: Glyph,
        label: &str,
    ) -> Hit {
        self.round_button_in(id, at, radius, glyph, label, None)
    }

    /// A round button that is on or off (auto-attack, a stance): like
    /// [`round_button`](Self::round_button), and while `on` it is lit, a
    /// warm halo that breathes and a bright ring, so the state reads from
    /// across the screen. Clicking does not flip it: the game does, from
    /// the returned [`Hit`].
    pub fn round_toggle(
        &self,
        id: impl Hash,
        at: Pos2,
        radius: f32,
        glyph: Glyph,
        label: &str,
        on: bool,
    ) -> Hit {
        self.round_button_in(id, at, radius, glyph, label, Some(on))
    }

    fn round_button_in(
        &self,
        id: impl Hash,
        at: Pos2,
        radius: f32,
        glyph: Glyph,
        label: &str,
        on: Option<bool>,
    ) -> Hit {
        let id = Id::new(("skin-button", Id::new(id)));
        let m = self.skin.motion.clone();
        let xf = Xf::translate(at.x, at.y);
        let px = self.px(xf);
        let r = radius.max(8.0);
        let c = Pos2::ZERO;
        let hit = self.hit_circle(id, xf, c, r);
        let hov = self.spring(id.with("hover"), hit.hovered, m.hover);
        let press = self.spring(id.with("press"), hit.pressed, 0.12);
        let bx = |rr: f32| Rect::from_center_size(c, Vec2::splat(rr * 2.0));
        self.glow(xf, c + vec2(0.0, 3.0), r * 0.8, r + 14.0, black(1.0), 0.4);
        // A toggle that is on: a warm halo that breathes (like a lit socket).
        let lit = on.map_or(0.0, |on| {
            self.spring(id.with("lit"), on, m.hover).clamp(0.0, 1.0)
        });
        if lit > 0.01 {
            let breath = 0.5 + 0.5 * self.wave(m.breathe, 0.0);
            self.glow(
                xf,
                c,
                r * 0.9,
                r + 16.0 + 6.0 * breath,
                self.skin.rgba("warm"),
                lit * (0.4 + 0.25 * breath),
            );
        }
        if r >= 30.0 {
            self.fill(xf, &paint::disc(c, r, px), "button", bx(r), 1.0, 0.0);
            self.ticks(
                xf.then(Xf::rotate_deg(hov * m.hover_turn_deg * 2.0)),
                c,
                r - 2.0,
                32,
                4.0,
                1.0,
                self.skin.rgba("brass_hi"),
                0.7,
            );
            // Now and then a little wiggle, to be noticed.
            let wig = if m.wiggle_every > 0.0 && !self.reduced() {
                let ph = (self.t / m.wiggle_every).fract();
                let key = [
                    (0.92, 0.0),
                    (0.94, -9.0),
                    (0.96, 7.0),
                    (0.98, -3.0),
                    (1.0, 0.0),
                ];
                let mut a = 0.0;
                for w in key.windows(2) {
                    if ph >= w[0].0 && ph <= w[1].0 {
                        let k = (ph - w[0].0) / (w[1].0 - w[0].0);
                        a = w[0].1 + (w[1].1 - w[0].1) * k;
                    }
                }
                a
            } else {
                0.0
            };
            let inner = xf
                .then(Xf::rotate_deg(wig))
                .then(Xf::scale(1.0 - 0.06 * press.clamp(0.0, 1.0)));
            let ri = r - 12.0;
            self.fill(inner, &paint::disc(c, ri, px), "iron", bx(ri), 1.0, 0.0);
            if lit > 0.01 {
                self.fill_color(inner, &paint::disc(c, ri, px), EMBER, lit * 0.85);
            }
            self.ring_mat(inner, c, ri, 3.0, "brass", 1.0);
            self.glyph(inner, glyph, ri * 0.75);
            self.filigree(xf, c, r, 8, false);
        } else {
            let inner = xf.then(Xf::scale(1.0 - 0.06 * press.clamp(0.0, 1.0)));
            self.fill_color(inner, &paint::disc(c, r, px), [0.08, 0.086, 0.12, 1.0], 1.0);
            if lit > 0.01 {
                self.fill_color(inner, &paint::disc(c, r, px), EMBER, lit * 0.85);
            }
            self.ring_mat(inner, c, r - 1.0, 2.0, "brass", 1.0);
            if hov > 0.01 {
                self.glow(
                    inner,
                    c,
                    r,
                    r + 8.0,
                    self.skin.rgba("brass_hi"),
                    0.3 * hov.clamp(0.0, 1.0),
                );
            }
            self.glyph(inner, glyph, r * 0.62);
        }
        if lit > 0.01 {
            // The bright ring of a toggle that is on.
            let ring: Vec<Pos2> = (0..=48)
                .map(|i| paint::polar(c, r + 1.0, i as f32 * 7.5))
                .collect();
            self.line(xf, &ring, 2.5, self.skin.rgba("warm"), lit);
        }
        if !label.is_empty() {
            self.text(
                xf,
                pos2(0.0, r + 6.0),
                Align2::CENTER_TOP,
                label,
                "key",
                1.0,
            );
        }
        hit
    }

    fn glyph(&self, xf: Xf, glyph: Glyph, s: f32) {
        self.glyph_at(xf, glyph, s, 1.0);
    }

    /// A glyph of size `s` at `xf`'s origin, faded by `alpha`.
    pub(crate) fn glyph_at(&self, xf: Xf, glyph: Glyph, s: f32, alpha: f32) {
        let k = s / 24.0;
        let col = self.skin.rgba("brass_hi");
        match glyph {
            Glyph::Bag => {
                let body = [
                    pos2(-16.0, -6.0),
                    pos2(16.0, -6.0),
                    pos2(12.0, 16.0),
                    pos2(-12.0, 16.0),
                    pos2(-16.0, -6.0),
                ]
                .map(|p| pos2(p.x * k, p.y * k));
                self.line(xf, &body, 2.5 * k, col, alpha);
                let handle: Vec<Pos2> = (0..=16)
                    .map(|i| {
                        let a = std::f32::consts::PI * i as f32 / 16.0;
                        pos2(-a.cos() * 10.0 * k, (-6.0 - a.sin() * 9.0) * k)
                    })
                    .collect();
                self.line(xf, &handle, 2.5 * k, col, alpha);
            }
            Glyph::Close => {
                let d = 7.0 * k * 1.4;
                self.line(
                    xf,
                    &[pos2(-d, -d), pos2(d, d)],
                    2.0 * k.max(0.8),
                    col,
                    alpha,
                );
                self.line(
                    xf,
                    &[pos2(-d, d), pos2(d, -d)],
                    2.0 * k.max(0.8),
                    col,
                    alpha,
                );
            }
            Glyph::Swords => {
                // Two blades crossed at the centre, hilts at the bottom.
                for side in [-1.0_f32, 1.0] {
                    let p = |x: f32, y: f32| pos2(side * x * k, y * k);
                    let w = 3.4 * k.max(0.6);
                    // Blade: from the guard up to the point.
                    self.line(xf, &[p(-7.0, 7.0), p(12.0, -12.0)], w, col, alpha);
                    // Point.
                    self.line(
                        xf,
                        &[p(10.0, -14.5), p(14.5, -14.5), p(14.5, -10.0)],
                        w * 0.8,
                        col,
                        alpha,
                    );
                    // Guard across the blade.
                    self.line(xf, &[p(-11.0, 3.0), p(-3.0, 11.0)], w, col, alpha);
                    // Grip and pommel.
                    self.line(xf, &[p(-7.0, 7.0), p(-12.5, 12.5)], w * 1.2, col, alpha);
                    self.fill_color(
                        xf,
                        &paint::disc(p(-13.5, 13.5), 2.2 * k, self.px(xf)),
                        col,
                        alpha,
                    );
                }
            }
            Glyph::Image(img) => self.disc_image(xf, Pos2::ZERO, s, img, alpha),
            Glyph::Text(t) => {
                self.text(xf, Pos2::ZERO, Align2::CENTER_CENTER, t, "close", alpha);
            }
        }
    }

    /// A pane of the skin's glass with a brass edge. `radii`: top-left,
    /// top-right, bottom-right, bottom-left.
    pub fn glass_panel(&self, rect: Rect, radii: [f32; 4]) {
        self.panel_in(Xf::IDENTITY, rect, radii, "glass", "brass", 1.0);
    }

    pub(crate) fn panel_in(
        &self,
        xf: Xf,
        rect: Rect,
        radii: [f32; 4],
        material: &str,
        edge: &str,
        alpha: f32,
    ) {
        self.panel_in_with(xf, rect, radii, material, edge, alpha, None);
    }

    /// [`Self::panel_in`]; with a `pane`, the glass (and its shadow) is laid
    /// round it in four pieces that meet without a seam, and a brass rim
    /// goes round the clear pane.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn panel_in_with(
        &self,
        xf: Xf,
        rect: Rect,
        radii: [f32; 4],
        material: &str,
        edge: &str,
        alpha: f32,
        pane: Option<Rect>,
    ) {
        let px = self.px(xf);
        let pieces = match pane {
            Some(p) => around(rect, p, radii),
            None => vec![(rect, radii)],
        };
        // A soft shadow below (none under a pane: the view stays bright).
        if pane.is_none() {
            for i in 1..=5 {
                let e = i as f32 * 5.0;
                let g = paint::round_rect(
                    rect.expand(e).translate(vec2(0.0, e * 0.8)),
                    paint::corners(radii.map(|r| r + e)),
                    px,
                );
                self.fill_color(xf, &g, black(1.0), 0.07 * alpha);
            }
        }
        // Pieces round a pane meet edge to edge: no soft edge there, or the
        // seam would show (the brass lines cover the outer edges).
        let soft = if pane.is_some() { px * 0.02 } else { px };
        for (part, r) in pieces {
            let g = paint::round_rect(part, paint::corners(r), soft);
            self.fill(xf, &g, material, rect, alpha, (rect.min.x * 0.017).fract());
        }
        if let Some(p) = pane {
            let rim = rr_outline(p.expand(1.0), [3.0; 4]);
            self.line(xf, &rim, 2.0, self.skin.rgba(edge), alpha);
        }
        let outline = rr_outline(rect, radii);
        self.line(xf, &outline, 1.0, self.skin.rgba(edge), alpha);
        let inner = rr_outline(rect.shrink(1.5), radii.map(|r| (r - 1.5).max(0.0)));
        self.line(xf, &inner, 1.0, self.skin.rgba("glass"), 0.12 * alpha);
    }

    /// The message log: a glass pane with the newest lines at the bottom.
    /// Each line is `(text, colour)` with a palette colour name.
    pub fn log(&self, rect: Rect, lines: &[(&str, &str)]) {
        let xf = Xf::IDENTITY;
        self.panel_in(xf, rect, [4.0, 16.0, 4.0, 4.0], "glass", "brass_lo", 1.0);
        let st = self.skin.text_style("log");
        let inner = rect.shrink2(vec2(12.0, 10.0));
        let mut y = inner.max.y;
        for (text, color) in lines.iter().rev() {
            let mut s = st.clone();
            s.color = self.skin.rgba(color);
            let galley = self.painter.layout(
                text.to_string(),
                self.font(&s, xf),
                Color32::WHITE,
                inner.width() * self.stage.s,
            );
            let hh = galley.size().y / self.stage.s;
            if y - hh < inner.min.y {
                break;
            }
            y -= hh;
            self.wrapped(
                xf,
                pos2(inner.min.x, y),
                inner.width(),
                text,
                &s,
                |_| 1.0,
                1.35,
            );
        }
    }

    /// A tooltip whose top-left corner is near `at`, kept on the canvas. It
    /// unfolds like a leaf when it appears.
    pub fn tooltip(&self, id: impl Hash, at: Pos2, tip: &Tooltip) {
        let id = Id::new(("skin-tip", Id::new(id)));
        let age = self.shown_for(id);
        let k = self.progress(age, self.skin.motion.tooltip);
        let w = if tip.width > 0.0 { tip.width } else { 260.0 };
        let inner_w = w - 28.0;
        // Measure first.
        let measure = |text: &str, st: &super::skin::TextStyle| {
            let g = self.painter.layout(
                text.to_string(),
                self.font(st, Xf::IDENTITY),
                Color32::WHITE,
                inner_w * self.stage.s,
            );
            g.size().y / self.stage.s
        };
        let title_st = self.skin.text_style("tip_title");
        let mut styles = vec![];
        let mut h = 12.0 + measure(tip.title, &title_st) + 4.0;
        for (text, style) in tip.lines {
            let st = if self.skin.text.contains_key(*style) {
                self.skin.text_style(style)
            } else {
                let mut s = self.skin.text_style("tip");
                s.color = self.skin.rgba(style);
                s
            };
            h += measure(text, &st) + 2.0;
            styles.push(st);
        }
        h += 10.0;
        let x = at.x.clamp(8.0, (self.size.x - w - 8.0).max(8.0));
        let y = at.y.clamp(8.0, (self.size.y - h - 8.0).max(8.0));
        let s = 0.6 + 0.4 * back_out(k);
        let xf = Xf::translate(x, y)
            .then(Xf::rotate_deg(-6.0 * (1.0 - k)))
            .then(Xf::scale(s));
        let alpha = k.min(1.0);
        // Above everything.
        let me = SkinUi {
            root: false,
            skin: self.skin,
            ctx: self.ctx.clone(),
            painter: self.top.clone(),
            top: self.top.clone(),
            stage: self.stage,
            size: self.size,
            t: self.t,
            ppp: self.ppp,
            fonts_ok: self.fonts_ok,
        };
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(w, h));
        me.panel_in(xf, rect, [4.0, 14.0, 4.0, 14.0], "glass", "brass", alpha);
        let mut yy = 10.0;
        yy += me.wrapped_style(
            xf,
            pos2(14.0, yy),
            inner_w,
            tip.title,
            &{
                let mut t = title_st.clone();
                if let Some(c) = tip.title_color {
                    t.color = rgbaf(c);
                }
                t
            },
            alpha,
        ) + 4.0;
        for ((text, _), st) in tip.lines.iter().zip(&styles) {
            yy += me.wrapped_style(xf, pos2(14.0, yy), inner_w, text, st, alpha) + 2.0;
        }
    }

    fn wrapped_style(
        &self,
        xf: Xf,
        at: Pos2,
        width: f32,
        text: &str,
        st: &super::skin::TextStyle,
        alpha: f32,
    ) -> f32 {
        self.wrapped(xf, at, width, text, st, |_| alpha, 1.25)
    }

    /// This UI drawing above everything else of the skin this frame (the
    /// tooltips' layer): a notice or a confirmation stays on top, whatever
    /// the game draws after it.
    pub fn above(&self) -> SkinUi<'a> {
        SkinUi {
            root: false,
            skin: self.skin,
            ctx: self.ctx.clone(),
            painter: self.top.clone(),
            top: self.top.clone(),
            stage: self.stage,
            size: self.size,
            t: self.t,
            ppp: self.ppp,
            fonts_ok: self.fonts_ok,
        }
    }

    /// A notice in a glass pane centred on `at`: a title and a line under
    /// it ("Screenshot saved", the file). `age` is seconds since it was
    /// raised; it fades in, holds, and fades out by `life` seconds. Draw it
    /// on [`Self::above`] to keep it over the rest of the UI.
    pub fn notice(&self, at: Pos2, title: &str, detail: &str, age: f32, life: f32) {
        if !(0.0..life).contains(&age) {
            return;
        }
        let a = (age / 0.2).min(1.0) * ((life - age) / 0.4).min(1.0);
        let w = self
            .text_width(title, "tip_title")
            .max(self.text_width(detail, "small"))
            + 48.0;
        let h = if detail.is_empty() { 46.0 } else { 66.0 };
        let rise = if self.reduced() {
            0.0
        } else {
            (1.0 - (age / 0.25).min(1.0)) * 8.0
        };
        let rect = Rect::from_center_size(at + vec2(0.0, rise), vec2(w, h));
        self.panel_in(Xf::IDENTITY, rect, [10.0; 4], "glass", "brass", a);
        let title_at = if detail.is_empty() {
            rect.center()
        } else {
            pos2(rect.center().x, rect.min.y + 22.0)
        };
        let xf = Xf::IDENTITY;
        self.text(xf, title_at, Align2::CENTER_CENTER, title, "tip_title", a);
        if !detail.is_empty() {
            let at = pos2(rect.center().x, rect.max.y - 20.0);
            self.text(xf, at, Align2::CENTER_CENTER, detail, "small", a);
        }
    }

    /// A short message in the middle of the screen; `age` is seconds since
    /// it was raised. It fades in and out over the skin's toast time.
    pub fn toast(&self, at: Pos2, text: &str, age: f32) {
        let life = self.skin.motion.toast;
        if !(0.0..life).contains(&age) {
            return;
        }
        let a = (age / 0.25).min(1.0) * ((life - age) / 0.25).min(1.0);
        let rise = if self.reduced() {
            0.0
        } else {
            (1.0 - (age / 0.3).min(1.0)) * 6.0
        };
        self.text(
            Xf::IDENTITY,
            at + vec2(0.0, rise),
            Align2::CENTER_CENTER,
            text,
            "toast",
            a,
        );
    }
}

/// The outline of a rounded rectangle, closed.
/// `rect` without `hole`, as up to four pieces with their corner radii (the
/// outer corners keep `radii`: top-left, top-right, bottom-right,
/// bottom-left). The pieces share their edges exactly.
pub(crate) fn around(rect: Rect, hole: Rect, radii: [f32; 4]) -> Vec<(Rect, [f32; 4])> {
    let h = hole.intersect(rect);
    if h.width() <= 0.0 || h.height() <= 0.0 {
        return vec![(rect, radii)];
    }
    let [tl, tr, br, bl] = radii;
    let pieces = [
        (
            Rect::from_min_max(rect.min, pos2(rect.max.x, h.min.y)),
            [tl, tr, 0.0, 0.0],
        ),
        (
            Rect::from_min_max(pos2(rect.min.x, h.max.y), rect.max),
            [0.0, 0.0, br, bl],
        ),
        (
            Rect::from_min_max(pos2(rect.min.x, h.min.y), pos2(h.min.x, h.max.y)),
            [0.0; 4],
        ),
        (
            Rect::from_min_max(pos2(h.max.x, h.min.y), pos2(rect.max.x, h.max.y)),
            [0.0; 4],
        ),
    ];
    pieces
        .into_iter()
        .filter(|(r, _)| r.width() > 0.0 && r.height() > 0.0)
        .collect()
}

pub(crate) fn rr_outline(rect: Rect, radii: [f32; 4]) -> Vec<Pos2> {
    let half = rect.width().min(rect.height()) * 0.5;
    let r = radii.map(|v| v.clamp(0.0, half));
    let centers = [
        pos2(rect.min.x + r[0], rect.min.y + r[0]),
        pos2(rect.max.x - r[1], rect.min.y + r[1]),
        pos2(rect.max.x - r[2], rect.max.y - r[2]),
        pos2(rect.min.x + r[3], rect.max.y - r[3]),
    ];
    // Start angles (degrees, 0 up, clockwise) of each corner's quarter.
    let starts = [270.0, 0.0, 90.0, 180.0];
    let mut pts = vec![];
    for i in 0..4 {
        let steps = if r[i] > 0.0 { 8 } else { 1 };
        for s in 0..=steps {
            let a = starts[i] + 90.0 * s as f32 / steps as f32;
            pts.push(polar(centers[i], r[i], a));
        }
    }
    pts.push(pts[0]);
    pts
}

#[cfg(test)]
mod pane_tests {
    use super::around;
    use egui::{pos2, Rect};

    #[test]
    #[ignore = "full"]
    fn a_pane_leaves_four_pieces_that_cover_the_rest_exactly() {
        let rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(100.0, 80.0));
        let hole = Rect::from_min_max(pos2(40.0, 10.0), pos2(90.0, 70.0));
        let parts = around(rect, hole, [12.0; 4]);
        assert_eq!(parts.len(), 4);
        let area: f32 = parts.iter().map(|(r, _)| r.area()).sum();
        assert!((area - (rect.area() - hole.area())).abs() < 1e-3);
        for (r, _) in &parts {
            assert!(r.intersect(hole).area() <= 0.0, "{r:?} covers the pane");
        }
        assert_eq!(
            parts[0].1,
            [12.0, 12.0, 0.0, 0.0],
            "the top keeps its corners"
        );
        let outside = Rect::from_min_max(pos2(200.0, 0.0), pos2(210.0, 5.0));
        assert_eq!(around(rect, outside, [3.0; 4]), vec![(rect, [3.0; 4])]);
    }
}
