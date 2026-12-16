//! Text in the world: a name over an entity ([`Label`]) and numbers that
//! float up and fade (`World::float_text`), drawn over the scene each frame.

use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use glam::Vec3;

/// Text that hangs over an entity: a name, a price, "Press E". Put it on
/// with `world.set_label(id, Label::new("Shop"))`; it goes away with the
/// entity. It keeps its size on screen and fades out with distance.
#[derive(Clone, Debug, PartialEq)]
pub struct Label {
    pub text: String,
    pub color: Color,
    /// Text size in points at close range.
    pub size: f32,
    /// Metres above the entity's place (its origin), default 2.2.
    pub above: f32,
    /// Hidden past this distance from the camera (m), fading out before.
    pub max_distance: f32,
    /// Hide it when a wall or the ground is between the camera and it
    /// (one physics ray a frame per label). Default off.
    pub hidden_by_walls: bool,
    /// A chevron over the name in this colour: the mark of a selected
    /// target (or anything the player must find in a crowd). A marked
    /// label shows at any distance. `None`: no mark.
    pub mark: Option<Color>,
    /// The chevron's width in points at close range.
    pub mark_size: f32,
    /// How the letters are drawn: size, weight, slant and an edge
    /// round them (a mob's rank). Plain by default.
    pub look: NameLook,
}

/// How a name's letters are drawn: bigger or smaller, bold, slanted, and
/// an edge of another colour round them, so one thing can say a second
/// fact without changing the name's colour (the colour says a mob's level,
/// the look its rank). Used by world [`Label`]s and the skinned target
/// frame ([`crate::ui_skin::Target::name_look`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NameLook {
    /// Times the text size (1 = as set).
    pub scale: f32,
    /// Heavier letters.
    pub bold: bool,
    /// Slanted letters.
    pub italic: bool,
    /// An edge round the letters, outside a thin dark line.
    pub edge: Option<NameEdge>,
}

/// The edge round a name's letters ([`NameLook::edge`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NameEdge {
    pub color: Color,
    /// Its width in points at a 14 point name (it grows with the text).
    pub width: f32,
    /// A soft glow outside it, in points at a 14 point name (0: none).
    pub glow: f32,
}

impl Default for NameLook {
    fn default() -> Self {
        Self::PLAIN
    }
}

impl NameLook {
    /// As the text is set: no change.
    pub const PLAIN: Self = Self {
        scale: 1.0,
        bold: false,
        italic: false,
        edge: None,
    };

    pub fn scale(mut self, times: f32) -> Self {
        self.scale = times;
        self
    }

    pub fn bold(mut self, on: bool) -> Self {
        self.bold = on;
        self
    }

    pub fn italic(mut self, on: bool) -> Self {
        self.italic = on;
        self
    }

    /// An edge in `color`, `width` points wide at a 14 point name.
    pub fn edge(mut self, color: Color, width: f32) -> Self {
        self.edge = Some(NameEdge {
            color,
            width,
            glow: 0.0,
        });
        self
    }

    /// A soft glow outside the edge (needs an edge).
    pub fn glow(mut self, points: f32) -> Self {
        if let Some(e) = &mut self.edge {
            e.glow = points;
        }
        self
    }

    /// Draws like plain text (the old soft-shadow path).
    pub fn is_plain(&self) -> bool {
        self.scale == 1.0 && !self.bold && !self.italic && self.edge.is_none()
    }

    pub fn validate(&self) -> EngineResult<()> {
        let edge_ok = self.edge.is_none_or(|e| {
            e.width.is_finite() && e.width >= 0.0 && e.glow.is_finite() && e.glow >= 0.0
        });
        if self.scale.is_finite() && self.scale > 0.0 && edge_ok {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(format!(
                "name look: scale must be > 0 and edge width and glow finite and >= 0 ({self:?})"
            )))
        }
    }

    /// How far the edge and its glow reach past the letters, in points at
    /// a 14 point name.
    pub(crate) fn reach(&self) -> f32 {
        self.edge.map_or(0.0, |e| EDGE_GAP + e.width + e.glow)
    }
}

/// The dark line between letters and their edge, in points at 14 points.
pub(crate) const EDGE_GAP: f32 = 1.0;

impl Label {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            color: Color::WHITE,
            size: 18.0,
            above: 2.2,
            max_distance: 40.0,
            hidden_by_walls: false,
            mark: None,
            mark_size: 15.0,
            look: NameLook::PLAIN,
        }
    }

    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    pub fn size(mut self, points: f32) -> Self {
        self.size = points;
        self
    }

    pub fn above(mut self, metres: f32) -> Self {
        self.above = metres;
        self
    }

    pub fn max_distance(mut self, metres: f32) -> Self {
        self.max_distance = metres;
        self
    }

    pub fn hidden_by_walls(mut self, on: bool) -> Self {
        self.hidden_by_walls = on;
        self
    }

    /// Put a chevron in `color` over the name (`None` takes it away); a
    /// marked label shows at any distance.
    pub fn mark(mut self, color: Option<Color>) -> Self {
        self.mark = color;
        self
    }

    pub fn mark_size(mut self, points: f32) -> Self {
        self.mark_size = points;
        self
    }

    /// Draw the letters bigger, bold, slanted or edged ([`NameLook`]).
    pub fn look(mut self, look: NameLook) -> Self {
        self.look = look;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        let ok = self.size.is_finite()
            && self.size > 0.0
            && self.above.is_finite()
            && self.max_distance.is_finite()
            && self.max_distance > 0.0
            && self.mark_size.is_finite()
            && self.mark_size > 0.0;
        if ok {
            self.look.validate()
        } else {
            Err(EngineError::InvalidValue(format!(
                "label {:?}: size, max_distance and mark_size must be > 0 and every number \
                 finite (size {}, above {}, max_distance {}, mark_size {})",
                self.text, self.size, self.above, self.max_distance, self.mark_size
            )))
        }
    }
}

/// How long floating text lives (s) and how far it rises (m).
pub(crate) const FLOAT_LIFE: f32 = 1.2;
pub(crate) const FLOAT_RISE: f32 = 1.2;

/// Text that rises from a point and fades: damage numbers, "+10".
#[derive(Clone, Debug)]
pub(crate) struct FloatText {
    pub at: Vec3,
    pub text: String,
    pub color: Color,
    pub age: f32,
}

impl FloatText {
    /// Where it is now and how visible (1 = solid, 0 = gone).
    pub fn now(&self) -> (Vec3, f32) {
        let t = (self.age / FLOAT_LIFE).clamp(0.0, 1.0);
        let rise = FLOAT_RISE * (1.0 - (1.0 - t) * (1.0 - t));
        let alpha = if t < 0.5 { 1.0 } else { 1.0 - (t - 0.5) * 2.0 };
        (self.at + Vec3::Y * rise, alpha)
    }
}
