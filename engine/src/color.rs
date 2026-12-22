use crate::error::{EngineError, EngineResult};
use glam::{Vec3, Vec4};

/// A colour in **linear** RGBA, 0..1 (`a = 1` is fully opaque).
///
/// Linear is what shading maths and the GPU want. Bytes are what people
/// author — a hex code out of a palette is sRGB — so [`Color::rgb`] and
/// [`Color::rgba`] convert on the way in, exactly as an `Rgba8UnormSrgb`
/// texture does when it is sampled. Float constructors take linear values and
/// pass them straight through, which is also what glTF factors are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };

    /// An sRGB byte triple (0..=255) as it would be written in hex, opaque.
    pub fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self::rgba(r, g, b, 255)
    }

    /// An sRGB byte quad (0..=255); alpha is a plain fraction, not a colour.
    pub fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: srgb_to_linear(r),
            g: srgb_to_linear(g),
            b: srgb_to_linear(b),
            a: a as f32 / 255.0,
        }
    }

    /// Linear float RGB in 0..1, opaque. Rejects non-finite values.
    pub fn rgb01(r: f32, g: f32, b: f32) -> EngineResult<Self> {
        Self::rgba01(r, g, b, 1.0)
    }

    /// Linear float RGBA in 0..1. Rejects non-finite values.
    pub fn rgba01(r: f32, g: f32, b: f32, a: f32) -> EngineResult<Self> {
        if !r.is_finite() || !g.is_finite() || !b.is_finite() || !a.is_finite() {
            return Err(EngineError::InvalidColor(
                "color channels must be finite".into(),
            ));
        }
        Ok(Self {
            r: r.clamp(0.0, 1.0),
            g: g.clamp(0.0, 1.0),
            b: b.clamp(0.0, 1.0),
            a: a.clamp(0.0, 1.0),
        })
    }

    /// Like [`rgb01`] but panics on invalid input (internal/tests only).
    pub fn rgb01_unchecked(r: f32, g: f32, b: f32) -> Self {
        Self::rgb01(r, g, b).expect("invalid color")
    }

    pub fn with_alpha(mut self, a: f32) -> Self {
        self.a = a.clamp(0.0, 1.0);
        self
    }

    /// Linear component-wise blend; `t = 0` is `self`, `t = 1` is `other`.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        Self {
            r: mix(self.r, other.r),
            g: mix(self.g, other.g),
            b: mix(self.b, other.b),
            a: mix(self.a, other.a),
        }
    }

    pub fn is_transparent(self) -> bool {
        self.a < 0.999
    }

    pub fn to_vec3(self) -> Vec3 {
        Vec3::new(self.r, self.g, self.b)
    }

    pub fn to_vec4(self) -> Vec4 {
        Vec4::new(self.r, self.g, self.b, self.a)
    }

    /// Back to sRGB bytes `[r, g, b, a]`, as [`Color::rgba`] takes them.
    pub fn to_srgba8(self) -> [u8; 4] {
        [
            linear_to_srgb(self.r),
            linear_to_srgb(self.g),
            linear_to_srgb(self.b),
            (self.a.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }
}

impl From<Color> for Vec3 {
    fn from(c: Color) -> Self {
        c.to_vec3()
    }
}

impl From<Color> for Vec4 {
    fn from(c: Color) -> Self {
        c.to_vec4()
    }
}

/// The sRGB transfer curve, byte in, linear out.
pub(crate) fn srgb_to_linear(c: u8) -> f32 {
    let s = c as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB transfer curve, linear in, byte out: looked up ([`ToSrgb`]),
/// because a map being made smaller asks it three times a texel.
pub(crate) fn linear_to_srgb(c: f32) -> u8 {
    static TABLE: std::sync::OnceLock<Box<ToSrgb>> = std::sync::OnceLock::new();
    TABLE.get_or_init(ToSrgb::new).byte(c)
}

/// [`srgb_curve`] as a table that answers the same for every number.
struct ToSrgb {
    /// The smallest number that comes out as each byte.
    from: [f32; 256],
    /// The byte at the start of each of `STEPS` even steps from 0 to 1.
    start: [u8; ToSrgb::STEPS + 1],
}

impl ToSrgb {
    const STEPS: usize = 4096;

    fn new() -> Box<Self> {
        Box::new(ToSrgb {
            from: std::array::from_fn(|byte| {
                // (Neighbouring positive floats are neighbouring bit patterns.)
                let (mut lo, mut hi) = (0, 1.0f32.to_bits());
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if usize::from(srgb_curve(f32::from_bits(mid))) >= byte {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                f32::from_bits(lo)
            }),
            start: std::array::from_fn(|i| srgb_curve(i as f32 / Self::STEPS as f32)),
        })
    }

    fn byte(&self, c: f32) -> u8 {
        let c = c.clamp(0.0, 1.0);
        let mut byte = self.start[(c * Self::STEPS as f32) as usize];
        while byte < 255 && c >= self.from[usize::from(byte) + 1] {
            byte += 1;
        }
        byte
    }
}

/// The curve itself.
fn srgb_curve(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

/// Shorthand for [`Color::rgb`].
pub fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::rgb(r, g, b)
}

/// Shorthand for [`Color::rgba`].
pub fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color::rgba(r, g, b, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_srgb_table_answers_as_the_curve_does() {
        // Every byte's edge and its neighbours, then all over the range.
        let table = ToSrgb::new();
        let edges = table.from.iter().flat_map(|e| {
            let bits = e.to_bits();
            [bits.saturating_sub(1), bits, bits + 1].map(f32::from_bits)
        });
        let spread = (0..20_000).map(|i| i as f32 / 19_999.0);
        for c in edges.chain(spread).chain([-1.0, 2.0, f32::NAN]) {
            assert_eq!(table.byte(c), srgb_curve(c), "{c}");
        }
    }
}
