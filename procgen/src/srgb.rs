//! Colours as people write them: `#rrggbb`, and the sRGB curve to the linear
//! light that shading wants.
//!
//! Data that holds a colour holds an [`Srgb`], not a `String`: a typo is then
//! an error of the file that names it, and no reader needs a parser or a
//! stand-in colour of its own. Another parser or curve anywhere else stops
//! the build (`engine_seams::HEX`, `engine_seams::SRGB`).

use std::fmt;
use std::str::FromStr;

/// The sRGB transfer curve: a channel as written, 0..1, to linear light.
#[inline]
pub fn to_linear(s: f32) -> f32 {
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// The sRGB transfer curve back: linear light, 0..1, to a channel as written.
#[inline]
pub fn from_linear(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// A written colour, `#rrggbb` in a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, engine_shelf::Keep)]
pub struct Srgb(pub [u8; 3]);

impl Srgb {
    /// The channels as written, 0..1.
    #[inline]
    pub fn unit(self) -> [f32; 3] {
        self.0.map(|c| c as f32 / 255.0)
    }

    /// The channels in linear light, 0..1.
    #[inline]
    pub fn linear(self) -> [f32; 3] {
        self.unit().map(to_linear)
    }
}

/// `#rrggbb` or `#rrggbbaa` as bytes, opaque without an alpha.
pub fn parse_rgba(s: &str) -> Result<[u8; 4], NotAColour> {
    let bad = || NotAColour(s.to_string());
    let digits = s.strip_prefix('#').ok_or_else(bad)?;
    if !matches!(digits.len(), 6 | 8) || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(bad());
    }
    let n = u32::from_str_radix(digits, 16).map_err(|_| bad())?;
    Ok(if digits.len() == 8 {
        n.to_be_bytes()
    } else {
        ((n << 8) | 0xff).to_be_bytes()
    })
}

impl FromStr for Srgb {
    type Err = NotAColour;
    fn from_str(s: &str) -> Result<Self, NotAColour> {
        match parse_rgba(s)? {
            [r, g, b, _] if s.len() == 7 => Ok(Self([r, g, b])),
            _ => Err(NotAColour(s.to_string())),
        }
    }
}

/// Text that is no colour.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotAColour(pub String);

impl fmt::Display for NotAColour {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "colour {:?} is not #rrggbb", self.0)
    }
}

impl std::error::Error for NotAColour {}

impl fmt::Display for Srgb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [r, g, b] = self.0;
        write!(f, "#{r:02x}{g:02x}{b:02x}")
    }
}

impl<'de> serde::Deserialize<'de> for Srgb {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl serde::Serialize for Srgb {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_colour_is_six_digits_after_a_sign_or_an_error() {
        let c: Srgb = "#ff8A3c".parse().unwrap();
        assert_eq!(c, Srgb([255, 138, 60]));
        assert_eq!(c.to_string(), "#ff8a3c");
        for bad in [
            "ff8a3c",
            "#ff8a3",
            "#ff8a3c80",
            "#+f8a3c",
            "#ff8a3ü",
            "",
            "#",
        ] {
            assert!(bad.parse::<Srgb>().is_err(), "{bad}");
        }
        assert_eq!(parse_rgba("#01020304"), Ok([1, 2, 3, 4]));
        assert_eq!(parse_rgba("#010203"), Ok([1, 2, 3, 255]));
    }

    #[test]
    fn every_byte_survives_linear_light() {
        for b in 0..=255u8 {
            let back = from_linear(to_linear(b as f32 / 255.0));
            assert_eq!((back * 255.0).round() as u8, b);
        }
        assert_eq!(Srgb([0, 255, 0]).linear(), [0.0, 1.0, 0.0]);
    }
}
