//! Oil paint for shaders: one function that lays a motif down in strokes,
//! for pictures that come alive in the world (a custom material), for
//! full-screen passages (a [`crate::UiShader`]) and for the whole view
//! ([`crate::world::World::set_painted`]).

/// WGSL to put in front of your own code. You supply the motif,
/// `fn brush_source(p: vec2<f32>) -> vec3<f32>`: linear light at `p`, in any
/// unit of length. `brush(p, width, clock, stir)` gives the paint there:
/// `color`, `lean` (which way its ridges lean, for the light on them) and
/// `id` (a number of its own for the stroke on top, 0 to 1). `width` is a
/// broad stroke's in your unit, finer ones go over it where the motif needs
/// them; `stir` 0 to 1 lets the strokes slide along themselves with `clock`
/// (seconds). A small picture stays crisp however near one comes: only its
/// colours are read from it, the hairs of the brush are worked out.
pub const BRUSH_WGSL: &str = include_str!("brush.wgsl");
