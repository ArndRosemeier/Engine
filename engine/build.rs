use engine_seams::{guard, guard_shaders, Seam, MATHS, NAME_HASH, SWITCH, THREAD};

/// The generated land in WGSL: the ground, its shadow and its grass must read
/// the same one, or they part from each other.
const LAND: Seam = Seam {
    what: "the land's noise and its lakes in WGSL",
    instead: "render::land_wgsl (hash21, value_noise, fbm2, land_lake, land_field)",
    code: &["1597334677u", "0xC0FFEEu"],
    home: &["render/land_wgsl.rs"],
};

/// Slopes and pixel sizes on the screen come from the place seen from the eye.
/// Far from the world's middle the place itself is too coarse a number.
const SEEN: Seam = Seam {
    what: "differences between pixels of a place in the world",
    instead: "seen_p, the place seen from the eye (render/pipeline.rs, VsOut)",
    code: &[
        "dpdx(world_p",
        "dpdx(in.world_p",
        "fwidth(world_p",
        "fwidth(in.world_p",
    ],
    home: &[],
};

/// How the haze thickens with distance and height. Particles had a copy of
/// their own that knew nothing of the atmosphere: far smoke hung in the sky.
const HAZE: Seam = Seam {
    what: "the haze between the eye and a place in WGSL",
    instead: "haze (surfaces) or through_air and haze_share (smoke, fog, glow), render/pipeline.rs",
    code: &["u.haze_base_y"],
    home: &["render/pipeline.rs"],
};

/// A loop in a shader counts in whole numbers. One that ends when a number
/// with a fraction is used up never ends where that is no number (0 / 0): some
/// drivers turn the question round, and the card hangs until it is reset.
const ENDLESS: Seam = Seam {
    what: "a loop in a shader that counts in numbers with a fraction",
    instead: "an i32 or u32 counter up to a clamped count (lamp_air_light, render/pipeline.rs)",
    code: &["> 0.0; _ -= _) {", "< _; _ += 1.0) {"],
    home: &[],
};

/// What `std` has that stops a program on a web page. (`cargo check` cannot
/// tell: it compiles there, and stops when it is reached.)
const PLATFORM: Seam = Seam {
    what: "a clock or a thread straight from std",
    instead: "crate::platform::{time, thread}: the same names, and they work on a page too",
    code: &["std::time", "std::thread"],
    home: &["platform/"],
};

/// Bytes on their way back from the card: when to ask, when to look, and what
/// becomes of a buffer that failed.
const READ_BACK: Seam = Seam {
    what: "reading a buffer back from the card",
    instead: "render::read_back::{ReadBack, now}",
    code: &[".map_async("],
    home: &["render/read_back.rs"],
};

/// A list of things that shine or burn in the world, by id.
const EFFECTS: Seam = Seam {
    what: "a store of effects by id",
    instead: "effects::Effects (implement Effect for what it holds)",
    code: &["retain(|(i, _, _)| *i != id)", "retain(|(i, _)| *i != id)"],
    home: &["effects.rs"],
};

/// How far a sphere grows when its mesh is scaled.
const SCALE: Seam = Seam {
    what: "the largest scale of a transform",
    instead: "place::largest_scale",
    code: &["max(_.z_axis.truncate().length())"],
    home: &["place.rs"],
};

/// Numbers of the water that its shaders share with the CPU.
const WATER: Seam = Seam {
    what: "a number of the water's written into a shader",
    instead: "water::render_data::wgsl_numbers, surface::water_clearance!",
    code: &[
        "const DRY:",
        "const STILL:",
        "const DRAW_DEPTH:",
        "const FOAM_SECONDS:",
        "const DRYING_SECONDS:",
        "const SAND_BIT:",
        "const WATER_CLEARANCE:",
    ],
    home: &[],
};

/// What has one home in the engine: a second copy stops the build.
fn main() {
    let own = [
        // AssetGenerator's `hashString`, number for number (UTF-16).
        NAME_HASH.at(&["settlement/rng.rs"]),
        THREAD.at(&["parallel.rs"]),
        SWITCH.at(&["env.rs"]),
        PLATFORM,
        READ_BACK,
        EFFECTS,
        SCALE,
    ];
    let maths = MATHS.iter().filter(|s| s.what != NAME_HASH.what);
    guard(&maths.chain(&own).copied().collect::<Vec<_>>());
    guard_shaders(&[LAND, SEEN, HAZE, WATER, ENDLESS]);
}
