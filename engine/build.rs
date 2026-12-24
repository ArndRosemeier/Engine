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

/// What has one home in the engine: a second copy stops the build.
fn main() {
    let own = [
        // AssetGenerator's `hashString`, number for number (UTF-16).
        NAME_HASH.at(&["settlement/rng.rs"]),
        THREAD.at(&["parallel.rs"]),
        SWITCH.at(&["env.rs"]),
    ];
    let maths = MATHS.iter().filter(|s| s.what != NAME_HASH.what);
    guard(&maths.chain(&own).copied().collect::<Vec<_>>());
    guard_shaders(&[LAND, SEEN]);
}
