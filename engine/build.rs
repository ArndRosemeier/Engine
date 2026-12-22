use engine_seams::{guard, guard_shaders, Seam, MATHS, NAME_HASH, SWITCH, THREAD};

/// The generated land in WGSL: the ground, its shadow and its grass must read
/// the same one, or they part from each other.
const LAND: Seam = Seam {
    what: "the land's noise and its lakes in WGSL",
    instead: "render::land_wgsl (hash21, value_noise, fbm2, land_lake, land_field)",
    code: &["1597334677u", "0xC0FFEEu"],
    home: &["render/land_wgsl.rs"],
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
    guard_shaders(&[LAND]);
}
