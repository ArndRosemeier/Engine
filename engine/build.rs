use engine_seams::{guard, MATHS, NAME_HASH, SWITCH, THREAD};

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
}
