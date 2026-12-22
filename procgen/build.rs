use engine_seams::*;

/// This crate is where the shared maths lives.
fn main() {
    guard(&[
        EASE.at(&["ease.rs"]),
        TURN.at(&["angle.rs"]),
        FLAT_DISTANCE,
        HEADING.at(&["real.rs"]),
        TURNED.at(&["flat.rs"]),
        SRGB.at(&["srgb.rs"]),
        HEX.at(&["srgb.rs"]),
        NAME_HASH.at(&["rng.rs"]),
        SCRAMBLE.at(&["rng.rs"]),
    ]);
}
