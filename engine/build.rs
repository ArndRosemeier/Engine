use engine_seams::{guard, Seam, MATHS, NAME_HASH};

/// What has one home in the engine: a second copy stops the build.
fn main() {
    let own = [
        // AssetGenerator's `hashString`, number for number (UTF-16).
        NAME_HASH.at(&["settlement/rng.rs"]),
        Seam {
            what: "a thread",
            instead: "parallel::{spawn_background, Job, frame_pool}",
            code: &["thread::spawn", "thread::Builder"],
            home: &["parallel.rs"],
        },
        Seam {
            what: "reading a switch",
            instead: "env::{flag, number, text, path}",
            code: &["env::var(", "env::var_os("],
            home: &["env.rs"],
        },
    ];
    let maths = MATHS.iter().filter(|s| s.what != NAME_HASH.what);
    guard(&maths.chain(&own).copied().collect::<Vec<_>>());
}
