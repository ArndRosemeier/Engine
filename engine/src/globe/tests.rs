use super::tree::{Look, Tree};
use super::*;

const R: f64 = 6_371_000.0;

fn fib(n: usize) -> impl Iterator<Item = DVec3> {
    let turn = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..n).map(move |i| {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let (s, c) = (turn * i as f64).sin_cos();
        let r = (1.0 - y * y).sqrt();
        DVec3::new(r * c, y, r * s)
    })
}

#[test]
fn a_living_globe_has_the_sea_it_was_asked_for_and_high_mountains() {
    for share in [0.3, 0.66] {
        let g = LivingGlobe::new(5).sea_share(share);
        let heights: Vec<f64> = fib(1200).map(|d| g.height(d, 20_000.0)).collect();
        let wet = heights.iter().filter(|h| **h < 0.0).count() as f32 / 1200.0;
        // Frozen sea counts as land.
        assert!(
            (share - 0.14..share + 0.05).contains(&wet),
            "{share}: {wet}"
        );
        let top = fib(1200).map(|d| g.height(d, 50.0)).fold(0.0, f64::max);
        assert!((1800.0..9000.0).contains(&top), "{top}");
    }
}

/// Coming down, the ground gains detail and never jumps.
#[test]
fn finer_ground_is_the_same_ground() {
    let g = LivingGlobe::new(5);
    for d in fib(150) {
        let mut last = g.height(d, 64.0);
        for fine in [32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.0] {
            let h = g.height(d, fine);
            assert!((h - last).abs() < 30.0, "{last} {h} at {fine}");
            last = h;
        }
    }
}

/// From every height the tree draws the ground under the eye once, as fine as
/// it is near, with few enough patches for the card.
#[test]
#[ignore = "full"]
fn the_ground_is_drawn_whole_from_every_height() {
    let globe = Globe::new(LivingGlobe::new(5));
    let mut tree = Tree::new(globe);
    let down = DVec3::new(0.3, 0.4, 0.86).normalize();
    for high in [2.0e7, 4.0e5] {
        let look = Look {
            eye: down * (R + high),
            // Sees to one side.
            sides: [down.cross(DVec3::Y).as_vec3(); 4],
            covered_m: 0.0,
            time: 1.0,
        };
        tree.look(&look, true);
        assert!(!tree.is_behind());
        assert!(
            tree.draws.len() < super::tree::SLOTS,
            "{}",
            tree.draws.len()
        );
        let under: Vec<_> = (tree.draws.iter())
            .filter(|d| d.key == super::cube::PatchKey::holding(down, d.key.level))
            .collect();
        assert_eq!(under.len(), 1, "{high}");
        assert!(under[0].key.size(R) < high.max(3000.0) / 2.5, "{high}");
    }
}

/// What a patch costs, for whoever tunes a generator: `--nocapture` prints it.
#[test]
#[ignore = "full"]
fn a_patch_is_made_in_good_time() {
    let land = LivingGlobe::new(5);
    let down = DVec3::new(0.3, 0.4, 0.86).normalize();
    for level in [2, 8, 14, 18] {
        let key = super::cube::PatchKey::holding(down, level);
        let began = crate::platform::time::Instant::now();
        let patch = super::patch::Patch::build(&land, key);
        let ms = began.elapsed().as_secs_f32() * 1000.0;
        println!(
            "level {level}: {ms:.1} ms, ground {} to {} m",
            patch.low, patch.high
        );
        assert!(ms < 1000.0);
    }
}
