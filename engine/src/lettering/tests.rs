use super::*;
use SignFont::*;

#[test]
#[ignore = "full"]
fn the_middle_of_an_o_is_open_on_both_faces() {
    let area = Inscription::new(Roman, 2., 1.);
    let mesh = area.raised("O", 0.08, Color::WHITE).unwrap();
    let (a, b) = mesh.bounds().unwrap();
    assert!(a.x >= -1. && b.x <= 1. && (b.y - a.y - 1.).abs() < 1e-4);
    assert_eq!((a.z, b.z), (0., 0.08));
    let mut caps = [0; 2];
    let mut walls = 0;
    for [a, b, c] in mesh.triangles() {
        let n = (b - a).cross(c - a);
        if a.z == b.z && a.z == c.z {
            let front = a.z > 0.;
            caps[front as usize] += 1;
            assert_eq!(n.z > 0., front);
            let edges = [a.cross(b).z, b.cross(c).z, c.cross(a).z];
            assert!(edges.iter().any(|e| *e < 0.) && edges.iter().any(|e| *e > 0.));
        } else {
            walls += 1;
        }
    }
    assert!(caps[0] > 0 && caps[0] == caps[1] && walls > 0);
}

#[test]
#[ignore = "full"]
fn all_sign_faces_can_also_be_raised_on_a_round_wall() {
    for font in [
        Roman,
        Friendly,
        Calligraphy,
        Organic,
        Runic,
        Blackletter,
        Stencil,
        Noble,
        Block,
        Engraved,
        Modern,
    ] {
        let area = Inscription::new(font, 4., 0.6).curved(5.);
        let mesh = area
            .raised("Gate 8", 0.025, Color::WHITE)
            .unwrap_or_else(|e| panic!("{font:?}: {e}"));
        for p in mesh.triangles().flatten() {
            let radius = (p.x.hypot(p.z - 5.) - 5.).abs();
            assert!(radius < 0.0001 || (radius - 0.025).abs() < 0.0001);
        }
    }
}

#[test]
#[ignore = "full"]
fn a_passage_wraps_without_adding_a_mesh_per_letter() {
    let area = Inscription::new(Calligraphy, 2., 1.).paragraph();
    let text = "Eighteen strokes and a pause. He thinks the whole shift is trapped below.";
    let page = area.painted(text, Color::BLACK, Color::WHITE).unwrap();
    let map = page.albedo().unwrap();
    assert_eq!((map.width, map.height), (512, 256));
    assert_eq!(page.face_count(), 1);
    let rows = map
        .rgba
        .chunks_exact(4 * 512)
        .map(|row| {
            assert_eq!(row[0], 255);
            assert_eq!(row[row.len() - 4], 255);
            row.contains(&0)
        })
        .collect::<Vec<_>>();
    assert!(rows.windows(2).filter(|pair| !pair[0] && pair[1]).count() >= 2);
    assert!(area
        .painted(&text.repeat(100), Color::BLACK, Color::WHITE)
        .is_err());
    assert!(area.curved(0.).panel(Color::WHITE).is_err());
    assert!(area.raised(" ", 0.01, Color::WHITE).is_err());
    assert!(area.raised("hello", f32::NAN, Color::WHITE).is_err());
}
