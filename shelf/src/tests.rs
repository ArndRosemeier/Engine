use super::*;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Keep)]
enum Kind {
    Plain,
    Tall(f32, String),
    Wide { list: Vec<[f32; 3]>, on: bool },
}

#[derive(Clone, Debug, PartialEq, Keep)]
struct Thing {
    kinds: Vec<Kind>,
    names: std::collections::BTreeMap<String, Option<glam::Vec3>>,
    texels: [Arc<Vec<u8>>; 2],
    word: &'static str,
}

fn thing() -> Thing {
    let texels = Arc::new(vec![7; 100]);
    Thing {
        kinds: vec![
            Kind::Plain,
            Kind::Tall(1.5, "oak".into()),
            Kind::Wide {
                list: vec![[1.0, 2.0, 3.0]; 5],
                on: true,
            },
        ],
        names: [("a".into(), None), ("b".into(), Some(glam::Vec3::Y))].into(),
        texels: [texels.clone(), texels],
        word: "stone",
    }
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("engine-shelf-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn shelf(&self, base: &[u8], room: u64) -> Shelf {
        Shelf::open(&self.0, Print::of(base), room).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

/// What `fetch` gave, and whether it had to be made.
fn fetch(shelf: &Shelf, name: &str, print: &[u8]) -> (Thing, bool) {
    let mut made = false;
    let got = shelf.fetch(name, Print::of(print), || {
        made = true;
        Ok::<_, ()>(thing())
    });
    (got.unwrap(), made)
}

#[test]
fn a_piece_comes_back_the_same_and_shares_what_it_shared() {
    let dir = Folder::new("same");
    let shelf = dir.shelf(b"1", 1 << 20);
    assert_eq!(fetch(&shelf, "a thing", b"x"), (thing(), true));
    let (back, made) = fetch(&shelf, "a thing", b"x");
    assert_eq!((&back, made), (&thing(), false));
    assert!(Arc::ptr_eq(&back.texels[0], &back.texels[1]));
}

#[test]
fn another_program_other_numbers_or_other_files_make_it_anew() {
    let dir = Folder::new("anew");
    fetch(&dir.shelf(b"1", 1 << 20), "t", b"x");
    assert!(
        fetch(&dir.shelf(b"2", 1 << 20), "t", b"x").1,
        "another program"
    );
    assert!(
        fetch(&dir.shelf(b"2", 1 << 20), "t", b"y").1,
        "other numbers"
    );
    assert!(!fetch(&dir.shelf(b"2", 1 << 20), "t", b"y").1);
    assert_eq!(
        std::fs::read_dir(&dir.0).unwrap().count(),
        1,
        "the old one gave way"
    );

    let sources = Folder::new("sources");
    let stamps = || Print::default().and_stamps(&sources.0).unwrap();
    std::fs::create_dir_all(sources.0.join("deep")).unwrap();
    std::fs::write(sources.0.join("deep/a.json"), "one").unwrap();
    let before = stamps();
    assert_eq!(before, stamps());
    std::fs::write(sources.0.join("deep/a.json"), "three").unwrap();
    assert_ne!(before, stamps());
}

#[test]
fn a_damaged_piece_is_made_anew() {
    let dir = Folder::new("damaged");
    let shelf = dir.shelf(b"1", 1 << 20);
    fetch(&shelf, "t", b"x");
    let path = shelf.path("t");
    let whole = std::fs::read(&path).unwrap();
    let mut other = whole.clone();
    other[HEAD + 20] ^= 1;
    for bad in [&whole[..whole.len() - 3], &whole[..10], &other[..]] {
        std::fs::write(&path, bad).unwrap();
        assert_eq!(fetch(&shelf, "t", b"x"), (thing(), true));
        assert_eq!(fetch(&shelf, "t", b"x"), (thing(), false));
    }
}

#[test]
fn the_folder_never_holds_more_than_its_room() {
    let dir = Folder::new("room");
    let one = {
        let shelf = dir.shelf(b"1", 1 << 20);
        fetch(&shelf, "a", b"x");
        std::fs::metadata(shelf.path("a")).unwrap().len()
    };
    let shelf = dir.shelf(b"1", one * 5 / 2);
    let set = |name: &str, s: u64| {
        let file = std::fs::File::options()
            .append(true)
            .open(shelf.path(name))
            .unwrap();
        file.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(s))
            .unwrap();
    };
    fetch(&shelf, "b", b"x");
    set("a", 2);
    set("b", 1);
    fetch(&shelf, "c", b"x");
    let held = ["a", "b", "c"].map(|n| shelf.path(n).exists());
    assert_eq!(held, [true, false, true], "the one unused for longest went");
    let tiny = dir.shelf(b"1", 10);
    assert!(fetch(&tiny, "d", b"x").1);
    assert!(
        !tiny.path("d").exists(),
        "too large to keep, but there for this run"
    );
}
