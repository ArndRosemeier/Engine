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
    #[keep(anew)]
    asked: std::cell::Cell<u32>,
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
        asked: Default::default(),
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
    let asked = thing();
    asked.asked.set(3);
    shelf
        .fetch("asked", Print::default(), || Ok::<_, ()>(asked))
        .unwrap();
    let back = shelf.fetch("asked", Print::default(), || Err(()));
    assert_eq!(back, Ok(thing()), "what a run fills is empty in the next");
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
    assert_eq!(files(&dir.0).unwrap().len(), 1, "the old one gave way");
    let next = dir.shelf(b"3", 1 << 20);
    assert_eq!(files(&dir.0).unwrap(), [], "what nobody can use is gone");
    fetch(&next, "t", b"x");
    dir.shelf(b"3", 1 << 20);
    assert_eq!(files(&dir.0).unwrap().len(), 1, "and what one can stays");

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
    *other.last_mut().unwrap() ^= 1;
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
    // (This run used both that are left.)
    let now = || std::time::UNIX_EPOCH.elapsed().unwrap().as_secs() + 9;
    set("a", now());
    set("c", now());
    fetch(&shelf, "d", b"x");
    assert!(!shelf.path("d").exists(), "nothing in use goes for it");
    fetch(&shelf.with_room(one * 7 / 2), "d", b"x");
    assert!(shelf.path("d").exists());
    let tiny = dir.shelf(b"1", 10);
    assert!(fetch(&tiny, "e", b"x").1);
    assert!(
        !tiny.path("e").exists(),
        "too large to keep, but there for this run"
    );
}

#[test]
fn long_lists_are_packed_and_come_back_bit_for_bit() {
    let dir = Folder::new("packed");
    let shelf = dir.shelf(b"1", 1 << 24);
    let wave = |i: usize| (i as f32 * 0.001).sin();
    let points: Vec<glam::Vec3> = (0..20_001).map(|i| glam::Vec3::splat(wave(i))).collect();
    let bytes: Vec<u8> = (0..4099).map(|i| (i / 100) as u8).collect();
    let wild: Vec<u64> = (0..999u64)
        .map(|i| content_hash(&i.to_le_bytes()))
        .collect();
    let all = (points, bytes, wild, vec![[1.5f32; 3]; 400]);
    let read = || {
        shelf.fetch("t", Print::default(), || {
            Err::<(Vec<glam::Vec3>, _, _, _), _>(())
        })
    };
    shelf
        .fetch("t", Print::default(), || Ok::<_, ()>(all.clone()))
        .unwrap();
    assert!(read() == Ok(all));
    let len = std::fs::metadata(shelf.path("t")).unwrap().len();
    assert!(len < 150_000, "{len} bytes of 250 000");
}

#[test]
fn a_list_that_comes_again_is_written_once() {
    let dir = Folder::new("again");
    let shelf = dir.shelf(b"1", 1 << 24);
    let wild = |from: u64| -> Vec<u64> {
        let number = |i: u64| content_hash(&i.to_le_bytes());
        (from..from + 5_000).map(number).collect()
    };
    let smooth: Vec<f32> = (0..5_000).map(|i| i as f32).collect();
    // (Not shared: made twice, as two models with one picture are.)
    let all = vec![
        (wild(0), smooth.clone()),
        (wild(9_000), smooth.clone()),
        (wild(0), smooth),
    ];
    shelf.put("t", Print::default(), &all);
    let len = std::fs::metadata(shelf.path("t")).unwrap().len();
    assert!(len < 2 * 40_000 + 20_000, "{len} bytes for two wild lists");
    assert!(shelf.find("t", Print::default()) == Some(all));
}

#[test]
fn pieces_with_the_same_long_list_keep_it_once() {
    let dir = Folder::new("shared");
    let shelf = dir.shelf(b"1", 1 << 24);
    let number = |i: u64| content_hash(&i.to_le_bytes());
    let wild: Vec<u64> = (0..10_000).map(number).collect();
    // (The last is long, and the piece itself holds next to nothing of it.)
    let piece = |name: &str| (name.to_string(), wild.clone(), vec![1.5f32; 300_000]);
    let find = |name: &str| shelf.find(name, Print::default());
    for name in ["a", "b", "c"] {
        shelf.put(name, Print::default(), &piece(name));
    }
    for name in ["a", "b", "c"] {
        assert!(find(name) == Some(piece(name)));
    }
    let held: u64 = files(&dir.0).unwrap().iter().map(|f| f.1).sum();
    assert!(held < 90_000, "{held} bytes for one wild list of 80 000");

    // A list that is damaged or gone is made anew, and only once.
    let lists = || {
        files(&dir.0)
            .unwrap()
            .into_iter()
            .filter(|f| f.2.extension().unwrap() == LIST)
    };
    let damage: [fn(&Path); 2] = [
        |list| std::fs::write(list, [0; 99]).unwrap(),
        |list| std::fs::remove_file(list).unwrap(),
    ];
    for damage in damage {
        lists().for_each(|(_, _, list)| damage(&list));
        assert!(find("a").is_none());
        shelf.put("a", Print::default(), &piece("a"));
        assert!(find("a") == Some(piece("a")) && find("b") == Some(piece("b")));
    }
}

// Room for one more is made from what is unused, never from a list the new
// piece reads too: it would lie there without it.
#[test]
fn a_shared_list_stays_for_the_piece_that_comes() {
    let dir = Folder::new("stays");
    let number = |i: u64| content_hash(&i.to_le_bytes());
    let wild = |from: u64| -> Vec<u64> { (from..from + 10_000).map(number).collect() };
    let shelf = dir.shelf(b"1", 1 << 24);
    shelf.put("old", Print::default(), &(wild(0), 1u32));
    shelf.put("other", Print::default(), &(wild(20_000), 2u32));
    for (_, _, path) in files(&dir.0).unwrap() {
        let file = std::fs::File::options().append(true).open(path).unwrap();
        file.set_modified(std::time::UNIX_EPOCH).unwrap();
    }
    let new = (wild(0), wild(40_000));
    let shelf = dir.shelf(b"1", 170_000);
    shelf.put("new", Print::default(), &new);
    assert!(shelf.find("new", Print::default()) == Some(new));
    let held: u64 = files(&dir.0).unwrap().iter().map(|f| f.1).sum();
    assert!(held <= 170_000, "{held}");
}

#[test]
fn a_piece_of_many_blocks_is_read_whole() {
    let dir = Folder::new("blocks");
    let shelf = dir.shelf(b"1", 1 << 26);
    let all: Vec<u64> = (0..40_000u64).map(|i| i * i % 977).collect();
    assert_eq!(shelf.find::<Vec<u64>>("t", Print::default()), None);
    shelf.put("t", Print::default(), &all);
    assert!(shelf.find("t", Print::default()) == Some(all.clone()));
    assert!(copy(&all).unwrap() == all);
}

// A function of another build that is called from a piece brings the game down.
// Over budget: 10 to 30 ms; it reads and hashes the whole test program (20 MB).
#[test]
fn a_function_is_kept_for_the_very_program_only() {
    fn twice(x: f32) -> f32 {
        x * 2.0
    }
    let dir = Folder::new("function");
    let read = |shelf: &Shelf| shelf.fetch("f", Print::default(), || Err::<fn(f32) -> f32, _>(()));
    let make = |shelf: &Shelf| {
        let make = || Ok::<_, ()>(twice as fn(f32) -> f32);
        shelf.fetch("f", Print::default(), make).unwrap()
    };
    let own = Shelf::open(&dir.0, Print::default().and_program().unwrap(), 1 << 20).unwrap();
    make(&own);
    assert_eq!(read(&own).unwrap()(4.0), 8.0);
    let any = dir.shelf(b"1", 1 << 20);
    make(&any);
    assert!(read(&any).is_err(), "it was not kept");
}
