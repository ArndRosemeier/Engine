//! A second copy does not compile.
//!
//! Private fields and types keep state behind its one owner, and that is
//! always the first choice. Some copies no type can catch: a hand-written
//! easing curve is only arithmetic on `f32`, a background thread only a call
//! into `std`. For those a crate's `build.rs` lists its [`Seam`]s and calls
//! [`guard`]: code that spells one out anywhere but in its home stops the
//! build with the file, the line and what to use instead.
//!
//! ```no_run
//! use engine_seams::{guard, Seam, MATHS, PROGRAM};
//!
//! // build.rs. MATHS is what every crate on the engine should share, PROGRAM
//! // what a game on it should, and a crate adds its own.
//! guard(&[MATHS, PROGRAM, &[Seam {
//!     what: "the price of a night at the inn",
//!     instead: "inn::price",
//!     code: &["NIGHT_COPPER *"],
//!     home: &["inn.rs"],
//! }]].concat());
//! ```
//!
//! `code` is Rust, compared token by token: spaces, line breaks, `3.` or
//! `3.0_f32`, `0xAB_CD` or `0xabcd` make no difference, comments and strings
//! (WGSL in them too) are not looked at, and `_` stands for any one token.
//!
//! What shaders share is guarded by [`guard_shaders`] the same way: its seams
//! are WGSL, looked for in `.wgsl` files and in raw strings (`r#"…"#`) only.
//!
//! Where a second place is right, say why on the line or in the comment
//! just above it: `// seam-ok: <why>`.

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// One thing with one home.
#[derive(Clone, Copy, Debug)]
pub struct Seam<'a> {
    /// What the code is, as the error names it ("an easing curve").
    pub what: &'a str,
    /// What to use instead, with its path.
    pub instead: &'a str,
    /// How a copy reads in Rust, or in WGSL for [`guard_shaders`]. Any one of them is a copy.
    pub code: &'a [&'a str],
    /// The files it lives in, from `src/` ("rng.rs", "render/gpu_kit.rs"). A
    /// name ending in `/` is a whole folder.
    pub home: &'a [&'a str],
}

impl<'a> Seam<'a> {
    /// The same seam, at home in `home`.
    pub const fn at(self, home: &'a [&'a str]) -> Self {
        Self { home, ..self }
    }
}

/// The smooth S written out.
pub const EASE: Seam = Seam {
    what: "an easing curve",
    instead: "engine::ease::{ease, s_curve, smoothstep}",
    code: &["(3.0 - 2.0 * _)"],
    home: &[],
};

/// The short way round written out.
pub const TURN: Seam = Seam {
    what: "a turn the short way round",
    instead: "engine::angle::{wrap_deg, turn_deg, wrap_rad}",
    code: &[
        "rem_euclid(360.0) - 180.0",
        "rem_euclid(360.0)) - 180.0",
        "rem_euclid(TAU) - PI",
        "+ 540.0) % 360.0",
    ],
    home: &[],
};

/// The distance of two places on the map written out.
pub const FLAT_DISTANCE: Seam = Seam {
    what: "a distance over the ground",
    instead: "engine::flat::dist (takes [x, y, z], [x, z], Vec3 and Vec2)",
    code: &["[0]).hypot(", ".x).hypot("],
    home: &[],
};

/// The place on a line nearest to a point written out.
pub const ON_LINE: Seam = Seam {
    what: "the nearest place on a line",
    instead: "engine::flat::{to_line, along_line}",
    code: &[
        "+ (_ - _) * _) / _).clamp(",
        "+ (_ - _.1) * _) / _).clamp(",
        "+ (_ - _[1]) * _) / _).clamp(",
        "+ (_[1] - _[1]) * _) / _).clamp(",
        "+ (_[2] - _[1]) * _) / _).clamp(",
        "+ (_[2] - _[2]) * _) / _).clamp(",
        "+ (_.z - _.z) * _) / _).clamp(",
    ],
    home: &[],
};

/// The heading along a step over the ground written out.
pub const HEADING: Seam = Seam {
    what: "the heading along a direction",
    instead: "engine::flat::{yaw_of, yaw_to}",
    code: &[
        ".x.atan2(_.z).to_degrees()",
        "[2]).to_degrees()",
        ".z).to_degrees()",
    ],
    home: &[],
};

/// The direction of a heading written out.
pub const TOWARD: Seam = Seam {
    what: "the direction a heading faces",
    instead: "engine::flat::{toward, ahead}, or Turn for a turned thing's points",
    code: &[
        "yaw_deg.to_radians().sin_cos()",
        "yaw.to_radians().sin_cos()",
        "yaw_degrees.to_radians();",
        "yaw_deg.to_radians();",
        "yaw.to_radians();",
    ],
    home: &[],
};

/// Points turned by a heading written out.
pub const TURNED: Seam = Seam {
    what: "turning points by a heading",
    instead: "engine::flat::{Turn, Frame}",
    code: &[
        "* c - _ * s, _ * s + _ * c",
        "* c + _ * s, -_ * s + _ * c",
        "* c + _ * s, _ - _ * s + _ * c",
        "* cos - _ * sin, _ * sin + _ * cos",
        "* cos + _ * sin, -_ * sin + _ * cos",
        "* cos + _ * sin, _ - _ * sin + _ * cos",
        "* c - _[1] * s,",
        "* c + _[1] * s,",
    ],
    home: &[],
};

/// The sRGB transfer curve written out.
pub const SRGB: Seam = Seam {
    what: "the sRGB curve",
    instead: "engine::srgb::{to_linear, from_linear} or Srgb::linear",
    code: &["12.92"],
    home: &[],
};

/// A parser for colours in hex digits.
pub const HEX: Seam = Seam {
    what: "reading #rrggbb",
    instead: "engine::srgb::Srgb in the data's own type (or its parse)",
    code: &["from_str_radix"],
    home: &[],
};

/// A name's hash (FNV-1a) written out.
pub const NAME_HASH: Seam = Seam {
    what: "a name's hash",
    instead: "engine::rng::{name_hash, name_hash32, hash_bytes}",
    code: &["0xcbf2_9ce4_8422_2325", "0x811c_9dc5"],
    home: &[],
};

/// splitmix64's scrambler or an xorshift step written out.
pub const SCRAMBLE: Seam = Seam {
    what: "a random number generator",
    instead: "engine::rng::{SplitMix64, mix64, xorshift64, xorshift32}",
    code: &["0x94D0_49BB_1331_11EB", "<< 13;"],
    home: &[],
};

/// A thread started by hand. It keeps the priority of the frame's own threads,
/// so on a busy machine a build on it can take a core from a frame.
pub const THREAD: Seam = Seam {
    what: "a thread",
    instead: "engine::parallel::{spawn_background, Job}",
    code: &["thread::spawn", "thread::Builder"],
    home: &[],
};

/// A switch from the environment read by hand: each reader then has its own
/// idea of what "0", "off" and an empty value mean, and a typo does nothing.
pub const SWITCH: Seam = Seam {
    what: "reading a switch",
    instead: "engine::env::{flag, number, text, path}",
    code: &["env::var(", "env::var_os("],
    home: &[],
};

/// What a program that runs the engine should share besides [`MATHS`].
pub const PROGRAM: &[Seam] = &[THREAD, SWITCH];

/// The small maths every crate on the engine would otherwise write again.
/// It lives in `engine_procgen`, which draws nothing, so a server or a rules
/// crate can use it too.
pub const MATHS: &[Seam] = &[
    EASE,
    TURN,
    FLAT_DISTANCE,
    ON_LINE,
    HEADING,
    TOWARD,
    TURNED,
    SRGB,
    HEX,
    NAME_HASH,
    SCRAMBLE,
];

/// A copy found outside its home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copy {
    /// The file, from `src/`.
    pub file: PathBuf,
    /// The line, from 1.
    pub line: usize,
    /// What it is and what to use instead.
    pub why: String,
}

impl fmt::Display for Copy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "src/{}:{}: {}", self.file.display(), self.line, self.why)
    }
}

/// For a `build.rs`: stops the build when the crate's `src/` holds a copy of
/// a seam outside its home.
pub fn guard(seams: &[Seam]) {
    report(seams, copies);
}

/// The same for shader code: stops the build when WGSL in the crate's `src`
/// (a `.wgsl` file or a raw string) holds a copy of one of `seams`.
pub fn guard_shaders(seams: &[Seam]) {
    report(seams, shader_copies);
}

fn report(seams: &[Seam], copies: fn(&Path, &[Seam]) -> std::io::Result<Vec<Copy>>) {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src");
    let src = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default()).join("src");
    match copies(&src, seams) {
        Ok(found) => {
            for c in found {
                println!("cargo::error={c}");
            }
        }
        Err(e) => println!("cargo::error=seams: {}: {e}", src.display()),
    }
}

/// Every copy under `src`, by file and line.
///
/// # Errors
/// When a source cannot be read, or a seam's code holds no token.
pub fn copies(src: &Path, seams: &[Seam]) -> std::io::Result<Vec<Copy>> {
    let rules = rules(seams)?;
    let mut found = vec![];
    for (file, text) in sources(src, &["rs"])? {
        scan(&file, &text, &rules, &mut found);
    }
    Ok(found)
}

/// Every copy in the shader code under `src`, by file and line.
///
/// # Errors
/// As [`copies`].
pub fn shader_copies(src: &Path, seams: &[Seam]) -> std::io::Result<Vec<Copy>> {
    let rules = rules(seams)?;
    let mut found = vec![];
    for (file, text) in sources(src, &["rs", "wgsl"])? {
        if file.extension().is_some_and(|e| e == "rs") {
            scan(&file, &raw_strings(&text), &rules, &mut found);
        } else {
            scan(&file, &text, &rules, &mut found);
        }
    }
    Ok(found)
}

/// `text` with everything but the insides of its raw strings blanked out, so
/// that lines keep their numbers.
fn raw_strings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let blank = |s: &str| -> String {
        s.chars()
            .map(|c| if c == '\n' { '\n' } else { ' ' })
            .collect()
    };
    let mut done = 0;
    for t in tokens(text).0 {
        let raw = &text[t.span.clone()];
        if t.text != "\"\"" || !raw.starts_with('r') {
            continue;
        }
        out.push_str(&blank(&text[done..t.span.start]));
        // The marks round it and quotes inside would read as strings again.
        out.push_str(&raw.replacen('r', " ", 1).replace(['"', '#'], " "));
        done = t.span.end;
    }
    out.push_str(&blank(&text[done..]));
    out
}

/// The files under `src` that end in one of `kinds`, in order, with their text.
fn sources(src: &Path, kinds: &[&str]) -> std::io::Result<Vec<(PathBuf, String)>> {
    let mut files = vec![];
    let mut dirs = vec![src.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.is_dir() {
                dirs.push(path);
            } else if path
                .extension()
                .is_some_and(|e| kinds.iter().any(|k| e == *k))
            {
                files.push(path);
            }
        }
    }
    files.sort();
    files
        .into_iter()
        .map(|path| {
            let text = std::fs::read_to_string(&path)?;
            Ok((path.strip_prefix(src).unwrap_or(&path).to_path_buf(), text))
        })
        .collect()
}

/// A seam with its code cut into tokens.
struct Rule<'a> {
    seam: &'a Seam<'a>,
    code: Vec<Vec<Cow<'a, str>>>,
}

fn rules<'a>(seams: &'a [Seam<'a>]) -> std::io::Result<Vec<Rule<'a>>> {
    seams
        .iter()
        .map(|seam| {
            let code: Vec<Vec<_>> = seam
                .code
                .iter()
                .map(|c| tokens(c).0.into_iter().map(|t| t.text).collect())
                .collect();
            // A wildcard first would try the rest at every token of the crate.
            if code.iter().any(|c| c.first().is_none_or(|t| t == "_")) {
                return Err(std::io::Error::other(format!(
                    "the seam {:?} needs code that starts with a token of its own",
                    seam.what
                )));
            }
            Ok(Rule { seam, code })
        })
        .collect()
}

fn scan(file: &Path, text: &str, rules: &[Rule], found: &mut Vec<Copy>) {
    let name = file.to_string_lossy().replace('\\', "/");
    let away: Vec<&Rule> = rules
        .iter()
        .filter(|r| {
            !r.seam
                .home
                .iter()
                .any(|h| name == *h || (h.ends_with('/') && name.starts_with(h)))
        })
        .collect();
    if away.is_empty() {
        return;
    }
    let (code, excused) = tokens(text);
    for (at, first) in code.iter().enumerate() {
        for rule in &away {
            let copy = rule.code.iter().any(|c| {
                c[0] == first.text
                    && c.len() <= code.len() - at
                    && c.iter()
                        .zip(&code[at..])
                        .all(|(want, have)| want == "_" || *want == have.text)
            });
            if copy && !excused.contains(&first.line) {
                found.push(Copy {
                    file: file.to_path_buf(),
                    line: first.line,
                    why: format!(
                        "{} has one home: use {} (or say why not: `// seam-ok: <why>`)",
                        rule.seam.what, rule.seam.instead
                    ),
                });
            }
        }
    }
}

#[derive(Debug)]
struct Token<'a> {
    text: Cow<'a, str>,
    line: usize,
    span: Range<usize>,
}

/// The code's tokens, and the lines a `seam-ok:` comment excuses: its own
/// and the first line of code below it.
fn tokens(text: &str) -> (Vec<Token<'_>>, Vec<usize>) {
    let b = text.as_bytes();
    let (mut out, mut excused) = (Vec::<Token>::new(), vec![]);
    let (mut i, mut line, mut pending) = (0, 1, false);
    while i < b.len() {
        let start = i;
        match b[i] {
            b'\n' => {
                line += 1;
                i += 1;
                continue;
            }
            c if c.is_ascii_whitespace() => {
                i += 1;
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                if excuse(&text[start..i]) {
                    excused.push(line);
                    pending = out.last().is_none_or(|t| t.line != line);
                }
                continue;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i = block_comment(b, i);
                line += newlines(&b[start..i]);
                continue;
            }
            b'"' => i = string(b, i),
            b'r' | b'b' | b'c' if prefixed_string(b, i).is_some() => {
                i = prefixed_string(b, i).unwrap_or(i + 1);
            }
            b'\'' => i = char_or_lifetime(b, i),
            c if c.is_ascii_digit() => i = number(b, i),
            c if is_word(c) => {
                while i < b.len() && is_word(b[i]) {
                    i += 1;
                }
            }
            _ => i += 1,
        }
        if pending {
            excused.push(line);
            pending = false;
        }
        let raw = &text[start..i];
        out.push(Token {
            text: match b[start] {
                c if c.is_ascii_digit() => plain_number(raw).into(),
                b'"' => "\"\"".into(),
                _ if raw.ends_with(['"', '#']) && raw.len() > 1 => "\"\"".into(),
                _ => raw.into(),
            },
            line,
            span: start..i,
        });
        line += newlines(&b[start..i]);
    }
    (out, excused)
}

/// Whether a comment excuses a copy: the mark and a reason.
fn excuse(comment: &str) -> bool {
    comment
        .split_once("seam-ok:")
        .is_some_and(|(_, why)| !why.trim().is_empty())
}

fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

fn newlines(b: &[u8]) -> usize {
    b.iter().filter(|c| **c == b'\n').count()
}

fn block_comment(b: &[u8], mut i: usize) -> usize {
    let mut depth = 0;
    while i < b.len() {
        match (b[i], b.get(i + 1)) {
            (b'/', Some(b'*')) => {
                depth += 1;
                i += 2;
            }
            (b'*', Some(b'/')) => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    break;
                }
            }
            _ => i += 1,
        }
    }
    i
}

/// Past the plain string that starts at `i`.
fn string(b: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < b.len() && b[i] != b'"' {
        i += 1 + usize::from(b[i] == b'\\');
    }
    (i + 1).min(b.len())
}

/// Past the `r"`, `r#"`, `b"`, `br"` or `c"` string that starts at `i`, if one does.
fn prefixed_string(b: &[u8], mut i: usize) -> Option<usize> {
    if matches!(b[i], b'b' | b'c') {
        i += 1;
    }
    if b.get(i) != Some(&b'r') {
        return (b.get(i) == Some(&b'"')).then(|| string(b, i));
    }
    i += 1;
    let hashes = b[i..].iter().take_while(|c| **c == b'#').count();
    i += hashes;
    if b.get(i) != Some(&b'"') {
        return None; // a raw name, or a word that starts with r
    }
    i += 1;
    while i < b.len() {
        if b[i] == b'"' && b[i + 1..].iter().take(hashes).all(|c| *c == b'#') {
            return Some((i + 1 + hashes).min(b.len()));
        }
        i += 1;
    }
    Some(i)
}

/// Past the `'x'` or the `'name` that starts at `i`.
fn char_or_lifetime(b: &[u8], i: usize) -> usize {
    if b.get(i + 1) == Some(&b'\\') {
        let mut end = i + 3;
        while end < b.len() && b[end] != b'\'' {
            end += 1;
        }
        return (end + 1).min(b.len());
    }
    let mut end = i + 1;
    while end < b.len() && is_word(b[end]) {
        end += 1;
    }
    if end == i + 1 {
        end += 1; // a sign such as '('
    }
    end + usize::from(b.get(end) == Some(&b'\''))
}

/// Past the number that starts at `i`: `0..n` and `1.max(2)` end before the dot.
fn number(b: &[u8], mut i: usize) -> usize {
    let word = |mut i: usize| {
        while i < b.len() && is_word(b[i]) {
            i += 1;
        }
        i
    };
    i = word(i);
    if b.get(i) == Some(&b'.') {
        let after = b.get(i + 1);
        if after.is_none_or(|c| *c != b'.' && (c.is_ascii_digit() || !is_word(*c))) {
            i = word(i + 1);
        }
    }
    i
}

/// One spelling per number: no `_`, no type, no `.0`, lower case.
fn plain_number(raw: &str) -> String {
    let mut n: String = raw
        .chars()
        .filter(|c| *c != '_')
        .collect::<String>()
        .to_ascii_lowercase();
    for ty in [
        "f32", "f64", "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64",
        "i128", "isize",
    ] {
        // `0x1f32` is a number, not a 1 of type f32.
        if n.starts_with("0x") && ty.starts_with('f') {
            continue;
        }
        if let Some(bare) = n.strip_suffix(ty) {
            n.truncate(bare.len());
            break;
        }
    }
    if n.contains('.') {
        n.truncate(n.trim_end_matches('0').trim_end_matches('.').len());
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    const HERE: &[&str] = &["ease.rs", "maths/"];

    fn lines(file: &str, text: &str) -> Vec<usize> {
        let seams = [EASE.at(HERE), NAME_HASH.at(HERE)];
        let mut found = vec![];
        scan(Path::new(file), text, &rules(&seams).unwrap(), &mut found);
        found.into_iter().map(|c| c.line).collect()
    }

    #[test]
    fn a_copy_is_found_however_it_is_spelled() {
        assert_eq!(lines("a.rs", "let y = t * t * (3.0 - 2.0 * t);"), [1]);
        assert_eq!(lines("a.rs", "\nt*t*(3.-2.*t)"), [2]);
        assert_eq!(lines("a.rs", "t * t\n * (3.0_f32\n - 2f32 * t)"), [2]);
        assert_eq!(lines("a.rs", "let h = 0xCBF29CE484222325u64;"), [1]);
        assert!(lines("a.rs", "t * (3.0 - 2.5 * t)").is_empty());
        assert!(lines("a.rs", "0..3; x.0.max(2)").is_empty());
    }

    #[test]
    fn its_home_comments_and_strings_are_left_alone() {
        let copy = "t * t * (3.0 - 2.0 * t)";
        assert!(lines("ease.rs", copy).is_empty());
        assert!(lines("maths/deep/a.rs", copy).is_empty());
        assert_eq!(lines("other/ease.rs", copy), [1]);
        for quiet in [
            format!("// {copy}"),
            format!("/* a /* b */ {copy} */"),
            format!("\"\\\" {copy}\""),
            format!("r#\"fn f() {{ \"{copy}\" }}\"#"),
        ] {
            assert!(lines("a.rs", &quiet).is_empty(), "{quiet}");
            // What follows is still read, on the right line.
            assert_eq!(lines("a.rs", &format!("{quiet}\n{copy}")), [2], "{quiet}");
        }
        assert_eq!(lines("a.rs", &format!("let q = '\"'; {copy}")), [1]);
        assert_eq!(lines("a.rs", &format!("fn f<'a>() {{ {copy} }}")), [1]);
    }

    #[test]
    fn shader_code_is_read_in_raw_strings_only() {
        let copy = "t * t * (3.0 - 2.0 * t)";
        let shader = |text: &str| lines("a.rs", &raw_strings(text));
        assert_eq!(
            shader(&format!(
                "{copy};\n// {copy}\nr#\"\nfn f() {{ {copy} }}\n\"#"
            )),
            [4]
        );
        assert!(shader(&format!("\"{copy}\"")).is_empty());
        let excused = format!("r#\"\n// seam-ok: its own curve\n{copy}\n\"#");
        assert!(shader(&excused).is_empty());
    }

    #[test]
    fn only_a_reason_excuses_a_copy_and_only_the_next_one() {
        let copy = "t * t * (3.0 - 2.0 * t);";
        assert!(lines("a.rs", &format!("{copy} // seam-ok: f64")).is_empty());
        assert!(lines("a.rs", &format!("// seam-ok: f64,\n// here only\n{copy}")).is_empty());
        assert_eq!(
            lines("a.rs", &format!("// seam-ok: f64\n{copy}\n{copy}")),
            [3]
        );
        assert_eq!(lines("a.rs", &format!("{copy} // seam-ok:")), [1]);
    }

    #[test]
    fn a_seam_without_code_is_refused() {
        for code in ["", "// only a comment", "_ * 2"] {
            let empty = [Seam {
                code: &[code],
                ..EASE
            }];
            assert!(rules(&empty).is_err(), "{code}");
        }
    }
}
