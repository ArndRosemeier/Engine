//! Reading `ENGINE_*` debug switches: one meaning for every switch.
//!
//! - [`flag`]: on or off. Unset (or empty) is the switch's default; `1`,
//!   `on`, `true` or `yes` is on; `0`, `off`, `false` or `no` is off.
//!   Anything else is a mistake and stops the program with a message that
//!   names the switch, so a typo never quietly does nothing.
//! - [`number`]: a parsed value; a value that does not parse stops the
//!   program the same way.
//! - [`text`], [`path`]: the raw value, unset or empty is `None`.
//! - [`verify_run`]: whether this run is a verify run (`ENGINE_VERIFY`).
//!
//! The `optional_*` forms return an error instead of stopping, for code that
//! can pass an [`EngineResult`] on. Games read their own switches the same
//! way (any name works, not only `ENGINE_*`).

use crate::{EngineError, EngineResult};
use std::path::PathBuf;

/// The switch as it was given. A page has no environment: its switches stand
/// in its address (`?ENGINE_QUALITY=low`).
fn raw(name: &str) -> Option<std::ffi::OsString> {
    #[cfg(target_arch = "wasm32")]
    return crate::platform::web::switch(name).map(Into::into);
    #[cfg(not(target_arch = "wasm32"))]
    std::env::var_os(name)
}

/// The value of `name`, `None` when unset or empty (spaces trimmed).
pub fn text(name: &str) -> Option<String> {
    let v = raw(name)?.into_string().ok()?;
    let v = v.trim();
    (!v.is_empty()).then(|| v.to_string())
}

/// Every switch there is, with its value.
pub(crate) fn all() -> Vec<(String, String)> {
    #[cfg(target_arch = "wasm32")]
    return crate::platform::web::switches();
    #[cfg(not(target_arch = "wasm32"))]
    std::env::vars().collect()
}

/// The value of `name` as a path, `None` when unset or empty.
pub fn path(name: &str) -> Option<PathBuf> {
    raw(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Whether `name` is set to anything at all (even empty).
pub fn is_set(name: &str) -> bool {
    raw(name).is_some()
}

/// The meaning of a switch's value: `Ok(None)` for unset or empty.
pub fn optional_flag(name: &str) -> EngineResult<Option<bool>> {
    let Some(v) = text(name) else {
        return Ok(None);
    };
    match v.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(Some(true)),
        "0" | "off" | "false" | "no" => Ok(Some(false)),
        _ => Err(EngineError::InvalidValue(format!(
            "{name}={v:?}: give 1 (on) or 0 (off)"
        ))),
    }
}

/// The switch `name`: `default` when unset or empty, otherwise its value.
///
/// # Panics
/// On a value that is neither on nor off (see the module docs).
pub fn flag(name: &str, default: bool) -> bool {
    match optional_flag(name) {
        Ok(v) => v.unwrap_or(default),
        Err(e) => panic!("{e}"),
    }
}

/// The value of `name` parsed as `T`: `Ok(None)` when unset or empty.
pub fn optional_number<T>(name: &str) -> EngineResult<Option<T>>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    text(name)
        .map(|raw| {
            raw.parse::<T>().map_err(|e| {
                EngineError::InvalidValue(format!("{name} has invalid value {raw:?}: {e}"))
            })
        })
        .transpose()
}

/// The value of `name` parsed as `T`, `None` when unset or empty.
///
/// # Panics
/// On a value that does not parse.
pub fn number<T>(name: &str) -> Option<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    optional_number(name).unwrap_or_else(|e| panic!("{e}"))
}

/// Whether this run is a verify run (`ENGINE_VERIFY=<folder>` set and not
/// empty): fixed steps, frames that must come out the same every time, so
/// background work is waited for. Read once.
pub fn verify_run() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| path("ENGINE_VERIFY").is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_switch_has_one_meaning() {
        // Names no one sets, so the test does not depend on the shell.
        std::env::set_var("ENGINE_TEST_ENV_ON", " Yes ");
        std::env::set_var("ENGINE_TEST_ENV_OFF", "0");
        std::env::set_var("ENGINE_TEST_ENV_BAD", "sometimes");
        std::env::set_var("ENGINE_TEST_ENV_EMPTY", "");
        assert!(flag("ENGINE_TEST_ENV_ON", false));
        assert!(!flag("ENGINE_TEST_ENV_OFF", true));
        assert!(flag("ENGINE_TEST_ENV_EMPTY", true));
        assert!(!flag("ENGINE_TEST_ENV_UNSET", false));
        assert!(optional_flag("ENGINE_TEST_ENV_BAD").is_err());
        std::env::set_var("ENGINE_TEST_ENV_N", "2.5");
        assert_eq!(number::<f32>("ENGINE_TEST_ENV_N"), Some(2.5));
        assert!(optional_number::<u32>("ENGINE_TEST_ENV_N").is_err());
    }
}
