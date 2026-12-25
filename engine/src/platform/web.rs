//! The page itself: its console, its address and the line of text it shows
//! while there is no picture.

use std::sync::LazyLock;
use wasm_bindgen::JsCast;

/// A line in the browser's console.
pub(crate) fn log(text: &str) {
    web_sys::console::log_1(&text.into());
}

/// A switch from the page's address: `?ENGINE_QUALITY=low` stands for the
/// environment variable of that name.
pub(crate) fn switch(name: &str) -> Option<String> {
    let (_, value) = SWITCHES.iter().find(|(n, _)| n == name)?;
    Some(value.clone())
}

/// Every switch in the page's address.
pub(crate) fn switches() -> Vec<(String, String)> {
    SWITCHES.clone()
}

static SWITCHES: LazyLock<Vec<(String, String)>> = LazyLock::new(|| {
    let query = web_sys::window().and_then(|w| w.location().search().ok());
    let query = query.and_then(|q| web_sys::UrlSearchParams::new_with_str(&q).ok());
    let pairs = query.and_then(|q| js_sys::try_iter(&q).ok().flatten());
    let pairs = pairs.into_iter().flatten();
    pairs
        .filter_map(|pair| {
            let pair = js_sys::Array::from(&pair.ok()?);
            Some((pair.get(0).as_string()?, pair.get(1).as_string()?))
        })
        .collect()
});

/// Reads the address. On the engine's own thread, before there is another:
/// the others know nothing of the page.
#[cfg(target_feature = "atomics")]
pub(crate) fn begin() {
    LazyLock::force(&SWITCHES);
}

fn element(id: &str) -> Option<web_sys::HtmlElement> {
    let document = web_sys::window()?.document()?;
    document.get_element_by_id(id)?.dyn_into().ok()
}

/// The page's canvas for the picture.
pub(crate) fn canvas() -> Option<web_sys::HtmlCanvasElement> {
    element("engine")?.dyn_into().ok()
}

/// Shows `text` in the page's `<... id="engine-status">`.
pub(crate) fn status(text: &str) {
    if let Some(e) = element("engine-status") {
        e.set_hidden(text.is_empty());
        e.set_text_content(Some(text));
        return;
    }
    // A thread beside the engine's own passes it on (tools/web_threads.js).
    let say = js_sys::Reflect::get(&js_sys::global(), &"engineStatus".into());
    if let Some(say) = say.ok().and_then(|s| s.dyn_into::<js_sys::Function>().ok()) {
        let _ = say.call1(&wasm_bindgen::JsValue::NULL, &text.into());
    }
}

/// The picture is there: it gets the keys.
pub(crate) fn running() {
    status("");
    if let Some(canvas) = canvas() {
        let _ = canvas.focus();
    }
}

/// The program stopped with an error.
pub(crate) fn stopped(error: &str) {
    web_sys::console::error_1(&format!("error: {error}").into());
    status(&format!("This program had to stop: {error}"));
}

/// A panic is told in the console and on the page.
pub(crate) fn watch_panics() {
    std::panic::set_hook(Box::new(|info| {
        console_error_panic_hook::hook(info);
        status(&format!("This program had to stop: {info}"));
    }));
}

/// Tells the page's script that the program reached `Engine::run`: one that
/// ends before that has nothing else to say so with.
pub(crate) fn started() {
    let _ = js_sys::Reflect::set(&js_sys::global(), &"engineStarted".into(), &true.into());
}
