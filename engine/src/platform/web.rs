//! The page itself: its console, its address and the line of text it shows
//! while there is no picture.

use wasm_bindgen::JsCast;

/// A line in the browser's console.
pub(crate) fn log(text: &str) {
    web_sys::console::log_1(&text.into());
}

/// A switch from the page's address: `?ENGINE_QUALITY=low` stands for the
/// environment variable of that name.
pub(crate) fn switch(name: &str) -> Option<String> {
    query()?.get(name)
}

/// Every switch in the page's address.
pub(crate) fn switches() -> Vec<(String, String)> {
    let Some(query) = query() else {
        return vec![];
    };
    js_sys::try_iter(&query)
        .ok()
        .flatten()
        .into_iter()
        .flatten()
        .filter_map(|pair| {
            let pair = js_sys::Array::from(&pair.ok()?);
            Some((pair.get(0).as_string()?, pair.get(1).as_string()?))
        })
        .collect()
}

fn query() -> Option<web_sys::UrlSearchParams> {
    let query = web_sys::window()?.location().search().ok()?;
    web_sys::UrlSearchParams::new_with_str(&query).ok()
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
