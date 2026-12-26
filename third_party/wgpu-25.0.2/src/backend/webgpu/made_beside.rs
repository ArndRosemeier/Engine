//! Not in the original wgpu: a pipeline the browser makes beside the page.
//!
//! `createRenderPipeline` answers at once, but the browser then compiles the
//! shader where it also carries out everything else the page asks of the
//! graphics card, so no frame is shown until it is done.
//! `createRenderPipelineAsync` compiles beside that and tells when the
//! pipeline is there. [`beside`] makes the ordinary calls of wgpu take that
//! way; `RenderPipeline::is_made` says when the pipeline may be used.

extern crate std;

use super::Held;
use alloc::rc::Rc;
use core::cell::{Cell, OnceCell};
use wasm_bindgen::{JsCast, JsValue};

std::thread_local!(static ASKED: Cell<bool> = const { Cell::new(false) });

/// Pipelines created inside `make` are made beside the page.
pub(crate) fn beside<R>(make: impl FnOnce() -> R) -> R {
    let before = ASKED.replace(true);
    let made = make();
    ASKED.set(before);
    made
}

pub(super) fn asked() -> bool {
    ASKED.get()
}

#[derive(Debug)]
pub struct MadeBeside<T: 'static>(Held<Rc<OnceCell<T>>>);

impl<T: JsCast + 'static> MadeBeside<T> {
    pub(super) fn now(pipeline: T) -> Self {
        Self(Held::new(Rc::new(OnceCell::from(pipeline))))
    }

    /// `again` makes it the ordinary way. Only for one the browser refuses:
    /// its error is then reported like that of any other pipeline.
    pub(super) fn later(promise: js_sys::Promise, again: impl FnOnce() -> T + 'static) -> Self {
        let there = Rc::new(OnceCell::new());
        let slot = Rc::downgrade(&there);
        wasm_bindgen_futures::spawn_local(async move {
            let made: Result<JsValue, JsValue> = wasm_bindgen_futures::JsFuture::from(promise).await;
            // (Nobody wants it any more.)
            let Some(slot) = slot.upgrade() else { return };
            let _ = slot.set(match made {
                Ok(pipeline) => pipeline.unchecked_into(),
                Err(_) => again(),
            });
        });
        Self(Held::new(there))
    }

    pub(crate) fn is_made(&self) -> bool {
        self.0.get().is_some()
    }
}

impl<T> core::ops::Deref for MadeBeside<T> {
    type Target = T;
    #[track_caller]
    fn deref(&self) -> &T {
        self.0
            .get()
            .expect("a pipeline was used before `is_made` said it is there")
    }
}
