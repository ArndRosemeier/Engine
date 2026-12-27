//! Immediate-mode UI (egui) for modals, buttons, labels, and images.

use crate::fast_map::HashMap;
use egui::{ColorImage, Context, TextureHandle, TextureOptions, Vec2};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

pub use egui;

/// Per-frame UI entry point passed on [`crate::world::Frame`].
#[derive(Clone)]
pub struct UiFrame {
    ctx: Context,
    textures: Rc<RefCell<HashMap<String, TextureHandle>>>,
    modal_open: Rc<Cell<bool>>,
    bind_listen: Rc<Cell<bool>>,
    /// How far each HUD corner is filled this frame (see `hud.rs`).
    pub(crate) hud_stacks: Rc<RefCell<HashMap<crate::hud::Anchor, f32>>>,
}

impl std::fmt::Debug for UiFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UiFrame")
            .field("modal_open", &self.modal_open.get())
            .field("bind_listen", &self.bind_listen.get())
            .finish_non_exhaustive()
    }
}

impl Default for UiFrame {
    fn default() -> Self {
        Self::new(
            Context::default(),
            Rc::new(RefCell::new(HashMap::default())),
        )
    }
}

impl UiFrame {
    pub(crate) fn new(ctx: Context, textures: Rc<RefCell<HashMap<String, TextureHandle>>>) -> Self {
        Self {
            ctx,
            textures,
            modal_open: Rc::new(Cell::new(false)),
            bind_listen: Rc::new(Cell::new(false)),
            hud_stacks: Rc::default(),
        }
    }

    /// Full egui context for custom widgets, menus, tables, etc.
    pub fn ctx(&self) -> &Context {
        &self.ctx
    }

    /// True if a [`Self::modal`] was shown this frame.
    pub fn modal_was_open(&self) -> bool {
        self.modal_open.get()
    }

    /// Escape was pressed this frame and no skinned window took it (see
    /// [`crate::ui_skin::Window`]): the game may use it (open its menu,
    /// clear the target). Ask this instead of reading the Escape key.
    pub fn escape_for_game(&self) -> bool {
        crate::ui_skin::input::with(&self.ctx, |r| r.escape_for_game())
    }

    /// A skinned window took this frame's Escape.
    pub fn escape_taken(&self) -> bool {
        crate::ui_skin::input::with(&self.ctx, |r| r.escape_taken())
    }

    /// The pointer is on skinned UI (a window, a HUD part, a button) or
    /// holds a press that began there: the world should not take it.
    /// Engine already clears `frame.input`'s pointer then.
    pub fn pointer_over_ui(&self) -> bool {
        crate::ui_skin::pointer_over_ui(&self.ctx)
    }

    /// The mouse wheel's turn this frame for the world (a camera zoom), in
    /// points: 0 while the pointer is on the UI, so a list or a map under
    /// it scrolls alone.
    pub fn wheel_for_game(&self) -> f32 {
        if self.pointer_over_ui() {
            0.0
        } else {
            self.ctx.input(|i| i.smooth_scroll_delta.y)
        }
    }

    /// How many skinned windows ([`crate::ui_skin::Window`]) were shown last
    /// frame: 0 means the game has the screen (a window sound, keys that
    /// only work in the world).
    pub fn windows_open(&self) -> usize {
        crate::ui_skin::input::with(&self.ctx, |r| r.windows_open())
    }

    /// A page or a modal window has the screen (small panels, like loot, do
    /// not count): names over things are not drawn, and the game's own marks
    /// should stay away too.
    pub fn page_open(&self) -> bool {
        crate::ui_skin::input::with(&self.ctx, |r| r.page_open())
    }

    /// A modal skinned window was shown last frame: game keys should wait.
    pub fn modal_window_open(&self) -> bool {
        crate::ui_skin::input::with(&self.ctx, |r| r.modal())
    }

    /// While true, Escape does not close [`Self::modal`].
    pub fn set_bind_listen(&self, listening: bool) {
        self.bind_listen.set(listening);
    }

    pub fn bind_listen(&self) -> bool {
        self.bind_listen.get()
    }

    /// Centered modal overlay. Builds content with [`UiPanel`].
    ///
    /// Closing: set `open` to false from the content closure, or let Escape /
    /// backdrop close it (`open` is cleared when egui reports should-close).
    pub fn modal(
        &self,
        title: &str,
        open: &mut bool,
        add_contents: impl FnOnce(&mut UiPanel<'_>, &mut bool),
    ) {
        if !*open {
            return;
        }
        self.modal_open.set(true);

        let modal = egui::Modal::new(egui::Id::new(title));
        let response = modal.show(&self.ctx, |ui| {
            ui.set_min_width(320.0);
            ui.heading(title);
            ui.separator();
            let mut panel = UiPanel {
                ui,
                ctx: self.ctx.clone(),
                textures: Rc::clone(&self.textures),
            };
            add_contents(&mut panel, open);
        });

        if response.should_close() {
            let escape = self.ctx.input(|i| i.key_pressed(egui::Key::Escape));
            if !(self.bind_listen.get() && escape) {
                *open = false;
            }
        }
    }
}

/// Widgets drawn inside a [`UiFrame::modal`] (or any egui `Ui` you pass in).
pub struct UiPanel<'a> {
    ui: &'a mut egui::Ui,
    ctx: Context,
    textures: Rc<RefCell<HashMap<String, TextureHandle>>>,
}

impl UiPanel<'_> {
    pub fn ui(&mut self) -> &mut egui::Ui {
        self.ui
    }

    pub fn label(&mut self, text: impl Into<egui::WidgetText>) {
        self.ui.label(text);
    }

    /// Returns true the frame the button is clicked.
    pub fn button(&mut self, text: impl Into<egui::WidgetText>) -> bool {
        self.ui.button(text).clicked()
    }

    /// Show an RGBA8 image (`width * height * 4` bytes, unmultiplied).
    ///
    /// `id` is stable across frames so the GPU texture is reused/updated.
    pub fn image(&mut self, id: &str, width: u32, height: u32, rgba: &[u8]) {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .expect("image dimensions overflow");
        assert_eq!(
            rgba.len(),
            expected,
            "image `{id}` expected {expected} RGBA bytes, got {}",
            rgba.len()
        );
        assert!(width > 0 && height > 0, "image `{id}` must be non-empty");

        let color = ColorImage::from_rgba_unmultiplied([width as usize, height as usize], rgba);
        let mut textures = self.textures.borrow_mut();
        let handle = textures
            .entry(id.to_string())
            .and_modify(|tex| tex.set(color.clone(), TextureOptions::NEAREST))
            .or_insert_with(|| {
                self.ctx
                    .load_texture(id.to_string(), color, TextureOptions::NEAREST)
            });

        let max_side = self.ui.available_width().clamp(64.0, 512.0);
        let scale = max_side / width.max(height) as f32;
        let size = Vec2::new(width as f32 * scale, height as f32 * scale);
        self.ui.image((handle.id(), size));
    }
}
