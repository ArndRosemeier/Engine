//! Skinned game UI: a look for the HUD and the game's pages that lives in
//! data (a JSON skin), drawn with anti-aliased vector shapes, gradients and
//! procedural textures on top of egui, with gentle idle motion.
//!
//! ```ignore
//! let skin = UiSkin::load("ui/moon_glass.json")?; // once, at setup
//! // every frame:
//! let ui = frame.ui.skin(&skin, frame.time).design_height(900.0);
//! ui.portrait("me", pos2(118.0, 118.0), &Portrait { radius: 58.0, health: 0.8, .. });
//! let hit = ui.hotbar("bar", &Hotbar { .. });
//! ```
//!
//! The skin names colours (palette), materials (layers of gradients and
//! textures: brass, cracked glass, frost, vellum), text styles, motion
//! (how fast rings turn, moons orbit, the compass sways) and a few shape
//! numbers. A skin file holds only what differs from the built-in
//! moon-glass skin, so another game can restyle everything with one file.

pub(crate) mod input;
mod maps;
mod menu;
mod menu_bar;
mod ornament;
mod pages;
mod paint;
mod skin;
mod state;
mod textures;
mod ui;
mod widgets;
mod window;

pub(crate) use input::finish as finish_input;
pub use input::{pointer_over_ui, DOUBLE_CLICK_S};
pub use maps::MapPin;
pub use menu::{ButtonKind, FieldHit};
pub use menu_bar::{MenuBarHit, MenuBarLayout, MenuIcon};
pub use pages::{Book, InkMark, InkWords, ItemHit, Orrery, SlotView};
pub use paint::Xf;
pub use skin::{unknown_names, Motion, ShapeKnobs, UiSkin, MOON_GLASS_JSON};
pub use textures::BUILT_IN as BUILT_IN_TEXTURES;
pub use ui::{Hit, SkinUi};
pub use widgets::{
    AbilitySlot, Buff, BuffsHit, CompassIcon, CompassMark, Glyph, Hotbar, HotbarHit, LabelSide,
    Portrait, RateChevrons, Target, Tooltip,
};
pub use window::{Window, WindowLook, WindowOut};
