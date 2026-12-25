//! The loading screen (see `crate::loading_screen`).
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::loading_screen::{LoadingRequest, LoadingScreen, LoadingStats};

impl World {
    /// Show `screen` over the window from this frame on, painted and
    /// presented by a thread of its own: it keeps moving however long the
    /// game's closure takes, so load in big steps (or block) while it is
    /// up. The world is still drawn every frame, but not shown, until
    /// [`World::hide_loading`]. Showing another screen replaces it.
    pub fn show_loading(&mut self, screen: LoadingScreen) {
        self.loading.request = Some(LoadingRequest::Show(Box::new(screen)));
        self.loading.shown = true;
        self.loading.stats = LoadingStats::default();
        self.set_loading_upload_budget(None);
    }

    /// How far the loading is, 0..1 ([`crate::loading_screen::LoadingFrame::progress`]).
    pub fn set_loading_progress(&mut self, progress: f32) {
        self.loading.progress = if progress.is_finite() {
            progress.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Give the window back to the world: the screen fades out over it for
    /// `fade_s` seconds (0: at once), painted on the main thread.
    pub fn hide_loading(&mut self, fade_s: f32) {
        if self.loading.shown {
            self.loading.request = Some(LoadingRequest::Hide {
                fade_s: if fade_s.is_finite() {
                    fade_s.max(0.0)
                } else {
                    0.0
                },
            });
        }
        self.loading.shown = false;
        self.set_loading_upload_budget(None);
    }

    /// Spread initial geometry and material uploads over covered frames.
    /// Set after showing the screen. Each slice admits at least one indivisible
    /// upload. Check loading_uploads_pending on the next update before adding
    /// more work or revealing the world. Hiding always completes a full sync.
    pub fn set_loading_upload_budget(&mut self, budget: Option<crate::platform::time::Duration>) {
        self.loading.upload_budget = budget.filter(|_| self.loading.shown);
        if self.loading.upload_budget.is_none() {
            self.loading.uploads_pending = false;
        }
    }

    /// The preceding covered frame yielded before publishing the scene, or
    /// close-up meshes are still on their way back to the card after the
    /// camera was put elsewhere (with an upload budget set).
    pub fn loading_uploads_pending(&self) -> bool {
        self.loading.uploads_pending || (self.loading.upload_budget.is_some() && self.levels_coming)
    }

    /// Voxel land in view is still being meshed for the card: until that is
    /// done the ground has holes, or shows the place the camera was at
    /// before. [`stream::Stream::is_ready`](crate::stream::Stream::is_ready)
    /// only says that the land is in the world. After a jump, take a loading
    /// screen away when both agree.
    pub fn land_pending(&self) -> bool {
        self.land_pending
    }

    /// A character within `within_m` of `at` is not drawn yet: its model is
    /// still being prepared on a background thread or on its way to the
    /// card. What it holds shows without it, so take a loading screen away
    /// only when the player's own body is there. Speaks of the last frame
    /// drawn or synced: a character spawned or dressed anew counts from the
    /// next one.
    pub fn bodies_pending(&self, at: Vec3, within_m: f32) -> bool {
        self.bodies_behind.iter().any(|id| {
            self.animated_entity(*id)
                .is_ok_and(|a| a.transform.w_axis.truncate().distance(at) <= within_m)
        })
    }

    pub(crate) fn finish_loading_uploads(&mut self, complete: bool) {
        self.loading.uploads_pending = !complete && self.loading.upload_budget.is_some();
    }

    /// Whether a loading screen is up (shown and not yet hidden).
    pub fn loading_shown(&self) -> bool {
        self.loading.shown
    }

    /// How smoothly the loading screen's thread showed its frames, since it
    /// was last shown.
    pub fn loading_stats(&self) -> LoadingStats {
        self.loading.stats
    }

    pub(crate) fn take_loading_request(&mut self) -> Option<LoadingRequest> {
        self.loading.request.take()
    }

    pub(crate) fn set_loading_stats(&mut self, stats: LoadingStats) {
        self.loading.stats = stats;
    }
}
