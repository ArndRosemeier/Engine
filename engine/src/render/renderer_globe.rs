//! A planet of full size ([`crate::globe`]): what of it changed, for the card.

use super::*;

impl Renderer {
    pub(super) fn sync_globe(&mut self, world: &mut World, vw: &View) {
        if let Some(by) = world.take_view_carried() {
            self.taa.carry(by);
            self.lens.carry(by);
            self.gi.carry(by);
        }
        let Some(state) = world.globe_state_mut() else {
            self.globe = None;
            return;
        };
        let new = state.take_uploads();
        let globe = self
            .globe
            .get_or_insert_with(|| globe_gpu::GlobeGpu::new(&self.device, &self.queue, HDR_FORMAT));
        globe.upload(&self.device, &self.queue, &new);
        if let Some(f) = vw.globe() {
            globe.write_patches(&self.device, &self.queue, f);
        }
    }
}
