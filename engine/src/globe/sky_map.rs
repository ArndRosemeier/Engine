//! Where a planet's clouds are, as a cube map for the card.

use super::GlobeGenerator;
use glam::DVec3;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};

/// Texels along a side of a face.
pub(crate) const SIDE: usize = 768;

/// How much cloud there is over each place, 0 to 255, in six faces.
#[derive(Debug)]
pub(crate) struct CloudMap {
    pub faces: [Vec<u8>; 6],
    /// The clouds' shapes ([`crate::clouds::cloud_noise`]).
    pub noise: Vec<u8>,
}

/// A map being made.
pub(crate) struct CloudJob {
    made: Mutex<Receiver<(usize, Vec<u8>)>>,
    parts: [Vec<u8>; 7],
}

/// The way a place on a cube map's face looks, as cards have it.
pub(crate) fn way(face: usize, u: f64, v: f64) -> DVec3 {
    let (s, t) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
    match face {
        0 => DVec3::new(1.0, -t, -s),
        1 => DVec3::new(-1.0, -t, s),
        2 => DVec3::new(s, 1.0, t),
        3 => DVec3::new(s, -1.0, -t),
        4 => DVec3::new(s, -t, 1.0),
        _ => DVec3::new(-s, -t, -1.0),
    }
    .normalize()
}

impl CloudJob {
    pub fn start(land: &Arc<dyn GlobeGenerator>) -> Self {
        let (done, made) = channel();
        for face in 0..6 {
            let (land, done) = (land.clone(), done.clone());
            crate::parallel::background_pool().spawn(move || {
                let texel = (land.radius_m() * 1.57 / SIDE as f64) as f32;
                let at = |i: usize| (i as f64 + 0.5) / SIDE as f64;
                let texels = (0..SIDE * SIDE)
                    .map(|i| {
                        let way = way(face, at(i % SIDE), at(i / SIDE));
                        (land.clouds(way, texel).clamp(0.0, 1.0) * 255.0) as u8
                    })
                    .collect();
                // Nobody listens once the globe is gone.
                let _ = done.send((face, texels));
            });
        }
        crate::parallel::background_pool().spawn(move || {
            let _ = done.send((6, crate::clouds::cloud_noise()));
        });
        Self {
            made: Mutex::new(made),
            parts: Default::default(),
        }
    }

    /// The map once it is whole; with `wait` it is.
    pub fn take(&mut self, wait: bool) -> Option<CloudMap> {
        let made = self.made.get_mut().expect("only held here");
        while self.parts.iter().any(Vec::is_empty) {
            let next = match wait {
                true => made.recv().ok(),
                false => made.try_recv().ok(),
            };
            let (part, bytes) = next?;
            self.parts[part] = bytes;
        }
        let [a, b, c, d, e, f, noise] = std::mem::take(&mut self.parts);
        Some(CloudMap {
            faces: [a, b, c, d, e, f],
            noise,
        })
    }
}
