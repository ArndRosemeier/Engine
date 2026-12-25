//! The `ENGINE_JITTER` watcher: see [`crate::jitter`].

use super::world_scan::{radius_from_env, reach};
use super::World;
use crate::jitter::JitterCheck;

#[derive(Debug, Default)]
pub(crate) struct JitterState {
    watch: Option<JitterCheck>,
}

impl World {
    /// `ENGINE_JITTER`: unset or `0` off, `1` 120 m around the camera, a
    /// number that many metres, `all` the whole world.
    pub(crate) fn watch_jitter_from_env(&mut self) {
        let Some(radius) = radius_from_env("ENGINE_JITTER", 120.0) else {
            return;
        };
        println!(
            "jitter watch on ({}): bodies that jump or shake are listed",
            reach(radius)
        );
        self.jitter.watch = Some(JitterCheck::new(radius));
    }

    /// After the poses of the frame are made.
    pub(crate) fn tick_jitter_watch(&mut self, dt: f32) {
        let Some(mut watch) = self.jitter.watch.take() else {
            return;
        };
        for line in watch.look(self, dt) {
            println!("jitter at {:.2} s: {line}", self.time());
        }
        self.jitter.watch = Some(watch);
    }

    /// What the watcher found, for a verify run's report.
    pub(crate) fn jitter_problems(&self) -> Vec<String> {
        let watch = self.jitter.watch.as_ref();
        watch.map_or(vec![], |w| {
            w.report().iter().map(|l| format!("jitter: {l}")).collect()
        })
    }
}
