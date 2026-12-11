//! Optional whole-run measurements. Reserve space once, write after the
//! event loop stops. Sampling must not make the game wait for the disk.

use crate::census::GpuCensus;
use crate::crash_report::FrameTimes;
use crate::render::GpuFrameStats;
use crate::world::World;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

// 50 minutes at 60 fps. Keep memory bounded even if left on overnight.
const MAX_FRAMES: usize = 180_000;

struct Sample {
    times: FrameTimes,
    eye: glam::Vec3,
    parked: usize,
    new_meshes: u32,
    rebuilt: u32,
    scale: u32,
    // Only on a regular census frame. Never query the driver for a capture.
    memory: Option<[u64; 3]>,
}

pub(crate) struct FrameCapture {
    file: File,
    samples: Vec<Sample>,
    truncated: bool,
    seen_play: bool,
}

impl FrameCapture {
    pub fn new(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: File::create_new(path)?,
            samples: Vec::with_capacity(MAX_FRAMES),
            truncated: false,
            seen_play: false,
        })
    }

    pub fn loading(&mut self) {
        self.seen_play = false;
    }

    pub fn record(
        &mut self,
        mut times: FrameTimes,
        interval: Option<f32>,
        world: &World,
        gpu: &GpuFrameStats,
        census: Option<&GpuCensus>,
    ) {
        // The first acquire after loading has no previous gameplay frame.
        // On a timeout the next successful interval includes the stall.
        if !std::mem::replace(&mut self.seen_play, true) {
            return;
        }
        let Some(seconds) = interval else { return };
        if self.samples.len() == MAX_FRAMES {
            self.truncated = true;
            return;
        }
        times.dt = seconds * 1000.0;
        self.samples.push(Sample {
            times,
            eye: world.camera().eye(),
            parked: world.parked_meshes.len(),
            new_meshes: gpu.mesh_new,
            rebuilt: gpu.mesh_rebuild,
            scale: gpu.render_scale_pct,
            memory: census.map(|c| [c.geometry_mib, c.buffer_mib, c.vram_used_mib]),
        });
    }

    pub fn finish(self) -> io::Result<()> {
        let mut out = BufWriter::new(self.file);
        writeln!(out, "frame,interval_ms,update_ms,anim_ms,sync_ms,render_ms,between_ms,x,y,z,parked,mesh_new,mesh_rebuild,scale_pct,geometry_mib,buffer_mib,vram_mib")?;
        for s in self.samples {
            let t = s.times;
            write!(
                out,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},",
                t.frame,
                t.dt,
                t.update,
                t.anim,
                t.sync,
                t.render,
                t.between,
                s.eye.x,
                s.eye.y,
                s.eye.z,
                s.parked,
                s.new_meshes,
                s.rebuilt,
                s.scale
            )?;
            match s.memory {
                Some([geometry, buffers, vram]) => writeln!(out, "{geometry},{buffers},{vram}")?,
                None => writeln!(out, ",,")?,
            }
        }
        out.flush()?;
        if self.truncated {
            return Err(io::Error::other(
                "ENGINE_FRAME_CAPTURE reached 180000 intervals, only the first 180000 were saved",
            ));
        }
        Ok(())
    }
}
