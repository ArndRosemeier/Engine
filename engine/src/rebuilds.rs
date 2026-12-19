//! The rebuild meter: which of the renderer's tables were made anew this
//! frame.
//!
//! A table here is something the renderer derives from the scene and keeps
//! between frames: the draw sources, the shadow casters' rows, the layout
//! of the instanced batches. Making one anew costs time in step with the
//! whole scene, so it belongs to a frame in which the scene changed as a
//! whole (new land, another space), never to a frame in which a few things
//! moved. A table that is made anew every frame of a steady scene is a
//! bug, and one that no single frame shows: each frame is only a little
//! slower. (Small life kept the instanced batches' layout new every frame
//! for weeks: 2 ms of every frame of a fight.)
//!
//! So every such place reports here, by name. The numbers are in
//! `ENGINE_CPU_TRACE` (`rebuilds: <table>`: share of frames), in the hitch
//! log (the `rebuilds` line of a slow frame) and in a verify run's report
//! (`rebuilds`: frames in all, and of the last [`STEADY_FRAMES`]).
//!
//! A new table in the renderer gets a [`Table`] and a `note` where it is
//! made anew.

/// The frames at the end of a verify run that count as steady: loading and
/// the first sight of the scene are over.
pub const STEADY_FRAMES: usize = 60;

/// A table the renderer keeps between frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// Everything brought over from the world anew (a change the change
    /// lists do not carry).
    FullSync,
    /// Which mesh draws with which pipeline.
    DrawSources,
    /// Which mesh casts a shadow, and the casting batches.
    ShadowSources,
    /// The plain meshes' rows on the GPU.
    GpuScene,
    /// The shadow casters' rows on the GPU.
    ShadowScene,
    /// Which entity's places lie where in which instanced batch.
    BatchSlots,
    /// Order, descriptors and draw buckets of the instanced batches.
    BatchLayout,
    /// The instanced batches' cull jobs (cheap, but every batch is read).
    BatchJobs,
    /// The static shadow layers, drawn again in full.
    StaticShadows,
    /// The surface table on the card, grown (made bigger and sent again).
    SurfacePalette,
}

impl Table {
    pub const ALL: [Table; 10] = [
        Table::FullSync,
        Table::DrawSources,
        Table::ShadowSources,
        Table::GpuScene,
        Table::ShadowScene,
        Table::BatchSlots,
        Table::BatchLayout,
        Table::BatchJobs,
        Table::StaticShadows,
        Table::SurfacePalette,
    ];

    /// The name in the trace, the hitch log and the report.
    pub fn name(self) -> &'static str {
        match self {
            Table::FullSync => "full sync",
            Table::DrawSources => "draw sources",
            Table::ShadowSources => "shadow sources",
            Table::GpuScene => "mesh rows",
            Table::ShadowScene => "shadow rows",
            Table::BatchSlots => "batch slots",
            Table::BatchLayout => "batch layout",
            Table::BatchJobs => "batch jobs",
            Table::StaticShadows => "static shadows",
            Table::SurfacePalette => "surface table",
        }
    }

    fn trace_row(self) -> &'static str {
        match self {
            Table::FullSync => "rebuilds: full sync",
            Table::DrawSources => "rebuilds: draw sources",
            Table::ShadowSources => "rebuilds: shadow sources",
            Table::GpuScene => "rebuilds: mesh rows",
            Table::ShadowScene => "rebuilds: shadow rows",
            Table::BatchSlots => "rebuilds: batch slots",
            Table::BatchLayout => "rebuilds: batch layout",
            Table::BatchJobs => "rebuilds: batch jobs",
            Table::StaticShadows => "rebuilds: static shadows",
            Table::SurfacePalette => "rebuilds: surface table",
        }
    }
}

/// How often each table was made anew in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rebuilds {
    counts: [u32; Table::ALL.len()],
}

impl Rebuilds {
    /// A table was made anew.
    pub fn note(&mut self, table: Table) {
        self.counts[table as usize] += 1;
    }

    /// How often `table` was made anew.
    pub fn of(&self, table: Table) -> u32 {
        self.counts[table as usize]
    }

    /// The trace's rows: a name, and 1 when the table was made anew this
    /// frame (so the average is the share of frames).
    pub(crate) fn rows(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        Table::ALL
            .into_iter()
            .map(|t| (t.trace_row(), f64::from(u8::from(self.of(t) > 0))))
    }

    /// One line for the hitch log: the tables made anew, or "none".
    pub fn line(&self) -> String {
        let names: Vec<&str> = Table::ALL
            .into_iter()
            .filter(|&t| self.of(t) > 0)
            .map(Table::name)
            .collect();
        if names.is_empty() {
            "none".to_owned()
        } else {
            names.join(", ")
        }
    }
}

/// A verify run's rebuilds: per table, the frames it was made anew in, in
/// all and among the last [`STEADY_FRAMES`].
#[derive(Clone, Debug, Default)]
pub(crate) struct RebuildLog {
    frames: [u32; Table::ALL.len()],
    recent: std::collections::VecDeque<Rebuilds>,
}

/// One table's line in a verify report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct RebuildCount {
    /// Frames of the whole run in which the table was made anew.
    pub frames: u32,
    /// The same among the run's last frames (at most [`STEADY_FRAMES`]):
    /// more than a few says a steady scene keeps making it anew.
    pub of_last_60: u32,
}

impl RebuildLog {
    pub(crate) fn add(&mut self, frame: &Rebuilds) {
        for t in Table::ALL {
            self.frames[t as usize] += u32::from(frame.of(t) > 0);
        }
        if self.recent.len() == STEADY_FRAMES {
            self.recent.pop_front();
        }
        self.recent.push_back(*frame);
    }

    /// The tables that were made anew at all, by name.
    pub(crate) fn report(&self) -> std::collections::BTreeMap<&'static str, RebuildCount> {
        Table::ALL
            .into_iter()
            .filter(|&t| self.frames[t as usize] > 0)
            .map(|t| {
                let recent = self.recent.iter().filter(|f| f.of(t) > 0).count();
                let count = RebuildCount {
                    frames: self.frames[t as usize],
                    of_last_60: u32::try_from(recent).expect("at most 60 frames"),
                };
                (t.name(), count)
            })
            .collect()
    }
}

/// A table made anew in this many of a run's last [`STEADY_FRAMES`] frames
/// is paid for in every frame: a verify run fails on it. (Streaming and a
/// start burst make a table anew now and then, never nearly every frame.)
pub(crate) const EVERY_FRAME: usize = 54;

/// The switch that names tables a verify run may make anew every frame,
/// by their names in the report, separated by commas.
pub(crate) const ALLOW: &str = "ENGINE_VERIFY_REBUILDS";

impl RebuildLog {
    /// What a verify run has to say about the tables: one problem for each
    /// that was still made anew in nearly every frame at the run's end,
    /// unless `allowed` names it, and one for a name in `allowed` that is
    /// no table's (a typo would allow nothing and hide that it does).
    pub(crate) fn problems(&self, allowed: &str) -> Vec<String> {
        let allowed: Vec<&str> = allowed
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .collect();
        let mut problems: Vec<String> = allowed
            .iter()
            .filter(|name| Table::ALL.iter().all(|t| t.name() != **name))
            .map(|name| {
                let known: Vec<&str> = Table::ALL.iter().map(|t| t.name()).collect();
                format!(
                    "{ALLOW} names {name:?}, which is no table (the tables: {})",
                    known.join(", ")
                )
            })
            .collect();
        if self.recent.len() < STEADY_FRAMES {
            return problems;
        }
        for t in Table::ALL {
            let recent = self.recent.iter().filter(|f| f.of(t) > 0).count();
            if recent >= EVERY_FRAME && !allowed.contains(&t.name()) {
                problems.push(format!(
                    "the renderer made its table {:?} anew in {recent} of the last \
                     {STEADY_FRAMES} frames: a steady scene makes none anew, so something \
                     tells it every frame that it changed (ENGINE_CPU_TRACE=1 shows the \
                     cost; {ALLOW}={:?} allows it for a run that means to)",
                    t.name(),
                    t.name()
                ));
            }
        }
        problems
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_tells_a_start_burst_from_a_table_made_anew_every_frame() {
        let mut log = RebuildLog::default();
        for frame in 0..200 {
            let mut r = Rebuilds::default();
            if frame < 3 {
                r.note(Table::DrawSources);
                r.note(Table::DrawSources);
            }
            r.note(Table::BatchLayout);
            assert_eq!(r.line().contains("draw sources"), frame < 3);
            log.add(&r);
        }
        let report = log.report();
        assert_eq!(report.len(), 2);
        let at_start = RebuildCount {
            frames: 3,
            of_last_60: 0,
        };
        assert_eq!(report["draw sources"], at_start);
        let every_frame = RebuildCount {
            frames: 200,
            of_last_60: 60,
        };
        assert_eq!(report["batch layout"], every_frame);
        assert_eq!(Rebuilds::default().line(), "none");
        // The run fails on the table made anew every frame, by name, and
        // not on the start burst; a named allowance lets it pass, and a
        // name that is no table's is itself a problem.
        let problems = log.problems("");
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("\"batch layout\""), "{problems:?}");
        assert_eq!(
            log.problems("draw sources, batch layout"),
            Vec::<String>::new()
        );
        let typo = log.problems("batch layouts");
        assert_eq!(typo.len(), 2, "{typo:?}");
        assert!(typo[0].contains("is no table"), "{typo:?}");
    }

    #[test]
    fn a_short_run_and_a_table_made_anew_now_and_then_pass() {
        let mut short = RebuildLog::default();
        let mut streaming = RebuildLog::default();
        for frame in 0..200 {
            let mut r = Rebuilds::default();
            r.note(Table::BatchJobs);
            if frame < STEADY_FRAMES - 1 {
                short.add(&r);
            }
            // Something streams in every other frame: not every frame.
            if frame % 2 == 0 {
                streaming.add(&r);
            } else {
                streaming.add(&Rebuilds::default());
            }
        }
        assert_eq!(short.problems(""), Vec::<String>::new());
        assert_eq!(streaming.problems(""), Vec::<String>::new());
    }
}
