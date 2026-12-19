//! Driver-budget feedback for optional GPU detail. The game's logical scene
//! and collision always use the original assets.

/// Pressure on the driver's local memory budget (0 when unavailable).
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pressure {
    #[default]
    Normal,
    /// Prefer smaller new assets.
    Guarded,
    /// Start trimming existing resources.
    Tight,
    /// Reduce prefetch and retire distant detail aggressively.
    Critical,
    /// The driver can already be paging.
    Over,
}

impl Pressure {
    fn at(used: u64, budget: u64) -> Self {
        if budget == 0 {
            return Self::Normal;
        }
        match u128::from(used) * 100 / u128::from(budget) {
            0..85 => Self::Normal,
            85..90 => Self::Guarded,
            90..95 => Self::Tight,
            95..100 => Self::Critical,
            _ => Self::Over,
        }
    }

    fn ease(self) -> (u64, Self) {
        match self {
            Self::Over => (95, Self::Critical),
            Self::Critical => (90, Self::Tight),
            Self::Tight => (85, Self::Guarded),
            Self::Guarded => (80, Self::Normal),
            Self::Normal => (0, Self::Normal),
        }
    }

    pub(crate) fn texture_drop(self) -> u8 {
        match self {
            Self::Normal | Self::Guarded => 0,
            Self::Tight | Self::Critical => 1,
            Self::Over => 2,
        }
    }
}

#[derive(Default, Debug)]
pub(crate) struct MemoryBudget {
    used: u64,
    budget: u64,
    pending: u64,
    pub pressure: Pressure,
    calm: u8,
    /// The game's own ceiling in MiB (`World::set_vram_budget_mib`), below
    /// the driver's budget: a big card then behaves like a small one.
    pub cap_mib: Option<u64>,
}

impl MemoryBudget {
    /// The budget the engine saves against, in MiB: the driver's, or the
    /// game's ceiling where that is lower. Without a driver budget the
    /// ceiling stands alone, and `counted` (what the engine itself holds
    /// on the card) stands in for the driver's use. Returns (used, budget).
    pub fn effective(&self, used: u64, budget: u64, counted: u64) -> (u64, u64) {
        match self.cap_mib {
            None => (used, budget),
            Some(cap) if budget == 0 => (if used == 0 { counted } else { used }, cap),
            Some(cap) => (used, budget.min(cap)),
        }
    }

    // The next driver reading subsumes charges since the previous sample.
    // Rising pressure acts immediately. Require several consecutive low
    // readings and a five-point gap before returning one step of detail.
    pub fn sample(&mut self, used: u64, budget: u64) {
        self.used = used;
        self.budget = budget;
        self.pending = 0;
        let level = Pressure::at(used, budget);
        let (threshold, next) = self.pressure.ease();
        if budget == 0 || level >= self.pressure {
            self.pressure = level;
            self.calm = 0;
        } else if u128::from(used) * 100 < u128::from(budget) * u128::from(threshold) {
            self.calm += 1;
            if self.calm == 6 {
                self.pressure = next;
                self.calm = 0;
            }
        } else {
            self.calm = 0;
        }
    }

    pub fn forecast(&self, bytes: u64) -> Pressure {
        let added = self.pending.saturating_add(bytes).div_ceil(1 << 20);
        self.pressure
            .max(Pressure::at(self.used.saturating_add(added), self.budget))
    }

    pub fn charge(&mut self, bytes: u64) {
        self.pending = self.pending.saturating_add(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn upload_bursts_count_before_the_driver_catches_up() {
        let mut b = MemoryBudget::default();
        assert_eq!(b.forecast(u64::MAX), Pressure::Normal);
        b.sample(6000, 7188);
        assert_eq!(b.forecast(623 << 20), Pressure::Tight);
        b.charge(623 << 20);
        assert_eq!(b.forecast(600 << 20), Pressure::Over);
        b.sample(6948, 7188);
        assert_eq!(b.forecast(0), Pressure::Critical);
        b.sample(7758, 7188);
        for _ in 0..10 {
            b.sample(7000, 7188);
        }
        assert_eq!(b.pressure, Pressure::Over);
        for _ in 0..6 {
            b.sample(5000, 7188);
        }
        assert_eq!(b.pressure, Pressure::Critical);
        b.sample(0, 0);
        assert_eq!(b.pressure, Pressure::Normal);
    }

    #[test]
    fn a_ceiling_makes_a_big_card_save_like_a_small_one() {
        let mut b = MemoryBudget::default();
        assert_eq!(b.effective(3900, 12000, 3500), (3900, 12000));
        b.cap_mib = Some(4096);
        let (used, budget) = b.effective(3900, 12000, 3500);
        assert_eq!((used, budget), (3900, 4096));
        b.sample(used, budget);
        assert_eq!(b.pressure, Pressure::Critical);
        // A driver that tells nothing: the engine's own count is the use.
        assert_eq!(b.effective(0, 0, 3500), (3500, 4096));
        // A ceiling above the driver's budget changes nothing.
        assert_eq!(b.effective(3900, 3000, 3500), (3900, 3000));
    }
}
