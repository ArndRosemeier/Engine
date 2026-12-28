use super::*;

// Plume dimensions follow impact speed. Two bounded emitters per fall,
// independent of the number of strips in the curtain.
pub(super) fn impact(s: Waterfall, at: Vec3) -> ([ParticleEmitter; 2], [FxVolume; 2]) {
    let v = (s.duration() * GRAVITY).min(42.);
    // At garden scale a fixed spray floor can engulf the entire sheet.
    // Drift reaches 3.02 radii above the pool. Leave the top third clear.
    // What drips off a wheel or a plank, or breaks on one, raises less.
    let share = if s.ends == Ends::POOLS { 1. } else { 0.6 };
    let r = ((v * 0.17).min(0.55 * s.width))
        .max(0.7 * s.width.min(1.))
        .min(s.drop_m * 0.22)
        * share;
    let forward = s.forward();
    let side = Vec3::Y.cross(forward);
    let white = rgb(222, 242, 250);
    let emit = ParticleEmitter::new(at + Vec3::Y * 0.18)
        .with_shape(ParticleShape::Plane)
        .with_orientation_xz(s.direction)
        .with_spread(Vec3::new(s.width * 0.48, 0.12, r * 0.53))
        .with_blend(ParticleBlend::Alpha)
        .with_lighting(0.6)
        .with_size_variation(0.61)
        .with_color(white.with_alpha(0.64))
        .with_secondary_color(white.with_alpha(0.));
    let drops = emit
        .with_seed(s.seed)
        .with_velocity((Vec3::Y * 0.27 + forward * 0.11) * v)
        .with_velocity_jitter(Vec3::new(0.16, 0.18, 0.16) * v)
        .with_acceleration(-Vec3::Y * GRAVITY)
        .with_size(0.022 + 0.009 * r)
        .with_velocity_stretch(0.014)
        .with_rate((s.width * 49.).min(2300.))
        .with_size_over_life(SizeOverLife::FadeInOut)
        .with_lifetime(0.065 * v);
    let plumes = emit
        .with_seed(s.seed ^ 3893)
        .with_velocity((Vec3::Y * 0.13 + forward * 0.08) * v)
        .with_velocity_jitter(Vec3::new(0.07, 0.12, 0.08) * v)
        .with_acceleration(-Vec3::Y * 2.)
        .with_size(r * 0.143)
        .with_color(white.with_alpha(0.17 * share))
        .with_silhouette(ParticleSilhouette::Puff)
        .with_size_over_life(SizeOverLife::Expand)
        .with_rate((s.width * 6.).min(240.))
        .with_lifetime(1.45);
    let foot = FxVolume::smoke(at + Vec3::Y * r * 0.32, r, white)
        .capsule(side, s.width * 0.91)
        .seed(s.seed)
        .density(0.45 * share)
        .flow(Vec3::Y * 3. + forward * 1.35)
        .turbulence(0.81)
        .erosion(0.48);
    let drift = FxVolume::smoke(at + (Vec3::Y * 0.92 + forward * 0.8) * r, 2.1 * r, white)
        .capsule(side, s.width * 0.67)
        .seed(s.seed ^ 733)
        .density(0.16 * share)
        .opacity(0.51)
        .flow(Vec3::Y * 1.5 + forward * 2.7 + side * 0.65)
        .turbulence(0.72)
        .erosion(0.6);
    ([drops, plumes], [foot, drift])
}
