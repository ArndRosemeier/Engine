//! How snow lies on things under the open sky, in WGSL
//! ([`crate::snow_cover::SnowCover`]): one copy for the scene's shader and
//! for the ground's own stones and litter, so a pebble carries the snow the
//! boulder beside it does.

/// `snow_here`, `snow_lies` and `snow_colour`, for a shader whose uniform
/// `owner` holds `snow_at` and `snow_map`, with `noise` as its smooth noise
/// over the world (0..1).
pub(crate) fn snow_wgsl(owner: &str, noise: &str) -> String {
    SNOW_WGSL.replace("OWNER", owner).replace("NOISE", noise)
}

const SNOW_WGSL: &str = r#"
// ---- Snow under the open sky (World::set_snow_cover) ----

fn snow_point(at: vec2<u32>) -> f32 {
    let k = at.y * 8u + at.x;
    return f32((OWNER.snow_map[k / 16u][(k / 4u) % 4u] >> ((k % 4u) * 8u)) & 255u) / 255.0;
}

// How much snow lies on the land here, 0 bare to 1 deep (SnowCover::at).
fn snow_here(xz: vec2<f32>) -> f32 {
    if OWNER.snow_at.w <= 0.0 {
        return 0.0;
    }
    let g = clamp((xz - OWNER.snow_at.xy) * OWNER.snow_at.z, vec2<f32>(0.0), vec2<f32>(7.0));
    let i = min(vec2<u32>(g), vec2<u32>(6u));
    let f = g - vec2<f32>(i);
    let low = mix(snow_point(i), snow_point(i + vec2<u32>(1u, 0u)), f.x);
    let high = mix(snow_point(i + vec2<u32>(0u, 1u)), snow_point(i + vec2<u32>(1u, 1u)), f.x);
    return mix(low, high, f.y);
}

// How many metres a pixel covers on a surface seen at `seen_p` (from the eye).
fn pixel_foot(seen_p: vec3<f32>) -> f32 {
    return max(length(dpdx(seen_p)), length(dpdy(seen_p)));
}

// What is left of a grain with `per_m` grains to the metre where a pixel
// covers `foot` metres: none once a pixel holds a whole grain, or far
// slopes are a grey noise that boils as one moves.
fn snow_grain_seen(per_m: f32, foot: f32) -> f32 {
    return 1.0 - smoothstep(0.25, 0.8, foot * per_m);
}

// How far snow hides a surface that looks `up` (its normal's y), where
// `amount` lies: first the level tops, then ever steeper faces, its edge
// broken into drifts. `foot`: the metres a pixel covers there.
fn snow_lies(amount: f32, up: f32, p: vec3<f32>, foot: f32) -> f32 {
    if amount <= 0.0 {
        return 0.0;
    }
    let seen = vec2<f32>(snow_grain_seen(1.3, foot), snow_grain_seen(5.7, foot));
    let drift = (NOISE(p * 1.3) - 0.5) * 0.6 * seen.x
        + (NOISE(p * 5.7 + vec3<f32>(3.0, 8.0, 1.0)) - 0.5) * 0.4 * seen.y;
    // Drifts too small to see make the edge a soft one: snow and rock mixed.
    let mixed = dot(vec2<f32>(0.1, 0.06), 1.0 - seen);
    let least = mix(1.02, 0.3, amount);
    return smoothstep(least - 0.08 - mixed, least + 0.14 + mixed, up + drift * 0.55) * min(amount * 4.0, 1.0);
}

// Old snow: white, a breath of blue, wind-packed in places.
fn snow_colour(p: vec3<f32>, foot: f32) -> vec3<f32> {
    let packed = (NOISE(p * 0.8 + vec3<f32>(1.0, 6.0, 4.0)) - 0.5) * snow_grain_seen(0.8, foot);
    return vec3<f32>(0.76, 0.81, 0.88) * (1.0 + 0.2 * packed);
}
"#;
