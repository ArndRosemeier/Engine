//! The shape of the generated land in WGSL: its noise and its height field.
//! The ground, its shadow, the horizon map, the grass and the sward's colour
//! all read this one copy, so none can stand on another land than the rest.
//!
//! On the CPU it is [`crate::proc_terrain::sample_field`], number for number.

/// The land's noise (`hash21`, `value_noise`, `fbm2`) and `land_field`, its
/// height at a spot under `LandRules`.
macro_rules! land_wgsl {
    () => {
        concat!(
            r#"
fn hash21(ix: i32, iy: i32, seed: u32) -> f32 {
    var n = u32(ix) * 1597334677u + u32(iy) * 3812015801u + seed * 2747636419u;
    n = n ^ (n >> 16u);
    n = n * 2246822519u;
    n = n ^ (n >> 13u);
    return f32(n >> 8u) / 16777215.0;
}

fn value_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let ix = i32(i.x);
    let iy = i32(i.y);
    let a = hash21(ix, iy, seed);
    let b = hash21(ix + 1, iy, seed);
    let c = hash21(ix, iy + 1, seed);
    let d = hash21(ix + 1, iy + 1, seed);
    let v = a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
    return v * 2.0 - 1.0;
}

fn fbm2(p0: vec2<f32>, seed: u32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    var p = p0;
    var amp = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var o = 0u; o < octaves; o++) {
        sum += amp * value_noise(p, seed);
        norm += amp;
        amp *= gain;
        p *= lacunarity;
    }
    if norm > 0.0 {
        return sum / norm;
    }
    return 0.0;
}

"#,
            "const WATER_CLEARANCE: f32 = ",
            $crate::surface::water_clearance!(),
            ";\n",
            r#"
// What shapes the land (crate::terrain::TerrainRules).
struct LandRules {
    seed: u32,
    base_height: f32,
    hill_height: f32,
    hill_scale: f32,
    lake_scale: f32,
    lake_threshold: f32,
    water_level: f32,
};

struct HeightOut {
    height: f32,
    ground: f32,
    water_top: f32,
    water: f32,
};

// How much of a lake a spot is (0..1), before the threshold.
fn land_lake(xz: vec2<f32>, land: LandRules) -> f32 {
    let lake = fbm2(
        xz * land.lake_scale + vec2(17.0, 9.0),
        land.seed ^ 0xC0FFEEu,
        3u,
        2.0,
        0.55,
    );
    return lake * 0.5 + 0.5;
}

fn land_field(xz: vec2<f32>, land: LandRules) -> HeightOut {
    let n = fbm2(xz * land.hill_scale, land.seed, 5u, 2.1, 0.5);
    let h_raw = land.base_height + land.hill_height * n;
    let lake_t = land_lake(xz, land);
    let span = max(1.0 - land.lake_threshold, 1e-3);
    let basin = clamp((lake_t - land.lake_threshold) / span, 0.0, 1.0);
    let floor_h = max(h_raw, land.water_level);
    let carved = floor_h - basin * 3.5;
    let near_shore = floor_h <= land.water_level + 1.5;
    let in_basin = basin > 0.25 && near_shore;
    var ground = floor_h;
    var water_top = -1e30;
    var water = false;
    if in_basin {
        water_top = land.water_level;
        ground = min(carved, water_top - WATER_CLEARANCE - 0.001);
        water = true;
    }
    var height = ground;
    if water {
        height = water_top;
    } else if basin > 0.0 && near_shore {
        var t = clamp(basin / 0.25, 0.0, 1.0);
        t = t * t * (3.0 - 2.0 * t);
        height = mix(floor_h, land.water_level, t);
    }
    var out: HeightOut;
    out.height = height;
    out.ground = ground;
    out.water_top = water_top;
    out.water = select(0.0, 1.0, water);
    return out;
}
"#
        )
    };
}
pub(crate) use land_wgsl;
