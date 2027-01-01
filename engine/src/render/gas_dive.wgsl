// A gas giant from among its clouds (space_sky.wgsl, which comes before
// this): two decks with clear air between them, marched as real volume at
// half the picture's width and height. Lengths are kilometres here.

@group(0) @binding(9) var cloud_tex: texture_3d<f32>;
@group(0) @binding(10) var cloud_smp: sampler;

// The top of the highest towers, the decks, and where it is dark and dense.
const TOP: f32 = 85.0;
const UPPER: f32 = -22.0;
const LOWER_TOP: f32 = -52.0;
const LOWER: f32 = -92.0;
const DEEP: f32 = -150.0;

struct Puff {
    // How thick it is, and its colour.
    thick: f32,
    col: vec3<f32>,
};

// What the cubes know of the gas over a place.
struct Wide {
    // Belt, third, storm.
    look: vec3<f32>,
    // How far the wind has pulled the heaps of cloud here, kilometres.
    pull: vec3<f32>,
};

fn gas_wide(p: vec3<f32>) -> Wide {
    let wind = textureSampleLevel(gas_wind, glow_smp, p, 0.0).xyz;
    let q = normalize(p - wind * s.gas.y);
    var out: Wide;
    out.look = textureSampleLevel(gas_look_a, glow_smp, q, 0.0).xyz * s.gas.z
        + textureSampleLevel(gas_look_b, glow_smp, q, 0.0).xyz * s.gas.w;
    out.pull = wind * (0.085 * (s.dive.w - s.dive.z));
    return out;
}

// The clouds at `a` (from the eye, in the planet's axes) `h` high, where
// `wide` is the gas there. `cell` is how large a pixel is.
fn puff(pl: Planet, a: vec3<f32>, h: f32, known: Wide, cell: f32, fine: bool) -> Puff {
    let wide = known.look;
    var out: Puff;
    out.thick = 0.0;
    out.col = vec3<f32>(0.0);
    if h > TOP {
        return out;
    }
    let at = s.dive_eye.xyz + a;
    let upper = h > UPPER;
    if !upper && (h > LOWER_TOP || h < LOWER) {
        return out;
    }
    let heaps = textureSampleLevel(cloud_tex, cloud_smp, (at - known.pull) * vec3<f32>(1.0, 2.0, 1.0) / 1024.0 + 0.37, 0.0);
    let heap = heaps.r * 0.65 + heaps.g * 0.35;
    var cover: f32;
    var hf: f32;
    var tall: f32;
    if upper {
        // Full over the zones, torn open over the belts, towering in storms.
        cover = clamp(0.98 - 0.95 * smoothstep(0.10, 0.85, wide.x) + 0.3 * wide.z + (heap - 0.5) * 1.3, 0.0, 1.0);
        hf = (h - UPPER) / (TOP - UPPER);
        let tower = smoothstep(0.50, 0.80, heaps.g * 0.55 + heaps.r * 0.45);
        tall = 0.20 + 0.16 * cover + 0.64 * tower * cover;
        out.col = mix(pl.low.rgb, pl.high.rgb, clamp(wide.y + (heap - 0.5) * 0.6, 0.0, 1.0));
        out.col = mix(out.col, pl.mid.rgb, smoothstep(0.35, 1.0, wide.x) * 0.6);
        out.col = mix(out.col, pl.storm.rgb, wide.z * 0.85);
    } else {
        cover = clamp(0.55 + (heap - 0.5) * 2.2, 0.0, 1.0);
        hf = (h - LOWER) / (LOWER_TOP - LOWER);
        tall = 0.45 + 0.55 * cover;
        out.col = mix(pl.mid.rgb, pl.high.rgb, 0.35 * heaps.b) * 0.8;
    }
    if cover <= 0.01 || hf >= tall {
        return out;
    }
    let shape = smoothstep(0.0, 0.10, hf) * (1.0 - smoothstep(tall * 0.55, tall, hf));
    let blur = smoothstep(8.0, 40.0, cell);
    let base = mix(textureSampleLevel(cloud_tex, cloud_smp, at / 256.0, 0.0).r, 0.62, blur);
    var d = clamp((base * shape - (1.0 - cover) * 0.9) / max(cover, 0.05), 0.0, 1.0);
    d = mix(d, cover * shape * 0.5, blur);
    if fine && d > 0.001 && cell < 2.5 {
        let w = textureSampleLevel(cloud_tex, cloud_smp, at / 64.0, 0.0).gba;
        var puffs = w.x * 0.6 + w.y * 0.27 + w.z * 0.13;
        if cell < 0.6 {
            let n = textureSampleLevel(cloud_tex, cloud_smp, at / 8.0, 0.0).gba;
            puffs = mix(puffs, n.x * 0.6 + n.y * 0.27 + n.z * 0.13, 0.40 * (1.0 - smoothstep(0.15, 0.6, cell)));
        }
        let eat = (1.0 - puffs) * 0.74 * (1.0 - smoothstep(0.8, 2.5, cell));
        d = clamp((d - eat) / (1.0 - eat), 0.0, 1.0);
    }
    out.thick = d;
    return out;
}

// How dense the clear gas is: the share of light it throws about in a km.
fn gas_haze(h: f32) -> f32 {
    return exp(clamp(-h / 34.0, -4.0, 5.0)) / 700.0;
}

fn lobe(c: f32, lean: f32) -> f32 {
    return (1.0 - lean * lean) / pow(max(1.0 + lean * lean - 2.0 * lean * c, 1e-3), 1.5);
}

// Lightning in the lower deck: how bright the clouds at `at` stand in it.
fn flash(at: vec3<f32>, h: f32) -> f32 {
    let size = 256.0;
    let c = floor(at / size);
    let time = s.dive_up.w * 1.4;
    let k = cell(c + vec3<f32>(0.0, floor(time) * 7.0, 0.0), 311.0);
    if k.x > 0.16 {
        return 0.0;
    }
    let mid = (c + 0.3 + 0.4 * cell(c, 312.0)) * size;
    let off = at - mid;
    let side = dot(off, off) / (26.0 * 26.0) + (h + 70.0) * (h + 70.0) / (30.0 * 30.0);
    let t = fract(time);
    let on = step(k.y * 0.7, t) * exp(-(t - k.y * 0.7) * 16.0) * (0.6 + 0.4 * sin(t * 190.0));
    return on * exp(-side * 0.5) * 9.0;
}

@fragment
fn fs_dive(v: VsOut) -> @location(0) vec4<f32> {
    let d = normalize(s.right.xyz * v.ndc.x * s.lens.x * s.lens.y + s.up.xyz * v.ndc.y * s.lens.x
        + s.forward.xyz);
    let pl = s.planets[i32(s.gas.x)];
    let r0 = s.dive.w;
    let h0 = s.dive.z;
    let radius = r0 - h0;
    let mu = dot(s.dive_up.xyz, d);
    // Where the way comes in, and where it leaves or ends.
    let low = r0 * r0 * (1.0 - mu * mu);
    let over = radius + TOP;
    let gap = over * over - low;
    if gap <= 0.0 || (h0 > TOP && mu > 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    var t = 0.0;
    // (r0 - over) = h0 - TOP, kept apart or f32 loses the metres.
    let above = (h0 - TOP) * (r0 + over);
    let root = sqrt(gap);
    if h0 > TOP {
        t = above / (-mu * r0 + root);
    }
    let end = -mu * r0 + root;
    let axes = mat3x3<f32>(pl.ax.xyz, pl.ay.xyz, pl.az.xyz);
    let way = d * axes;
    let up = s.dive_up.xyz * axes;
    let sun = s.suns[0];
    let has_sun = s.count.x > 0.0;
    let to_sun = sun.to.xyz * axes;
    let c = dot(d, sun.to.xyz);
    let glare = min(0.45 * lobe(c, -0.15) + 0.55 * lobe(c, 0.72), 4.0);
    let pixel = s.lens.z * 2.0;
    // A little noise in the first step hides the layers of the march.
    let px = vec2<f32>(v.clip.xy);
    let jitter = fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
    var light = vec3<f32>(0.0);
    var clear = 1.0;
    var first = true;
    var near = 0;
    let warm = pl.low.rgb * 0.6 + pl.mid.rgb * 0.4;
    for (var i = 0; i < 170; i++) {
        let r = sqrt(max(r0 * r0 + 2.0 * r0 * mu * t + t * t, 1.0));
        let h = h0 + (2.0 * r0 * mu * t + t * t) / (r + r0);
        if h < DEEP || t >= end || clear < 0.012 {
            break;
        }
        let slope = abs((r0 * mu + t) / r);
        var dt = clamp(min(0.35 + t * 0.03, 5.5 / max(slope, 0.015)), 0.3, 120.0);
        // Once in a cloud one looks closer.
        if near > 0 {
            dt *= 0.45;
        }
        if first {
            t += dt * jitter;
            first = false;
            continue;
        }
        let a = way * t;
        let p = normalize(up * r0 + a);
        let cell_km = pixel * t;
        let wide = gas_wide(p);
        let cloud = puff(pl, a, h, wide, cell_km, true);
        if cloud.thick > 0.0 && near == 0 {
            near = 6;
            // The edge lies somewhere in the last step: go back for it.
            t -= dt * (0.25 + 0.6 * jitter);
            continue;
        }
        near = select(near - 1, 6, cloud.thick > 0.0);
        near = max(near, 0);
        let haze = gas_haze(h);
        let thick = cloud.thick * 0.42 + haze;
        // What is left of the sun here.
        var sunny = vec3<f32>(0.0);
        var sky = vec3<f32>(0.0);
        if has_sun {
            let m = dot(p, to_sun);
            let day = smoothstep(-0.10, 0.10, m);
            if day > 0.0 {
                var od = 0.0;
                if cloud.thick > 0.0 || h < 10.0 {
                    var step = 2.2;
                    var go = 0.0;
                    for (var k = 0; k < 4; k++) {
                        go += step;
                        let b = a + to_sun * go;
                        let hb = h + go * m;
                        od += puff(pl, b, hb, wide, max(cell_km, 0.8), false).thick * 0.42 * step;
                        step *= 2.3;
                    }
                }
                let air = gas_haze(h) * 34.0 / max(m + 0.06, 0.06);
                let red = exp(-air * vec3<f32>(0.35, 0.62, 1.15));
                let sun_col = sun.col.rgb * day * red * SUNLIT;
                // Light thrown about many times goes deeper than the sun's own.
                let level = 0.30 + 0.70 * max(m, 0.0);
                sunny = sun_col * level
                    * (0.80 * exp(-od) * glare + 0.36 * exp(-od * 0.25) + 0.12 * exp(-od * 0.05));
                let deep = exp(min(h - 10.0, 0.0) / 46.0);
                sky = sun.col.rgb * day * SUNLIT * (0.06 + 0.12 * max(m, 0.0)) * deep;
            }
        }
        var got = (sunny + sky) * (cloud.col * cloud.thick * 0.42 + warm * haze * 0.9) / max(thick, 1e-6);
        if h < -20.0 {
            got += vec3<f32>(0.62, 0.68, 1.0) * flash(s.dive_eye.xyz + a, h) * (0.15 + cloud.thick);
        }
        let stops = 1.0 - exp(-thick * dt);
        light += clear * stops * got;
        clear *= 1.0 - stops;
        t += dt;
    }
    let r = sqrt(max(r0 * r0 + 2.0 * r0 * mu * t + t * t, 1.0));
    if h0 + (2.0 * r0 * mu * t + t * t) / (r + r0) < DEEP + 1.0 {
        // All that lies deeper is dark.
        clear = 0.0;
    }
    return vec4<f32>(light, clear);
}
