// A nebula as a picture (crate::nebula): a march through its gas, once, tile
// by tile, into a square that space_sky.wgsl lays into the sky. rgb is its
// light, a what it lets by. space_noise.wgsl stands before this.
//
// All places are in its radii from its middle, where its hot stars are.

struct Cloud {
    // Where the eye is; the kind: 0 a nursery, 1 a shell, 2 a ring, 3 dark.
    eye: vec4<f32>,
    // The picture's axes in the nebula's own, w of `ahead`: half its width
    // at a distance of 1.
    right: vec4<f32>,
    up: vec4<f32>,
    ahead: vec4<f32>,
    // Hydrogen far from the stars, oxygen near them, the hot fronts of dust.
    // w: seed, dust, brightness.
    far_col: vec4<f32>,
    near_col: vec4<f32>,
    front_col: vec4<f32>,
    // A texel's width at distance 1.
    fine: vec4<f32>,
};

@group(0) @binding(0) var<uniform> c: Cloud;

struct Gas {
    // How much glowing gas, how much dust.
    glow: f32,
    dust: f32,
    // The skin of the dust, where light boils it off.
    front: f32,
};

fn ridge(v: f32) -> f32 {
    return max(1.0 - abs(v) * 3.4, 0.0);
}

// The noise of space_noise.wgsl off its lattice's own planes, which would
// show as straight edges through the middle.
fn own(p: vec3<f32>, seed: f32) -> vec3<f32> {
    return TURN * (TURN * p) + vec3<f32>(0.37, 0.71, 0.13) * (seed + 3.3);
}
fn bent(p: vec3<f32>, seed: f32) -> vec3<f32> {
    let q = own(p, seed);
    return vec3<f32>(noise_d(q, seed).x, noise_d(q + 17.3, seed).x, noise_d(q + 41.9, seed).x);
}
fn clouds(p: vec3<f32>, seed: f32, octaves: i32, gain: f32, foot: f32) -> f32 {
    return fbm(own(p, seed), seed, octaves, gain, foot);
}

// A bubble blown free by the stars in its middle, open towards -z, with
// fingers of dust that the light has not worn away yet.
fn nursery(p: vec3<f32>, foot: f32, near: bool) -> Gas {
    let seed = c.far_col.w;
    let r = max(length(p), 1e-3);
    let out_of = p / r;
    let bend = bent(p * 1.4, seed + 1.0);
    // It has no outline: it thins out, here sooner and there later.
    let large = clouds(p * 1.15 + bend * 0.15, seed + 2.0, 3, 0.55, 0.0);
    let edge = smoothstep(0.0, 0.50, 0.86 - r + large * 0.95) * (1.0 - smoothstep(0.82, 1.0, r));
    if edge <= 0.0 {
        return Gas(0.0, 0.0, 0.0);
    }
    // Fingers: lumps drawn out along the way from the stars. The lumps
    // shade what lies behind them, so they get longer, not rounder.
    let lump = clouds(p / (r + 0.16) * 2.9 + vec3<f32>(r * 1.3) + bend * 0.16, seed + 5.0, 4, 0.55, foot * 4.0);
    var rough = 0.0;
    if near {
        rough = clouds(p * 9.0 + bend * 0.9, seed + 9.0, 6, 0.60, foot * 9.0);
    }
    let open = smoothstep(0.35, -0.60, out_of.z);
    let depth = (r - 0.50 - 0.55 * open) * 0.85 + lump * (1.30 - 0.5 * open) + large * 0.25 + rough * 0.30 - 0.20;
    let skin = exp(-pow((depth + 0.015) / 0.038, 2.0)) * (0.6 + 1.2 * max(rough + 0.3, 0.0));
    let dust = smoothstep(0.0, 0.085, depth) * (0.45 + 1.1 * max(rough + 0.25, 0.0)) * edge;
    var glow = 0.0;
    if near {
        // Thin gas in the bubble: sheets seen edge on, as threads.
        let q = p * 2.7 + bend * 0.55;
        let warp = bent(q * 1.9, seed + 20.0) * 0.28;
        let a = ridge(clouds(q + warp, seed + 21.0, 7, 0.60, foot * 2.7));
        let b = ridge(clouds(q * 2.1 - warp + 5.0, seed + 31.0, 6, 0.60, foot * 6.0));
        let body = smoothstep(-0.30, 0.45, clouds(p * 2.0 + 9.0, seed + 41.0, 4, 0.55, foot * 2.0));
        glow = (0.05 + 2.3 * a * a * a + 1.7 * b * b * b) * (0.08 + body * body * 1.2) * edge * smoothstep(0.0, 0.3, r);
    }
    return Gas(glow, dust, skin * edge);
}

// What a star threw off when it burst: thin torn sheets on a shell.
fn shell(p: vec3<f32>, foot: f32) -> Gas {
    let seed = c.far_col.w;
    let r = max(length(p), 1e-3);
    let out_of = p / r;
    let bend = bent(p * 2.1, seed + 1.0);
    let lumps = clouds(out_of * 2.1, seed + 3.0, 4, 0.6, 0.0);
    let rim = 0.76 + 0.34 * lumps;
    let off = (r - rim) / 0.075;
    let thin = exp(-off * off) * (1.0 - smoothstep(0.9, 1.0, r));
    let inside = smoothstep(rim + 0.05, rim - 0.25, r);
    if thin < 0.004 && inside <= 0.0 {
        return Gas(0.0, 0.0, 0.0);
    }
    let q = p * 3.3 + bend * 0.45;
    let warp = bent(q * 1.9, seed + 20.0) * 0.30;
    let a = ridge(clouds(q + warp, seed + 21.0, 7, 0.60, foot * 3.3) * 1.5);
    let b = ridge(clouds(q * 2.3 - warp, seed + 31.0, 6, 0.60, foot * 7.6) * 1.5);
    let torn = smoothstep(-0.20, 0.30, lumps + bend.x * 0.5);
    let sharp = a * a * a;
    let glow = thin * (0.15 + torn) * (5.5 * sharp * sharp + 2.6 * b * b * b * b + 0.06)
        + inside * (0.03 + 1.3 * sharp * b * b);
    return Gas(glow, 0.05 * thin * torn * a, 0.0);
}

// The coat a dying star blew off, in two lobes round a bright ring.
fn ring(p: vec3<f32>, foot: f32) -> Gas {
    let seed = c.far_col.w;
    let bend = bent(p * 2.3, seed + 1.0);
    let q = p + bend * 0.055;
    let flat = length(q.xy);
    let waist = 0.40 + 0.34 * smoothstep(0.0, 0.8, abs(q.z));
    let r = length(vec2<f32>(flat, q.z * 0.62));
    let lobe = exp(-pow((r - waist) / 0.075, 2.0)) * (1.0 - smoothstep(0.55, 1.0, abs(q.z)));
    let belt = exp(-pow((flat - 0.43) / 0.065, 2.0) - pow(q.z / 0.16, 2.0));
    // Knots with tails that point away from the star.
    let out_of = p / max(length(p), 1e-3);
    let knots = ridge(clouds(out_of * 11.0 + vec3<f32>(length(p) * 1.3) + bend * 0.4, seed + 7.0, 5, 0.6, foot * 20.0) * 1.3);
    let hair = ridge(clouds(p * 6.0 + bend * 0.7, seed + 15.0, 6, 0.6, foot * 6.0) * 1.3);
    let patch_ = 0.55 + 0.9 * clouds(p * 2.4, seed + 25.0, 3, 0.5, 0.0);
    let halo = exp(-pow((length(p) + bend.x * 0.03 - 0.88) / 0.035, 2.0)) * (0.2 + hair * hair) * 0.16;
    let inside = 1.0 - smoothstep(waist - 0.16, waist, r);
    let glow = (lobe * 0.45 + belt * 1.6) * patch_ * (0.25 + 1.5 * hair * hair * hair + 1.3 * knots * knots * knots)
        + inside * (0.05 + 0.12 * hair) + halo;
    return Gas(max(glow, 0.0), belt * knots * knots * 0.5, 0.0);
}

// A cloud too cold to glow: it is seen by what it hides.
fn dark(p: vec3<f32>, foot: f32) -> Gas {
    let seed = c.far_col.w;
    let bend = bent(p * 1.7, seed + 1.0);
    let n = clouds(p * vec3<f32>(1.5, 2.2, 1.5) + bend * 0.35, seed + 3.0, 8, 0.60, foot * 2.0);
    let body = n * 1.5 + 0.34 - dot(p, p) * 1.15;
    return Gas(0.0, smoothstep(0.0, 0.40, body) * (0.3 + max(n, 0.0)) * 0.7, 0.0);
}

fn gas(p: vec3<f32>, foot: f32, near: bool) -> Gas {
    if c.eye.w < 0.5 {
        return nursery(p, foot, near);
    }
    if c.eye.w < 1.5 {
        return shell(p, foot);
    }
    if c.eye.w < 2.5 {
        return ring(p, foot);
    }
    return dark(p, foot);
}

// How much of the light of the stars in the middle comes to `p`.
fn star_light(p: vec3<f32>, foot: f32, start: f32) -> f32 {
    let r = length(p);
    let toward = -p / max(r, 1e-4);
    var deep = 0.0;
    var at = 0.0;
    var step = 0.007;
    for (var i = 0; i < 8; i++) {
        let mid = at + step * (0.5 + 0.5 * (start - 0.5));
        if mid > r {
            break;
        }
        deep += gas(p + toward * mid, foot + step * 0.4, i < 2).dust * step;
        at += step;
        step *= 1.75;
    }
    return exp(-deep * 62.0 * c.near_col.w);
}

struct VsOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: VsOut;
    out.clip = vec4<f32>(p[i], 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(v: VsOut) -> @location(0) vec4<f32> {
    let uv = v.clip.xy * c.fine.y * 2.0 - 1.0;
    let d = normalize(c.ahead.xyz + (c.right.xyz * uv.x - c.up.xyz * uv.y) * c.ahead.w);
    let eye = c.eye.xyz;
    let mid = -dot(eye, d);
    let past = eye + d * mid;
    let in_it = 1.0 - dot(past, past);
    if in_it <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let half_way = sqrt(in_it);
    let from_t = max(mid - half_way, 0.0);
    let to_t = mid + half_way;
    let start = cell(vec3<f32>(v.clip.xy, 3.0), 7.0).x;
    let steps = i32(c.fine.z);
    let step = 2.0 / f32(steps);
    var t = from_t + step * start;
    var free = vec3<f32>(1.0);
    var col = vec3<f32>(0.0);
    let dusty = c.near_col.w;
    var reached = 1.0;
    for (var i = 0; i < steps; i++) {
        if t > to_t || free.g < 0.01 {
            break;
        }
        let p = eye + d * t;
        let foot = c.fine.x * t;
        let g = gas(p, foot, true);
        if g.glow + g.dust + g.front > 0.002 {
            let r = length(p);
            let flow = (fbm(p * 1.3 + 31.0, c.far_col.w + 61.0, 2, 0.5, 0.0)) * 0.35;
            // Near the stars the light is hard enough for oxygen.
            var hard = smoothstep(0.66, 0.24, r + flow);
            if c.eye.w > 0.5 && c.eye.w < 1.5 {
                // What burst was not mixed: each rag glows in its own gas.
                hard = max(hard, smoothstep(-0.03, 0.10, flow));
            }
            var light = 1.0;
            if c.eye.w < 0.5 {
                // In clear gas it changes slowly: every third step will do.
                if g.front + g.dust > 0.02 || i % 3 == 0 {
                    reached = star_light(p, foot, start);
                }
                light = reached / (0.30 + r * r * 1.9);
            }
            let tint = mix(c.far_col.rgb, c.near_col.rgb, hard);
            // The brightest threads burn out towards white.
            var out = mix(tint, vec3<f32>(0.9), 0.12 * min(g.glow, 2.0)) * g.glow * (0.30 + 0.9 * light);
            // Where the light meets dust it boils off, glowing.
            let front = g.front * light;
            out += mix(c.front_col.rgb, c.near_col.rgb, 0.25 * hard) * front * 2.6;
            // And dust throws a little of the light all round back.
            out += g.dust * ((c.far_col.rgb * 0.5 + c.front_col.rgb) * light * 0.8 + c.far_col.rgb * 0.05 + vec3<f32>(0.022, 0.016, 0.014));
            if c.eye.w > 2.5 {
                out = g.dust * vec3<f32>(0.14, 0.085, 0.055);
            }
            let stops = (g.dust * 42.0 * dusty + g.glow * 0.15) * vec3<f32>(0.80, 1.0, 1.28);
            let by = exp(-stops * step);
            col += free * out * (1.0 - by) / max(stops, vec3<f32>(1e-4));
            free *= by;
        }
        t += step;
    }
    return vec4<f32>(col * c.front_col.w, dot(free, vec3<f32>(0.35, 0.4, 0.25)));
}
