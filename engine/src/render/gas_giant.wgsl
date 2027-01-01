// The gas of a giant on its way with the wind (crate::gas_giant): one pass
// for each face of a cube, one step of time each.

struct Flow {
    // Turns in one step, a whole number for the noise, a texel's angle, unused.
    step: vec4<f32>,
    // The lives the two pictures live, unused.
    lives: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Flow;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var wind: texture_cube<f32>;
@group(0) @binding(3) var start: texture_cube<f32>;
@group(0) @binding(4) var from_was: texture_cube<f32>;
@group(0) @binding(5) var gas_was: texture_cube<f32>;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) face: u32,
    // 1 or 2 where a picture begins its life, 0 where it goes on.
    @location(2) @interpolate(flat) born: u32,
};

@vertex
fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> Out {
    let p = vec2<f32>(f32((v << 1u) & 2u), f32(v & 2u));
    var out: Out;
    out.clip = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    out.at = vec2<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0);
    out.face = n % 6u;
    out.born = n / 6u;
    return out;
}

fn way(face: u32, s: f32, t: f32) -> vec3<f32> {
    var d = vec3<f32>(-s, -t, -1.0);
    switch face {
        case 0u: { d = vec3<f32>(1.0, -t, -s); }
        case 1u: { d = vec3<f32>(-1.0, -t, s); }
        case 2u: { d = vec3<f32>(s, 1.0, t); }
        case 3u: { d = vec3<f32>(s, -1.0, -t); }
        case 4u: { d = vec3<f32>(s, -t, 1.0); }
        default: {}
    }
    return normalize(d);
}

fn corner(i: vec3<f32>, seed: f32) -> f32 {
    var n = bitcast<vec3<u32>>(vec3<i32>(i)) + vec3<u32>(u32(seed) * 7919u);
    n = n * 1664525u + 1013904223u;
    n.x += n.y * n.z;
    n.y += n.z * n.x;
    n.z += n.x * n.y;
    n = n ^ (n >> vec3<u32>(16u));
    n.x += n.y * n.z;
    return f32(n.x >> 8u) / 8388607.5 - 1.0;
}

fn lumps(p: vec3<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (3.0 - 2.0 * f);
    let o = vec2<f32>(0.0, 1.0);
    let a = mix(corner(i, seed), corner(i + o.yxx, seed), w.x);
    let b = mix(corner(i + o.xyx, seed), corner(i + o.yyx, seed), w.x);
    let c = mix(corner(i + o.xxy, seed), corner(i + o.yxy, seed), w.x);
    let d = mix(corner(i + o.xyy, seed), corner(i + o.yyy, seed), w.x);
    return mix(mix(a, b, w.y), mix(c, d, w.y), w.z);
}

struct Gas {
    // Where it came from, less where it is; how much it was drawn out.
    @location(0) from_now: vec4<f32>,
    // Belt, third colour, storm colour.
    @location(1) gas: vec4<f32>,
};

@fragment
fn fs(v: Out) -> Gas {
    let p = way(v.face, v.at.x, v.at.y);
    let w = textureSampleLevel(wind, smp, p, 0.0).xyz;
    let half = normalize(p - w * u.step.x * 0.5);
    let q = normalize(p - textureSampleLevel(wind, smp, half, 0.0).xyz * u.step.x);
    let was = textureSampleLevel(from_was, smp, q, 0.0).xyz;
    var gas = textureSampleLevel(gas_was, smp, q, 0.0).xyz;
    var came = q + was;
    if v.born > 0u {
        came = p;
        gas = textureSampleLevel(start, smp, p, 0.0).xyz;
        // No two lives begin alike: fresh clouds well up in other places.
        let seed = u.step.y + 13.0 * select(u.lives.x, u.lives.y, v.born == 2u);
        let long = vec3<f32>(1.0, 3.2, 1.0);
        let up = lumps(p * 8.0 * long, seed) * 0.16 + lumps(p * 21.0 * long, seed + 1.0) * 0.26
            + lumps(p * 50.0 * long, seed + 2.0) * 0.30;
        gas.x += up * (0.35 + 0.65 * gas.x) * (1.0 - gas.z);
        gas.y += lumps(p * 14.0 * long, seed + 3.0) * 0.5 * (1.0 - gas.z);
        gas = clamp(gas, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let drawn = max(length(dpdx(came)), length(dpdy(came))) / u.step.z;
    var out: Gas;
    out.from_now = vec4<f32>(came - p, clamp(drawn, 1.0, 60.0));
    out.gas = vec4<f32>(gas, 1.0);
    return out;
}
