// The long waves of a planet's sea, and the noise they are made of. The globe
// (globe.wgsl) and the sea laid near the eye (water_gpu.rs) both read this
// one copy, so the waves go on where one sea ends and the other begins.

fn hash2(c: vec2<u32>, salt: u32) -> u32 {
    var x = c.x * 0x9E3779B1u ^ (c.y * 0x85EBCA77u + salt);
    x ^= x >> 16u;
    x *= 0x21f0aaadu;
    x ^= x >> 15u;
    x *= 0x735a2d97u;
    return x ^ (x >> 15u);
}

fn corner(c: vec2<u32>, salt: u32, f: vec2<f32>) -> vec3<f32> {
    let h = hash2(c, salt);
    let d = vec2<f32>(f32(h & 65535u), f32(h >> 16u)) / 32767.5 - 1.0;
    return vec3<f32>(dot(d, f), d);
}

// Noise on a face's own lattice: cells in whole numbers, so it is as fine on
// the far side of the planet as anywhere. Value and slope per cell.
fn lattice_noise(cell: vec2<u32>, at: vec2<f32>, salt: u32) -> vec3<f32> {
    let low = floor(at);
    let f = at - low;
    let i = cell + vec2<u32>(vec2<i32>(low));
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let dw = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = corner(i, salt, f);
    let b = corner(i + vec2<u32>(1u, 0u), salt, f - vec2<f32>(1.0, 0.0));
    let c = corner(i + vec2<u32>(0u, 1u), salt, f - vec2<f32>(0.0, 1.0));
    let d = corner(i + vec2<u32>(1u, 1u), salt, f - vec2<f32>(1.0, 1.0));
    let lo = mix(a, b, w.x);
    let hi = mix(c, d, w.x);
    let all = mix(lo, hi, w.y);
    return vec3<f32>(all.x,
        all.y + dw.x * mix(b.x - a.x, d.x - c.x, w.y),
        all.z + dw.y * (hi.x - lo.x)) * 1.4;
}

// Waves of these many lengths lie over each other.
const SEA_WAVES: u32 = 5u;
// How steep each of them is.
const SEA_STEEP: f32 = 0.055;

fn sea_wave_m(i: u32) -> f32 {
    return 320.0 * pow(0.37, f32(i));
}

// How much of a wave shows where a pixel covers `pixel_m` of the sea.
fn sea_wave_seen(wave: f32, pixel_m: f32) -> f32 {
    return 1.0 - smoothstep(0.25, 0.6, pixel_m / wave);
}

// The slope of wave `i` at `at`, counted in waves from `cell`, after `t` seconds.
fn sea_wave(cell: vec2<u32>, at: vec2<f32>, i: u32, t: f32) -> vec2<f32> {
    let wave = sea_wave_m(i);
    let drift = t * sqrt(1.56 * wave) / wave * 0.5;
    return lattice_noise(cell, at + vec2<f32>(drift, drift * 0.6), 900u + i).yz * SEA_STEEP;
}
