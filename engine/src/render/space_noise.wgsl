// Noise for what is drawn of open space: space_sky.wgsl and nebula.wgsl.

fn mix3(v: vec3<u32>) -> vec3<u32> {
    // pcg3d (Jarzynski and Olano 2020).
    var n = v * 1664525u + 1013904223u;
    n.x += n.y * n.z;
    n.y += n.z * n.x;
    n.z += n.x * n.y;
    n = n ^ (n >> vec3<u32>(16u));
    n.x += n.y * n.z;
    n.y += n.z * n.x;
    n.z += n.x * n.y;
    return n;
}

fn cell(i: vec3<f32>, seed: f32) -> vec3<f32> {
    let u = bitcast<vec3<u32>>(vec3<i32>(i)) + vec3<u32>(u32(seed) * 7919u);
    return vec3<f32>(mix3(u) >> vec3<u32>(8u)) / 16777215.0;
}

// Value noise, -1..1, and its slope in yzw.
fn noise_d(p: vec3<f32>, seed: f32) -> vec4<f32> {
    let i = floor(p);
    let f = p - i;
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let dw = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = cell(i, seed).x;
    let b = cell(i + vec3<f32>(1.0, 0.0, 0.0), seed).x;
    let c = cell(i + vec3<f32>(0.0, 1.0, 0.0), seed).x;
    let d = cell(i + vec3<f32>(1.0, 1.0, 0.0), seed).x;
    let e = cell(i + vec3<f32>(0.0, 0.0, 1.0), seed).x;
    let g = cell(i + vec3<f32>(1.0, 0.0, 1.0), seed).x;
    let h = cell(i + vec3<f32>(0.0, 1.0, 1.0), seed).x;
    let k = cell(i + vec3<f32>(1.0, 1.0, 1.0), seed).x;
    let k1 = b - a;
    let k2 = c - a;
    let k3 = e - a;
    let k4 = a - b - c + d;
    let k5 = a - c - e + h;
    let k6 = a - b - e + g;
    let k7 = -a + b + c - d + e - g - h + k;
    let v = a + k1 * w.x + k2 * w.y + k3 * w.z + k4 * w.x * w.y + k5 * w.y * w.z
        + k6 * w.z * w.x + k7 * w.x * w.y * w.z;
    let g3 = dw * vec3<f32>(
        k1 + k4 * w.y + k6 * w.z + k7 * w.y * w.z,
        k2 + k5 * w.z + k4 * w.x + k7 * w.z * w.x,
        k3 + k6 * w.x + k5 * w.y + k7 * w.x * w.y);
    return vec4<f32>(v * 2.0 - 1.0, g3 * 2.0);
}

// Each octave is turned, or the lattice shows as a grid over the globe.
const TURN: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.00, 0.80, 0.60),
    vec3<f32>(-0.80, 0.36, -0.48),
    vec3<f32>(-0.60, -0.48, 0.64));

// Octaves of noise from `p` down to what a pixel of width `foot` still
// shows, and the slope. An octave fades out, it is never switched off.
fn fbm_d(p0: vec3<f32>, seed: f32, octaves: i32, gain: f32, foot: f32) -> vec4<f32> {
    var p = p0;
    var amp = 0.5;
    var scale = 1.0;
    var back = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < octaves; i++) {
        let seen = 1.0 - smoothstep(0.25, 0.7, foot * scale);
        if seen <= 0.0 {
            break;
        }
        let n = noise_d(p, seed + f32(i));
        sum += amp * seen * vec4<f32>(n.x, back * n.yzw * scale);
        amp *= gain;
        scale *= 2.03;
        p = TURN * p * 2.03;
        back = back * transpose(TURN);
    }
    return sum;
}

fn fbm(p: vec3<f32>, seed: f32, octaves: i32, gain: f32, foot: f32) -> f32 {
    return fbm_d(p, seed, octaves, gain, foot).x;
}
