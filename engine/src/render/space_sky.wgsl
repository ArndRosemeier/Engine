// Open space behind the scene (crate::space_sky): stars as small quads, then
// one full-screen pass for the galaxy's glow, the suns and the planets.
//
// Lengths of a planet are in its own radii, so f32 holds from a dot in the
// distance to a low orbit.

struct Planet {
    // Its middle seen from the eye; how much smaller than the largest it is.
    to: vec4<f32>,
    // The planet's own axes in the world: x, pole, z. w: seed, gas, sea level.
    ax: vec4<f32>,
    ay: vec4<f32>,
    az: vec4<f32>,
    // Three colours; w: ice, relief, craters.
    low: vec4<f32>,
    mid: vec4<f32>,
    high: vec4<f32>,
    // w: clouds.
    sea: vec4<f32>,
    // Colour and density.
    air: vec4<f32>,
    // Air's height, the clouds' drift (radians), cities, the radius (m).
    more: vec4<f32>,
    city: vec4<f32>,
    // Inner, outer, density, unused.
    ring: vec4<f32>,
    ring_col: vec4<f32>,
};

struct Sun {
    // Towards it; the sine of its half width.
    to: vec4<f32>,
    // Colour times light; the glow round it.
    col: vec4<f32>,
};

struct Space {
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    // tan of half the view's height, width over height, a pixel's angle,
    // the light of the stars.
    lens: vec4<f32>,
    // How far the eye has moved among the stars; w: how many planets.
    moved: vec4<f32>,
    // Which way it rushes; w: how fast.
    rush: vec4<f32>,
    // How many suns, whether there is a glow, how far the lens drags what it
    // bends, how many stars.
    count: vec4<f32>,
    // How the stars and the glow are turned, as a quaternion.
    turn: vec4<f32>,
    // Towards what bends the sky; the angle of its ring, 0 for none.
    bend: vec4<f32>,
    suns: array<Sun, 4>,
    planets: array<Planet, 8>,
};

struct Star {
    // Direction and distance.
    to: vec4<f32>,
    // Colour times light.
    col: vec4<f32>,
};

@group(0) @binding(0) var<uniform> s: Space;
@group(0) @binding(1) var glow_tex: texture_cube<f32>;
@group(0) @binding(2) var glow_smp: sampler;
@group(0) @binding(3) var<storage, read> stars: array<Star>;

// Full sunlight on a white wall, beside the brightness of the scene.
const SUNLIT: f32 = 1.5;

// ---- Noise -----------------------------------------------------------------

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

// ---- What bends light ------------------------------------------------------

// A mass as wide as this share of its ring: softer than a point, so its
// middle stays calm.
const CORE: f32 = 0.35;

// How far light that reaches the eye `a` from the lens has been turned.
fn bent_by(a: f32) -> f32 {
    let e = s.bend.w;
    let far = a / (5.0 * e);
    return e * e * a / (a * a + CORE * CORE * e * e) / (1.0 + far * far);
}

// Where light seen in direction `d` came from.
fn unbent(d: vec3<f32>) -> vec3<f32> {
    if s.bend.w <= 0.0 {
        return d;
    }
    let c = s.bend.xyz;
    let side = d - c * dot(d, c);
    let l = length(side);
    if l < 1e-6 {
        return d;
    }
    let a = atan2(l, dot(d, c));
    let b = a - bent_by(a);
    return c * cos(b) + side / l * sin(b);
}

// The angle from the lens at which a thing `b` from it shows: beside it, or
// (`b` below 0) its second image across the lens. -1: there is none.
fn shown_at(b: f32) -> f32 {
    let e = s.bend.w;
    var a = select(max(b, 0.0) + e, e, b < 0.0);
    for (var i = 0; i < 6; i++) {
        let h = 0.002 * e;
        let miss = a - bent_by(a) - b;
        let slope = 1.0 - (bent_by(a + h) - bent_by(a)) / h;
        a = clamp(a - miss / max(slope, 0.05), 0.02 * e, 3.2);
    }
    return select(-1.0, a, abs(a - bent_by(a) - b) < 0.01 * e);
}

// ---- Stars -----------------------------------------------------------------

struct StarOut {
    @builtin(position) clip: vec4<f32>,
    // Across and along the streak, in star radii.
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) col: vec3<f32>,
    @location(2) @interpolate(flat) long: f32,
    // For a streak that is an arc: how it curves, and where its middle is.
    @location(3) @interpolate(flat) bow: vec2<f32>,
};

// Where a star seen in direction `d` at rest shows at speed `b` towards `v`.
fn rushed(d: vec3<f32>, v: vec3<f32>, b: f32) -> vec3<f32> {
    let c = dot(d, v);
    let c2 = (c + b) / (1.0 + b * c);
    let side = d - v * c;
    let l = length(side);
    if l < 1e-5 {
        return d;
    }
    return v * c2 + side / l * sqrt(max(1.0 - c2 * c2, 0.0));
}

// From the star list's own directions to the world's; the other way round
// with the turn's xyz the other way.
fn turned(d: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
    return d + 2.0 * cross(q.xyz, cross(q.xyz, d) + q.w * d);
}

fn doppler(d: vec3<f32>) -> f32 {
    // `d` as seen while rushing: above 1 ahead, below 1 behind.
    let b = s.rush.w;
    return sqrt(1.0 - b * b) / max(1.0 - b * dot(d, s.rush.xyz), 1e-3);
}

fn shifted(c: vec3<f32>, shift: f32) -> vec3<f32> {
    let k = clamp(shift, 0.2, 4.0);
    return c * pow(vec3<f32>(k), vec3<f32>(0.5, 1.0, 1.6));
}

// What an eye still sees of faint things in direction `d` through the lit
// air of a planet: nothing from its ground by day, all from orbit.
fn past_daylight(d: vec3<f32>) -> f32 {
    var seen = 1.0;
    for (var i = 0; i < i32(s.moved.w); i++) {
        let pl = s.planets[i];
        if pl.air.w <= 0.0 || s.count.x < 1.0 {
            continue;
        }
        // The lowest point of the way out.
        let ahead = max(dot(pl.to.xyz, d), 0.0);
        let q = d * ahead - pl.to.xyz;
        let r = length(q);
        let scale = pl.more.x / 6.0;
        // A way that dips past the planet lies in its air on both sides of
        // that point, and level.
        let dips = smoothstep(0.0, 3.0 * sqrt(2.0 * scale), ahead);
        let thick = exp(-max(r - 1.0, 0.0) / scale) * mix(1.0, 8.0, dips);
        let day = smoothstep(-0.10, 0.12, dot(q, s.suns[0].to.xyz) / max(r, 1e-6));
        seen *= exp(-9.0 * thick * pl.air.w * day);
    }
    return seen;
}

// The share of what is far off in direction `d` that planets, their air
// and their rings let by.
fn let_by(d: vec3<f32>) -> f32 {
    var free = past_daylight(d);
    for (var i = 0; i < i32(s.moved.w); i++) {
        let pl = s.planets[i];
        let to = pl.to.xyz;
        let c = cross(to, d);
        let off = dot(c, c);
        if dot(to, d) > 0.0 && off < 1.0 {
            return 0.0;
        }
        if pl.ring.z > 0.0 && off < pl.ring.y * pl.ring.y {
            let lean = dot(d, pl.ay.xyz);
            let t = dot(to, pl.ay.xyz) / select(lean, 1e-6, abs(lean) < 1e-6);
            if t > 0.0 {
                let foot = s.lens.z * t / max(abs(lean), 0.02);
                let stops = ring_stops(pl, length(d * t - to), foot);
                free *= pow(1.0 - min(stops, 0.995), 1.0 / max(abs(lean), 0.12));
            }
        }
    }
    return free;
}

fn ndc_of(d: vec3<f32>) -> vec3<f32> {
    let z = dot(d, s.forward.xyz);
    return vec3<f32>(dot(d, s.right.xyz) / s.lens.y, dot(d, s.up.xyz), z);
}

@vertex
fn vs_star(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> StarOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let q = corners[v];
    var out: StarOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let many = u32(s.count.w);
    let star = stars[n % many];
    var d = star.to.xyz;
    var light = star.col.rgb;
    if star.to.w > 0.0 {
        let there = d * star.to.w - s.moved.xyz;
        let far = max(length(there), star.to.w * 1e-3);
        d = there / far;
        let nearer = star.to.w / far;
        light *= min(nearer * nearer, 1e6);
    }
    d = turned(d, s.turn);
    var tail = d;
    if s.rush.w > 0.0 {
        let b = s.rush.w;
        let rest = d;
        d = rushed(rest, s.rush.xyz, b);
        // The streak reaches back to where the star stood a moment ago.
        tail = rushed(rest, s.rush.xyz, b * (1.0 - 0.05 * b));
        light = shifted(light, doppler(d));
    }
    let source = d;
    var stretch = 1.0;
    if s.bend.w > 0.0 {
        let c = s.bend.xyz;
        let side = d - c * dot(d, c);
        let l = max(length(side), 1e-6);
        let b = atan2(l, dot(d, c));
        let at = shown_at(select(b, -b, n >= many));
        if at < 0.0 {
            return out;
        }
        let way = side / l * select(1.0, -1.0, n >= many);
        d = c * cos(at) + way * sin(at);
        stretch = sin(at) / max(sin(b), 0.02 * s.bend.w);
    }
    let a = ndc_of(d);
    if a.z <= 1e-3 {
        return out;
    }
    let free = let_by(source);
    if free <= 0.0 {
        return out;
    }
    // An eye does not see a star a hundred times as bright as another that
    // sends a hundred times the light: the range is pressed together.
    let power = max(max(light.r, light.g), light.b);
    let shown = pow(power, 0.70);
    let col = light / max(power, 1e-12) * shown * s.lens.w;
    if shown < 0.002 {
        return out;
    }
    // Bright stars are a little wider, faint ones about a pixel.
    let wide = clamp(0.80 + 0.75 * pow(shown, 0.55), 0.80, 3.4);
    let px = s.lens.z / s.lens.x;
    var across = vec2<f32>(1.0, 0.0);
    var long = 0.0;
    let head = a.xy / (a.z * s.lens.x);
    if s.rush.w > 0.0 {
        let t = ndc_of(tail);
        if t.z > 1e-3 {
            // In pixels, square: x of the clip space is squeezed.
            let to = (t.xy / (t.z * s.lens.x) - head) * vec2<f32>(s.lens.y, 1.0) / px;
            let l = length(to);
            if l > 0.01 {
                across = to / l;
                long = min(l, 600.0);
            }
        }
    }
    let reach = 3.0 * wide;
    var high = reach;
    var shift = 0.0;
    let mid = ndc_of(s.bend.xyz);
    if s.bend.w > 0.0 && mid.z > 1e-3 {
        // Light is drawn out round the lens, and the more the closer it passes.
        let to = (mid.xy / (mid.z * s.lens.x) - head) * vec2<f32>(s.lens.y, 1.0) / px;
        let r = max(length(to), 1.0);
        let near = s.bend.w * mid.z / (s.lens.x * px * r);
        long = wide * clamp(stretch - 1.0, 0.0, 40.0) + s.count.z * r * min(near * near, 1.0);
        long = min(long, 0.9 * r);
        if long > 0.5 * wide {
            across = vec2<f32>(-to.y, to.x) / r;
            shift = -0.5 * long;
            // `to` lies on the side that y counts down on.
            let sag = long * long / (8.0 * r);
            high += sag;
            out.bow = vec2<f32>(-0.5 * wide / r, 0.5 * long / wide);
        } else {
            long = 0.0;
        }
    }
    let along = select(-reach, long + reach, q.x > 0.0);
    let off = across * (along + shift) + vec2<f32>(-across.y, across.x) * q.y * high;
    out.clip = vec4<f32>(head + off * px / vec2<f32>(s.lens.y, 1.0), 0.0, 1.0);
    out.at = vec2<f32>(along, q.y * high) / wide;
    out.long = long / wide;
    // The same light, spread over the star's width and its streak.
    out.col = col * free * 4.2 / (wide * wide * (1.0 + 0.10 * long));
    return out;
}

@fragment
fn fs_star(v: StarOut) -> @location(0) vec4<f32> {
    let x = v.at.x - clamp(v.at.x, 0.0, v.long);
    let m = v.at.x - v.bow.y;
    let y = v.at.y - v.bow.x * m * m;
    let r2 = x * x + y * y;
    var fade = 1.0;
    if v.bow.x != 0.0 {
        let t = m / max(v.bow.y, 1e-3);
        fade = max(1.0 - t * t, 0.0);
    } else if v.long > 0.0 {
        let back = clamp(v.at.x / v.long, 0.0, 1.0);
        // A streak shorter than its star is wide is still that star, and as bright.
        fade = mix(1.0, (1.0 - back) * (1.0 - back), smoothstep(0.5, 4.0, v.long));
    }
    return vec4<f32>(v.col * exp(-r2 * 1.4) * fade * (1.0 - smoothstep(6.0, 9.0, r2)), 1.0);
}

// ---- Planets ---------------------------------------------------------------

struct Ground {
    col: vec3<f32>,
    // The way it faces, in the planet's own frame.
    n: vec3<f32>,
    // 1 where the sea lies open.
    wet: f32,
    // Lights at night.
    lamp: f32,
};

// Craters of one size: a change of height in x, its slope in yzw.
fn craters(p: vec3<f32>, freq: f32, seed: f32, share: f32) -> vec4<f32> {
    let q = p * freq;
    let base = floor(q - 0.5);
    var out = vec4<f32>(0.0);
    for (var i = 0; i < 8; i++) {
        let c = base + vec3<f32>(f32(i & 1), f32((i >> 1) & 1), f32((i >> 2) & 1));
        let h = cell(c, seed);
        if h.x > share {
            continue;
        }
        let k = cell(c, seed + 57.0);
        // Kept inside its cell, so eight cells are enough.
        let size = 0.12 + 0.30 * k.z * k.z;
        let centre = c + 0.5 + (vec3<f32>(k.xy, h.z) - 0.5) * (1.0 - 2.0 * size) * 0.9;
        let to = q - centre;
        let d = length(to);
        let x = d / size;
        if x > 1.6 {
            continue;
        }
        // A bowl with a flat floor, a raised rim, and a slope outwards.
        let bowl = smoothstep(0.35, 0.95, x);
        let rim = 1.0 - smoothstep(0.95, 1.6, x);
        let e = 0.03;
        let bowl2 = smoothstep(0.35, 0.95, x + e);
        let rim2 = 1.0 - smoothstep(0.95, 1.6, x + e);
        let high = select(rim * rim * 0.4, bowl * 1.4 - 1.0, x < 0.95);
        let high2 = select(rim2 * rim2 * 0.4, bowl2 * 1.4 - 1.0, x + e < 0.95);
        let depth = size * (0.4 + 0.6 * h.y);
        out.x += high * depth / freq;
        out += vec4<f32>(0.0, to / max(d, 1e-4) * (high2 - high) / e * depth / size);
    }
    return out;
}

// Turn `p` about a few middles, the more the nearer: spiral storms.
fn swirled(p: vec3<f32>, seed: f32, strength: f32) -> vec3<f32> {
    var q = p;
    for (var i = 0; i < 5; i++) {
        let h = cell(vec3<f32>(f32(i), 3.0, 5.0), seed) * 2.0 - 1.0;
        var c = vec3<f32>(h.x, 0.0, h.z + 1e-3);
        // They keep off the equator and the poles.
        let lat = (0.22 + 0.4 * abs(h.y)) * sign(h.y);
        c = normalize(c) * sqrt(1.0 - lat * lat) + vec3<f32>(0.0, lat, 0.0);
        let reach = 0.035 + 0.06 * fract(h.x * 7.3 + 2.0);
        let d = length(q - c) / reach;
        if d > 3.0 {
            continue;
        }
        let a = strength * sign(lat) * 3.4 * exp(-d * 1.5) * (1.0 - smoothstep(2.0, 3.0, d));
        q = q * cos(a) + cross(c, q) * sin(a) + c * dot(c, q) * (1.0 - cos(a));
    }
    return q;
}

// How thick the clouds are over `p`, 0..1.
fn cloudiness(p: vec3<f32>, seed: f32, cover: f32, octaves: i32, foot: f32) -> f32 {
    let q = swirled(p, seed + 91.0, 1.0);
    let bend = vec3<f32>(noise_d(q * 2.3, seed + 71.0).x, noise_d(q * 2.7 + 5.0, seed + 72.0).x,
        noise_d(q * 2.5 + 9.0, seed + 73.0).x);
    // Winds blow along the parallels, so the clouds are drawn out that way.
    let w = vec3<f32>(q.x, q.y * 1.5, q.z) + bend * 0.22;
    let big = fbm(w * 2.6, seed + 74.0, 5, 0.52, foot * 3.0);
    // Broken up into heaps and threads, whatever the size.
    let fine = fbm(w * 13.0 + bend, seed + 75.0, octaves, 0.68, foot * 15.0);
    let lumps = fbm(q * 34.0, seed + 76.0, max(octaves - 2, 2), 0.66, foot * 34.0);
    let heaps = 1.0 - abs(lumps) * 3.0;
    // Dry belts either side of the equator, wet ones on it and beyond.
    let lat = abs(p.y);
    let belt = 0.13 * cos(lat * 11.0);
    let edge = 0.50 - cover * 0.95 - belt;
    return smoothstep(edge, edge + 0.95, big * 1.3 + fine * 0.95 + heaps * 0.14);
}

fn rocky(pl: Planet, p: vec3<f32>, foot: f32) -> Ground {
    let seed = pl.ax.w;
    let sea = pl.az.w;
    let rough = pl.mid.w;
    // Land: large shapes with bent edges, and ranges where they rise.
    let bend = vec3<f32>(noise_d(p * 1.7, seed + 11.0).x, noise_d(p * 1.7 + 7.0, seed + 12.0).x,
        noise_d(p * 1.7 + 3.0, seed + 13.0).x);
    let q = p * 1.45 + bend * 0.38 + vec3<f32>(seed * 0.013);
    let shape = fbm_d(q, seed, 12, 0.56, foot * 1.45);
    let folds = fbm_d(p * 6.0 + bend * 1.6, seed + 31.0, 9, 0.55, foot * 6.0);
    let ridge = 1.0 - abs(folds.x) * 2.6;
    let height = shape.x * 1.25;
    // Half of all heights lie below 0; the sea takes its share of them.
    let level = (sea - 0.5) * 0.92 + select(0.0, -9.0, sea <= 0.0);
    let above = height - level;
    let range = smoothstep(0.08, 0.38, above) * max(ridge, 0.0);
    let grain = fbm(p * 23.0, seed + 41.0, 6, 0.6, foot * 23.0);

    let lat = abs(p.y);
    // Dry near the tropics, green at the equator and further up; what is
    // green is the first colour, what is dry the second.
    let dry = smoothstep(-0.30, 0.36,
        fbm(p * 2.9 + 4.0, seed + 51.0, 6, 0.55, foot * 2.9) * 1.2 + 0.24 * cos((lat - 0.38) * 7.0) + grain * 0.30);
    var col = mix(pl.low.rgb, pl.mid.rgb, dry);
    col = mix(col, pl.high.rgb, smoothstep(0.35, 0.95, range + grain * 0.35));
    col *= 1.0 + (0.55 * grain + 0.25 * shape.x) * (1.0 - 0.55 * pl.high.w);
    var slope = shape.yzw * 1.45 * 0.10 + folds.yzw * 6.0 * -sign(folds.x) * 0.022 * smoothstep(0.0, 0.3, above);

    if pl.high.w > 0.0 {
        var pit = vec4<f32>(0.0);
        var freq = 2.2;
        // Old craters have worn the hills down.
        slope *= 1.0 - 0.6 * pl.high.w;
        for (var i = 0; i < 9; i++) {
            if foot * freq > 0.12 {
                break;
            }
            let fade = 1.0 - smoothstep(0.05, 0.12, foot * freq);
            pit += fade * craters(p, freq, seed + 61.0 + f32(i), pl.high.w * (0.45 + 0.12 * f32(i)));
            freq *= 1.9;
        }
        slope += pit.yzw * 0.85;
        col *= clamp(1.0 + pit.x * 1.6, 0.6, 1.5);
    }

    var wet = 0.0;
    if sea > 0.0 {
        let shore = max(foot * 0.8, 0.0015);
        wet = 1.0 - smoothstep(-shore, shore, above);
        // Light goes down to the shelf along the coasts.
        let depth = smoothstep(0.0, 0.10, -above);
        let shelf = pl.sea.rgb * 2.0 + vec3<f32>(0.004, 0.045, 0.045);
        let deep = pl.sea.rgb * (1.0 + 0.35 * grain);
        col = mix(col, mix(shelf, deep, sqrt(depth)), wet);
        slope *= 1.0 - wet;
    }
    if pl.low.w > 0.0 {
        let edge = 1.0 - pl.low.w;
        // Snow lies lower on the heights and breaks up at its edge.
        let cold = lat + 0.20 * shape.x + 0.10 * grain + 0.14 * range * (1.0 - wet) - 0.03 * wet;
        let white = smoothstep(edge - 0.012, edge + 0.035, cold);
        col = mix(col, vec3<f32>(0.80, 0.85, 0.90) * (1.0 + 0.16 * grain), white);
        wet *= 1.0 - white;
    }
    var g: Ground;
    g.col = max(col, vec3<f32>(0.0));
    let along = slope - p * dot(slope, p);
    let steep = along * rough * 2.0;
    // However rough, no slope is steeper than rubble lies.
    g.n = normalize(p - steep / sqrt(1.0 + dot(steep, steep) * 1.6));
    g.wet = wet;
    g.lamp = 0.0;
    if pl.more.z > 0.0 && wet < 0.9 {
        // Towns crowd on low land and by the water, with roads between.
        let low = smoothstep(0.0, 0.01, above) * (1.0 - smoothstep(0.08, 0.45, above));
        let crowd = smoothstep(0.30 - 0.55 * pl.more.z, 0.42, fbm(p * 9.0 + 20.0, seed + 81.0, 5, 0.6, foot * 9.0));
        let town = max(fbm(p * 170.0, seed + 82.0, 5, 0.85, foot * 110.0) + 0.02, 0.0);
        let web = fbm(p * 34.0, seed + 83.0, 4, 0.6, foot * 34.0);
        let road = max(1.0 - abs(web) * 26.0, 0.0) * 0.10;
        g.lamp = low * crowd * (town * town * town * 24.0 + road * 1.4);
    }
    return g;
}

fn gassy(pl: Planet, p: vec3<f32>, foot: f32) -> Ground {
    let seed = pl.ax.w;
    let q = swirled(p, seed + 21.0, 0.85);
    // Bands bend where they rub along each other.
    let eddy = vec3<f32>(q.x * 5.0, q.y * 21.0, q.z * 5.0);
    let turn = vec3<f32>(noise_d(eddy * 0.9, seed + 3.0).x, 0.0, noise_d(eddy * 0.9 + 7.0, seed + 4.0).x);
    let curl = fbm(eddy + turn * 1.5, seed + 5.0, 7, 0.62, foot * 21.0);
    let slow = noise_d(q * 2.2, seed + 6.0).x;
    let y = q.y + curl * 0.034 + slow * 0.012;
    let bands = noise_d(vec3<f32>(3.1, y * 8.5, 1.7), seed + 7.0).x
        + 0.55 * noise_d(vec3<f32>(9.4, y * 21.0, 4.2), seed + 8.0).x
        + 0.22 * noise_d(vec3<f32>(5.6, y * 63.0, 8.8), seed + 9.0).x;
    // Threads drawn out along the wind.
    let t = vec3<f32>(q.x * 8.0, y * 105.0, q.z * 8.0) + curl * 2.5;
    let threads = fbm(t, seed + 10.0, 5, 0.6, foot * 105.0);
    let k = clamp(0.5 + bands * 0.72 + threads * 0.20, 0.0, 1.0);
    var col = mix(pl.low.rgb, pl.mid.rgb, smoothstep(0.42, 0.88, k));
    col = mix(col, pl.high.rgb, 1.0 - smoothstep(0.10, 0.44, k));
    col *= 1.0 + 0.32 * threads + 0.16 * curl;
    // The poles are darker and mottled, not striped.
    let pole = smoothstep(0.72, 0.98, abs(p.y));
    let spots = fbm(p * 13.0, seed + 14.0, 6, 0.6, foot * 13.0);
    col = mix(col, mix(pl.mid.rgb, pl.high.rgb, 0.5) * (0.62 + 0.5 * spots), pole);
    var g: Ground;
    g.col = max(col, vec3<f32>(0.0));
    g.n = p;
    g.wet = 0.0;
    g.lamp = 0.0;
    return g;
}

// How much light the rings stop `r` radii out.
fn ring_stops(pl: Planet, r: f32, foot: f32) -> f32 {
    let inner = pl.ring.x;
    let outer = pl.ring.y;
    if r <= inner || r >= outer || pl.ring.z <= 0.0 {
        return 0.0;
    }
    let seed = pl.ax.w + 200.0;
    let t = (r - inner) / max(outer - inner, 1e-4);
    var v = 0.62;
    var freq = 5.0;
    var amp = 0.42;
    let w = foot / max(outer - inner, 1e-4);
    for (var i = 0; i < 7; i++) {
        let seen = 1.0 - smoothstep(0.25, 0.7, w * freq);
        v += amp * seen * noise_d(vec3<f32>(t * freq, 0.5, 0.5), seed + f32(i)).x;
        freq *= 2.3;
        amp *= 0.74;
    }
    // Moons have swept two lanes clean.
    for (var i = 0; i < 2; i++) {
        let h = cell(vec3<f32>(f32(i), 1.0, 2.0), seed);
        let at = 0.35 + 0.5 * h.x;
        let half = 0.008 + 0.018 * h.y;
        v *= smoothstep(half * 0.7, half + w + 0.004, abs(t - at));
    }
    let ends = smoothstep(0.0, 0.05, t) * smoothstep(0.0, 0.02, 1.0 - t);
    return clamp(v * ends, 0.0, 1.0) * pl.ring.z;
}

// The share of sun `k` that reaches the point `p` (radii of planet `n`,
// from its middle) past its rings and past the other planets.
fn sun_reaches(n: i32, p: vec3<f32>, k: i32, foot: f32) -> f32 {
    let pl = s.planets[n];
    let sun = s.suns[k].to;
    var free = 1.0;
    let lean = dot(sun.xyz, pl.ay.xyz);
    if pl.ring.z > 0.0 && abs(lean) > 1e-3 {
        let t = -dot(p, pl.ay.xyz) / lean;
        if t > 0.0 {
            let blur = foot + t * sun.w / abs(lean);
            free *= 1.0 - 0.9 * ring_stops(pl, length(p + sun.xyz * t), blur);
        }
    }
    for (var j = 0; j < i32(s.moved.w); j++) {
        if j == n {
            continue;
        }
        let other = s.planets[j];
        let share = other.more.w / pl.more.w;
        // The other's middle, seen from the point.
        let there = other.to.xyz * share - pl.to.xyz - p;
        let along = dot(there, sun.xyz);
        if along <= 0.0 {
            continue;
        }
        let off = length(cross(there, sun.xyz));
        let soft = along * sun.w;
        let cover = min(share * share / max(soft * soft, 1e-12), 1.0);
        free *= 1.0 - cover * (1.0 - smoothstep(share - soft, share + soft, off));
    }
    return free;
}

// Sunlight left after the planet's air, on its way down to height `h` (in
// scale heights) where the sun stands `mu` over the horizon.
fn through_air(beta: vec3<f32>, h: f32, mu: f32) -> vec3<f32> {
    // Chapman's function, roughly: 1 overhead, some 30 at the horizon.
    let m = max(mu, -0.12);
    let long = 1.0 / (max(m, 0.0) + 0.034);
    let under = exp(clamp(-m, 0.0, 0.12) * 34.0);
    return exp(-beta * exp(-h) * long * under);
}

// Draw planet `n` over `behind`.
fn planet(n: i32, d: vec3<f32>, behind: vec3<f32>) -> vec3<f32> {
    let pl = s.planets[n];
    let to = pl.to.xyz;
    let mid = dot(to, d);
    let c = cross(to, d);
    let off = length(c);
    let far = length(to);
    // A pixel's width at its middle, in radii.
    let px = s.lens.z * max(mid, 0.0);
    let has_air = pl.air.w > 0.0;
    let shell = select(1.0, 1.0 + pl.more.x, has_air);
    let ringed = pl.ring.z > 0.0;
    // Smaller than a pixel: keep it that wide, and dim it instead.
    let size = max(1.0, 0.75 * px);
    let dim = 1.0 / (size * size);
    var reach = max(shell, size) + px;
    if ringed {
        reach = max(reach, pl.ring.y + px);
    }
    if off > reach || (mid <= 0.0 && far > reach) {
        return behind;
    }
    let suns = i32(s.count.x);
    var out = behind;

    // The rings: where the ray goes through their plane, and what they show.
    var ring_at = -1.0;
    var ring = vec4<f32>(0.0);
    if ringed {
        let lean = dot(d, pl.ay.xyz);
        let t = dot(to, pl.ay.xyz) / select(lean, 1e-6, abs(lean) < 1e-6);
        if t > 0.0 {
            let q = d * t - to;
            let r = length(q);
            let foot = s.lens.z * t / max(abs(lean), 0.02);
            // A layer seen aslant stops more.
            let flat = ring_stops(pl, r, foot);
            let stops = 1.0 - pow(1.0 - min(flat, 0.995), 1.0 / max(abs(lean), 0.12));
            if stops > 0.0 {
                var lit = vec3<f32>(0.0);
                for (var k = 0; k < suns; k++) {
                    let sun = s.suns[k].to;
                    // The planet's own shadow falls across them.
                    let back = dot(q, sun.xyz);
                    let side = length(q - sun.xyz * back);
                    let soft = 0.004 + sun.w * abs(back);
                    var free = 1.0;
                    if back < 0.0 {
                        free = smoothstep(1.0 - soft, 1.0 + soft, side);
                    }
                    // Lit from this side, or shining through from the other.
                    let same = dot(sun.xyz, pl.ay.xyz) * -lean > 0.0;
                    let through = 0.42 * (1.0 - 0.75 * flat);
                    let glare = pow(max(dot(d, sun.xyz), 0.0), 12.0) * 1.2 * (1.0 - flat);
                    lit += s.suns[k].col.rgb * free * (select(through, 0.72, same) + glare);
                }
                // Seen aslant every ringlet hides what is behind it, so what
                // tells them apart is how much ice there is to shine.
                let threads = fbm(vec3<f32>(r * 23.0, 0.3, 0.7), pl.ax.w + 230.0, 6, 0.8, foot * 23.0);
                let shade = 0.30 + 0.62 * flat / pl.ring.z + 0.34 * threads;
                ring = vec4<f32>(pl.ring_col.rgb * shade * lit * SUNLIT, stops);
                ring_at = t;
            }
        }
    }

    let half = sqrt(max(1.0 - off * off, 0.0));
    let front = mid - half;
    let solid = off < size && mid > 0.0 && far > 1.0;
    let ring_behind = ring_at > 0.0 && (!solid || ring_at > front);
    if ring_behind {
        out = mix(out, ring.rgb, ring.a);
    }

    // The disc's edge covers its pixels in part.
    let cover = select(0.0, clamp((size - off) / max(px, 1e-6) + 0.5, 0.0, 1.0), mid > 0.0);
    if cover > 0.0 && far > 1.0 {
        let spot = normalize(d * front - to);
        let slant = max(dot(spot, -d), 0.05);
        let foot = s.lens.z * max(front, 0.0) / sqrt(slant);
        let p = vec3<f32>(dot(spot, pl.ax.xyz), dot(spot, pl.ay.xyz), dot(spot, pl.az.xyz));
        var g: Ground;
        let gas = pl.ay.w > 0.5;
        if gas {
            g = gassy(pl, p, foot);
        } else {
            g = rocky(pl, p, foot);
        }
        let face = normalize(pl.ax.xyz * g.n.x + pl.ay.xyz * g.n.y + pl.az.xyz * g.n.z);
        let beta = (pl.air.rgb * 0.115 + vec3<f32>(0.006)) * pl.air.w;
        // Clouds, in a frame that drifts over the ground.
        var cloud = 0.0;
        let drift = pl.more.y;
        let cp = vec3<f32>(p.x * cos(drift) - p.z * sin(drift), p.y, p.x * sin(drift) + p.z * cos(drift));
        if pl.sea.w > 0.0 && !gas {
            cloud = cloudiness(cp, pl.ax.w, pl.sea.w, 8, foot);
        }
        var lit = vec3<f32>(0.0);
        var night = 1.0;
        for (var k = 0; k < suns; k++) {
            let sun = s.suns[k];
            let mu = dot(spot, sun.to.xyz);
            night *= 1.0 - smoothstep(-0.10, 0.02, mu);
            let soft = 0.012 + sun.to.w;
            let day = smoothstep(-soft, soft * 2.0, mu);
            if day <= 0.0 && mu < -0.25 {
                continue;
            }
            let free = sun_reaches(n, spot, k, foot);
            var light = sun.col.rgb * free;
            if has_air {
                light *= through_air(beta, 0.0, mu);
            }
            var shade = 1.0;
            var over = 0.0;
            if cloud > 0.0 || (pl.sea.w > 0.0 && !gas) {
                // The clouds' shadow falls beside them when the sun is low.
                let sp = vec3<f32>(dot(sun.to.xyz, pl.ax.xyz), dot(sun.to.xyz, pl.ay.xyz), dot(sun.to.xyz, pl.az.xyz));
                let sq = vec3<f32>(sp.x * cos(drift) - sp.z * sin(drift), sp.y, sp.x * sin(drift) + sp.z * cos(drift));
                over = cloudiness(normalize(cp + sq * 0.0055 / max(mu, 0.12)), pl.ax.w, pl.sea.w, 5, foot);
                shade = 1.0 - 0.72 * over;
            }
            // Dust throws light back; a rough ball looks flatter than a smooth one.
            let ndl = max(dot(face, sun.to.xyz), 0.0) * day;
            lit += g.col * light * ndl * shade;
            if g.wet > 0.0 {
                // The sun's glitter on the sea, wide where it stands low.
                let h = normalize(sun.to.xyz - d);
                let nh = max(dot(spot, h), 0.0);
                let shine = 0.35 * pow(nh, 260.0) + 0.05 * pow(nh, 36.0);
                let fres = 0.25 + 0.75 * pow(1.0 - max(dot(h, -d), 0.0), 4.0);
                lit += light * g.wet * shine * fres * day * shade * 2.2;
            }
            if cloud > 0.0 {
                // Clouds stand up: thick ones are lit on the side of the sun.
                let puff = max(mu * 0.75 + 0.25, 0.0) * smoothstep(-0.06, 0.09, mu);
                let grey = clamp(0.80 + 0.24 * cloud + (cloud - over) * 1.5, 0.35, 1.05);
                lit = mix(lit, light * puff * grey, smoothstep(0.0, 0.55, cloud) * 0.96);
            }
        }
        lit += pl.city.rgb * g.lamp * night * (1.0 - 0.85 * cloud) * pl.more.z * 0.9;
        out = mix(out, lit * SUNLIT * dim, cover);
    }

    if has_air && off < shell && mid + sqrt(shell * shell - off * off) > 0.0 {
        // Along the ray through the air, from the near side to the ground
        // or out at the back.
        let wide = sqrt(shell * shell - off * off);
        let t0 = max(mid - wide, 0.0);
        let t1 = select(mid + wide, front, off < 1.0 && far > 1.0 && mid > 0.0);
        let beta = pl.air.rgb * 0.115 * pl.air.w;
        let dust = 0.006 * pl.air.w;
        // Six scale heights up to where the air ends.
        let scale = pl.more.x / 6.0;
        var clear = vec3<f32>(1.0);
        var glow = vec3<f32>(0.0);
        let steps = 10;
        let dt = max(t1 - t0, 0.0) / f32(steps);
        for (var i = 0; i < steps; i++) {
            let q = d * (t0 + dt * (f32(i) + 0.5)) - to;
            let r = length(q);
            let h = max(r - 1.0, 0.0) / scale;
            let thick = exp(-h) * dt / scale;
            let step = exp(-(beta + dust) * thick);
            var got = vec3<f32>(0.0);
            for (var k = 0; k < suns; k++) {
                let sun = s.suns[k];
                let mu = dot(q, sun.to.xyz) / r;
                // The planet's shadow reaches up into the air behind the dusk.
                let side = length(q - sun.to.xyz * dot(q, sun.to.xyz));
                var free = 1.0;
                if mu < 0.0 {
                    free = smoothstep(0.992, 1.004, side);
                }
                let co = dot(d, sun.to.xyz);
                let ray = 0.75 * (1.0 + co * co);
                let mie = 0.10 / pow(max(1.58 - 1.5 * co, 0.02), 1.5);
                let left = through_air(beta + dust, h, mu);
                got += sun.col.rgb * free * left * (beta * ray + vec3<f32>(dust * mie * 12.0));
            }
            // Light that was thrown about more than once fills the day side.
            glow += clear * got * thick * 0.42;
            clear *= step;
        }
        out = out * clear + glow * SUNLIT * dim;
    }

    if ring_at > 0.0 && !ring_behind {
        out = mix(out, ring.rgb, ring.a);
    }
    return out;
}

// ---- The whole sky ---------------------------------------------------------

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: VsOut;
    // Reversed-Z: 0 is the far plane, behind every surface.
    out.clip = vec4<f32>(p[i], 0.0, 1.0);
    out.ndc = p[i];
    return out;
}

// Added to the stars, which leave out what a planet hides (`let_by`).
@fragment
fn fs_main(v: VsOut) -> @location(0) vec4<f32> {
    let d = unbent(normalize(s.right.xyz * v.ndc.x * s.lens.x * s.lens.y
        + s.up.xyz * v.ndc.y * s.lens.x + s.forward.xyz));
    var col = vec3<f32>(0.0);
    var rest = d;
    var shift = 1.0;
    if s.rush.w > 0.0 {
        rest = rushed(d, s.rush.xyz, -s.rush.w);
        shift = doppler(d);
    }
    if s.count.y > 0.0 {
        let own = turned(rest, vec4<f32>(-s.turn.xyz, s.turn.w));
        col = textureSampleLevel(glow_tex, glow_smp, own, 0.0).rgb * past_daylight(d);
        if s.rush.w > 0.0 {
            col = shifted(col, shift);
        }
    }
    for (var k = 0; k < i32(s.count.x); k++) {
        let sun = s.suns[k];
        let ahead = dot(d, sun.to.xyz);
        let off = length(cross(d, sun.to.xyz));
        let a = off / sun.to.w;
        if ahead > 0.0 {
            let edge = s.lens.z / sun.to.w;
            let disc = 1.0 - smoothstep(1.0 - edge, 1.0 + edge, a);
            // Its rim is darker and redder than its middle.
            let mu = sqrt(max(1.0 - a * a, 0.0));
            let tint = pow(vec3<f32>(0.35 + 0.65 * mu), vec3<f32>(0.6, 0.9, 1.3));
            let hue = sun.col.rgb / max(max(sun.col.r, max(sun.col.g, sun.col.b)), 1e-6);
            let bright = clamp(sun.col.r + sun.col.g + sun.col.b, 0.3, 30.0);
            col += hue * bright * disc * tint * 18.0;
            let halo = 0.55 / (1.0 + a * a * 0.35) + 0.030 / (1.0 + a * 0.16);
            col += hue * min(bright, 3.0) * halo * sun.col.a * (1.0 - smoothstep(0.0, 0.75, off));
        }
    }
    for (var i = 0; i < i32(s.moved.w); i++) {
        col = planet(i, d, col);
    }
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(20000.0)), 1.0);
}
