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
    // The colour of a giant's great storm.
    storm: vec4<f32>,
};

struct Sun {
    // Towards it; the sine of its half width.
    to: vec4<f32>,
    // Colour times light; the glow round it.
    col: vec4<f32>,
    // The colour of its face; the share of it that nothing hides.
    face: vec4<f32>,
    // How fine it boils (cells across its radius), how strongly, its spots,
    // its flames and corona.
    boil: vec4<f32>,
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
    // How many suns, whether there is a glow, seconds, how many stars.
    count: vec4<f32>,
    // How the stars and the glow are turned, as a quaternion.
    turn: vec4<f32>,
    // The giant whose gas flows in the cubes (-1: none), the turns since
    // they were made, how much each of the two pictures shows.
    gas: vec4<f32>,
    // The lives of the two pictures; how much of the flow shows at all.
    gas_life: vec4<f32>,
    // Near that giant's clouds (gas_dive.wgsl): how much they show as
    // volume, how much of the stars, the eye's height over them and its
    // distance from the middle, kilometres.
    dive: vec4<f32>,
    // Up at the eye, the seconds for lightning.
    dive_up: vec4<f32>,
    // The eye in the giant's own axes, within a tile of the clouds' shapes.
    dive_eye: vec4<f32>,
    // How many nebulae there are in each of two sets of pictures, how much
    // of the second set shows.
    clouds: vec4<f32>,
    // The rings near the eye: where it is over their plane within a tile of
    // their chunks, how high, metres; which planet's (-1: none).
    ring_eye: vec4<f32>,
    // Their axes as they turn.
    ring_x: vec4<f32>,
    ring_z: vec4<f32>,
    // The way out at the eye along those, and its distance from the middle.
    ring_out: vec4<f32>,
    // Towards what bends the sky; the angle of its ring, 0 for none.
    bend: vec4<f32>,
    // How far that drags what it bends; the rest is unused.
    drag: vec4<f32>,
    suns: array<Sun, 4>,
    planets: array<Planet, 8>,
    nebulae: array<Nebula, 8>,
};

// Where a nebula's picture stands among the stars.
struct Nebula {
    // Its middle; half its width at a distance of 1.
    ahead: vec4<f32>,
    // Its right; how far off it is, in the unit of the stars.
    right: vec4<f32>,
    up: vec4<f32>,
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
// A giant's wind, and two pictures of its gas: where it came from and what
// it looks like (gas_giant.wgsl).
@group(0) @binding(4) var gas_wind: texture_cube<f32>;
@group(0) @binding(5) var gas_from_a: texture_cube<f32>;
@group(0) @binding(6) var gas_look_a: texture_cube<f32>;
@group(0) @binding(7) var gas_from_b: texture_cube<f32>;
@group(0) @binding(8) var gas_look_b: texture_cube<f32>;
// The same giant's clouds as volume: their light, and what they let by.
@group(0) @binding(11) var dive_tex: texture_2d<f32>;
// The nebulae, a layer each: the pictures that show and those to come.
@group(0) @binding(12) var cloud_now: texture_2d_array<f32>;
@group(0) @binding(13) var cloud_next: texture_2d_array<f32>;
// What each planet's rings are made of, from the inside out.
@group(0) @binding(14) var ring_tex: texture_2d_array<f32>;
// The real ground of planets that have a picture (planet_picture.rs).
@group(0) @binding(15) var picture_tex: texture_2d_array<f32>;

// Half the thickness of rings and the tile of their chunks, metres
// (crate::rings).
const RING_HALF: f32 = 40.0;
const RING_TILE: f32 = 65536.0;

// Full sunlight on a white wall, beside the brightness of the scene.
const SUNLIT: f32 = 1.5;

// ---- Nebulae ---------------------------------------------------------------

// A nebula's light in direction `d` of the star list, and what it lets by.
fn cloud_at(n: Nebula, d: vec3<f32>, layer: i32, next: bool) -> vec4<f32> {
    let z = dot(d, n.ahead.xyz);
    let at = vec2<f32>(dot(d, n.right.xyz), -dot(d, n.up.xyz)) / (max(z, 1e-4) * n.ahead.w);
    if z <= 0.0 || dot(at, at) >= 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let uv = at * 0.5 + 0.5;
    if next {
        return textureSampleLevel(cloud_next, glow_smp, uv, layer, 0.0);
    }
    return textureSampleLevel(cloud_now, glow_smp, uv, layer, 0.0);
}

// All of them that lie nearer than `far` (0: all).
fn clouds_at(d: vec3<f32>, far: f32) -> vec4<f32> {
    var sets = array<vec4<f32>, 2>(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    for (var k = 0; k < 2; k++) {
        if k == 1 && s.clouds.z <= 0.0 {
            break;
        }
        for (var i = 0; i < i32(s.clouds[k]); i++) {
            let n = s.nebulae[k * 4 + i];
            if far <= 0.0 || (n.right.w > 0.0 && n.right.w < far) {
                let c = cloud_at(n, d, i, k == 1);
                sets[k] = vec4<f32>(sets[k].rgb * c.a + c.rgb, sets[k].a * c.a);
            }
        }
    }
    return mix(sets[0], sets[1], s.clouds.z);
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
    var free = past_daylight(d) * s.dive.y;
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
    if s.clouds.x + s.clouds.y > 0.0 {
        light *= clouds_at(d, star.to.w).a;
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
        long = wide * clamp(stretch - 1.0, 0.0, 40.0) + s.drag.x * r * min(near * near, 1.0);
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

// A place on a planet's picture: the ground (`over` 0) or what is over it (1).
fn pictured(pl: Planet, p: vec3<f32>, foot: f32, over: i32) -> vec4<f32> {
    // The faces as cards number them (globe/sky_map.rs, `way`).
    let a = abs(p);
    var face = 0;
    var st = vec2<f32>(0.0);
    if a.x >= a.y && a.x >= a.z {
        face = select(1, 0, p.x > 0.0);
        st = vec2<f32>(-p.z * sign(p.x), -p.y) / a.x;
    } else if a.y >= a.z {
        face = select(3, 2, p.y > 0.0);
        st = vec2<f32>(p.x, p.z * sign(p.y)) / a.y;
    } else {
        face = select(5, 4, p.z > 0.0);
        st = vec2<f32>(p.x * sign(p.z), -p.y) / a.z;
    }
    let side = f32(textureDimensions(picture_tex).x);
    let own = side - 2.0 * PICTURE_PAST;
    let at = (PICTURE_PAST + (st * 0.5 + 0.5) * own) / side;
    let level = log2(max(foot * own * 0.5, 1.0));
    let root = textureSampleLevel(picture_tex, glow_smp, at, i32(pl.city.w) - 1 + face * 2 + over, level);
    return root * root;
}

fn photographed(pl: Planet, p: vec3<f32>, foot: f32) -> Ground {
    let seen = pictured(pl, p, foot, 0);
    var g: Ground;
    g.col = seen.rgb;
    g.n = p;
    g.wet = seen.a;
    g.lamp = 0.0;
    return g;
}

// The clouds over `p`, which has drifted by `drift` against the ground.
fn clouds_over(pl: Planet, p: vec3<f32>, octaves: i32, foot: f32) -> f32 {
    if pl.city.w > 0.0 {
        return pictured(pl, p, foot, 1).r;
    }
    return cloudiness(p, pl.ax.w, pl.sea.w, octaves, foot);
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

// Small clouds that come and go (every half turn of the wind), drawn out a
// little by it: what one sees from so close that the cubes hold no more.
fn gas_grain(p: vec3<f32>, seed: f32, foot: f32) -> f32 {
    if foot > 0.012 {
        return 0.0;
    }
    let wind = textureSampleLevel(gas_wind, glow_smp, p, 0.0).xyz;
    var sum = 0.0;
    for (var i = 0; i < 2; i++) {
        let age = fract(s.gas_life.w + 0.5 * f32(i));
        let shows = 1.0 - abs(2.0 * age - 1.0);
        let q = p - wind * (0.06 + 0.32 * age) + f32(i) * 3.1;
        let at = vec3<f32>(q.x * 44.0, q.y * 78.0, q.z * 44.0);
        let bent = at + noise_d(at * 0.6, seed + 20.0).yzw * 0.2;
        sum += shows * fbm(bent, seed + 21.0 + f32(i), 12, 0.64, foot * 110.0);
    }
    return sum;
}

// The clouds of the giant in the cubes at `p`: colour, and height in w.
fn gas_clouds(pl: Planet, p: vec3<f32>, foot: f32) -> vec4<f32> {
    let seed = pl.ax.w;
    // The cubes hold the last whole step; the wind has blown on since.
    let q = normalize(p - textureSampleLevel(gas_wind, glow_smp, p, 0.0).xyz * s.gas.y);
    var sum = vec4<f32>(0.0);
    let grain = gas_grain(p, seed, foot);
    for (var i = 0; i < 2; i++) {
        let shows = select(s.gas.z, s.gas.w, i == 1);
        if shows < 0.004 {
            continue;
        }
        var from_now: vec4<f32>;
        var look: vec3<f32>;
        if i == 0 {
            from_now = textureSampleLevel(gas_from_a, glow_smp, q, 0.0);
            look = textureSampleLevel(gas_look_a, glow_smp, q, 0.0).xyz;
        } else {
            from_now = textureSampleLevel(gas_from_b, glow_smp, q, 0.0);
            look = textureSampleLevel(gas_look_b, glow_smp, q, 0.0).xyz;
        }
        // Finer than the cubes: clouds the gas had where it came from, drawn
        // out to threads by the same wind.
        let o = q + from_now.xyz;
        let wide = foot * from_now.w;
        let at = vec3<f32>(o.x * 15.0, o.y * 40.0, o.z * 15.0) + s.gas_life[i] * 3.7;
        let fine = fbm(at, seed + 10.0, 9, 0.66, wide * 40.0) + grain * 0.7;
        let belt = clamp(look.x + fine * (0.16 + 0.75 * look.x * (1.35 - look.x)), 0.0, 1.0);
        var col = mix(pl.low.rgb, pl.high.rgb, clamp(look.y + fine * 0.5 * look.y, 0.0, 1.0));
        // The darkest of a belt is deeper than its colour: one looks down a hole.
        col = mix(col, pl.mid.rgb, smoothstep(0.12, 0.75, belt));
        col *= 1.0 - 0.45 * smoothstep(0.62, 1.0, belt);
        col = mix(col, pl.storm.rgb * (1.0 + 1.1 * fine), look.z * clamp(0.80 - 0.5 * fine, 0.0, 1.0));
        col *= 1.0 + 0.34 * fine;
        let high = mix(0.78 - 0.55 * belt, 0.95, look.z) + 0.30 * fine;
        sum += shows * vec4<f32>(col, high);
    }
    return sum;
}

// As `gassy`, from the cubes: with the clouds' own relief in the light of
// the first sun.
fn gas_flow(pl: Planet, p: vec3<f32>, foot: f32) -> Ground {
    var g: Ground;
    let here = gas_clouds(pl, p, foot);
    g.col = here.rgb;
    g.n = p;
    g.wet = 0.0;
    g.lamp = 0.0;
    if s.count.x > 0.0 {
        let to = s.suns[0].to.xyz;
        let sun = vec3<f32>(dot(to, pl.ax.xyz), dot(to, pl.ay.xyz), dot(to, pl.az.xyz));
        let mu = dot(sun, p);
        let flat = sun - p * mu;
        let l = length(flat);
        if mu > -0.1 && l > 0.02 {
            let reach = max(foot * 1.5, 0.0011);
            let there = gas_clouds(pl, normalize(p + flat / l * reach), foot);
            // Clouds stand some tens of kilometres high.
            let rise = (here.w - there.w) * 0.0016 / reach;
            g.col *= clamp(1.0 + rise * l / max(mu + 0.15, 0.15), 0.45, 1.6);
        }
    }
    g.col = max(g.col, vec3<f32>(0.0));
    return g;
}

// What the rings are like `r` radii out (crate::rings): how much light they
// stop straight through, how bright their ice is.
fn ring_look(pl: Planet, r: f32, foot: f32) -> vec2<f32> {
    let inner = pl.ring.x;
    let wide = max(pl.ring.y - inner, 1e-4);
    if r <= inner || r >= pl.ring.y || pl.ring.z <= 0.0 {
        return vec2<f32>(0.0);
    }
    let size = f32(textureDimensions(ring_tex).x);
    let level = log2(max(foot / wide * size, 1.0));
    let at = vec2<f32>((r - inner) / wide, 0.5);
    return textureSampleLevel(ring_tex, glow_smp, at, i32(pl.ring.w), level).rg * vec2<f32>(pl.ring.z, 1.0);
}

fn ring_stops(pl: Planet, r: f32, foot: f32) -> f32 {
    return ring_look(pl, r, foot).x;
}

// One size of ice chunks on the plane of the rings at `at` (metres), laid
// over those in `under`: how much they cover, how the sun stands on them.
// `wide`: a cell's width; `sun`: in the rings' axes, y up towards the eye.
fn chunks(under: vec2<f32>, at: vec2<f32>, wide: f32, share: f32, sun: vec3<f32>, foot: f32, seed: f32) -> vec2<f32> {
    let seen = 1.0 - smoothstep(0.05, 0.20, foot / wide);
    if seen <= 0.0 {
        return under;
    }
    let many = RING_TILE / wide;
    let i = floor(at / wide);
    let whole = i - many * floor(i / many);
    let own = cell(vec3<f32>(whole, 3.0), seed);
    let more = cell(vec3<f32>(whole, 4.0), seed);
    if more.x > share * 0.95 {
        return under;
    }
    let size = 0.10 + 0.36 * own.z * own.z;
    let mid = vec2<f32>(0.5) + (own.xy - 0.5) * (1.0 - 2.1 * size);
    let off = (at / wide - i - mid) / size;
    // Not balls: broken ice, with flat faces and a ragged edge.
    let c = cos(more.y * 6.28);
    let q = vec2<f32>(off.x * c - off.y * (1.0 - c), off.y * c + off.x * (1.0 - c));
    let rough = fbm_d(vec3<f32>(off * 1.5, own.x * 40.0), seed + 5.0, 5, 0.6, foot / (wide * size) * 1.5);
    let r = length(off * vec2<f32>(1.0, 0.72 + 0.6 * more.z)) + 0.35 * rough.x;
    let edge = foot / (wide * size);
    let cover = (1.0 - smoothstep(0.92 - edge, 0.92 + edge, r)) * seen;
    let facet = cell(floor(vec3<f32>(q * 1.6 + 9.0, own.y * 30.0)), seed + 7.0) - 0.5;
    let n = normalize(vec3<f32>(off.x, sqrt(max(1.0 - r * r, 0.06)), off.y) + facet * 1.1
        - vec3<f32>(rough.y, 0.0, rough.z) * 0.22);
    // It throws its shadow on what lies lower.
    let fall = length(off + sun.xz / max(sun.y, 0.25) * 0.55);
    let shade = mix(1.0, 0.25, (1.0 - smoothstep(0.7, 1.15, fall)) * seen);
    let lit = (0.10 + max(dot(n, sun), 0.0)) * (0.75 + 0.5 * more.y);
    return vec2<f32>(mix(under.x, 1.0, cover), mix(under.y * shade, lit, cover));
}

// The share of a disc of radius `a` that one of radius `b` hides whose
// middle lies `d` off (crate::space_sky::covered).
fn covered(a: f32, b: f32, d: f32) -> f32 {
    if d >= a + b {
        return 0.0;
    }
    if d <= b - a {
        return 1.0;
    }
    let r = b / max(a, 1e-9);
    if d <= a - b {
        return r * r;
    }
    let x = d / max(a, 1e-9);
    if r > 30.0 {
        // So much larger that its edge is straight.
        let e = clamp(x - r, -1.0, 1.0);
        return (acos(e) - e * sqrt(1.0 - e * e)) / 3.14159265;
    }
    let u = clamp((x * x + 1.0 - r * r) / (2.0 * x), -1.0, 1.0);
    let v = clamp((x * x + r * r - 1.0) / (2.0 * x * r), -1.0, 1.0);
    let w = max((1.0 + r - x) * (x + 1.0 - r) * (x - 1.0 + r) * (x + 1.0 + r), 0.0);
    return clamp((acos(u) + r * r * acos(v) - 0.5 * sqrt(w)) / 3.14159265, 0.0, 1.0);
}

// The share of sun `k` that reaches the point `p` (radii of planet `n`,
// from its middle) past its rings and past the other planets.
fn sun_reaches(n: i32, p: vec3<f32>, k: i32, foot: f32) -> vec3<f32> {
    let pl = s.planets[n];
    let sun = s.suns[k].to;
    var free = 1.0;
    var ember = vec3<f32>(0.0);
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
        let hidden = covered(soft, share, off);
        free *= 1.0 - hidden;
        if hidden > 0.9 && other.air.w > 0.0 {
            // All the sunsets of a world with air, thrown into its shadow.
            let deep = 1.0 - 0.65 * smoothstep(share, 0.0, off);
            ember = max(ember, vec3<f32>(0.030, 0.0065, 0.0020) * deep * min(other.air.w, 1.5)
                * smoothstep(0.9, 1.0, hidden));
        }
    }
    return max(vec3<f32>(free), ember);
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
fn planet(n: i32, d: vec3<f32>, behind: vec3<f32>, at: vec2<f32>) -> vec3<f32> {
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
        // Close to them everything is told from the eye, in metres.
        let close = i32(s.ring_eye.w) == n;
        var high = -dot(to, pl.ay.xyz);
        if close {
            high = s.ring_eye.z / pl.more.w;
        }
        let thick = RING_HALF / pl.more.w;
        let slope = select(lean, 1e-6, abs(lean) < 1e-6);
        // Where the ray leaves the layer, and how much of it it goes through.
        let past = (select(-thick, thick, slope > 0.0) - high) / slope;
        let enter = max((select(thick, -thick, slope > 0.0) - high) / slope, 0.0);
        if past > 0.0 {
            // From outside it is all of it. (Worked out, the rounding of f32
            // would say otherwise here and there, in dots.)
            let within = abs(high) < thick;
            let share = select(1.0, clamp((past - enter) * abs(slope) / (2.0 * thick), 0.0, 1.0), within);
            let t = select(-high / slope, 0.5 * (enter + past), within);
            let q = d * t - to;
            var r = length(q);
            let foot = s.lens.z * t / max(abs(lean), 0.02);
            let look = ring_look(pl, r, foot);
            var flat = look.x;
            // A layer seen aslant stops more.
            var aslant = share / max(abs(lean), select(0.12, 0.02, within));
            var ice = look.y;
            var cover = 1.0;
            var glint = vec2<f32>(0.0);
            let far_m = t * pl.more.w;
            if close && flat > 0.0 && far_m < 3.0e6 {
                let way = vec3<f32>(dot(d, s.ring_x.xyz), lean, dot(d, s.ring_z.xyz));
                let go = way.xz * far_m;
                let along = dot(go, s.ring_out.xy);
                let aside = dot(go, go) - along * along;
                let km = (s.ring_out.z + along + aside / (2.0 * s.ring_out.z)) / 1000.0;
                let foot_m = s.lens.z * far_m / max(abs(lean), 0.05);
                // Ringlets down to a few hundred metres.
                let threads = fbm(vec3<f32>(km * 0.11, 0.3, 0.7), pl.ax.w + 230.0, 7, 0.78, foot_m * 0.00011);
                flat = clamp(flat * (1.0 + 0.9 * threads), 0.0, 1.0);
                ice *= 1.0 + 0.35 * threads;
                if foot_m < 300.0 {
                    // The chunks gather in long slanting drifts.
                    let w = s.ring_eye.xy + go;
                    let long_way = vec2<f32>(-s.ring_out.y, s.ring_out.x) * 0.92 + s.ring_out.xy * 0.39;
                    let u = vec2<f32>(dot(w, long_way) * 0.22, dot(w, vec2<f32>(-long_way.y, long_way.x))) / 420.0;
                    let drifts = fbm(vec3<f32>(u.x, 0.4, u.y), 240.0, 7, 0.72, foot_m / 420.0);
                    flat = clamp(flat * (1.0 + 0.9 * drifts), 0.0, 1.0);
                    ice *= 1.0 + 0.42 * drifts;
                }
                if foot_m < 4.0 && !within {
                    // And then the chunks themselves.
                    let at = s.ring_eye.xy + go;
                    let side = select(-1.0, 1.0, high > 0.0);
                    var sun = vec3<f32>(0.0, 1.0, 0.0);
                    if suns > 0 {
                        let l = s.suns[0].to.xyz;
                        sun = vec3<f32>(dot(l, s.ring_x.xyz), dot(l, pl.ay.xyz) * side, dot(l, s.ring_z.xyz));
                    }
                    var all = vec2<f32>(flat, 1.0) * mix(0.32, 1.0, smoothstep(0.03, 2.5, foot_m)) * vec2<f32>(1.0, 0.61);
                    for (var k = 0; k < 7; k++) {
                        let wide = exp2(f32(k / 2));
                        let shift = vec2<f32>(0.37, 0.61) * wide * f32(k % 2) + f32(k) * 7.0;
                        all = chunks(all, at + shift, wide * 2.0, flat, sun, foot_m, 301.0 + f32(k));
                    }
                    let near = 1.0 - smoothstep(1.5, 4.0, foot_m);
                    cover = mix(1.0, all.x, near);
                    glint = vec2<f32>(all.y, near);
                }
                // Right at the eye real chunks drift, and hardly any dust. They
                // take over on the last 100 m down to the layer.
                let real = 1.0 - smoothstep(45.0, 150.0, abs(s.ring_eye.z));
                aslant *= mix(1.0, smoothstep(0.0, 2500.0, far_m), real);
            }
            let stops = min(1.0 - pow(1.0 - min(flat, 0.995), aslant), 1.0) * min(cover, 1.0);
            if stops > 0.0 {
                var lit = vec3<f32>(0.0);
                for (var k = 0; k < suns; k++) {
                    let sun = s.suns[k].to;
                    // The planet's own shadow falls across them.
                    let back = dot(q, sun.xyz);
                    var free = 1.0;
                    if back < 0.0 {
                        let side = length(q - sun.xyz * back);
                        free = 1.0 - covered(sun.w * -back, 1.0, side);
                    }
                    // Lit from this side, or shining through from the other.
                    let same = dot(sun.xyz, pl.ay.xyz) * high > 0.0;
                    let through = 0.50 * (1.0 - 0.85 * flat);
                    let to_sun = dot(d, sun.xyz);
                    // Dust shines towards the sun, ice straight back from it.
                    let glare = pow(max(to_sun, 0.0), 12.0) * 1.2 * (1.0 - flat);
                    let back_glow = 0.45 * exp((-to_sun - 1.0) * 60.0);
                    var face = select(through, 0.66 + back_glow, same);
                    if within {
                        face = mix(0.35, face, 0.5);
                    }
                    face *= mix(1.0, 0.08 + 1.5 * glint.x, glint.y);
                    lit += s.suns[k].col.rgb * free * (face + glare);
                }
                // By night the planet's day side lights them a little.
                lit += pl.mid.rgb * 0.035 / (r * r);
                // Clean ice is paler than dusty ice.
                let tint = mix(pl.ring_col.rgb, vec3<f32>(dot(pl.ring_col.rgb, vec3<f32>(0.33))) * 1.15, 0.5 * (ice - 0.4));
                ring = vec4<f32>(tint * (0.10 + 1.25 * ice * ice) * mix(0.55, 1.0, flat) * lit * SUNLIT, stops);
                ring_at = t;
            }
        }
    }

    let half = sqrt(max(1.0 - off * off, 0.0));
    let front = mid - half;
    let solid = off < size && mid > 0.0 && far > 1.0;
    let ring_behind = ring_at > 0.0 && ring_at > select(mid, front, solid);
    if ring_behind {
        out = mix(out, ring.rgb, ring.a);
    }

    let volume = s.dive.x > 0.0 && i32(s.gas.x) == n;
    let far_off = out;
    if volume && s.dive.x >= 1.0 {
        return dived(far_off, at);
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
            let flows = i32(s.gas.x) == n && s.gas_life.z > 0.0;
            if !flows || s.gas_life.z < 1.0 {
                g = gassy(pl, p, foot);
            }
            if flows {
                let f = gas_flow(pl, p, foot);
                let plain = g.col;
                g = f;
                g.col = mix(plain, f.col, s.gas_life.z);
            }
        } else if pl.city.w > 0.0 {
            g = photographed(pl, p, foot);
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
            cloud = clouds_over(pl, cp, 8, foot);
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
                over = clouds_over(pl, normalize(cp + sq * 0.0055 / max(mu, 0.12)), 5, foot);
                shade = 1.0 - 0.72 * over;
            }
            // Dust throws light back; a rough ball looks flatter than a smooth one.
            let ndl = max(dot(face, sun.to.xyz), 0.0) * day;
            lit += g.col * light * ndl * shade;
            if g.wet > 0.0 {
                // The sun's glitter on the sea, wide where it stands low.
                let h = normalize(sun.to.xyz - d);
                let nh = max(dot(spot, h), 0.0);
                // Seen with its real ground, as the planet's own shader has it (globe.wgsl).
                let shine = select(0.35, 0.8, pl.city.w > 0.0) * pow(nh, 260.0) + 0.05 * pow(nh, 36.0);
                let fres = 0.25 + 0.75 * pow(1.0 - max(dot(h, -d), 0.0), 4.0);
                lit += light * g.wet * shine * fres * day * shade * 2.2;
            }
            if cloud > 0.0 {
                // Clouds stand up: thick ones are lit on the side of the sun.
                let puff = max(mu * 0.75 + 0.25, 0.0) * smoothstep(-0.06, 0.09, mu);
                let grey = clamp(0.80 + 0.24 * cloud + (cloud - over) * 1.5, 0.35, 1.05);
                if pl.city.w > 0.0 {
                    let hides = clamp(cloud * 1.25 - 0.06, 0.0, 0.985);
                    lit = mix(lit, light * puff * (0.60 + 0.12 * cloud), hides);
                } else {
                    lit = mix(lit, light * puff * grey, smoothstep(0.0, 0.55, cloud) * 0.96);
                }
            }
        }
        lit += pl.city.rgb * g.lamp * night * (1.0 - 0.85 * cloud) * pl.more.z * 0.9;
        if pl.city.w > 0.0 {
            // The card mixes the roots of the lights, which makes lone ones dimmer.
            lit += 1.6 * pictured(pl, p, foot, 1).gba * night * (1.0 - 0.85 * cloud) / SUNLIT;
        }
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

    if volume {
        out = mix(out, dived(far_off, at), s.dive.x);
    }
    if ring_at > 0.0 && !ring_behind {
        out = mix(out, ring.rgb, ring.a);
    }
    return out;
}

// What the clouds round the eye leave of `behind`, and their own light.
fn dived(behind: vec3<f32>, at: vec2<f32>) -> vec3<f32> {
    // Each texel's march starts a little elsewhere; four of them together
    // are smooth.
    let texel = 0.75 / vec2<f32>(textureDimensions(dive_tex));
    let c = 0.25 * (textureSampleLevel(dive_tex, glow_smp, at + texel, 0.0)
        + textureSampleLevel(dive_tex, glow_smp, at - texel, 0.0)
        + textureSampleLevel(dive_tex, glow_smp, at + texel * vec2<f32>(1.0, -1.0), 0.0)
        + textureSampleLevel(dive_tex, glow_smp, at + texel * vec2<f32>(-1.0, 1.0), 0.0));
    return behind * c.a + c.rgb;
}

// ---- Suns ------------------------------------------------------------------

// The face of a sun where the way `n` from its middle points at the eye by
// `mu`: how bright, 1 the usual. `foot`: a pixel's width, in its radii.
fn sun_face(sun: Sun, n: vec3<f32>, mu: f32, foot: f32) -> vec3<f32> {
    let time = s.count.z;
    let fine = sun.boil.x;
    let a = time * 0.004;
    let p = vec3<f32>(n.x * cos(a) - n.z * sin(a), n.y, n.x * sin(a) + n.z * cos(a));
    let wide = foot / max(mu, 0.15);
    // Cells of hot gas well up bright and sink dark along their edges.
    let drift = vec3<f32>(0.0, time * 0.06, time * 0.045);
    let bend = noise_d(p * fine * 0.5 + drift, 41.0).yzw * 0.30;
    let cells = fbm(p * fine + bend + drift, 42.0, 6, 0.55, wide * fine);
    let lanes = 1.0 - abs(fbm(p * fine * 1.7 + bend - drift, 48.0, 5, 0.55, wide * fine * 1.7)) * 3.2;
    let large = fbm(p * 2.6 + drift * 0.05, 54.0, 3, 0.5, wide * 2.6);
    var light = exp(sun.boil.y * (cells * 1.7 - max(lanes, 0.0) * 0.45 + large * 0.7));
    // Spots in two belts, in groups: black hearts in a streaked border.
    if sun.boil.z > 0.0 {
        let lat = abs(p.y);
        let belt = smoothstep(0.06, 0.16, lat) * (1.0 - smoothstep(0.45, 0.62, lat));
        let group = fbm(p * 3.1 + 7.0, 58.0, 2, 0.5, wide * 3.0);
        let q = p * 15.0 + noise_d(p * 24.0, 61.0).yzw * 0.10;
        let hole = fbm(q, 62.0, 4, 0.5, wide * 15.0) * 1.3 + group * 1.1 - 1.02 + 0.62 * sun.boil.z;
        let dark = belt * smoothstep(0.0, 0.11, hole);
        let heart = belt * smoothstep(0.13, 0.19, hole);
        let streaks = fbm(p * 110.0, 66.0, 3, 0.6, wide * 110.0);
        light *= 1.0 - dark * (0.50 + 0.25 * streaks) - heart * 0.47;
        // Bright veins round them, clearest near the rim.
        let vein = 1.0 - abs(fbm(p * 21.0 + bend, 70.0, 5, 0.6, wide * 21.0)) * 4.0;
        light += belt * max(vein, 0.0) * smoothstep(-0.5, 0.05, hole) * (1.0 - dark) * (1.25 - mu) * 0.5;
        // Threads of cooler gas hang over the face.
        let thread = abs(fbm(p * 4.3 + 3.0, 75.0, 4, 0.5, wide * 4.3));
        light *= 1.0 - 0.45 * sun.boil.w * (1.0 - smoothstep(0.003, 0.014, thread)) * smoothstep(0.05, 0.25, group + 0.1);
    }
    light = max(light, 0.03);
    // Its rim is darker and redder than its middle; what is cooler is redder.
    let rim = pow(vec3<f32>(0.32 + 0.68 * mu), vec3<f32>(0.55, 0.9, 1.35));
    return rim * pow(vec3<f32>(light), vec3<f32>(0.85, 1.25, 1.7));
}

// Loops of glowing gas that stand on a sun along its magnetic field, seen on
// the way `to` the sun's middle that passes it at `at` * `a` (its radii).
// `w`: how much they shade what lies behind them on its face.
fn sun_loops(to: vec3<f32>, at: vec3<f32>, a: f32, foot: f32, strength: f32) -> vec4<f32> {
    let time = s.count.z;
    var glow = vec3<f32>(0.0);
    var shade = 0.0;
    for (var i = 0; i < 22; i++) {
        let u = cell(vec3<f32>(f32(i), 3.0, 17.0), 101.0);
        let v = cell(vec3<f32>(f32(i), 11.0, 5.0), 103.0);
        // Most stand in the two belts where the spots are.
        let y = clamp((0.14 + 0.42 * u.x) * select(-1.0, 1.0, v.z > 0.5), -0.9, 0.9);
        let turn = (u.y + f32(i)) * 2.39996 + time * 0.004;
        let c = vec3<f32>(sqrt(1.0 - y * y) * cos(turn), y, sqrt(1.0 - y * y) * sin(turn));
        let size = 0.05 + 0.24 * u.z * u.z;
        // Is it near this way at all?
        let near = at * a + to * dot(c, to);
        if length(near - c) > size * 3.2 {
            continue;
        }
        let side = normalize(cross(c, vec3<f32>(v.x - 0.5, 1.7 * v.y - 0.85, 0.31)));
        let m = cross(c, side);
        let slant = dot(to, m);
        let steep = select(-1.0, 1.0, slant >= 0.0) * max(abs(slant), 0.12);
        let back = -dot(at * a, m) / steep;
        let q = at * a + to * back;
        // Behind the sun?
        if a < 1.0 && back > -sqrt(max(1.0 - a * a, 0.0)) {
            continue;
        }
        let x = dot(q, side) / size;
        let h = (dot(q, c) - 1.0) / size;
        if h < -0.6 || h > 2.4 || abs(x) > 2.4 {
            continue;
        }
        let bent = noise_d(vec3<f32>(x * 2.2, h * 2.2, f32(i) + time * 0.02), 105.0);
        // A loop is a bundle of thin strands, each an arch of its own; the
        // feet stand closer than the arch is wide.
        let wide = 1.0 - 0.30 * smoothstep(0.6, -0.2, h);
        let r = length(vec2<f32>(x / wide, (h - 0.25) * (0.75 + 0.35 * v.x))) + bent.x * 0.10;
        let along = atan2(h - 0.25, x);
        let fine = foot / size;
        let strand = fbm(vec3<f32>(r * 16.0, along * 1.1, f32(i) * 3.7), 107.0, 4, 0.62, fine * 16.0);
        let body = exp(-pow((r - 0.86) / 0.17, 2.0)) * clamp(0.28 + 2.1 * strand, 0.0, 2.0);
        // And a spray of hairs from one foot of some.
        let root = vec2<f32>(x + 0.72, h + 0.1);
        let out_r = length(root);
        let hair = fbm(vec3<f32>(atan2(root.y, root.x) * 7.0 + bent.y * 0.1, out_r * 0.8, f32(i)), 109.0, 4, 0.6,
            fine * 7.0 / max(out_r, 0.1));
        let spray = smoothstep(0.35, 0.8, v.y) * exp(-out_r * 2.3) * clamp(0.1 + 3.0 * hair, 0.0, 2.0);
        // It is drawn out and rains back in knots.
        let knots = clamp(0.8 + 1.6 * bent.z * 0.4 + 1.3 * fbm(vec3<f32>(along * 3.0 - time * 0.03, r * 5.0, f32(i)), 111.0, 3, 0.5, fine * 5.0), 0.15, 2.0);
        let thin = body * knots * smoothstep(-0.35, 0.0, h) + spray * 1.3;
        glow += thin * mix(vec3<f32>(1.0, 0.33, 0.10), vec3<f32>(1.0, 0.62, 0.34), clamp(thin * 0.6, 0.0, 1.0));
        shade += thin;
    }
    return vec4<f32>(glow * 1.7, min(shade, 1.0)) * strength;
}

// What burns round a sun `a` of its radii from its middle, where `at` is the
// way out from it on the sky: the fringe on its rim and its corona.
fn sun_round(sun: Sun, at: vec3<f32>, a: f32, foot: f32, glass: f32) -> vec3<f32> {
    let high = a - 1.0;
    if high <= -foot || sun.boil.w <= 0.0 {
        return vec3<f32>(0.0);
    }
    let time = s.count.z;
    let up = max(high, 0.0);
    // Streamers: long where the gas escapes, drawn out from the middle.
    let rays = fbm(at * 2.3 + vec3<f32>(0.0, 0.0, up * 0.25), 81.0, 2, 0.5, 0.0);
    let lean = noise_d(at * 2.0 + up * 0.35, 83.0).yzw * 0.08 * up;
    let hair = fbm((at + lean) * 15.0 + vec3<f32>(up * 0.5), 84.0, 5, 0.62, foot * 15.0);
    let reach = 2.6 - 2.2 * rays;
    let dark = 1.0 - sun.face.w;
    let corona = (1.0 + 2.5 * dark * dark) * (0.34 * exp(-up * 3.4) + 0.075 / pow(1.0 + up, reach * 1.6))
        * clamp(0.70 + 1.5 * hair + 1.3 * rays, 0.05, 2.2);
    var out = mix(vec3<f32>(0.86, 0.92, 1.0), sun.face.rgb, 0.65 * glass) * corona * 0.30;
    if foot < 0.05 && up < 0.2 {
        // A fringe of short flames all along the rim.
        let blade = fbm(at * 90.0 + vec3<f32>(0.0, time * 0.05, up * 30.0), 88.0, 3, 0.6, foot * 90.0);
        let tall = 0.006 * (1.0 + 2.2 * max(blade * 1.5 + 0.3, 0.0));
        out += sun.face.rgb * vec3<f32>(1.3, 0.55, 0.35) * 1.1 * exp(-up / tall);
    }
    return out * sun.boil.w * smoothstep(-foot, foot, high);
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
    let clouded = s.clouds.x + s.clouds.y > 0.0;
    if s.count.y > 0.0 || clouded {
        let own = turned(rest, vec4<f32>(-s.turn.xyz, s.turn.w));
        col = textureSampleLevel(glow_tex, glow_smp, own, 0.0).rgb * s.count.y;
        if clouded {
            let c = clouds_at(own, 0.0);
            col = col * c.a + c.rgb;
        }
        col *= past_daylight(d);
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
            let mu = sqrt(max(1.0 - a * a, 0.0));
            let hue = sun.col.rgb / max(max(sun.col.r, max(sun.col.g, sun.col.b)), 1e-6);
            let bright = clamp(sun.col.r + sun.col.g + sun.col.b, 0.3, 30.0);
            // A sun that fills much of the view is looked at through a dark
            // glass: its face shows instead of its glare.
            let glass = smoothstep(0.012, 0.11, sun.to.w);
            let out_of_it = (d - sun.to.xyz * ahead) / max(off, 1e-6);
            if disc > 0.0 {
                let n = out_of_it * min(a, 1.0) - sun.to.xyz * mu;
                var face = vec3<f32>(0.35 + 0.65 * mu);
                if edge < 0.25 {
                    face = sun_face(sun, n, mu, edge);
                }
                col += mix(hue * bright * 18.0, pow(sun.face.rgb, vec3<f32>(1.0 + 1.1 * glass)) * 1.25, pow(glass, 0.35))
                    * face * disc;
            }
            let halo = 0.55 / (1.0 + a * a * 0.35) + 0.030 / (1.0 + a * 0.16);
            let glare = sun.col.a * sun.face.w * (1.0 - 0.93 * glass);
            col += hue * min(bright, 3.0) * halo * glare * (1.0 - smoothstep(0.0, 0.75, off));
            if a < 14.0 {
                col += sun_round(sun, out_of_it, a, edge, glass);
            }
            if a < 1.7 && edge < 0.03 && sun.boil.w > 0.0 {
                let loops = sun_loops(sun.to.xyz, out_of_it, a, edge, sun.boil.w);
                // On its face they are seen against the light: dark threads.
                let over = smoothstep(1.0 - edge, 1.0 + edge, a);
                col = mix(col * (1.0 - 0.45 * loops.w * (1.0 - over)), col, over);
                col += loops.rgb * mix(vec3<f32>(1.0), sun.face.rgb, 0.5) * mix(0.10, 1.0, over);
            }
        }
    }
    for (var i = 0; i < i32(s.moved.w); i++) {
        col = planet(i, d, col, v.ndc * vec2<f32>(0.5, -0.5) + 0.5);
    }
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(20000.0)), 1.0);
}
