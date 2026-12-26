// The surf: what a wave does between open water and dry sand. The twin of
// `water/surf.rs` (see there for the model); the test
// `the_card_draws_the_waves_a_swimmer_rides` holds the two together.
// Needs `wp` (surf, surf_grid, sea) and `surf_tex`.

const SURF_G: f32 = 9.81;
const SURF_DEEP_M: f32 = 5.0;

struct Shore {
    // Seconds a wave takes from here to the beach, and its gradient.
    tau: f32,
    tau_grad: vec2<f32>,
    // Still water over the bed (m, negative on land), and its gradient.
    depth: f32,
    depth_grad: vec2<f32>,
    // The gradient of the beach's broad lie, without the unevenness of its
    // sand: what a sheet of water feels that slides over it.
    lie: vec2<f32>,
    // How open the coast lies to the sea, 0..1.
    open: f32,
};

// How much the shore field has to say at `p`: 1 inside its window, fading to
// 0 over the last 24 m before its edge.
fn shore_known(p: vec2<f32>) -> f32 {
    if wp.surf.w <= 0.0 {
        return 0.0;
    }
    let extent = vec2<f32>(textureDimensions(surf_tex)) * wp.surf.z;
    let local = p - wp.surf_grid.xy;
    let edge = min(min(local.x, local.y), min(extent.x - local.x, extent.y - local.y));
    return smoothstep(0.0, 24.0, edge);
}

fn shore_at(p: vec2<f32>) -> Shore {
    var out: Shore;
    let known = shore_known(p);
    if known <= 0.0 {
        return out;
    }
    let size = vec2<i32>(textureDimensions(surf_tex));
    let local = p - wp.surf_grid.xy;
    let q = local / wp.surf.z - 0.5;
    let i = floor(q + 0.5);
    let d = q - i;
    let wx = vec3<f32>(0.5 * (0.5 - d.x) * (0.5 - d.x), 0.75 - d.x * d.x, 0.5 * (0.5 + d.x) * (0.5 + d.x));
    let wz = vec3<f32>(0.5 * (0.5 - d.y) * (0.5 - d.y), 0.75 - d.y * d.y, 0.5 * (0.5 + d.y) * (0.5 + d.y));
    let dx = vec3<f32>(d.x - 0.5, -2.0 * d.x, d.x + 0.5) / wp.surf.z;
    let dz = vec3<f32>(d.y - 0.5, -2.0 * d.y, d.y + 0.5) / wp.surf.z;
    var v = vec3<f32>(0.0);
    var gx = vec3<f32>(0.0);
    var gz = vec3<f32>(0.0);
    for (var z = 0; z < 3; z++) {
        for (var x = 0; x < 3; x++) {
            let at = clamp(vec2<i32>(i) + vec2<i32>(x - 1, z - 1), vec2<i32>(0), size - 1);
            let s = textureLoad(surf_tex, at, 0);
            v += s.xyz * wx[x] * wz[z];
            gx += s.xyw * dx[x] * wz[z];
            gz += s.xyw * wx[x] * dz[z];
        }
    }
    out.tau = v.x;
    out.tau_grad = vec2<f32>(gx.x, gz.x);
    out.depth = v.y;
    out.depth_grad = vec2<f32>(gx.y, gz.y);
    out.lie = vec2<f32>(gx.z, gz.z);
    out.open = v.z * known;
    return out;
}

fn surf_hash(x0: u32) -> u32 {
    var x = x0;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn surf_unit(seed: u32, x: i32, y: i32) -> f32 {
    let h = surf_hash(seed ^ surf_hash((u32(x) * 0x27d4eb2du) ^ surf_hash(u32(y) * 0x165667b1u)));
    return f32(h >> 8u) / 16777216.0;
}

// Smooth noise 0..1 on a grid of 1.
fn surf_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = smoothstep(vec2<f32>(0.0), vec2<f32>(1.0), p - i);
    let c = vec2<i32>(i);
    let a = surf_unit(seed, c.x, c.y);
    let b = surf_unit(seed, c.x + 1, c.y);
    let d = surf_unit(seed, c.x, c.y + 1);
    let e = surf_unit(seed, c.x + 1, c.y + 1);
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

fn sech2(x: f32) -> f32 {
    let c = cosh(min(abs(x), 12.0));
    return 1.0 / (c * c);
}

// How much later (in wave periods) wave `n` comes at `p` than its mates:
// no crest is a ruled line.
fn surf_late(p: vec2<f32>, n: i32) -> f32 {
    let seed = u32(n) * 7u;
    return (surf_noise(p / 41.0, seed) - 0.5) * 0.17 + (surf_noise(p / 9.0, seed + 1u) - 0.5) * 0.045;
}

// Twin of set_height. Floor division also keeps the set before time zero intact.
fn surf_set_height(n: i32) -> f32 {
    // Divide towards zero after biasing negative numbers. A signed
    // remainder can differ between shader backends for the previous set.
    let group = (n - select(0, 6, n < 0)) / 7;
    let peak = 1 + i32(5.0 * surf_unit(981u, group, 0));
    let roll = surf_unit(977u, n, 0);
    let distance = abs(n - 7 * group - peak);
    return select(select(0.72 + 0.43 * roll, 1.02 + 0.3 * roll, distance == 1),
        1.76 + 0.4 * roll, distance == 0);
}

// How high wave `n` is at `p`, about 1: waves come in sets, and each is
// higher in some places along the beach than in others.
fn surf_size(p: vec2<f32>, n: i32) -> f32 {
    let broad = 0.62 + 0.76 * surf_noise(p / 33.0, u32(n) * 7u + 2u);
    // Within a crest there are gaps where it has not broken yet.
    let gaps = 0.76 + 0.48 * surf_noise(p / 10.5, u32(n) * 7u + 5u);
    let height = surf_set_height(n);
    let variation = 1.0 - 0.5 * smoothstep(1.3, 1.75, height);
    return height * (1.0 + (broad * gaps - 1.0) * variation);
}

struct Wave {
    // Surface above the still level (m).
    eta: f32,
    // How far the crest is thrown ahead of itself (m) and falls (m).
    lip: f32,
    drop: f32,
    // How hard this stretch of the lip is landing. Also drives the spray.
    impact: f32,
    // Whitewater on the front and the crest, 0..1.
    white: f32,
    // Foam the last wave left behind, 0..1.
    trail: f32,
    // The thin top of a wave about to break, 0..1.
    crest: f32,
    // Seconds since its crest went by, negative before it comes, and how
    // long its front takes to pass (s).
    behind: f32,
    front: f32,
    // How high it stands here at its crest (m).
    high: f32,
};

// How far the water between two waves lies below the still level (m), for
// waves `free` high over `h` metres: the mean of what they sink it by.
fn surf_between(free: f32, h: f32) -> f32 {
    return 0.13 * min(free, 0.6 * h + 0.05);
}

// The wave at `p` over a shore, `t` seconds on the sea's clock, for waves
// `height` high in open water.
fn surf_wave(p: vec2<f32>, shore: Shore, t: f32, height: f32) -> Wave {
    var out: Wave;
    let tall = height * shore.open;
    if tall <= 0.001 || shore.depth < -1.5 {
        return out;
    }
    let period = wp.surf.y;
    let phi = (t + shore.tau) / period;
    let turn = floor(phi + 0.5);
    let n = i32(turn);
    let late = surf_late(p, n);
    let s = phi - turn + late;
    let h = max(shore.depth, 0.0);
    let shoal = pow(SURF_DEEP_M / clamp(shore.depth, 0.3, 40.0), 0.25);
    let scale = surf_size(p, n);
    let free = tall * scale * shoal;
    let ratio = free / max(h, 0.05);
    // Broken, 0..1, and the height a broken wave keeps.
    let broken = smoothstep(0.62, 1.0, ratio);
    let surge = 0.5 + 0.18 * smoothstep(1.3, 2.0, scale);
    let bore = min(free, surge * h + 0.1 * smoothstep(-0.25, 0.1, shore.depth));
    let high = mix(min(free, 0.9 * h + 0.02), bore, broken);
    // Crest widths as parts of the period: a solitary wave's, then steeper
    // in front, then a wall of whitewater with a long back.
    let c = sqrt(SURF_G * (h + 0.5 * high + 0.05));
    let round = clamp(h * sqrt(1.3333 * max(h, 0.05) / max(high, 0.05)) / (c * period), 0.02, 0.17);
    let steep = smoothstep(0.3, 0.62, ratio);
    let front = mix(round * (1.0 - 0.6 * steep), clamp((0.45 * high + 0.1) / (c * period), 0.004, 0.17), broken);
    let back = mix(round * (1.0 + 0.4 * steep), 0.13, broken);
    let width = select(back, front, s < 0.0);
    // Nothing is left of a wave where its neighbour takes over.
    let away = smoothstep(0.24, 0.38, abs(s));
    let profile = sech2(s / width) * (1.0 - away);
    // A wave sinks the water round it by what it lifts itself; where the next
    // one takes over, both have sunk it by the same. A step there of a few
    // centimetres is a sharp edge along the whole trough, which glitters.
    out.eta = high * profile - mix(0.8 * high * (front + back), surf_between(tall * shoal, h), away);
    out.high = high;
    let behind = s * period;
    out.behind = behind;
    out.front = front * period;
    out.crest = steep * (1.0 - 0.8 * broken) * profile;
    if ratio > 0.4 && s > -4.0 * front {
        // The lip spills in sections. Follow this point to the crest so the
        // whole face, from the top to the foot, shares one stage of the fall.
        // Each stretch folds over as it meets the next patch of shallow water.
        let crest = p + surf_run(shore) * clamp(behind, -0.5, 0.5);
        let seed = u32(n) * 7u;
        let load = 0.72 * surf_noise(crest / 3.2, seed + 6u)
            + 0.28 * surf_noise(crest / 1.16, seed + 4u);
        let spent = smoothstep(0.95, 1.5, ratio);
        let fall = smoothstep(0.23, 0.76, load);
        let local = ratio + (fall - 0.5) * 0.32;
        let plunge = smoothstep(0.56, 0.82, local) * (1.0 - spent);
        let breaking = smoothstep(0.64, 1.02, local);
        out.impact = breaking * (0.18 + 0.82 * fall);
        let top = clamp((profile - 0.4) / 0.6, 0.0, 1.0);
        // The cap pitches out, then drops. A low tongue of froth runs out
        // ahead of the collapsing section, even after the curl is spent.
        let x = s / front;
        let toe = smoothstep(-3.5, -1.45, x) * (1.0 - smoothstep(-1.45, 0.25, x));
        let reach = out.impact * min(high, 0.85);
        out.lip = high * top * top * (plunge * (1.14 - 0.52 * fall) + 0.1 * broken)
            + 0.24 * reach * toe;
        out.drop = high * plunge * (0.14 + 0.19 * fall) * top * top * top
            + reach * (0.12 * top - 0.30 * toe);
        // First a feather on the rim, then whitewater down to the toe.
        let ahead = smoothstep(-2.25 - 1.75 * out.impact, -1.1 - 0.87 * out.impact, x);
        let spill = smoothstep(0.56, 0.87, local) * smoothstep(0.68, 0.99, profile);
        out.white = max(breaking * select(exp(-behind / 0.55), ahead, s < 0.0), spill);
    }
    // Leave foam only where this wave broke. At the handover the next wave
    // looks back at this same crest, even when it was the giant of the set.
    let usual = tall * shoal / max(h, 0.05);
    // (Its own lateness is left out by the time the next wave takes over.)
    let since = s - late * away;
    // Churn the old lace into fresh foam over a few frames. Switching from
    // one wave's age to the next in a single frame shows through the gaps.
    let age = max(since, 0.0) * period;
    let fresh = smoothstep(0.0, min(0.23, period * 0.2), age);
    if usual > 0.18 {
        var old = 0.0;
        if fresh < 1.0 {
            old = surf_residue(p, n - 1, usual * surf_size(p, n - 1), (1.0 + since) * period);
        }
        out.trail = mix(old, surf_residue(p, n, ratio, age), fresh);
    }
    return out;
}

// Dense ropes of bubbles survive between patches of clear water. The
// thinner parts drain first, at different places on each successive wave.
fn surf_residue(p: vec2<f32>, n: i32, ratio: f32, age: f32) -> f32 {
    let dense = surf_noise(p / 2.7, u32(n) * 7u + 6u);
    let spread = smoothstep(0.55, 1.22, ratio);
    let life = mix(1.25, 4.65, smoothstep(0.18, 0.78, dense));
    return spread * exp(-age / life);
}

// How a crest runs over the shore at `p` (m/s): towards the beach, slower the
// shallower it gets.
fn surf_run(shore: Shore) -> vec2<f32> {
    let g = shore.tau_grad;
    return -g / max(dot(g, g), 0.015);
}

// Whitewater tumbles along with its wave. A pattern that stood still in the
// world would race through the front and change from frame to frame, so the
// pattern is carried at the wave's own speed: two copies of it, each set back
// while the other is the one seen, because the speed differs from place to
// place and would pull a pattern apart in the long run.
const RIDE_S: f32 = 1.5;

struct Ride {
    a: vec2<f32>,
    b: vec2<f32>,
    // Shares of the two copies.
    wa: f32,
    wb: f32,
};

fn surf_ride(p: vec2<f32>, run: vec2<f32>, t: f32) -> Ride {
    let k = t / RIDE_S;
    let fa = fract(k);
    let fb = fract(k + 0.5);
    var out: Ride;
    // Each round of a copy starts elsewhere in the pattern.
    out.a = p - run * ((fa - 0.5) * RIDE_S) + vec2<f32>(5.3, 11.9) * f32(i32(floor(k)) % 64);
    out.b = p - run * ((fb - 0.5) * RIDE_S) + vec2<f32>(9.7, 3.1) * f32(i32(floor(k + 0.5)) % 64);
    out.wa = smoothstep(0.0, 1.0, 1.0 - abs(2.0 * fa - 1.0));
    out.wb = 1.0 - out.wa;
    return out;
}

// The white water of a front does more than ride along: it pours down the face
// faster than the wave runs, and its lumps rise and burst within half a second.
// A pattern that only rode along would slide in like one stiff piece.
const POUR: f32 = 1.3;

// Round lumps of froth with sharp creases between them, 0..1 (x), and their
// slope (yz), about one to each square of 1. Each swells and bursts at a pace
// of its own, in about 1.3 of `t`, and jostles its neighbours meanwhile.
fn surf_lumps(p: vec2<f32>, t: f32, seed: u32) -> vec3<f32> {
    let i = floor(p);
    let f = p - i;
    let c = vec2<i32>(i);
    var out = vec3<f32>(0.0);
    var sum = 0.0;
    for (var z = -1; z <= 1; z++) {
        for (var x = -1; x <= 1; x++) {
            let h = surf_hash(seed ^ surf_hash((u32(c.x + x) * 0x27d4eb2du) ^ surf_hash(u32(c.y + z) * 0x165667b1u)));
            let own = vec4<f32>(vec4<u32>(h, h >> 8u, h >> 16u, h >> 24u) & vec4<u32>(255u)) / 256.0;
            let beat = sin(t * (3.0 + 4.0 * own.x) + own.y * 6.2832);
            let mid = vec2<f32>(f32(x), f32(z)) + 0.15 + 0.7 * own.zw + 0.16 * vec2<f32>(beat, sin(t * (2.0 + 3.0 * own.w) + own.x * 6.2832));
            let d = f - mid;
            let tall = 0.62 + 0.38 * beat;
            let v = tall * (1.0 - 0.85 * dot(d, d));
            // (The crease between two lumps is a fold, not a straight cut.)
            let w = exp(14.0 * v);
            out += vec3<f32>(v, -1.7 * tall * d) * w;
            sum += w;
        }
    }
    return out / sum;
}

// How the white water is heaped at `q`: 0 in its deepest creases to 1 (x), and
// the slope of its small lumps, which no mesh can draw (yz, per metre).
// `fine` leaves out what is too small to see, 0..1.
const HEAP_MEAN: f32 = 0.55;

fn heap_of(q: vec2<f32>, t: f32, fine: f32) -> vec3<f32> {
    // Turned against each other, so that no two sizes share their rows.
    let b = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    let c = mat2x2<f32>(0.28, 0.96, -0.96, 0.28);
    // Froth is torn, not blown up like bubbles: bent out of its round.
    let bent = q + (vec2<f32>(surf_noise(q * 2.3 + 4.1, 97u), surf_noise(q * 2.3 + 4.1, 98u)) - 0.5) * 0.5
        + (vec2<f32>(surf_noise(q * 6.1 + 9.2, 97u), surf_noise(q * 6.1 + 9.2, 98u)) - 0.5) * 0.2;
    let big = surf_lumps(bent * 1.9, t / 0.7, 91u);
    let mid = surf_lumps(b * bent * 4.3 + big.yz * 0.35, t / 0.45, 92u);
    if fine <= 0.0 {
        return vec3<f32>(big.x * 0.5 + mid.x * 0.3 + 0.13, 0.0, 0.0);
    }
    let torn = (vec2<f32>(surf_noise(q * 13.0, 99u), surf_noise(q * 13.0 + 31.0, 99u)) - 0.5) * 0.09;
    let small = surf_lumps(c * (bent + torn) * 11.0 + mid.yz * 0.3, t / 0.3, 93u);
    let tiny = surf_lumps(b * (q + torn * 0.6) * 27.0 + small.yz * 0.3, t / 0.22, 94u);
    return vec3<f32>(
        big.x * 0.5 + mid.x * 0.3 + mix(0.13, small.x * 0.15 + tiny.x * 0.05, fine),
        mid.yz * b * (0.3 * 4.3) + (small.yz * c * (0.12 * 11.0) + tiny.yz * b * (0.03 * 27.0)) * fine,
    );
}

// The heaps of a front that runs by at `run`, for the place `laid` on it.
fn surf_heap(laid: vec2<f32>, run: vec2<f32>, t: f32, fine: f32) -> vec3<f32> {
    let ride = surf_ride(laid, run * POUR, t);
    // The mean of two patterns is flatter than either: as lively again.
    let lively = 1.0 / sqrt(ride.wa * ride.wa + ride.wb * ride.wb);
    let mean = vec3<f32>(HEAP_MEAN, 0.0, 0.0);
    let a = heap_of(ride.a, t, fine) - mean;
    let b = heap_of(ride.b, t, fine) - mean;
    return mean + (a * ride.wa + b * ride.wb) * lively;
}

// How much of a front's froth is still astir in the water it ran through, 1
// right behind it and settled within some three seconds. `trail`: `Wave.trail`.
fn surf_astir(trail: f32) -> f32 {
    return trail * trail;
}

// The backwash stretches the lace into fingers. Slow eddies shear the
// strands sideways. Use one moving point for the net, lumps and their tilt.
fn surf_drift(p: vec2<f32>, run: vec2<f32>, t: f32) -> vec2<f32> {
    let along = run / max(length(run), 1.0);
    let across = vec2<f32>(-along.y, along.x);
    let q = p + along * (0.32 * t);
    let shear = surf_noise(q * 0.72, 131u) - 0.5;
    let curl = surf_noise(q * 1.23 + across * shear, 132u) - 0.5;
    return p + along * (0.88 * shear) + across * (0.34 * curl);
}

// Heaps at the drifting point, churning more slowly than the front.
fn surf_left(p: vec2<f32>, t: f32, fine: f32) -> vec3<f32> {
    return heap_of(p, t * 0.55, fine);
}

// How far the heaps of a wave stand out (m).
fn heap_size(w: Wave) -> f32 {
    return w.white * min(0.75 * w.high + 0.03, 0.45);
}

// Metres `p` lies behind the middle of the front of the wave that passes,
// `speed` being that of `surf_run`.
fn behind_front(w: Wave, speed: f32, spacing: f32) -> f32 {
    // At a distance the spilling edge can fall between rows. Centre the
    // tightest sampling there. Up close we resolve both it and the curl.
    let toe = smoothstep(0.25, 0.85, spacing) * min(1.45 * w.front * speed, 0.55);
    return (w.behind + 0.8 * w.front) * speed + toe;
}

// Where the sheet's vertex that rests at `rest` is best placed: near the
// front of the wave that passes, at one of a row of places that go with it.
// A front is a few tenths of a metre wide and runs a quarter of a cell each
// frame, so vertices that stay where they are catch it differently every time
// and its crest jumps. A vertex keeps its place in the wave until the wave has
// run on by one vertex, then takes over the place of the one before it: the
// front is always drawn through the same points of itself, close together.
// `spacing` is what lies between two vertices.
fn surf_gather(rest: vec2<f32>, shore: Shore, t: f32, spacing: f32) -> vec2<f32> {
    let run = surf_run(shore);
    let speed = length(run);
    let reach = min(10.0 * spacing, 0.3 * wp.surf.y * speed);
    if speed < 0.05 || shore.open <= 0.0 {
        return rest;
    }
    let d = behind_front(surf_wave(rest, shore, t, wp.surf.x), speed, spacing);
    let x = abs(d) / max(reach, 0.01);
    if x >= 1.0 {
        return rest;
    }
    // Its place in the row, or its own place where the row fades out.
    // Ease between rows. Snapping to the nearest row skips a whole strip
    // in one frame when the crest passes diagonally across the lattice.
    let rows = d / spacing;
    let riding = floor(rows) + smoothstep(0.17, 0.83, fract(rows));
    // Close up we have enough vertices to keep sampling between the rows.
    // Coarser patches need the full pull or they can miss a narrow crest.
    let pull = mix(0.22, 1.0, smoothstep(0.125, 0.5, spacing));
    let row = mix(d, riding * spacing, pull * (1.0 - smoothstep(0.45, 0.95, x)));
    // Two thirds of the way to the front near it, nothing from `reach` on.
    let y = 1.0 - min(abs(row) / reach, 1.0);
    let place = row * (1.0 - 0.72 * y * y);
    let ahead = run / speed;
    let p = rest + ahead * (d - place);
    // The speed changes on the way there: once more from where that led.
    let there = shore_at(p);
    let off = behind_front(surf_wave(p, there, t, wp.surf.x), length(surf_run(there)), spacing) - place;
    return p + ahead * clamp(off, -0.5 * spacing, 0.5 * spacing);
}

// The sea's long waves at `p`: height, d/dx, d/dz of the directional swell
// out in deep water, giving way to the surf over the shelf.
fn deep_share(shore: Shore) -> f32 {
    return mix(1.0, smoothstep(3.0, 9.0, shore.depth), min(shore.open * 4.0, 1.0));
}

struct Swash {
    // Height of the film's edge above the still level (m).
    reach: f32,
    // Seconds since that wave arrived.
    since: f32,
    // Highest it got (m).
    peak: f32,
    // Metres its water has yet to slide up the sand to where the wave as a
    // whole turns, or has slid back from there (negative).
    ride: f32,
};

// How steep the beach is (m per m), as its swash feels it.
fn swash_slope(shore: Shore) -> f32 {
    return clamp(length(shore.lie), 0.02, 0.5);
}

// How high above the still level the water runs up a beach at most, if a
// steep one would let it reach `peak`. It loses its strength on the way: on a
// flat beach it is spent after some metres, however little it has climbed.
const RUN_UP_M: f32 = 6.0;

fn swash_high(peak: f32, slope: f32) -> f32 {
    let q = peak / (RUN_UP_M * slope);
    return peak / pow(1.0 + q * q * q, 0.3333);
}

// The sheet of water a broken wave sends up the sand, at `p` on a beach.
fn surf_swash(p: vec2<f32>, shore: Shore, t: f32, height: f32) -> Swash {
    var out: Swash;
    out.reach = -10.0;
    let period = wp.surf.y;
    let slope = swash_slope(shore);
    // Where it sets out from, below the still level.
    let low = min(0.12, 2.5 * slope);
    let n0 = i32(floor(t / period + 0.2));
    for (var k = 0; k < 3; k++) {
        let n = n0 - k;
        let since = (t / period - f32(n) + surf_late(p, n)) * period;
        if since < 0.0 {
            continue;
        }
        let tongue = 0.62 + 0.5 * surf_noise(p / 6.5, u32(n) * 7u + 3u) + 0.26 * surf_noise(p / 2.1, u32(n) * 7u + 4u);
        let push = 0.62 * height * shore.open * surf_size(p, n);
        let peak = swash_high(push * tongue, slope);
        let up = 0.33 * period;
        var g = 0.0;
        if since < up {
            // It gathers speed before it slows, or it would shoot up the sand.
            let u = since / up;
            g = u * u * (3.0 - 2.0 * u);
        } else {
            let a = (since - up) / (0.8 * period);
            g = 1.0 - a * a;
        }
        let reach = -low + (peak + low) * max(g, -0.5);
        if reach > out.reach {
            out.reach = reach;
            out.since = since;
            out.peak = peak;
            // Not by its tongues: they differ from metre to metre, and what
            // rides on them would be sheared to shreds.
            out.ride = (swash_high(push, slope) + low) * (max(g, -0.5) - 1.0) / slope;
        }
    }
    return out;
}

// How far what floats on the sheet lies from its place in the sheet: it rides
// up the sand and back.
fn swash_ride(shore: Shore, sheet: Swash) -> vec2<f32> {
    return shore.lie / max(length(shore.lie), 0.02) * sheet.ride;
}
