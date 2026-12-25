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
    var gx = vec2<f32>(0.0);
    var gz = vec2<f32>(0.0);
    for (var z = 0; z < 3; z++) {
        for (var x = 0; x < 3; x++) {
            let at = clamp(vec2<i32>(i) + vec2<i32>(x - 1, z - 1), vec2<i32>(0), size - 1);
            let s = textureLoad(surf_tex, at, 0).xyz;
            v += s * wx[x] * wz[z];
            gx += s.xy * dx[x] * wz[z];
            gz += s.xy * wx[x] * dz[z];
        }
    }
    out.tau = v.x;
    out.tau_grad = vec2<f32>(gx.x, gz.x);
    out.depth = v.y;
    out.depth_grad = vec2<f32>(gx.y, gz.y);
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

// How high wave `n` is at `p`, about 1: waves come in sets, and each is
// higher in some places along the beach than in others.
fn surf_size(p: vec2<f32>, n: i32) -> f32 {
    return (0.72 + 0.5 * surf_unit(977u, n, 0)) * (0.62 + 0.76 * surf_noise(p / 33.0, u32(n) * 7u + 2u));
}

struct Wave {
    // Surface above the still level (m).
    eta: f32,
    // How far the crest is thrown ahead of itself (m) and falls (m).
    lip: f32,
    drop: f32,
    // Whitewater on the front and the crest, 0..1.
    white: f32,
    // Foam the last wave left behind, 0..1.
    trail: f32,
    // The thin top of a wave about to break, 0..1.
    crest: f32,
};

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
    let s = phi - turn + surf_late(p, n);
    let h = max(shore.depth, 0.0);
    let shoal = pow(SURF_DEEP_M / clamp(shore.depth, 0.3, 40.0), 0.25);
    let free = tall * surf_size(p, n) * shoal;
    let ratio = free / max(h, 0.05);
    // Broken, 0..1, and the height a broken wave keeps.
    let broken = smoothstep(0.62, 1.0, ratio);
    let bore = min(free, 0.5 * h + 0.1 * smoothstep(-0.25, 0.1, shore.depth));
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
    let profile = sech2(s / width) * (1.0 - smoothstep(0.24, 0.38, abs(s)));
    out.eta = high * (profile - 0.8 * (front + back));
    let plunge = smoothstep(0.5, 0.78, ratio) * (1.0 - smoothstep(0.95, 1.5, ratio));
    let top = clamp((profile - 0.4) / 0.6, 0.0, 1.0);
    out.lip = high * top * top * (1.15 * plunge + 0.25 * broken);
    out.drop = high * plunge * 0.3 * top * top * top;
    out.crest = steep * (1.0 - 0.8 * broken) * profile;
    // White: the tumbling front and the crest, thinning down the back.
    let behind = s * period;
    let ahead = smoothstep(-2.4 * front, -1.1 * front, s);
    let spill = smoothstep(0.78, 0.95, ratio) * smoothstep(0.75, 0.98, profile);
    out.white = clamp(max(broken * select(exp(-behind / 0.8), ahead, s < 0.0), spill), 0.0, 1.0);
    // The lace it leaves, older the longer ago the last crest went by.
    let usual = tall * shoal / max(h, 0.05);
    let age = select(s, 1.0 + s, s < 0.0) * period;
    out.trail = smoothstep(0.55, 1.3, usual) * exp(-max(age, 0.0) / 3.4);
    return out;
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
};

// The sheet of water a broken wave sends up the sand, at `p` on a beach.
fn surf_swash(p: vec2<f32>, open: f32, t: f32, height: f32) -> Swash {
    var out: Swash;
    out.reach = -10.0;
    let period = wp.surf.y;
    let n0 = i32(floor(t / period + 0.2));
    for (var k = 0; k < 3; k++) {
        let n = n0 - k;
        let since = (t / period - f32(n) + surf_late(p, n)) * period;
        if since < 0.0 {
            continue;
        }
        let tongue = 0.62 + 0.5 * surf_noise(p / 6.5, u32(n) * 7u + 3u) + 0.26 * surf_noise(p / 2.1, u32(n) * 7u + 4u);
        let peak = 0.62 * height * open * surf_size(p, n) * tongue;
        let up = 0.33 * period;
        var g = 0.0;
        if since < up {
            let a = 1.0 - since / up;
            g = 1.0 - a * a;
        } else {
            let a = (since - up) / (0.8 * period);
            g = 1.0 - a * a;
        }
        let reach = -0.12 + (peak + 0.12) * max(g, -0.5);
        if reach > out.reach {
            out.reach = reach;
            out.since = since;
            out.peak = peak;
        }
    }
    return out;
}
