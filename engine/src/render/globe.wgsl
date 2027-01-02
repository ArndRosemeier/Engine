// A planet of full size (crate::globe): its ground in patches, the sea over
// it, and the air round all of it, seen from any side.
//
// Everything is measured from the eye, so a patch near by keeps its
// centimetres; only directions and heights come from the planet's middle.

struct Globe {
    view_proj: mat4x4<f32>,
    // Clip space back to ways from the eye, for the sky's rays.
    inv_view_proj: mat4x4<f32>,
    // w: seconds.
    eye: vec4<f32>,
    // The planet's middle seen from the eye; its radius.
    middle: vec4<f32>,
    // The way up at the eye; its height above the radius.
    up: vec4<f32>,
    // The planet's own axes in the world.
    ax: vec4<f32>,
    ay: vec4<f32>,
    az: vec4<f32>,
    // Towards the sun; its light above the air.
    sun: vec4<f32>,
    // The sea's own colour; whether there is one.
    water: vec4<f32>,
    // Streamed land's reach round the eye, how far the globe ducks under it,
    // how much of the sky is ours, whether there is air.
    land: vec4<f32>,
    // Rayleigh scattering per metre; its height.
    rayleigh: vec4<f32>,
    // Mie scattering, extinction, height, lean.
    mie: vec4<f32>,
    // Ozone; the air's top above the radius.
    ozone: vec4<f32>,
    // The eye in the clouds' noise, in its periods; periods per metre
    // (0: no clouds).
    cloud_eye: vec4<f32>,
    // Where clouds begin and end above the radius, extinction per metre of
    // the thickest, steps.
    cloud: vec4<f32>,
    // The view's own way; what shifts the march from frame to frame.
    ahead: vec4<f32>,
    // Turns depth into metres along `ahead`; the edges' wisps; unused.
    depth: vec4<f32>,
    // The corner of the map of the clouds' shadows from the eye, on the
    // plane where clouds begin; metres per texel.
    shade: vec4<f32>,
    // Where the sun is down: towards the moons, their light, and the sky's
    // on level ground (w: the air's share at the eye). Without air only the
    // last, by day too.
    night_toward: vec4<f32>,
    night_key: vec4<f32>,
    night_sky: vec4<f32>,
    // The air's glow by night where it is thick.
    night_glow: vec4<f32>,
};

struct Vertex {
    at: vec4<f32>,
    to_parent: vec4<f32>,
};

struct Patch {
    // Its middle from the eye; how far it is folded into its parent at least.
    middle: vec4<f32>,
    // The face's u axis in the world; its size in metres.
    along: vec4<f32>,
    // Where folding begins and ends, metres from the eye; unused.
    fold: vec4<f32>,
    // Slot, parent's slot, level, which quarter of the parent (x + 2 y).
    slot: vec4<u32>,
    // Where it lies on its face, in patches; the face.
    lattice: vec4<u32>,
};

@group(0) @binding(0) var<uniform> g: Globe;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> patches: array<Patch>;
@group(0) @binding(3) var cover_tex: texture_2d_array<f32>;
@group(0) @binding(4) var shape_tex: texture_2d_array<f32>;
@group(0) @binding(5) var trans_tex: texture_2d<f32>;
@group(0) @binding(6) var ms_tex: texture_2d<f32>;
@group(0) @binding(7) var sky_tex: texture_2d<f32>;
@group(0) @binding(8) var smp: sampler;
@group(0) @binding(9) var cover_cube: texture_cube<f32>;
@group(0) @binding(10) var cloud_tex: texture_3d<f32>;
@group(0) @binding(11) var cloud_smp: sampler;
@group(0) @binding(12) var lights_tex: texture_2d_array<f32>;

const PI: f32 = 3.14159265;

// ---- The air ---------------------------------------------------------------

fn table_uv(at: vec2<f32>, size: vec2<f32>) -> vec2<f32> {
    return (clamp(at, vec2<f32>(0.0), vec2<f32>(1.0)) * (size - 1.0) + 0.5) / size;
}

// How much sunlight comes through the air to a height, where the sun stands
// at `mu` over level (crate::atmosphere, Tables::trans_uv).
fn sun_through(high: f32, mu: f32) -> vec3<f32> {
    let big = g.middle.w;
    let top = g.ozone.w;
    let h = clamp(high, 0.0, top);
    let r = big + h;
    // Written so that the radius' own size does not eat the metres.
    let span = sqrt(top * (2.0 * big + top));
    let rho = sqrt(h * (2.0 * big + h));
    // Dips under the ground's edge: a soft line, half a degree of sun.
    let edge = -rho / r;
    let lit = smoothstep(edge - 0.01, edge, mu);
    if lit <= 0.0 {
        return vec3<f32>(0.0);
    }
    let m = max(mu, edge);
    let d = max(-r * m + sqrt(max(r * r * m * m + (top - h) * (2.0 * big + top + h), 0.0)), 0.0);
    let d_min = top - h;
    let x = (d - d_min) / max(rho + span - d_min, 1e-3);
    let uv = table_uv(vec2<f32>(x, rho / span), vec2<f32>(64.0, 32.0));
    return textureSampleLevel(trans_tex, smp, uv, 0.0).rgb * lit;
}

fn more_light(high: f32, mu: f32) -> vec3<f32> {
    let uv = table_uv(vec2<f32>(mu * 0.5 + 0.5, high / g.ozone.w), vec2<f32>(16.0));
    return textureSampleLevel(ms_tex, smp, uv, 0.0).rgb;
}

// Sky light on level ground, for a sun of light 1.
fn sky_light(high: f32, mu: f32) -> vec3<f32> {
    let uv = table_uv(vec2<f32>((mu + 0.3) / 1.3, high / SKY_TOP), vec2<f32>(64.0, 4.0));
    return textureSampleLevel(sky_tex, smp, uv, 0.0).rgb;
}

// How much it is day, and how much the moons light, where the sun stands at
// `mu` over level: as in `sky_lighting_moons` (crate::sky), which lights all
// that is no part of the globe.
fn day_at(mu: f32) -> f32 {
    return smoothstep(-0.12, 0.15, mu);
}

// Sky light on level ground by day and by night. Under the sky dusk fades as
// it does for the scene; seen from space the air's own light is all there is.
fn sky_over(high: f32, mu: f32) -> vec3<f32> {
    let day = day_at(mu);
    return g.night_sky.rgb * (1.0 - day)
        + sky_light(high, mu) * g.sun.w * mix(1.0, day, g.night_sky.w);
}

fn moons_at(mu: f32) -> f32 {
    return (1.0 - smoothstep(-0.2, 0.02, mu)) * (1.0 - smoothstep(-0.07, -0.03, mu));
}

struct Air {
    light: vec3<f32>,
    through: vec3<f32>,
};

// How high above the radius the point `t` metres along `dir` is. The eye's
// own height is known to a metre, and what the way adds is worked out apart.
fn high_at(dir: vec3<f32>, t: f32) -> f32 {
    let r = g.middle.w + g.up.w;
    let along = dot(dir, g.up.xyz);
    let more = t * (t + 2.0 * r * along);
    return g.up.w + more / (sqrt(max(r * r + more, 0.0)) + r);
}

// The ways from the eye into and out of the ball `h` metres above the radius;
// y < x when it is missed.
fn ball(dir: vec3<f32>, h: f32) -> vec2<f32> {
    let r = g.middle.w + g.up.w;
    let b = r * dot(dir, g.up.xyz);
    // r^2 - ball^2, without squaring millions first.
    let c = (g.up.w - h) * (r + g.middle.w + h);
    let disc = b * b - c;
    if disc < 0.0 {
        return vec2<f32>(1.0, -1.0);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s);
}

const AIR_STEPS: i32 = 16;

// The air between the eye and `far` metres along `dir`.
fn air_between(dir: vec3<f32>, far: f32) -> Air {
    var air = Air(vec3<f32>(0.0), vec3<f32>(1.0));
    if g.land.w <= 0.0 {
        return air;
    }
    let shell = ball(dir, g.ozone.w);
    let near = max(shell.x, 0.0);
    let end = min(shell.y, far);
    if end <= near {
        return air;
    }
    let span = end - near;
    let c = dot(dir, g.sun.xyz);
    let lean = g.mie.w;
    let p_r = 3.0 / (16.0 * PI) * (1.0 + c * c);
    let p_m = (1.0 - lean * lean)
        / (4.0 * PI * pow(max(1.0 + lean * lean - 2.0 * lean * c, 1e-4), 1.5));
    // Steps are close together where the air is thick: at the eye when it is
    // low down, at the far end when it looks in from outside, and where a way
    // that only grazes the planet comes lowest, both sides of that.
    let lowest = clamp(-dot(dir, g.up.xyz) * (g.middle.w + g.up.w) - near, 0.0, span);
    var before = 0.0;
    var night = vec3<f32>(0.0);
    for (var i = 0; i < AIR_STEPS; i++) {
        let after = air_step(f32(i + 1) / f32(AIR_STEPS), lowest, span);
        let t = air_step((f32(i) + 0.5) / f32(AIR_STEPS), lowest, span);
        let len = after - before;
        before = after;
        let at = near + t;
        let h = max(high_at(dir, at), 0.0);
        let up = normalize(dir * at - g.middle.xyz);
        let mu = dot(up, g.sun.xyz);
        let ray = g.rayleigh.rgb * exp(-h / g.rayleigh.w);
        let dust = exp(-h / g.mie.z);
        let mie = g.mie.x * dust;
        let o = g.ozone.rgb * max(1.0 - abs(h - 25000.0) / 15000.0, 0.0);
        let ext = ray + vec3<f32>(g.mie.y * dust) + o;
        let source = (ray * p_r + vec3<f32>(mie * p_m)) * sun_through(h, mu)
            + (ray + vec3<f32>(mie)) * more_light(h, mu);
        let pass_on = exp(-ext * len);
        let lit = air.through * (vec3<f32>(1.0) - pass_on) / max(ext, vec3<f32>(1e-12));
        air.light += lit * source;
        night += lit * (ray + vec3<f32>(mie)) * (1.0 - day_at(mu));
        air.through *= pass_on;
    }
    // Radiance times pi, the engine's unit.
    air.light = air.light * PI * g.sun.w + night * g.night_glow.rgb;
    return air;
}

fn air_step(x: f32, lowest: f32, span: f32) -> f32 {
    let split = lowest / span;
    // At least a few steps for each side that has any length.
    let share = select(clamp(split, 0.2, 0.8), split, split < 1e-4 || split > 0.9999);
    if x < share {
        let y = 1.0 - x / share;
        return lowest * (1.0 - y * y);
    }
    let y = (x - share) / max(1.0 - share, 1e-6);
    return lowest + (span - lowest) * y * y;
}

// ---- Clouds -------------------------------------------------------------------

fn to_planet(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, g.ax.xyz), dot(v, g.ay.xyz), dot(v, g.az.xyz));
}

// How thick the cloud is at a place `at` from the eye and `h` above the
// radius, 0 to 1. What is smaller than `foot` metres shows as its mean.
fn cloud_at(at: vec3<f32>, h: f32, foot: f32, fine: bool) -> f32 {
    let hf = (h - g.cloud.x) / (g.cloud.y - g.cloud.x);
    if hf <= 0.0 || hf >= 1.0 {
        return 0.0;
    }
    let over = to_planet(normalize(at - g.middle.xyz));
    let wide = textureSampleLevel(cover_cube, smp, over, 0.0).r;
    if wide <= 0.004 {
        return 0.0;
    }
    let q = g.cloud_eye.xyz + to_planet(at) * g.cloud_eye.w;
    let cell = foot * g.cloud_eye.w;
    // Heaps of clouds, where the map knows only how many there are.
    let n1 = textureSampleLevel(cloud_tex, cloud_smp, q * 0.125 + 0.37, 0.0);
    let heap = mix(n1.r * 0.7 + n1.g * 0.3, 0.5, smoothstep(0.3, 1.2, cell));
    let cover = clamp(wide * 1.25 - 0.06 + (heap - 0.5) * 1.1 * (1.0 - wide * 0.6), 0.0, 1.0);
    if cover <= 0.0 {
        return 0.0;
    }
    // Flat below, and the more there is of it the higher it towers.
    let tall = 0.30 + 0.70 * cover;
    let shape = smoothstep(0.0, 0.06, hf) * (1.0 - smoothstep(tall * 0.45, tall, hf));
    // One cloud is a fifth of a period wide: past that a pixel would show all
    // of it or nothing, in hard little squares.
    let blur = smoothstep(0.015, 0.11, cell);
    // Of all sizes: large ones with small ones on them and between them.
    let large = textureSampleLevel(cloud_tex, cloud_smp, q * 0.375 + 0.61, 0.0).r;
    let base = mix(mix(textureSampleLevel(cloud_tex, cloud_smp, q, 0.0).r, large, 0.25 + 0.5 * n1.b), 0.62, blur);
    var d = clamp((base * shape - (1.0 - cover)) / max(cover, 1e-3), 0.0, 1.0);
    d *= 0.35 + 0.65 * cover;
    // From afar as much is hidden as there is cloud, no more.
    let mean = -log(1.0 - min(cover, 0.985)) / (g.cloud.z * (g.cloud.y - g.cloud.x) * tall * 0.65);
    d = mix(d, mean * shape, blur);
    if fine && d > 0.002 && cell < 0.06 {
        let w = textureSampleLevel(cloud_tex, cloud_smp, q * 5.0, 0.0).gba;
        let puffs = w.x * 0.625 + w.y * 0.25 + w.z * 0.125;
        let eat = mix(1.0 - puffs, puffs, clamp(hf * 3.0, 0.0, 1.0)) * g.depth.z * 0.5;
        let eaten = clamp((d - eat) / (1.0 - eat), 0.0, 1.0);
        d = mix(eaten, d, smoothstep(0.02, 0.06, cell));
    }
    return d;
}

// The share of the sun's light that the clouds leave on a place.
fn cloud_shade(at: vec3<f32>, high: f32, mu: f32, foot: f32) -> f32 {
    if g.cloud_eye.w <= 0.0 || mu <= 0.0 {
        return 1.0;
    }
    let deep = g.cloud.y - g.cloud.x;
    var od = 0.0;
    for (var i = 0; i < 3; i++) {
        let h = g.cloud.x + deep * (0.12 + 0.2 * f32(i));
        let p = at + g.sun.xyz * (max(h - high, 0.0) / max(mu, 0.08));
        od += cloud_at(p, h, max(foot, 60.0), false);
    }
    return mix(1.0, 0.10 + 0.90 * exp(-od * g.cloud.z * deep * 0.16), smoothstep(0.0, 0.08, mu));
}

// Henyey and Greenstein's, 1 in the mean.
fn lobe(c: f32, lean: f32) -> f32 {
    return (1.0 - lean * lean) / pow(max(1.0 + lean * lean - 2.0 * lean * c, 1e-3), 1.5);
}

// The clouds along `dir` before `far`: light, and how much they hide.
fn clouds_along(dir: vec3<f32>, far: f32, pixel: f32, shift: f32) -> vec4<f32> {
    let outer = ball(dir, g.cloud.y);
    let inner = ball(dir, g.cloud.x);
    let ground = ball(dir, 0.0);
    if g.cloud_eye.w <= 0.0 || outer.y <= max(outer.x, 0.0) {
        return vec4<f32>(0.0);
    }
    var from_ = max(outer.x, 0.0);
    var to = outer.y;
    if g.up.w < g.cloud.x {
        // Under them: not through the ground.
        if ground.y > ground.x && ground.x > 0.0 {
            return vec4<f32>(0.0);
        }
        from_ = inner.y;
    } else if inner.y > inner.x && inner.x > 0.0 {
        to = inner.x;
    }
    // The ground a pixel shows ends nearer on one side of it than on the
    // other: from far up by more than the clouds are high.
    to = min(to, far * (1.0 + pixel * 10.0));
    if to <= from_ || from_ > 2.5e6 && g.up.w < 20000.0 {
        return vec4<f32>(0.0);
    }
    let long = to - from_;
    let steps = i32(g.cloud.w);
    // Closer together by the eye when it is among them.
    let bend = mix(2.4, 1.0, smoothstep(2000.0, 30000.0, from_));
    let c = dot(dir, g.sun.xyz);
    let p1 = mix(lobe(c, 0.72), lobe(c, -0.25), 0.35);
    let p2 = mix(lobe(c, 0.36), lobe(c, -0.12), 0.35);
    var light = vec3<f32>(0.0);
    var left = 1.0;
    var mean = 0.0;
    var before = 0.0;
    for (var i = 0; i < steps; i++) {
        let after = long * pow(f32(i + 1) / f32(steps), bend);
        let len = after - before;
        let t = from_ + before + len * shift;
        before = after;
        let at = dir * t;
        let h = high_at(dir, t);
        let foot = max(t * pixel, min(len * 0.35, 1500.0));
        let d = cloud_at(at, h, foot, true);
        if d <= 0.001 {
            continue;
        }
        let sigma = d * g.cloud.z;
        let up = normalize(at - g.middle.xyz);
        let mu = dot(up, g.sun.xyz);
        // Cloud between here and the sun.
        var od = 0.0;
        var step_ = 130.0;
        var on = step_ * 0.5;
        for (var k = 0; k < 4; k++) {
            let q = at + g.sun.xyz * on;
            od += cloud_at(q, h + on * mu, max(foot, step_ * 0.4), k < 1) * g.cloud.z * step_;
            on += step_ * 1.4;
            step_ *= 1.9;
        }
        let hf = (h - g.cloud.x) / (g.cloud.y - g.cloud.x);
        // Light once scattered, and twice and more, which goes deeper.
        let sun = sun_through(h, mu) * g.sun.w * 0.25
            * (p1 * exp(-od) + 0.62 * p2 * exp(-od * 0.34) + 0.85 * exp(-od * 0.08));
        let sky = sky_over(min(h, SKY_TOP), mu) * (0.30 + 0.45 * hf);
        // Edges are darker than what lies behind them.
        let powder = 1.0 - 0.45 * exp(-sigma * 260.0);
        let pass_on = exp(-sigma * len);
        // The moons' light, lower down through more of the cloud.
        let moons = g.night_key.rgb * moons_at(mu) * (0.15 + 0.35 * hf);
        light += left * ((sun + moons) * powder + sky) * (1.0 - pass_on);
        mean += left * (1.0 - pass_on) * t;
        left *= pass_on;
        if left < 0.015 {
            left = 0.0;
            break;
        }
    }
    let hides = 1.0 - left;
    if hides < 0.002 {
        return vec4<f32>(0.0);
    }
    let air = air_between(dir, mean / hides);
    return vec4<f32>(light * air.through + air.light * hides, hides);
}

// ---- Noise finer than the maps ----------------------------------------------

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

// ---- The ground -------------------------------------------------------------

struct Out {
    @builtin(position) clip: vec4<f32>,
    // From the eye.
    @location(0) at: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) folded: f32,
    @location(3) @interpolate(flat) patch_no: u32,
};

fn to_world(v: vec3<f32>) -> vec3<f32> {
    return g.ax.xyz * v.x + g.ay.xyz * v.y + g.az.xyz * v.z;
}

@vertex
fn vs_ground(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Out {
    let p = patches[n];
    let v = vertices[p.slot.x * VERTICES + i];
    let fine = p.middle.xyz + to_world(v.at.xyz);
    let folded = max(p.middle.w, smoothstep(p.fold.x, p.fold.y, length(fine)));
    var at = fine + to_world(v.to_parent.xyz) * folded;
    // Streamed land lies over the globe near the eye: it ducks under that,
    // and comes up again past its edge.
    if g.land.x > 0.0 {
        let round_eye = length(at - g.up.xyz * dot(at, g.up.xyz));
        let down = 1.0 - smoothstep(g.land.x * 0.86, g.land.x * 1.15, round_eye);
        at -= normalize(at - g.middle.xyz) * down * g.land.y;
    }
    var o: Out;
    o.clip = g.view_proj * vec4<f32>(at + g.eye.xyz, 1.0);
    o.at = at;
    o.uv = vec2<f32>(v.at.w, v.to_parent.w);
    o.folded = folded;
    o.patch_no = n;
    return o;
}

// A place on a patch's tile of the atlas.
fn tile_uv(slot: u32, uv: vec2<f32>) -> vec3<f32> {
    let cell = vec2<f32>(f32(slot % TILES), f32((slot / TILES) % TILES));
    return vec3<f32>((cell * MAP + BORDER + uv * TEXELS) / (f32(TILES) * MAP), f32(slot / (TILES * TILES)));
}

struct Ground {
    cover: vec4<f32>,
    shape: vec4<f32>,
    lights: vec3<f32>,
};

fn ground_of(slot: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> Ground {
    let at = tile_uv(slot, uv);
    let k = TEXELS / (f32(TILES) * MAP);
    return Ground(
        textureSampleGrad(cover_tex, smp, at.xy, i32(at.z), dx * k, dy * k),
        textureSampleGrad(shape_tex, smp, at.xy, i32(at.z), dx * k, dy * k),
        textureSampleGrad(lights_tex, smp, at.xy, i32(at.z), dx * k, dy * k).rgb);
}

@fragment
fn fs_ground(in: Out) -> @location(0) vec4<f32> {
    let p = patches[in.patch_no];
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    var it = ground_of(p.slot.x, in.uv, dx, dy);
    let quarter = vec2<f32>(f32(p.slot.w & 1u), f32(p.slot.w >> 1u)) * 0.5;
    let old = ground_of(p.slot.y, select(in.uv, in.uv * 0.5 + quarter, p.slot.x != p.slot.y),
        dx * 0.5, dy * 0.5);
    let part = select(in.folded, 0.0, p.slot.x == p.slot.y);
    it.cover = mix(it.cover, old.cover, part);
    it.shape = mix(it.shape, old.shape, part);
    it.lights = mix(it.lights, old.lights, part);

    let far = length(in.at);
    let dir = in.at / far;
    let up = normalize(in.at - g.middle.xyz);
    let along = normalize(p.along.xyz - up * dot(up, p.along.xyz));
    let across = cross(up, along);
    let high = it.shape.z;
    let mu = dot(up, g.sun.xyz);

    // Without air sun and shade are as on everything else of the scene.
    var sun = g.rayleigh.rgb;
    var sky = g.night_sky.rgb;
    if g.land.w > 0.0 {
        sun = sun_through(max(high, 0.0), mu) * g.sun.w;
        sky = sky_over(max(high, 0.0), mu);
        let shade = cloud_shade(in.at, max(high, 0.0), mu, length(fwidth(in.uv)) * p.along.w);
        // What the clouds keep off comes down grey from all of them.
        sky += sun * max(mu, 0.0) * (1.0 - shade) * 0.28;
        sun *= shade;
    }

    let moons = g.night_key.rgb * moons_at(mu);
    let moon_up = max(dot(up, g.night_toward.xyz), 0.0);

    // What the maps are too coarse for, as far as a pixel still shows it.
    let texel = p.along.w / TEXELS;
    let foot = length(fwidth(in.uv)) * TEXELS;
    var rough_ground = vec3<f32>(0.0);
    var size = 1.0;
    for (var i = 0u; i < 4u; i++) {
        let seen = 1.0 - smoothstep(0.3, 0.9, foot / size);
        // The coarser maps hold this octave once they are blended away.
        let own = select(1.0, 1.0 - part, i == 0u);
        if seen * own > 0.0 {
            let fine = 64u << i;
            let n = lattice_noise(p.lattice.xy * fine, in.uv * f32(fine), 77u + p.slot.z + i);
            rough_ground += vec3<f32>(n.x * 0.5, n.yz) * seen * own * 0.5;
        }
        size *= 0.5;
    }

    let water_share = g.water.w * smoothstep(0.25, -0.25, high / max(texel * 0.02, 0.4));
    var color = vec3<f32>(0.0);
    if water_share < 1.0 {
        var tilt = it.shape.xy;
        let steep = length(tilt);
        tilt += rough_ground.yz * (0.03 + 0.22 * steep);
        let up_part = sqrt(max(1.0 - dot(tilt, tilt), 0.05));
        let n = normalize(along * tilt.x + across * tilt.y + up * up_part);
        let base = it.cover.rgb * (1.0 + clamp(rough_ground.x, -0.5, 0.5) * 0.35);
        // Rounds the sun's edge over slopes turned away from it.
        let nl = max(dot(n, g.sun.xyz), 0.0);
        // Hollows see less of the sky, and slopes some of the ground.
        let open = clamp(it.shape.w, 0.3, 1.15) * (0.55 + 0.45 * dot(n, up));
        let bounce = base * (sun * max(mu, 0.0) + sky) * 0.25 * (1.0 - dot(n, up));
        color = base * (sun * nl * min(it.shape.w, 1.0) + sky * open + bounce);
        color += base * moons * max(dot(n, g.night_toward.xyz), 0.0) * min(it.shape.w, 1.0);
        // The pale sheen of rough ground towards the sun, as streamed land
        // has it.
        color += sun * glint(g.sun.xyz, n, -dir, max(it.cover.a, 0.3), 0.04) * nl;
        // Rivers and lakes: smoother than any ground (globe/patch.rs,
        // `wetted`). Their light comes out of the water they carry, and the
        // sky and the sun lie on them.
        let inland = smoothstep(0.30, 0.08, it.cover.a);
        if inland > 0.0 {
            let flat_ = normalize(up - along * rough_ground.y * 0.02 - across * rough_ground.z * 0.02);
            let nv = clamp(dot(flat_, -dir), 0.0, 1.0);
            let fresnel = 0.02 + 0.80 * pow(1.0 - nv, 5.0);
            let lit = it.cover.rgb * (sun * max(mu, 0.0) + moons * moon_up + sky);
            let mirrored = sky * mix(1.9, 0.9, clamp(nv * 1.6, 0.0, 1.0));
            let still = mix(lit, mirrored, fresnel) + sun * glint(g.sun.xyz, flat_, -dir, 0.16, 0.02) * max(mu, 0.0)
                + moons * glint(g.night_toward.xyz, flat_, -dir, 0.16, 0.02) * moon_up;
            color = mix(color, still, inland);
        }
    }
    if water_share > 0.0 {
        color = mix(color, sea(p, in, it, up, along, across, dir, far, sun, sky, moons, foot * texel), water_share);
    }
    // Lamps go on as the sun goes down.
    color += it.lights * smoothstep(0.06, -0.08, mu);
    let air = air_between(dir, far);
    return vec4<f32>(min(color * air.through + air.light, vec3<f32>(60000.0)), 1.0);
}

// GGX, for light of `pi` radiance as the scene's shader has it.
fn glint(to: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32, f0: f32) -> f32 {
    let h = normalize(to + v);
    let nh = max(dot(n, h), 0.0);
    let nl = max(dot(n, to), 0.0);
    let nv = max(dot(n, v), 0.02);
    let a = rough * rough;
    let den = nh * nh * (a * a - 1.0) + 1.0;
    let d = a * a / (PI * den * den);
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let shade = 1.0 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
    let f = f0 + (1.0 - f0) * pow(max(1.0 - max(dot(v, h), 0.0), 0.0), 5.0);
    return min(d * shade * f * 0.25 * PI, 60.0);
}

fn sea(p: Patch, in: Out, it: Ground, up: vec3<f32>, along: vec3<f32>, across: vec3<f32>,
    dir: vec3<f32>, far: f32, sun: vec3<f32>, sky: vec3<f32>, moons: vec3<f32>, pixel_m: f32) -> vec3<f32> {
    // Swell a pixel can still show turns the surface; the rest only spreads
    // the sun's image.
    var slope = vec2<f32>(0.0);
    var hidden = 0.0;
    var wave = 320.0;
    for (var i = 0u; i < 5u; i++) {
        let cells = round(log2(max(p.along.w / wave, 1e-6)));
        let steep = 0.055;
        let seen = select(1.0 - smoothstep(0.25, 0.6, pixel_m / wave), 0.0, cells < 0.0);
        hidden += steep * steep * (1.0 - seen);
        if seen > 0.0 {
            let fine = 1u << u32(cells);
            let drift = g.eye.w * sqrt(1.56 * wave) / wave * 0.5;
            let n = lattice_noise(p.lattice.xy * fine, in.uv * f32(fine) + vec2<f32>(drift, drift * 0.6), 900u + i);
            slope += n.yz * steep * seen;
        }
        wave *= 0.37;
    }
    let n = normalize(up - along * slope.x - across * slope.y);
    let v = -dir;
    let rough = clamp(sqrt(0.010 + hidden * 2.2), 0.14, 0.40);
    let nv = clamp(dot(n, v), 0.0, 1.0);
    // Low down the sea laid near the eye goes on as this one (water_gpu.rs),
    // and both mirror the sky that stands over them.
    let low = 1.0 - smoothstep(8000.0, 30000.0, g.up.w);
    let fresnel = 0.02 + 0.98 * pow(1.0 - nv, 5.0) * (1.0 - rough * 1.1 * (1.0 - low));
    let nl = max(dot(n, g.sun.xyz), 0.0);
    // Down through the water to its floor and back.
    let deep = max(-it.shape.z, 0.0);
    let way = deep * (1.0 + 1.0 / max(nv, 0.25));
    let seen = exp(-vec3<f32>(0.34, 0.075, 0.055) * way);
    let moon_up = max(dot(up, g.night_toward.xyz), 0.0);
    let lit = sun * max(dot(up, g.sun.xyz), 0.0) + moons * moon_up + sky;
    let body = mix(g.water.rgb, it.cover.rgb * vec3<f32>(0.55, 0.80, 0.75), seen) * lit;
    // The sky it mirrors: paler and brighter low down.
    let back = reflect(dir, n);
    var mirrored = sky * mix(1.9, 0.9, clamp(dot(back, up) * 1.6, 0.0, 1.0));
    if low * fresnel > 0.01 {
        let rise = max(abs(dot(back, up)), 0.01);
        let out = normalize(back - up * dot(back, up)) * sqrt(1.0 - rise * rise) + g.up.xyz * rise;
        mirrored = mix(mirrored, air_between(out, 1e9).light, low);
    }
    return mix(body, mirrored, fresnel) + sun * glint(g.sun.xyz, n, v, rough, 0.02) * nl
        + moons * glint(g.night_toward.xyz, n, v, rough, 0.02) * moon_up;
}

// ---- The air behind it all ----------------------------------------------------

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    let at = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return SkyOut(vec4<f32>(at, 0.0, 1.0), at);
}

// Adds the air's light to the stars and the sun behind it, and dims them by
// what it takes (the blend multiplies what is there by alpha).
@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let near = g.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(near.xyz / near.w);
    let floor_ = ball(dir, 0.0);
    // Ground that is not on the card yet still hides what is behind it.
    let hit = floor_.y > floor_.x && floor_.x > 0.0;
    let air = air_between(dir, select(1e9, floor_.x, hit));
    let bright = dot(air.light, vec3<f32>(0.3, 0.5, 0.2));
    // Eyes used to this much light see no stars beside it.
    var left = dot(air.through, vec3<f32>(1.0 / 3.0)) / (1.0 + bright * 30.0);
    left = select(left, 0.0, hit);
    return vec4<f32>(air.light * g.land.z, mix(1.0, left, g.land.z));
}

// The shadows that streamed land and all that stands on it lie in.
@fragment
fn fs_cloud_shadow(in: SkyOut) -> @location(0) vec4<f32> {
    let at = g.shade.xyz + vec3<f32>(in.clip.x, 0.0, in.clip.y) * g.shade.w;
    let light = cloud_shade(at, g.cloud.x, max(g.sun.y, 0.01), g.shade.w);
    return vec4<f32>(light, light, 0.0, 1.0);
}

// ---- The clouds' own passes (render/globe_clouds.rs) --------------------------

@group(1) @binding(0) var depth_tex: DEPTH_TYPE;
@group(1) @binding(1) var half_light: texture_2d<f32>;
@group(1) @binding(2) var half_depth: texture_2d<f32>;

struct CloudOut {
    @location(0) light: vec4<f32>,
    @location(1) depth: vec4<f32>,
};

// At half the picture's width and height.
@fragment
fn fs_clouds(in: SkyOut) -> CloudOut {
    let p = vec2<i32>(in.clip.xy);
    let last = vec2<i32>(textureDimensions(depth_tex)) - 1;
    var near = 0.0;
    var far = 1e9;
    for (var k = 0; k < 4; k++) {
        let d = textureLoad(depth_tex, min(p * 2 + vec2<i32>(k & 1, k >> 1u), last), 0);
        near = max(near, d);
        far = min(far, d);
    }
    // The nearest and the farthest of four in turn, like a chessboard.
    let d = select(far, near, ((p.x + p.y) & 1) == 0);
    let way = g.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(way.xyz / way.w);
    let to = select(1e9, g.depth.x / max(d + g.depth.y, 1e-12) / max(dot(dir, g.ahead.xyz), 0.01), d > 0.0);
    let shift = fract(52.9829189 * fract(dot(in.clip.xy + g.ahead.w * 5.588238, vec2<f32>(0.06711056, 0.00583715))));
    let pixel = length(dpdx(dir)) * 0.5;
    return CloudOut(clouds_along(dir, to, pixel, shift), vec4<f32>(d, 0.0, 0.0, 0.0));
}

// Over the picture: each pixel takes the clouds of the neighbours that end
// as far away as it does.
@fragment
fn fs_clouds_over(in: SkyOut) -> @location(0) vec4<f32> {
    let d = textureLoad(depth_tex, vec2<i32>(in.clip.xy), 0);
    let h = in.clip.xy * 0.5 - 0.5;
    let base = floor(h);
    let f = h - base;
    let last = vec2<i32>(textureDimensions(half_light)) - 1;
    var sum = vec4<f32>(0.0);
    var all_ = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let p = clamp(vec2<i32>(base) + o, vec2<i32>(0), last);
        let there = textureLoad(half_depth, p, 0).r;
        let apart = (there - d) / max(max(there, d), 1e-12);
        let blend = mix(1.0 - f, f, vec2<f32>(o));
        let w = blend.x * blend.y / (1e-3 + apart * apart) + 1e-5;
        sum += textureLoad(half_light, p, 0) * w;
        all_ += w;
    }
    return sum / all_;
}
