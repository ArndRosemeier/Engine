// Dust, gravel and broken stone without weather, for asteroids, comets and
// drifting rocks. The texture coordinates say which cube of the body this is
// (asteroid/mesh.rs, place_uv), so nothing shows where two cubes meet.

struct AstroPlace {
    cube: vec3<i32>,   // whole finest cubes from the body's middle
    at: vec3<f32>,     // metres from there
    block: bool,
};

fn astro_place(m: MaterialIn) -> AstroPlace {
    let low = i32(round(m.uv.x));
    let code = i32(round(fract(m.uv.y + 0.001) * 64.0));
    let finest = 4.0 * exp2(-f32(code & 31));
    var p: AstroPlace;
    p.cube = vec3<i32>(low & 255, low >> 8u, i32(floor(m.uv.y + 0.001)));
    p.at = m.object_pos;
    p.block = code >= 32;
    if finest < 4.0 {
        p.at += vec3<f32>(p.cube) * finest;
        p.cube = vec3<i32>(0);
    }
    return p;
}

fn astro_hash(c: vec3<i32>, salt: u32) -> vec4<f32> {
    let v = vec3<u32>(c);
    var h = v.x * 0x85EBCA77u ^ (v.y * 0x9E3779B1u + 0x165667B1u) ^ (v.z * 0xC2B2AE3Du + salt);
    h = (h ^ (h >> 16u)) * 0x21F0AAADu;
    h = (h ^ (h >> 15u)) * 0x735A2D97u;
    h = h ^ (h >> 15u);
    let k = (h ^ (h >> 13u)) * 0x5BD1E995u;
    return vec4<f32>(vec4<u32>(h & 1023u, h >> 10u & 1023u, h >> 20u & 1023u, k >> 22u)) / 1023.0;
}

// Cells `n` to four metres: the cell and how far into it.
fn astro_cell(p: AstroPlace, n: i32) -> array<vec3<f32>, 2> {
    let q = p.at * (f32(n) * 0.25);
    return array<vec3<f32>, 2>(floor(q), fract(q));
}

// Smooth lumps: the slope in xyz, the height in w, both about -1 to 1.
fn astro_lumps(p: AstroPlace, n: i32, salt: u32) -> vec4<f32> {
    let c = astro_cell(p, n);
    let base = vec3<i32>(c[0]) + p.cube * n;
    let f = c[1];
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let dw = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    var v: array<f32, 8>;
    var g = vec3<f32>(0.0);
    for (var i = 0; i < 8; i++) {
        let o = vec3<i32>(i & 1, i >> 1u & 1, i >> 2u);
        let s = astro_hash(base + o, salt).xyz * 2.0 - 1.0;
        v[i] = dot(s, f - vec3<f32>(o));
        let a = mix(1.0 - w, w, vec3<f32>(o));
        g += s * a.x * a.y * a.z;
    }
    let x = vec4<f32>(mix(v[0], v[1], w.x), mix(v[2], v[3], w.x), mix(v[4], v[5], w.x), mix(v[6], v[7], w.x));
    let y = vec2<f32>(mix(x.x, x.y, w.y), mix(x.z, x.w, w.y));
    let dx = mix(mix(v[1] - v[0], v[3] - v[2], w.y), mix(v[5] - v[4], v[7] - v[6], w.y), w.z);
    let dy = mix(x.y - x.x, x.w - x.z, w.z);
    g += dw * vec3<f32>(dx, dy, y.y - y.x);
    return vec4<f32>(g, mix(y.x, y.y, w.z)) * 1.3;
}

// Stones lying side by side: slope, height (0 between them), and a tone.
struct AstroStones { slope: vec3<f32>, height: f32, tone: f32 };

fn astro_stones(p: AstroPlace, n: i32, salt: u32, share: f32) -> AstroStones {
    var q = p;
    q.at -= 2.0 / f32(n); // half a cell
    let c = astro_cell(q, n);
    let base = vec3<i32>(c[0]) + p.cube * n;
    var s: AstroStones;
    for (var i = 0; i < 8; i++) {
        let o = vec3<i32>(i & 1, i >> 1u & 1, i >> 2u);
        let h = astro_hash(base + o, salt);
        if h.w > share { continue; }
        let d = c[1] - vec3<f32>(o) - (h.xyz - 0.5) * 0.5;
        // Not balls: each is cut askew by a side of its own.
        let way = normalize(h.zxy - 0.5 + vec3<f32>(0.001));
        let r = 0.3 + 0.2 * fract(h.w * 37.0);
        let flat = dot(d, way);
        let k = d + way * max(flat, 0.0) * 0.8;
        let high = 1.0 - dot(k, k) / (r * r);
        if high > s.height {
            s.height = high;
            s.slope = -2.0 * k / (r * r);
            s.tone = h.y - 0.5;
        }
    }
    return s;
}

fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let p = astro_place(m);
    let dx = dpdx(m.seen_pos);
    let dy = dpdy(m.seen_pos);
    let ox = dpdx(m.object_pos);
    let oy = dpdy(m.object_pos);
    let foot = max(length(dx), length(dy));
    // Slopes of a height in metres, per metre along the body's own axes.
    var slope = vec3<f32>(0.0);
    var tone = 0.0;
    var hollow = 1.0;
    let rock = select(0.0, 1.0, p.block);
    if p.block {
        // Broken stone: some of it smooth where it split, some rough; cracks
        // along its joints, pits, and few of any one size.
        var n = 1;
        for (var i = 0; i < 9; i++) {
            let size = 4.0 / f32(n);
            let see = 1.0 - smoothstep(0.2, 0.55, foot / size);
            if see <= 0.0 { break; }
            let l = astro_lumps(p, n, 11u + u32(i));
            // Where the size above was high, this one is strong.
            let strong = clamp(0.35 + tone * 2.2, 0.06, 1.0);
            slope += l.xyz * see * 0.2 * strong;
            // A crack runs where the lumps cross nothing.
            let d = abs(l.w) * size / max(length(l.xyz), 0.35);
            let wide = max(size * 0.018, foot * 0.7);
            let crack = (1.0 - smoothstep(0.0, wide, d)) * see * select(0.0, 1.0, i < 5 && (i & 1) == 0) * strong;
            hollow *= 1.0 - 0.5 * crack;
            slope += sign(l.w) * l.xyz * crack * 0.5;
            tone += l.w * see * 0.12;
            n = (n * 9 + 4) / 5;
        }
    } else {
        var n = 2;
        for (var i = 0; i < 7; i++) {
            let size = 4.0 / f32(n);
            let see = 1.0 - smoothstep(0.2, 0.55, foot / size);
            if see <= 0.0 { break; }
            let l = astro_lumps(p, n, 11u + u32(i));
            slope += l.xyz * see * 0.13;
            tone += l.w * see * 0.10;
            n *= 2;
        }
    }
    if !p.block {
        // Gravel in three sizes, more of it in some places than in others.
        var stony = 0.75;
        if foot < 2.0 {
            stony = clamp(0.62 + astro_lumps(p, 1, 71u).w * 1.1, 0.15, 1.0);
        }
        var g = 16;
        for (var i = 0; i < 3; i++) {
            let size = 4.0 / f32(g);
            let see = 1.0 - smoothstep(0.15, 0.45, foot / size);
            if see <= 0.0 { break; }
            let s = astro_stones(p, g, 31u + u32(i), stony);
            let on = smoothstep(0.0, 0.25, s.height);
            slope = mix(slope, slope * 0.5 + s.slope * 0.2, on * see);
            tone += s.tone * on * see * 0.35;
            hollow *= mix(1.0, mix(0.62, 1.08, smoothstep(0.0, 0.5, s.height)), see);
            g = g * 5 / 2;
        }
    }
    // The slope on the screen, turned back into the world's axes.
    let N = normalize(m.normal);
    let sx = dot(slope, ox);
    let sy = dot(slope, oy);
    let rx = cross(dy, N);
    let ry = cross(N, dx);
    let det = dot(dx, rx);
    let lean = (rx * sx + ry * sy) * sign(det);
    o.normal = normalize(abs(det) * N - lean);
    var c = base.color.rgb * clamp(1.0 + tone, 0.3, 1.9) * hollow;
    // Dust without air throws light back, as the full moon does: no darker
    // at its rim. (Turns the lit shader's Lambert into Lommel-Seeliger.)
    let sun = max(dot(o.normal, sun_from(m.world_pos)), 0.0);
    let eye = max(dot(o.normal, m.view_dir), 0.0);
    c *= mix(1.0, clamp(1.15 / (sun + eye + 0.15), 0.55, 1.7), 0.8);
    o.color = vec4<f32>(c, base.color.a);
    // Bare metal shows where dust does not lie: in the blocks and on the
    // steep. Broken and sandblasted, so no mirror.
    let bare = base.metallic * mix(0.45, 1.0, rock);
    o.roughness = mix(mix(0.96, 0.9, rock), 0.5, bare);
    o.metallic = bare * 0.6;
    o.soft = 0.0;
    return o;
}
