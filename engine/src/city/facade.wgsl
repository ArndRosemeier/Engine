// Windows with rooms behind them. `uv` counts bays along the wall and
// storeys up it; 256 storeys on begins the next kind of front.
//
// params[0]: x how much of the city's light is on, y the share of rooms lit,
// z how bright a lamp is, w how bright a room is by day.

struct Room {
    color: vec3<f32>,
    glow: vec3<f32>,
};

fn mixed(a: u32, b: u32, c: u32) -> u32 {
    var x = a * 374761393u + b * 668265263u + c * 2246822519u;
    x = (x ^ (x >> 13u)) * 1274126177u;
    x = (x ^ (x >> 16u)) * 2654435769u;
    return x ^ (x >> 15u);
}

fn share(at: vec2<f32>, k: u32) -> f32 {
    return f32(mixed(u32(i32(at.x) + 32768), u32(i32(at.y) + 32768), k) & 0xffffu) / 65535.0;
}

fn in_box(p: vec2<f32>, lo: vec2<f32>, hi: vec2<f32>) -> f32 {
    return select(0.0, 1.0, all(p > lo) && all(p < hi));
}

// What one sees through the glass: a box of a room with a lamp, a back wall,
// furniture half way in, curtains and blinds.
// `cell`: which room, `p`: where on the glass (m), `size`: the room (m),
// `d`: the way one looks: along, up, in.
fn look_in(cell: vec2<f32>, p: vec2<f32>, size: vec3<f32>, d: vec3<f32>, shop: bool) -> Room {
    let into = max(d.z, 0.02);
    let tx = select(p.x, size.x - p.x, d.x > 0.0) / max(abs(d.x), 1e-4);
    let ty = select(p.y, size.y - p.y, d.y > 0.0) / max(abs(d.y), 1e-4);
    let tz = size.z / into;
    let t = min(min(tx, ty), tz);
    let hit = vec3<f32>(p, 0.0) + vec3<f32>(d.xy, into) * t;
    let h1 = share(cell, 1u);
    let h2 = share(cell, 2u);
    let h3 = share(cell, 3u);
    let h4 = share(cell, 4u);

    let wall = mix(vec3<f32>(0.62, 0.58, 0.51), mix(vec3<f32>(0.50, 0.55, 0.56), vec3<f32>(0.58, 0.44, 0.34), h2), step(0.6, h1));
    var c = wall;
    var lamp = 0.0;
    if t == ty {
        if d.y > 0.0 {
            c = vec3<f32>(0.72);
            // Lamps in rows on the ceiling.
            let g = abs(fract(hit.xz / vec2<f32>(1.5, 2.0)) - 0.5);
            lamp = step(max(g.x * 3.0, g.y), 0.16);
        } else {
            let board = fract(hit.x * 5.0) * 0.06;
            c = mix(vec3<f32>(0.36, 0.25, 0.16), vec3<f32>(0.30, 0.30, 0.31), step(0.55, h3)) * (0.94 + board);
        }
    } else if t == tz {
        // Shelves, a door, pictures.
        let q = hit.xy / size.xy;
        let shelf = step(0.45, h4);
        let row = vec2<f32>(floor(hit.x * 5.0), floor(hit.y * 2.6));
        let thing = share(row + cell * 7.0, 9u);
        let on = shelf * in_box(q, vec2<f32>(0.1, 0.05), vec2<f32>(0.62, 0.78)) * step(0.2, fract(hit.y * 2.6));
        c = mix(c, mix(vec3<f32>(0.24, 0.13, 0.08), vec3<f32>(0.55, 0.48, 0.36), thing) * (0.4 + thing), on);
        c = mix(c, vec3<f32>(0.20, 0.15, 0.11), in_box(q, vec2<f32>(0.70, 0.0), vec2<f32>(0.70 + 0.95 / size.x, 0.66)));
        c = mix(c, vec3<f32>(0.25, 0.32, 0.36) * (0.6 + h3), (1.0 - shelf) * in_box(q, vec2<f32>(0.22, 0.42), vec2<f32>(0.5, 0.72)));
    }
    // What stands in the room.
    let half_way = size.z * mix(0.3, 0.55, h3);
    let tf = half_way / into;
    if tf < t {
        let q = p + d.xy * tf;
        let n = floor(q.x / 0.8);
        let k = share(vec2<f32>(n, cell.y) + cell * 3.0, 5u);
        var top = select(0.0, 0.45 + 0.5 * k, k > 0.35);
        // Now and then somebody, or a plant.
        let x = abs(fract(q.x / 0.8) - 0.5) * 0.8;
        if k > 0.86 {
            top = select(0.0, 1.72, x < 0.2 - 0.12 * smoothstep(1.3, 1.6, q.y));
        }
        if q.y < top {
            c = mix(vec3<f32>(0.16, 0.13, 0.11), vec3<f32>(0.36, 0.33, 0.28), share(vec2<f32>(n, cell.x), 6u));
            lamp = 0.0;
        }
    }
    let deep = min(hit.z, half_way * 2.0);
    let day = exp(-deep * 0.24) * m_day;
    // Shops keep their lamps on by day, and a few rooms do.
    let on = select(step(share(cell, 7u), m_share) * max(m_night, 0.12), max(m_night * 0.34, 0.22), shop);
    let tone = mix(vec3<f32>(1.0, 0.62, 0.32), vec3<f32>(1.0, 0.86, 0.70), share(cell, 8u));
    let near_lamp = 0.5 + 0.5 * hit.y / size.y;
    var out: Room;
    out.color = c * day;
    out.glow = tone * (c * near_lamp + vec3<f32>(lamp * 2.5)) * on * m_lamp * (0.45 + 0.9 * share(cell, 10u));

    if !shop {
        // Curtains a hand behind the glass.
        let q = p + d.xy * (0.12 / into);
        let drawn = max(h4 * 1.5 - 0.55, 0.06);
        let side = abs(q.x / size.x - 0.5) * 2.0;
        if side > 1.0 - drawn {
            let fold = 0.75 + 0.25 * sin(q.x * 42.0 + h1 * 9.0);
            let cloth = mix(vec3<f32>(0.66, 0.63, 0.57), vec3<f32>(0.42, 0.44, 0.47), step(0.72, h2)) * fold;
            out.color = cloth * 0.62 * min(m_day * 1.6, 1.0);
            out.glow = cloth * tone * on * m_lamp * 0.34;
        }
        if q.y / size.y > 1.0 - max(h3 * 1.3 - 0.75, 0.0) {
            let slat = 0.8 + 0.2 * step(0.3, fract(q.y * 14.0));
            out.color = vec3<f32>(0.62, 0.61, 0.58) * slat * 0.6 * min(m_day * 1.6, 1.0);
            out.glow = tone * slat * on * m_lamp * 0.22;
        }
    }
    return out;
}

var<private> m_night: f32;
var<private> m_share: f32;
var<private> m_lamp: f32;
var<private> m_day: f32;

// A row of the styles, and the storey in it.
fn row_of(v: f32) -> i32 {
    return clamp(i32(floor(v / 256.0)), 0, 15);
}

struct Pane {
    color: vec3<f32>,
    glow: vec3<f32>,
};

// How much of the mean light a patch of `k` rooms gives: most are nearly dark,
// a few far brighter.
fn lit_patch(cell: vec2<f32>, k: vec2<f32>) -> f32 {
    let h = share(floor(cell / k), 91u + u32(k.x) + 8u * u32(k.y));
    let q = h * h * h * h;
    return 0.03 + 5.5 * q * q;
}

// Light seen from afar, `wide` rooms to a pixel: in patches about a pixel
// wide however far off one is, with dark storeys between, so that a tower
// never turns into one even block.
fn far_glow(cell: vec2<f32>, wide: vec2<f32>) -> f32 {
    let level = max(log2(max(wide, vec2<f32>(1e-3)) * 1.1), vec2<f32>(0.0));
    let k = exp2(floor(level));
    let f = fract(level);
    let low = mix(lit_patch(cell, k), lit_patch(cell, k * vec2<f32>(2.0, 1.0)), f.x);
    let high = mix(lit_patch(cell, k * vec2<f32>(1.0, 2.0)), lit_patch(cell, k * 2.0), f.x);
    let storey = share(vec2<f32>(7.0, floor(cell.y / k.y)), 57u);
    return mix(low, high, f.y) * select(1.0, 0.2, storey < 0.25);
}

// The glass at `uv`, averaged when a bay is smaller than a pixel or two.
fn pane(m: MaterialIn, row: i32, uv: vec2<f32>, wide: vec2<f32>) -> Pane {
    let s = SIZES[row];
    let in_room = s.z;
    let cell = vec2<f32>(floor(uv.x / in_room), floor(uv.y));
    let f = vec2<f32>(fract(uv.x / in_room), fract(uv.y));
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let n = normalize(m.normal);
    let along = normalize(cross(up, n));
    let d = vec3<f32>(-dot(m.view_dir, along), -m.view_dir.y, dot(m.view_dir, n));
    let size = vec3<f32>(s.x * in_room, s.y, s.w);
    var o: Pane;
    let blur = clamp(max(wide.x / in_room, wide.y) * 2.2 - 0.25, 0.0, 1.0);
    let mean_glow = vec3<f32>(1.0, 0.72, 0.46) * 0.34 * m_share * m_night * m_lamp;
    o.color = vec3<f32>(0.19, 0.185, 0.175) * m_day;
    o.glow = mean_glow * far_glow(cell, wide / vec2<f32>(in_room, 1.0));
    if blur < 1.0 {
        let r = look_in(cell + vec2<f32>(0.0, f32(row) * 61.0), f * size.xy, size, d, row == 0);
        o.color = mix(r.color, o.color, blur);
        o.glow = mix(r.glow, o.glow, blur);
    }
    return o;
}

fn start(m: MaterialIn) {
    m_night = m.params[0].x;
    m_share = m.params[0].y;
    m_lamp = m.params[0].z;
    m_day = m.params[0].w;
}
